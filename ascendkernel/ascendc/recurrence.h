#pragma once

#include "vector.h"

namespace ascend_kernel {
using namespace AscendC;

// The recurrence kernels intentionally keep the state in GM.  This gives every
// public recurrence entry point an independent device implementation and keeps
// the state layout identical to the PyTorch/Triton contract.
__aicore__ inline float RecurrenceExp(float value) {
    const float clamped = value < -16.0F ? -16.0F : (value > 0.0F ? 0.0F : value);
    const float inv_ln2 = 1.4426950408889634F;
    int32_t exponent = static_cast<int32_t>(clamped * inv_ln2);
    if (static_cast<float>(exponent) * 0.6931471805599453F > clamped) {
        --exponent;
    }
    const float remainder = clamped - static_cast<float>(exponent) * 0.6931471805599453F;
    const float polynomial = 1.0F + remainder *
        (1.0F + remainder *
        (0.5F + remainder *
        (0.1666666666666667F + remainder *
        (0.0416666666666667F + remainder * 0.0083333333333333F))));
    float scale = 1.0F;
    if (exponent < 0) {
        for (int32_t index = 0; index < -exponent; ++index) {
            scale *= 0.5F;
        }
    } else {
        for (int32_t index = 0; index < exponent; ++index) {
            scale *= 2.0F;
        }
    }
    return polynomial * scale;
}

__aicore__ inline float RecurrenceFactor(
    __gm__ const float* values, uint32_t row, uint32_t feature, uint32_t width) {
    return values[row * width + (width == 1 ? 0 : feature)];
}

__aicore__ inline void GatedDeltaRule(
    GM_ADDR query_address, GM_ADDR key_address, GM_ADDR value_address,
    GM_ADDR decay_address, GM_ADDR beta_address, GM_ADDR initial_address,
    GM_ADDR output_address, GM_ADDR final_address, uint32_t batch_size,
    uint32_t sequence_length, uint32_t query_heads, uint32_t key_heads,
    uint32_t value_heads, uint32_t key_dimension, uint32_t value_dimension,
    uint32_t decay_width, uint32_t beta_width, float scale) {
    auto query = reinterpret_cast<__gm__ const float*>(query_address);
    auto key = reinterpret_cast<__gm__ const float*>(key_address);
    auto value = reinterpret_cast<__gm__ const float*>(value_address);
    auto decay = reinterpret_cast<__gm__ const float*>(decay_address);
    auto beta = reinterpret_cast<__gm__ const float*>(beta_address);
    auto initial = reinterpret_cast<__gm__ const float*>(initial_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    auto final_state = reinterpret_cast<__gm__ float*>(final_address);
    const uint32_t tasks = batch_size * value_heads;
    for (uint32_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint32_t batch = task / value_heads;
        const uint32_t value_head = task % value_heads;
        const uint32_t query_head = query_heads >= value_heads
                                        ? value_head * (query_heads / value_heads)
                                        : value_head / (value_heads / query_heads);
        const uint32_t state_base =
            (batch * value_heads + value_head) * key_dimension * value_dimension;
        for (uint32_t key_dimension_index = 0; key_dimension_index < key_dimension;
             ++key_dimension_index) {
            for (uint32_t value_dimension_index = 0; value_dimension_index < value_dimension;
                 ++value_dimension_index) {
                final_state[state_base + key_dimension_index * value_dimension +
                            value_dimension_index] =
                    initial[state_base + key_dimension_index * value_dimension +
                            value_dimension_index];
            }
        }
        for (uint32_t sequence_index = 0; sequence_index < sequence_length;
             ++sequence_index) {
            const uint32_t decay_row =
                (batch * sequence_length + sequence_index) * value_heads + value_head;
            const float beta_value = RecurrenceFactor(
                beta, decay_row, 0, beta_width);
            for (uint32_t key_dimension_index = 0; key_dimension_index < key_dimension;
                 ++key_dimension_index) {
                const uint32_t key_head = key_heads == value_heads
                                              ? value_head
                                              : query_head;
                const uint32_t key_offset =
                    ((batch * sequence_length + sequence_index) * key_heads + key_head) *
                    key_dimension + key_dimension_index;
                const float key_value = key[key_offset];
                const float factor = RecurrenceExp(RecurrenceFactor(
                    decay, decay_row, key_dimension_index, decay_width));
                for (uint32_t value_dimension_index = 0;
                     value_dimension_index < value_dimension; ++value_dimension_index) {
                    const uint32_t state_offset =
                        state_base + key_dimension_index * value_dimension + value_dimension_index;
                    const uint32_t value_offset =
                        ((batch * sequence_length + sequence_index) * value_heads + value_head) *
                            value_dimension + value_dimension_index;
                    final_state[state_offset] = factor * final_state[state_offset] +
                        beta_value * key_value * value[value_offset];
                }
            }
            const uint32_t output_base =
                ((batch * sequence_length + sequence_index) * value_heads + value_head) *
                value_dimension;
            for (uint32_t value_dimension_index = 0; value_dimension_index < value_dimension;
                 ++value_dimension_index) {
                float result = 0.0F;
                for (uint32_t key_dimension_index = 0; key_dimension_index < key_dimension;
                     ++key_dimension_index) {
                    const uint32_t query_offset =
                        ((batch * sequence_length + sequence_index) * query_heads + query_head) *
                            key_dimension + key_dimension_index;
                    result += query[query_offset] *
                        final_state[state_base + key_dimension_index * value_dimension +
                                    value_dimension_index];
                }
                output[output_base + value_dimension_index] = result * scale;
            }
        }
    }
}

__aicore__ inline void ChunkDeltaState(
    GM_ADDR key_address, GM_ADDR weights_address, GM_ADDR updated_address,
    GM_ADDR decay_address, GM_ADDR initial_address, GM_ADDR states_address,
    GM_ADDR final_address, uint32_t batch_size, uint32_t sequence_length,
    uint32_t heads, uint32_t key_dimension, uint32_t value_dimension,
    uint32_t decay_width) {
    auto key = reinterpret_cast<__gm__ const float*>(key_address);
    auto weights = reinterpret_cast<__gm__ const float*>(weights_address);
    auto updated = reinterpret_cast<__gm__ const float*>(updated_address);
    auto decay = reinterpret_cast<__gm__ const float*>(decay_address);
    auto initial = reinterpret_cast<__gm__ const float*>(initial_address);
    auto states = reinterpret_cast<__gm__ float*>(states_address);
    auto final_state = reinterpret_cast<__gm__ float*>(final_address);
    const uint32_t tasks = batch_size * heads;
    for (uint32_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint32_t batch = task / heads;
        const uint32_t head = task % heads;
        const uint32_t state_size = key_dimension * value_dimension;
        const uint32_t state_base = (batch * heads + head) * state_size;
        for (uint32_t index = 0; index < state_size; ++index) {
            final_state[state_base + index] = initial[state_base + index];
        }
        for (uint32_t sequence_index = 0; sequence_index < sequence_length;
             ++sequence_index) {
            const uint32_t row = (batch * sequence_length + sequence_index) * heads + head;
            for (uint32_t key_index = 0; key_index < key_dimension; ++key_index) {
                const float factor = RecurrenceExp(RecurrenceFactor(
                    decay, row, key_index, decay_width));
                const float weight = weights[row * key_dimension + key_index];
                const uint32_t key_offset = row * key_dimension + key_index;
                for (uint32_t value_index = 0; value_index < value_dimension; ++value_index) {
                    const uint32_t state_offset = state_base + key_index * value_dimension + value_index;
                    const uint32_t value_offset = row * value_dimension + value_index;
                    final_state[state_offset] = factor * final_state[state_offset] +
                        weight * updated[value_offset];
                    states[(row * key_dimension + key_index) * value_dimension + value_index] =
                        final_state[state_offset];
                }
                (void)key[key_offset];
            }
        }
    }
}

__aicore__ inline void RwkvTimeMix(
    GM_ADDR query_address, GM_ADDR key_address, GM_ADDR value_address,
    GM_ADDR decay_address, GM_ADDR bonus_address, GM_ADDR initial_address,
    GM_ADDR output_address, GM_ADDR final_address, uint32_t batch_size,
    uint32_t sequence_length, uint32_t heads, uint32_t dimension, float scale) {
    auto query = reinterpret_cast<__gm__ const float*>(query_address);
    auto key = reinterpret_cast<__gm__ const float*>(key_address);
    auto value = reinterpret_cast<__gm__ const float*>(value_address);
    auto decay = reinterpret_cast<__gm__ const float*>(decay_address);
    auto bonus = reinterpret_cast<__gm__ const float*>(bonus_address);
    auto initial = reinterpret_cast<__gm__ const float*>(initial_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    auto final_state = reinterpret_cast<__gm__ float*>(final_address);
    const uint32_t tasks = batch_size * heads;
    for (uint32_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint32_t batch = task / heads;
        const uint32_t head = task % heads;
        const uint32_t state_base = (batch * heads + head) * dimension * dimension;
        for (uint32_t index = 0; index < dimension * dimension; ++index) {
            final_state[state_base + index] = initial[state_base + index];
        }
        for (uint32_t sequence_index = 0; sequence_index < sequence_length;
             ++sequence_index) {
            const uint32_t row =
                (batch * sequence_length + sequence_index) * heads + head;
            const float factor = RecurrenceExp(decay[row]);
            for (uint32_t key_index = 0; key_index < dimension; ++key_index) {
                for (uint32_t value_index = 0; value_index < dimension; ++value_index) {
                    const uint32_t state_offset = state_base + key_index * dimension + value_index;
                    final_state[state_offset] = factor * final_state[state_offset] +
                        key[row * dimension + key_index] * value[row * dimension + value_index];
                }
            }
            const uint32_t output_base = row * dimension;
            for (uint32_t value_index = 0; value_index < dimension; ++value_index) {
                float result = 0.0F;
                float key_sum = 0.0F;
                for (uint32_t key_index = 0; key_index < dimension; ++key_index) {
                    result += query[row * dimension + key_index] *
                        final_state[state_base + key_index * dimension + value_index];
                    key_sum += key[row * dimension + key_index];
                }
                output[output_base + value_index] =
                    result * scale + bonus[row] * key_sum * value[row * dimension + value_index];
            }
        }
    }
}
}  // namespace ascend_kernel
