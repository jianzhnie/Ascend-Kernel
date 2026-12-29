#pragma once

#include "vector.h"

namespace ascend_kernel {
using namespace AscendC;

// Scalar exponential used by the independent attention kernel.  The Ascend C
// device headers do not expose the host libc expf symbol to AICore code, so we
// use range reduction to keep the approximation stable over the softmax range.
__aicore__ inline float FastExp(float value) {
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

__aicore__ inline void FlashAttention(
    GM_ADDR query_address, GM_ADDR key_address, GM_ADDR value_address,
    GM_ADDR mask_address, GM_ADDR output_address, uint32_t batch_size,
    uint32_t query_length, uint32_t key_length, uint32_t query_heads,
    uint32_t key_heads, uint32_t query_dimension, uint32_t value_dimension,
    float scale, bool causal) {
    auto query = reinterpret_cast<__gm__ float*>(query_address);
    auto key = reinterpret_cast<__gm__ float*>(key_address);
    auto value = reinterpret_cast<__gm__ float*>(value_address);
    auto mask = reinterpret_cast<__gm__ uint8_t*>(mask_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    const uint32_t groups = query_heads / key_heads;
    const uint32_t tasks = batch_size * query_length * query_heads;
    for (uint32_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint32_t batch = task / (query_length * query_heads);
        const uint32_t query_position = (task / query_heads) % query_length;
        const uint32_t query_head = task % query_heads;
        const uint32_t key_head = query_head / groups;
        const uint32_t query_offset =
            ((batch * query_length + query_position) * query_heads + query_head) *
            query_dimension;
        const uint32_t output_offset =
            ((batch * query_length + query_position) * query_heads + query_head) *
            value_dimension;
        float maximum = -3.402823466e+38F;
        for (uint32_t key_position = 0; key_position < key_length; ++key_position) {
            const bool causal_valid = !causal ||
                key_position <= key_length - query_length + query_position;
            const bool mask_valid = mask_address == nullptr ||
                mask[(batch * query_length + query_position) * key_length + key_position];
            if (!causal_valid || !mask_valid) {
                continue;
            }
            const uint32_t key_offset =
                ((batch * key_length + key_position) * key_heads + key_head) * query_dimension;
            float score = 0.0F;
            for (uint32_t dimension = 0; dimension < query_dimension; ++dimension) {
                score += query[query_offset + dimension] * key[key_offset + dimension];
            }
            maximum = score * scale > maximum ? score * scale : maximum;
        }
        float denominator = 0.0F;
        for (uint32_t dimension = 0; dimension < value_dimension; ++dimension) {
            output[output_offset + dimension] = 0.0F;
        }
        for (uint32_t key_position = 0; key_position < key_length; ++key_position) {
            const bool causal_valid = !causal ||
                key_position <= key_length - query_length + query_position;
            const bool mask_valid = mask_address == nullptr ||
                mask[(batch * query_length + query_position) * key_length + key_position];
            if (!causal_valid || !mask_valid) {
                continue;
            }
            const uint32_t key_offset =
                ((batch * key_length + key_position) * key_heads + key_head) * query_dimension;
            float score = 0.0F;
            for (uint32_t dimension = 0; dimension < query_dimension; ++dimension) {
                score += query[query_offset + dimension] * key[key_offset + dimension];
            }
            const float probability = FastExp(score * scale - maximum);
            denominator += probability;
            const uint32_t value_offset =
                ((batch * key_length + key_position) * key_heads + key_head) * value_dimension;
            for (uint32_t dimension = 0; dimension < value_dimension; ++dimension) {
                output[output_offset + dimension] += probability * value[value_offset + dimension];
            }
        }
        const float inverse_denominator = denominator > 0.0F ? 1.0F / denominator : 0.0F;
        for (uint32_t dimension = 0; dimension < value_dimension; ++dimension) {
            output[output_offset + dimension] *= inverse_denominator;
        }
    }
}

__aicore__ inline void RotaryPositionEmbedding(
    GM_ADDR input_address, GM_ADDR cosine_address, GM_ADDR sine_address,
    GM_ADDR output_address, uint32_t batch_size, uint32_t sequence_length,
    uint32_t heads, uint32_t hidden_dimension, uint32_t rotary_dimension,
    bool interleaved) {
    auto input = FloatTensor(input_address);
    auto cosine = FloatTensor(cosine_address);
    auto sine = FloatTensor(sine_address);
    auto output = FloatTensor(output_address);
    const uint32_t half_dimension = rotary_dimension / 2;
    const uint32_t rows = batch_size * sequence_length * heads;
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        const uint32_t sequence_index = (row / heads) % sequence_length;
        const uint32_t row_offset = row * hidden_dimension;
        if (interleaved) {
            auto values = BufferAt(0);
            auto result = BufferAt(1);
            auto angles_cosine = BufferAt(2);
            auto angles_sine = BufferAt(3);
            DataCopy(values, input[row_offset], hidden_dimension);
            DataCopy(angles_cosine, cosine[sequence_index * rotary_dimension], rotary_dimension);
            DataCopy(angles_sine, sine[sequence_index * rotary_dimension], rotary_dimension);
            for (uint32_t pair = 0; pair < half_dimension; ++pair) {
                const float first = values.GetValue(pair * 2);
                const float second = values.GetValue(pair * 2 + 1);
                const float cosine_value = angles_cosine.GetValue(pair * 2);
                const float sine_value = angles_sine.GetValue(pair * 2);
                result.SetValue(pair * 2, first * cosine_value - second * sine_value);
                result.SetValue(pair * 2 + 1, second * cosine_value + first * sine_value);
            }
            DataCopy(output[row_offset], result, rotary_dimension);
        } else {
            for (uint32_t offset = 0; offset < half_dimension; offset += kMaxRow) {
                const uint32_t width = (half_dimension - offset < kMaxRow)
                                           ? half_dimension - offset
                                           : kMaxRow;
                auto first = BufferAt(0);
                auto second = BufferAt(1);
                auto angles_cosine = BufferAt(2);
                auto angles_sine = BufferAt(3);
                auto result = BufferAt(4);
                auto work = BufferAt(5);
                DataCopy(first, input[row_offset + offset], width);
                DataCopy(second, input[row_offset + half_dimension + offset], width);
                DataCopy(angles_cosine, cosine[sequence_index * rotary_dimension + offset], width);
                DataCopy(angles_sine, sine[sequence_index * rotary_dimension + offset], width);
                PipeBarrier<PIPE_ALL>();
                Mul(result, first, angles_cosine, width);
                Mul(work, second, angles_sine, width);
                PipeBarrier<PIPE_V>();
                Sub(result, result, work, width);
                PipeBarrier<PIPE_ALL>();
                DataCopy(output[row_offset + offset], result, width);
                Mul(result, second, angles_cosine, width);
                Mul(work, first, angles_sine, width);
                PipeBarrier<PIPE_V>();
                Add(result, result, work, width);
                PipeBarrier<PIPE_ALL>();
                DataCopy(output[row_offset + half_dimension + offset], result, width);
            }
        }
        if (rotary_dimension < hidden_dimension) {
            auto tail = BufferAt(0);
            const uint32_t tail_width = hidden_dimension - rotary_dimension;
            DataCopy(tail, input[row_offset + rotary_dimension], tail_width);
            DataCopy(output[row_offset + rotary_dimension],
                     tail, tail_width);
        }
    }
}

__aicore__ inline void CausalConv(
    GM_ADDR input_address, GM_ADDR weight_address, GM_ADDR bias_address,
    GM_ADDR residual_address, GM_ADDR output_address, uint32_t batch_size,
    uint32_t sequence_length, uint32_t channels, uint32_t kernel_width,
    bool activate) {
    auto input = FloatTensor(input_address);
    auto weight = FloatTensor(weight_address);
    auto output = FloatTensor(output_address);
    auto bias = FloatTensor(bias_address);
    auto residual = FloatTensor(residual_address);
    auto values = BufferAt(0);
    auto coefficients = BufferAt(1);
    auto result = BufferAt(2);
    auto product = BufferAt(3);
    const uint32_t rows = batch_size * sequence_length;
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        const uint32_t batch = row / sequence_length;
        const uint32_t time = row % sequence_length;
        for (uint32_t channel_offset = 0; channel_offset < channels;
             channel_offset += kMaxRow) {
            const uint32_t width = (channels - channel_offset < kMaxRow)
                                       ? channels - channel_offset
                                       : kMaxRow;
            Duplicate(result, 0.0f, width);
            for (uint32_t tap = 0; tap < kernel_width; ++tap) {
                const int32_t source_time = static_cast<int32_t>(time) +
                                            static_cast<int32_t>(tap) -
                                            static_cast<int32_t>(kernel_width - 1);
                if (source_time < 0) {
                    Duplicate(values, 0.0f, width);
                } else {
                    DataCopy(values,
                             input[(batch * sequence_length + source_time) * channels +
                                   channel_offset],
                             width);
                }
                DataCopy(coefficients, weight[tap * channels + channel_offset], width);
                PipeBarrier<PIPE_ALL>();
                Mul(product, values, coefficients, width);
                PipeBarrier<PIPE_V>();
                Add(result, result, product, width);
                PipeBarrier<PIPE_V>();
            }
            if (bias_address != nullptr) {
                DataCopy(coefficients, bias[channel_offset], width);
                PipeBarrier<PIPE_ALL>();
                Add(result, result, coefficients, width);
            }
            if (activate) {
                PipeBarrier<PIPE_ALL>();
                Activate(SILU, result, values, result, width);
            }
            if (residual_address != nullptr) {
                DataCopy(values, residual[row * channels + channel_offset], width);
                PipeBarrier<PIPE_ALL>();
                Add(result, result, values, width);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(output[row * channels + channel_offset], result, width);
        }
    }
}

__aicore__ inline void CausalConvUpdate(
    GM_ADDR hidden_address, GM_ADDR state_address, GM_ADDR weight_address,
    GM_ADDR bias_address, GM_ADDR output_address, GM_ADDR new_state_address,
    uint32_t batch_size, uint32_t channels, uint32_t kernel_width, bool activate) {
    auto hidden = FloatTensor(hidden_address);
    auto state = FloatTensor(state_address);
    auto weight = FloatTensor(weight_address);
    auto bias = FloatTensor(bias_address);
    auto output = FloatTensor(output_address);
    auto new_state = FloatTensor(new_state_address);
    auto values = BufferAt(0);
    auto coefficients = BufferAt(1);
    auto result = BufferAt(2);
    auto product = BufferAt(3);
    for (uint32_t row = GetBlockIdx(); row < batch_size * channels;
         row += GetBlockNum()) {
        const uint32_t batch = row / channels;
        const uint32_t channel = row % channels;
        Duplicate(result, 0.0f, 1);
        for (uint32_t tap = 0; tap < kernel_width; ++tap) {
            if (tap + 1 == kernel_width) {
                DataCopy(values, hidden[batch * channels + channel], 1);
            } else {
                DataCopy(values,
                         state[(batch * channels + channel) * (kernel_width - 1) + tap],
                         1);
            }
            DataCopy(coefficients, weight[channel * kernel_width + tap], 1);
            PipeBarrier<PIPE_ALL>();
            Mul(product, values, coefficients, 1);
            PipeBarrier<PIPE_V>();
            Add(result, result, product, 1);
        }
        if (bias_address != nullptr) {
            DataCopy(coefficients, bias[channel], 1);
            PipeBarrier<PIPE_ALL>();
            Add(result, result, coefficients, 1);
        }
        if (activate) {
            PipeBarrier<PIPE_ALL>();
            Activate(SILU, result, values, result, 1);
        }
        DataCopy(output[batch * channels + channel], result, 1);
        if (kernel_width > 2) {
            for (uint32_t tap = 0; tap < kernel_width - 2; ++tap) {
                DataCopy(values,
                         state[(batch * channels + channel) * (kernel_width - 1) + tap + 1],
                         1);
                DataCopy(new_state[(batch * channels + channel) * (kernel_width - 2) + tap],
                         values, 1);
            }
        }
        DataCopy(values, hidden[batch * channels + channel], 1);
        DataCopy(new_state[(batch * channels + channel) * (kernel_width - 2) +
                           kernel_width - 2],
                 values, 1);
    }
}

__aicore__ inline void PagedCacheRead(
    GM_ADDR key_cache_address, GM_ADDR value_cache_address, GM_ADDR block_table_address,
    GM_ADDR sequence_lengths_address, GM_ADDR key_address, GM_ADDR value_address,
    GM_ADDR valid_address, uint32_t batch_size, uint32_t block_count,
    uint32_t heads, uint32_t block_size, uint32_t head_dimension, uint32_t maximum_length) {
    auto key_cache = FloatTensor(key_cache_address);
    auto value_cache = FloatTensor(value_cache_address);
    auto key = FloatTensor(key_address);
    auto value = FloatTensor(value_address);
    auto block_table = reinterpret_cast<__gm__ int64_t*>(block_table_address);
    auto sequence_lengths = reinterpret_cast<__gm__ int64_t*>(sequence_lengths_address);
    auto valid = reinterpret_cast<__gm__ uint8_t*>(valid_address);
    auto transfer = BufferAt(0);
    for (uint32_t batch = GetBlockIdx(); batch < batch_size; batch += GetBlockNum()) {
        const uint32_t sequence_length = static_cast<uint32_t>(sequence_lengths[batch]);
        for (uint32_t position = 0; position < maximum_length; ++position) {
            const bool is_valid = position < sequence_length;
            valid[batch * maximum_length + position] = is_valid ? 1 : 0;
            if (!is_valid) {
                continue;
            }
            const uint32_t block = static_cast<uint32_t>(
                block_table[batch * ((maximum_length + block_size - 1) / block_size) +
                            position / block_size]);
            const uint32_t offset = position % block_size;
            for (uint32_t head = 0; head < heads; ++head) {
                const uint32_t cache_offset =
                    (((batch * block_count + block) * heads + head) * block_size + offset) *
                    head_dimension;
                const uint32_t output_offset =
                    ((batch * maximum_length + position) * heads + head) * head_dimension;
                DataCopy(transfer, key_cache[cache_offset], head_dimension);
                PipeBarrier<PIPE_ALL>();
                DataCopy(key[output_offset], transfer, head_dimension);
                DataCopy(transfer, value_cache[cache_offset], head_dimension);
                PipeBarrier<PIPE_ALL>();
                DataCopy(value[output_offset], transfer, head_dimension);
            }
        }
    }
}

__aicore__ inline void PagedCacheWrite(
    GM_ADDR key_cache_address, GM_ADDR value_cache_address, GM_ADDR key_address,
    GM_ADDR value_address, GM_ADDR block_table_address, GM_ADDR positions_address,
    uint32_t batch_size, uint32_t sequence_length, uint32_t block_count,
    uint32_t heads, uint32_t block_size, uint32_t head_dimension) {
    auto key_cache = FloatTensor(key_cache_address);
    auto value_cache = FloatTensor(value_cache_address);
    auto key = FloatTensor(key_address);
    auto value = FloatTensor(value_address);
    auto block_table = reinterpret_cast<__gm__ int64_t*>(block_table_address);
    auto positions = reinterpret_cast<__gm__ int64_t*>(positions_address);
    auto transfer = BufferAt(0);
    const uint32_t table_width = (sequence_length + block_size - 1) / block_size;
    for (uint32_t batch = GetBlockIdx(); batch < batch_size; batch += GetBlockNum()) {
        for (uint32_t position = 0; position < sequence_length; ++position) {
            const int64_t logical_position = positions[batch * sequence_length + position];
            if (logical_position < 0) {
                continue;
            }
            const uint32_t block = static_cast<uint32_t>(
                block_table[batch * table_width + logical_position / block_size]);
            const uint32_t offset = static_cast<uint32_t>(logical_position) % block_size;
            for (uint32_t head = 0; head < heads; ++head) {
                const uint32_t cache_offset =
                    (((batch * block_count + block) * heads + head) * block_size + offset) *
                    head_dimension;
                const uint32_t input_offset =
                    ((batch * sequence_length + position) * heads + head) * head_dimension;
                DataCopy(transfer, key[input_offset], head_dimension);
                PipeBarrier<PIPE_ALL>();
                DataCopy(key_cache[cache_offset], transfer, head_dimension);
                DataCopy(transfer, value[input_offset], head_dimension);
                PipeBarrier<PIPE_ALL>();
                DataCopy(value_cache[cache_offset], transfer, head_dimension);
            }
        }
    }
}
}  // namespace ascend_kernel
