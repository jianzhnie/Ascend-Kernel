#pragma once

#include "vector.h"

namespace ascend_kernel {
using namespace AscendC;

__aicore__ inline void ScaleRows(
    GM_ADDR input_address, GM_ADDR output_address, uint32_t count, uint32_t width,
    float factor) {
    auto input = reinterpret_cast<__gm__ const float*>(input_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t row = GetBlockIdx(); row < count; row += GetBlockNum()) {
        for (uint32_t column = 0; column < width; ++column) {
            output[row * width + column] = input[row * width + column] * factor;
        }
    }
}

__aicore__ inline void ArgmaxRows(
    GM_ADDR input_address, GM_ADDR output_address, uint32_t count, uint32_t width) {
    auto input = reinterpret_cast<__gm__ const float*>(input_address);
    auto output = reinterpret_cast<__gm__ int64_t*>(output_address);
    for (uint32_t row = GetBlockIdx(); row < count; row += GetBlockNum()) {
        uint32_t best = 0;
        float maximum = input[row * width];
        for (uint32_t column = 1; column < width; ++column) {
            const float value = input[row * width + column];
            if (value > maximum) {
                maximum = value;
                best = column;
            }
        }
        output[row] = static_cast<int64_t>(best);
    }
}

__aicore__ inline void TopKRows(
    GM_ADDR input_address, GM_ADDR values_address, GM_ADDR indices_address,
    uint32_t rows, uint32_t width, uint32_t topk) {
    auto input = reinterpret_cast<__gm__ const float*>(input_address);
    auto values = reinterpret_cast<__gm__ float*>(values_address);
    auto indices = reinterpret_cast<__gm__ int64_t*>(indices_address);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        for (uint32_t rank = 0; rank < topk; ++rank) {
            float maximum = -3.402823466e+38F;
            int32_t best = -1;
            for (uint32_t column = 0; column < width; ++column) {
                bool used = false;
                for (uint32_t previous = 0; previous < rank; ++previous) {
                    if (indices[row * topk + previous] == static_cast<int64_t>(column)) {
                        used = true;
                        break;
                    }
                }
                const float value = input[row * width + column];
                if (!used && (best < 0 || value > maximum)) {
                    maximum = value;
                    best = static_cast<int32_t>(column);
                }
            }
            values[row * topk + rank] = maximum;
            indices[row * topk + rank] = static_cast<int64_t>(best);
        }
    }
}

__aicore__ inline void ApplyRepetitionPenalty(
    GM_ADDR logits_address, GM_ADDR tokens_address, GM_ADDR output_address,
    uint32_t rows, uint32_t width, uint32_t token_count, float penalty) {
    auto logits = reinterpret_cast<__gm__ const float*>(logits_address);
    auto tokens = reinterpret_cast<__gm__ const int64_t*>(tokens_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        const uint32_t base = row * width;
        for (uint32_t column = 0; column < width; ++column) {
            output[base + column] = logits[base + column];
        }
        for (uint32_t index = 0; index < token_count; ++index) {
            const int64_t token = tokens[row * token_count + index];
            if (token < 0 || token >= static_cast<int64_t>(width)) {
                continue;
            }
            const uint32_t offset = base + static_cast<uint32_t>(token);
            const float value = output[offset];
            output[offset] = value < 0.0F ? value * penalty : value / penalty;
        }
    }
}

__aicore__ inline void GrammarMask(
    GM_ADDR logits_address, GM_ADDR mask_address, GM_ADDR output_address,
    uint32_t rows, uint32_t width, uint32_t mask_width, uint32_t packed) {
    auto logits = reinterpret_cast<__gm__ const float*>(logits_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    auto bool_mask = reinterpret_cast<__gm__ const uint8_t*>(mask_address);
    auto packed_mask = reinterpret_cast<__gm__ const int32_t*>(mask_address);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        for (uint32_t column = 0; column < width; ++column) {
            bool allowed = false;
            if (packed == 0) {
                allowed = bool_mask[row * mask_width + column] != 0;
            } else {
                const uint32_t word = column / 32;
                const uint32_t bit = column % 32;
                allowed = (packed_mask[row * mask_width + word] & (1 << bit)) != 0;
            }
            output[row * width + column] = allowed ? logits[row * width + column]
                                                    : -3.402823466e+38F;
        }
    }
}

__aicore__ inline void ChunkLocalCumsum(
    GM_ADDR input_address, GM_ADDR output_address, uint32_t batch_size,
    uint32_t sequence_length, uint32_t width, uint32_t chunk_size) {
    auto input = reinterpret_cast<__gm__ const float*>(input_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t batch = GetBlockIdx(); batch < batch_size; batch += GetBlockNum()) {
        for (uint32_t start = 0; start < sequence_length; start += chunk_size) {
            const uint32_t end = (start + chunk_size < sequence_length)
                                     ? start + chunk_size
                                     : sequence_length;
            for (uint32_t column = 0; column < width; ++column) {
                float total = 0.0F;
                for (uint32_t position = start; position < end; ++position) {
                    const uint32_t offset =
                        (batch * sequence_length + position) * width + column;
                    total += input[offset];
                    output[offset] = total;
                }
            }
        }
    }
}

__aicore__ inline void SpeculativeVerify(
    GM_ADDR draft_address, GM_ADDR target_address, GM_ADDR accepted_address,
    GM_ADDR correction_address, uint32_t rows, uint32_t width) {
    auto draft = reinterpret_cast<__gm__ const int64_t*>(draft_address);
    auto target = reinterpret_cast<__gm__ const int64_t*>(target_address);
    auto accepted = reinterpret_cast<__gm__ int64_t*>(accepted_address);
    auto correction = reinterpret_cast<__gm__ int64_t*>(correction_address);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        uint32_t first_mismatch = width;
        for (uint32_t column = 0; column < width; ++column) {
            if (first_mismatch == width &&
                draft[row * width + column] != target[row * width + column]) {
                first_mismatch = column;
            }
        }
        accepted[row] = static_cast<int64_t>(first_mismatch);
        const uint32_t correction_index = first_mismatch < width ? first_mismatch : width - 1;
        correction[row] = target[row * width + correction_index];
    }
}

__aicore__ inline void BuildTreeMask(
    GM_ADDR parents_address, GM_ADDR mask_address, uint32_t node_count) {
    auto parents = reinterpret_cast<__gm__ const int64_t*>(parents_address);
    auto mask = reinterpret_cast<__gm__ uint8_t*>(mask_address);
    for (uint32_t row = GetBlockIdx(); row < node_count; row += GetBlockNum()) {
        for (uint32_t column = 0; column < node_count; ++column) {
            mask[row * node_count + column] = 0;
        }
        int64_t current = static_cast<int64_t>(row);
        while (current >= 0 && current < static_cast<int64_t>(node_count)) {
            mask[row * node_count + static_cast<uint32_t>(current)] = 1;
            current = parents[current];
        }
    }
}

__aicore__ inline void LoraScatter(
    GM_ADDR updates_address, GM_ADDR indices_address, GM_ADDR output_address,
    uint32_t update_count, uint32_t total_tokens, uint32_t width) {
    auto updates = reinterpret_cast<__gm__ const float*>(updates_address);
    auto indices = reinterpret_cast<__gm__ const int64_t*>(indices_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t token = GetBlockIdx(); token < total_tokens; token += GetBlockNum()) {
        for (uint32_t column = 0; column < width; ++column) {
            float result = 0.0F;
            for (uint32_t row = 0; row < update_count; ++row) {
                if (indices[row] == static_cast<int64_t>(token)) {
                    result += updates[row * width + column];
                }
            }
            output[token * width + column] = result;
        }
    }
}

__aicore__ inline void ApplyLora(
    GM_ADDR hidden_address, GM_ADDR left_address, GM_ADDR right_address,
    GM_ADDR adapter_address, GM_ADDR output_address, uint32_t token_count,
    uint32_t hidden_width, uint32_t rank, uint32_t adapter_count, float scaling) {
    auto hidden = reinterpret_cast<__gm__ const float*>(hidden_address);
    auto left = reinterpret_cast<__gm__ const float*>(left_address);
    auto right = reinterpret_cast<__gm__ const float*>(right_address);
    auto adapters = reinterpret_cast<__gm__ const int64_t*>(adapter_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t token = GetBlockIdx(); token < token_count; token += GetBlockNum()) {
        const int64_t adapter = adapters[token];
        for (uint32_t column = 0; column < hidden_width; ++column) {
            float result = 0.0F;
            if (adapter >= 0 && adapter < static_cast<int64_t>(adapter_count)) {
                for (uint32_t component = 0; component < rank; ++component) {
                    float projected = 0.0F;
                    for (uint32_t input = 0; input < hidden_width; ++input) {
                        const uint32_t left_offset =
                            (static_cast<uint32_t>(adapter) * hidden_width + input) * rank +
                            component;
                        projected += hidden[token * hidden_width + input] * left[left_offset];
                    }
                    const uint32_t right_offset =
                        (static_cast<uint32_t>(adapter) * rank + component) * hidden_width +
                        column;
                    result += projected * right[right_offset];
                }
            }
            output[token * hidden_width + column] = result * scaling;
        }
    }
}

__aicore__ inline void MoeUnpermute(
    GM_ADDR permuted_address, GM_ADDR sorted_address, GM_ADDR weights_address,
    GM_ADDR output_address, uint32_t route_count, uint32_t token_count,
    uint32_t topk, uint32_t width, uint32_t weighted) {
    auto permuted = reinterpret_cast<__gm__ const float*>(permuted_address);
    auto sorted = reinterpret_cast<__gm__ const int64_t*>(sorted_address);
    auto weights = reinterpret_cast<__gm__ const float*>(weights_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t token = GetBlockIdx(); token < token_count; token += GetBlockNum()) {
        for (uint32_t column = 0; column < width; ++column) {
            float result = 0.0F;
            for (uint32_t route = 0; route < topk; ++route) {
                const uint32_t original = token * topk + route;
                for (uint32_t sorted_row = 0; sorted_row < route_count; ++sorted_row) {
                    if (sorted[sorted_row] == static_cast<int64_t>(original)) {
                        const float factor = weighted == 0
                                                 ? 1.0F
                                                 : weights[original];
                        result += permuted[sorted_row * width + column] * factor;
                        break;
                    }
                }
            }
            output[token * width + column] = result;
        }
    }
}

__aicore__ inline void MoePermutePadding(
    GM_ADDR hidden_address, GM_ADDR padded_address, GM_ADDR output_address,
    uint32_t route_count, uint32_t hidden_tokens, uint32_t topk, uint32_t width) {
    auto hidden = reinterpret_cast<__gm__ const float*>(hidden_address);
    auto padded = reinterpret_cast<__gm__ const int64_t*>(padded_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t route = GetBlockIdx(); route < route_count; route += GetBlockNum()) {
        const int64_t index = padded[route];
        const bool valid = index >= 0 && index < static_cast<int64_t>(hidden_tokens * topk);
        const uint32_t source = valid ? static_cast<uint32_t>(index) / topk : 0;
        for (uint32_t column = 0; column < width; ++column) {
            output[route * width + column] = valid ? hidden[source * width + column] : 0.0F;
        }
    }
}

__aicore__ inline void SolveLowerTriangular(
    GM_ADDR coefficients_address, GM_ADDR rhs_address, GM_ADDR output_address,
    uint32_t batch_size, uint32_t dimension, uint32_t rhs_width) {
    auto coefficients = reinterpret_cast<__gm__ const float*>(coefficients_address);
    auto rhs = reinterpret_cast<__gm__ const float*>(rhs_address);
    auto output = reinterpret_cast<__gm__ float*>(output_address);
    for (uint32_t batch = GetBlockIdx(); batch < batch_size; batch += GetBlockNum()) {
        for (uint32_t column = 0; column < rhs_width; ++column) {
            for (uint32_t row = 0; row < dimension; ++row) {
                float result = rhs[(batch * dimension + row) * rhs_width + column];
                for (uint32_t previous = 0; previous < row; ++previous) {
                    result -= coefficients[(batch * dimension + row) * dimension + previous] *
                        output[(batch * dimension + previous) * rhs_width + column];
                }
                result /= coefficients[(batch * dimension + row) * dimension + row];
                output[(batch * dimension + row) * rhs_width + column] = result;
            }
        }
    }
}
}  // namespace ascend_kernel
