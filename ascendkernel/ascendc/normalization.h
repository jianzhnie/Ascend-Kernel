#pragma once

#include "vector.h"

namespace ascend_kernel {
using namespace AscendC;

__aicore__ inline void FusedAddRmsNorm(
    GM_ADDR input_address, GM_ADDR residual_address, GM_ADDR weight_address,
    GM_ADDR output_address, GM_ADDR sum_address, uint32_t rows, uint32_t width,
    float epsilon) {
    auto input = FloatTensor(input_address);
    auto residual = FloatTensor(residual_address);
    auto weight = FloatTensor(weight_address);
    auto output = FloatTensor(output_address);
    auto sum = FloatTensor(sum_address);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        for (uint32_t offset = 0; offset < width; offset += kMaxRow) {
            const uint32_t size = width - offset < kMaxRow ? width - offset : kMaxRow;
            auto values = BufferAt(0);
            auto residual_values = BufferAt(1);
            auto factors = BufferAt(2);
            auto result = BufferAt(3);
            DataCopy(values, input[row * width + offset], size);
            DataCopy(residual_values, residual[row * width + offset], size);
            DataCopy(factors, weight[offset], size);
            PipeBarrier<PIPE_ALL>();
            Add(values, values, residual_values, size);
            PipeBarrier<PIPE_V>();
            DataCopy(sum[row * width + offset], values, size);
            Normalize(RMS, size, size, epsilon, values, factors, result);
            PipeBarrier<PIPE_ALL>();
            DataCopy(output[row * width + offset], result, size);
        }
    }
}

__aicore__ inline void GatedRmsNorm(
    GM_ADDR input_address, GM_ADDR gate_address, GM_ADDR weight_address,
    GM_ADDR output_address, uint32_t rows, uint32_t width, float epsilon) {
    auto input = FloatTensor(input_address);
    auto gate = FloatTensor(gate_address);
    auto weight = FloatTensor(weight_address);
    auto output = FloatTensor(output_address);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        for (uint32_t offset = 0; offset < width; offset += kMaxRow) {
            const uint32_t size = width - offset < kMaxRow ? width - offset : kMaxRow;
            auto values = BufferAt(0);
            auto gates = BufferAt(1);
            auto factors = BufferAt(2);
            auto normalized = BufferAt(3);
            auto activated = BufferAt(4);
            DataCopy(values, input[row * width + offset], size);
            DataCopy(gates, gate[row * width + offset], size);
            DataCopy(factors, weight[offset], size);
            PipeBarrier<PIPE_ALL>();
            Normalize(RMS, size, size, epsilon, values, factors, normalized);
            PipeBarrier<PIPE_ALL>();
            Activate(SILU, gates, activated, gates, size);
            PipeBarrier<PIPE_V>();
            Mul(normalized, normalized, gates, size);
            PipeBarrier<PIPE_ALL>();
            DataCopy(output[row * width + offset], normalized, size);
        }
    }
}
}  // namespace ascend_kernel
