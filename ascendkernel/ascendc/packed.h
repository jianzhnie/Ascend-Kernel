#pragma once

#include "vector.h"

namespace ascend_kernel {

template <class T>
__aicore__ inline void ReadRow(Buffer dest, GlobalTensor<T> source, uint32_t width,
                               uint32_t aligned) {
    auto local = dest.ReinterpretCast<T>();
    if constexpr (!std::is_same_v<T, float>) {
        local = BufferAt(6).ReinterpretCast<T>();
    }
    if (aligned == width) {
        DataCopy(local, source, width);
    } else {
        DataCopyExtParams copy{1, static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(aligned - width), 0};
        DataCopyPad(local, source, copy, pad);
    }
    PipeBarrier<PIPE_ALL>();
    if constexpr (!std::is_same_v<T, float>) {
        Cast(dest, local, RoundMode::CAST_NONE, aligned);
        PipeBarrier<PIPE_ALL>();
    }
}

template <class T>
__aicore__ inline void WriteRow(GlobalTensor<T> output, Buffer value, uint32_t width,
                                uint32_t aligned) {
    PipeBarrier<PIPE_V>();
    auto converted = value.ReinterpretCast<T>();
    if constexpr (!std::is_same_v<T, float>) {
        converted = BufferAt(6).ReinterpretCast<T>();
        Cast(converted, value, RoundMode::CAST_RINT, aligned);
    }
    PipeBarrier<PIPE_ALL>();
    if (aligned == width) {
        DataCopy(output, converted, width);
    } else {
        DataCopyExtParams copy{1, static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
        DataCopyPad(output, converted, copy);
    }
    PipeBarrier<PIPE_ALL>();
}

// Keep a vector of partial sums in UB. Only the final scalar depends on every tile.
template <class T>
__aicore__ inline void WideRms(GlobalTensor<T> input, GlobalTensor<T> weight,
                               GlobalTensor<T> output, uint32_t rows, uint32_t width,
                               float epsilon) {
    constexpr uint32_t lanes = 32 / sizeof(T);
    auto values = BufferAt(0);
    auto factors = BufferAt(1);
    auto squares = BufferAt(2);
    auto sums = BufferAt(3);
    auto scratch = BufferAt(4);
    auto scalar = BufferAt(5);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        const uint32_t base = row * width;
        for (uint32_t col = 0; col < width; col += kMaxRow) {
            const uint32_t size = width - col < kMaxRow ? width - col : kMaxRow;
            const uint32_t aligned = (size + lanes - 1) / lanes * lanes;
            ReadRow(values, input[base + col], size, aligned);
            if (col == 0) {
                Mul(sums, values, values, aligned);
            } else {
                Mul(squares, values, values, aligned);
                PipeBarrier<PIPE_V>();
                Add(sums, sums, squares, aligned);
            }
            PipeBarrier<PIPE_V>();
        }
        ReduceSum(scalar, sums, scratch, kMaxRow);
        PipeBarrier<PIPE_V>();
        Muls(scalar, scalar, 1.0f / width, 8);
        PipeBarrier<PIPE_V>();
        Adds(scalar, scalar, epsilon, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(scalar, scalar, 8);
        PipeBarrier<PIPE_ALL>();
        Duplicate(sums, scalar.GetValue(0), kMaxRow);
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < width; col += kMaxRow) {
            const uint32_t size = width - col < kMaxRow ? width - col : kMaxRow;
            const uint32_t aligned = (size + lanes - 1) / lanes * lanes;
            ReadRow(values, input[base + col], size, aligned);
            ReadRow(factors, weight[col], size, aligned);
            Div(values, values, sums, aligned);
            PipeBarrier<PIPE_V>();
            Mul(values, values, factors, aligned);
            WriteRow(output[base + col], values, size, aligned);
        }
    }
}

// Six FP32 rows plus one temporary for conversions fit in 112 KiB of UB.
template <class T>
__aicore__ inline void Packed(GM_ADDR states, GM_ADDR weights, GM_ADDR result,
                              uint32_t rows, uint32_t width, bool gated, float epsilon) {
    GlobalTensor<T> input, weight, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(states));
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(result));
    if (width > kMaxRow) {
        WideRms(input, weight, output, rows, width, epsilon);
        return;
    }
    constexpr uint32_t lanes = 32 / sizeof(T);
    const uint32_t aligned = (width + lanes - 1) / lanes * lanes;
    auto x = BufferAt(0);
    auto y = BufferAt(1);
    auto value = BufferAt(2);
    if (!gated) {
        ReadRow(y, weight, width, aligned);
    }
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        const uint32_t offset = row * width;
        if (gated) {
            ReadRow(y, input[2 * offset], width, aligned);
            ReadRow(x, input[2 * offset + width], width, aligned);
            Activate(SWIGLU, x, y, value, aligned);
        } else {
            ReadRow(x, input[offset], width, aligned);
            Normalize(RMS, aligned, width, epsilon, x, y, value);
        }
        WriteRow(output[offset], value, width, aligned);
    }
}
}  // namespace ascend_kernel

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_packed(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t rows, uint32_t width,
                uint32_t dtype, uint32_t gated, float epsilon) {
    if ASCEND_IS_AIC {
        return;
    }
    AscendC::TPipe pipe;
    if (dtype == 0) {
        ascend_kernel::Packed<half>(x, w, y, rows, width, gated, epsilon);
    } else if (dtype == 1) {
        ascend_kernel::Packed<bfloat16_t>(x, w, y, rows, width, gated, epsilon);
    } else {
        ascend_kernel::Packed<float>(x, w, y, rows, width, gated, epsilon);
    }
}
