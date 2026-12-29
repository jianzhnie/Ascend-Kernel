#pragma once

#include "kernel_operator.h"

namespace ascend_kernel {
using namespace AscendC;

enum VectorKind : uint32_t {
    RMS, L2, SOFTMAX, SUM, ABS_MAX, SILU, SIGMOID, GELU_TANH, SWIGLU,
    WEIGHTED_PAIR, ADAMW, TRANSPOSE, GATHER_ROWS, SCATTER_ROWS
};

constexpr uint32_t kWidth = 2048;
constexpr uint32_t kMaxRow = 4096;
constexpr uint32_t kSquare = 32;
using Buffer = LocalTensor<float>;

__aicore__ inline Buffer BufferAt(uint32_t index) {
    return Buffer(TPosition::VECCALC, index * kMaxRow * sizeof(float), kMaxRow);
}

__aicore__ inline GlobalTensor<float> FloatTensor(GM_ADDR address) {
    GlobalTensor<float> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address));
    return result;
}

__aicore__ inline void Normalize(uint32_t kind, uint32_t width, uint32_t valid,
                                 float epsilon, Buffer x, Buffer weight, Buffer output) {
    auto work = BufferAt(3);
    auto scratch = BufferAt(4);
    auto scalar = BufferAt(5);
    if (kind == RMS || kind == L2) {
        Mul(work, x, x, width);
        PipeBarrier<PIPE_V>();
        ReduceSum(scalar, work, scratch, width);
        PipeBarrier<PIPE_V>();
        if (kind == RMS) {
            Muls(scalar, scalar, 1.0f / valid, 8);
            PipeBarrier<PIPE_V>();
        }
        Adds(scalar, scalar, epsilon, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(scalar, scalar, 8);
        PipeBarrier<PIPE_ALL>();
        if (width == kMaxRow) {
            Muls(output, x, 1.0f / scalar.GetValue(0), width);
        } else {
            Duplicate(work, scalar.GetValue(0), width);
            PipeBarrier<PIPE_V>();
            Div(output, x, work, width);
        }
        PipeBarrier<PIPE_V>();
        if (kind == RMS) {
            Mul(output, output, weight, width);
        }
    } else if (kind == SOFTMAX) {
        ReduceMax(scalar, x, scratch, width, false);
        PipeBarrier<PIPE_ALL>();
        Adds(work, x, -scalar.GetValue(0), width);
        PipeBarrier<PIPE_V>();
        Exp(work, work, width);
        PipeBarrier<PIPE_V>();
        ReduceSum(scalar, work, scratch, width);
        PipeBarrier<PIPE_ALL>();
        Duplicate(output, scalar.GetValue(0), width);
        PipeBarrier<PIPE_V>();
        Div(output, work, output, width);
    } else if (kind == SUM) {
        ReduceSum(output, x, scratch, width);
    } else {
        Abs(work, x, width);
        PipeBarrier<PIPE_V>();
        ReduceMax(output, work, scratch, width, false);
    }
}

__aicore__ inline void Activate(uint32_t kind, Buffer x, Buffer y, Buffer output,
                               uint32_t size = kWidth) {
    if (kind == GELU_TANH) {
        Mul(output, x, x, size);
        PipeBarrier<PIPE_V>();
        Muls(output, output, 0.044715f, size);
        PipeBarrier<PIPE_V>();
        Adds(output, output, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Mul(output, output, x, size);
        PipeBarrier<PIPE_V>();
        Muls(output, output, -1.595769121605731f, size);
    } else {
        Muls(output, x, -1.0f, size);
    }
    PipeBarrier<PIPE_V>();
    Exp(output, output, size);
    PipeBarrier<PIPE_V>();
    Adds(output, output, 1.0f, size);
    if (kind == SIGMOID) {
        Duplicate(x, 1.0f, size);
    }
    PipeBarrier<PIPE_V>();
    Div(output, x, output, size);
    if (kind == SWIGLU) {
        PipeBarrier<PIPE_V>();
        Mul(output, output, y, size);
    }
}

__aicore__ inline void Update(Buffer x, Buffer grad, Buffer first, Buffer second,
                              Buffer result, float rate, float correction, float decay) {
    auto work = BufferAt(5);
    Muls(first, first, 0.9f, kWidth);
    Muls(second, second, 0.999f, kWidth);
    Muls(work, grad, 0.1f, kWidth);
    PipeBarrier<PIPE_V>();
    Add(first, first, work, kWidth);
    Mul(grad, grad, grad, kWidth);
    PipeBarrier<PIPE_V>();
    Muls(grad, grad, 0.001f, kWidth);
    PipeBarrier<PIPE_V>();
    Add(second, second, grad, kWidth);
    PipeBarrier<PIPE_V>();
    Muls(work, second, correction, kWidth);
    PipeBarrier<PIPE_V>();
    Sqrt(work, work, kWidth);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.e-8f, kWidth);
    Muls(x, x, decay, kWidth);
    PipeBarrier<PIPE_V>();
    Div(result, first, work, kWidth);
    PipeBarrier<PIPE_V>();
    Muls(result, result, rate, kWidth);
    PipeBarrier<PIPE_V>();
    Sub(result, x, result, kWidth);
}

__aicore__ inline void TransposeBlocks(GlobalTensor<float> input, GlobalTensor<float> out,
                                      uint32_t rows, uint32_t cols) {
    auto x = BufferAt(0);
    auto result = BufferAt(1);
    auto offsets = BufferAt(2).ReinterpretCast<uint32_t>();
    for (uint32_t i = 0; i < kSquare * kSquare; ++i) {
        offsets.SetValue(i, ((i % kSquare) * kSquare + i / kSquare) * sizeof(float));
    }
    const uint32_t across = cols / kSquare;
    const uint32_t tiles = rows / kSquare * across;
    DataCopyParams read{kSquare, 4, static_cast<uint16_t>((cols - kSquare) / 8), 0};
    DataCopyParams write{kSquare, 4, 0, static_cast<uint16_t>((rows - kSquare) / 8)};
    for (uint32_t id = GetBlockIdx(); id < tiles; id += GetBlockNum()) {
        const uint32_t row = id / across * kSquare;
        const uint32_t col = id % across * kSquare;
        DataCopy(x, input[row * cols + col], read);
        PipeBarrier<PIPE_ALL>();
        Gather(result, x, offsets, 0, kSquare * kSquare);
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[col * rows + row], result, write);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void MoveRows(GlobalTensor<float> input, GM_ADDR ids, GlobalTensor<float> out,
                               uint32_t count, uint32_t width, uint32_t limit, bool scatter) {
    auto indices = reinterpret_cast<__gm__ int32_t*>(ids);
    auto x = BufferAt(0);
    for (uint32_t row = GetBlockIdx(); row < count; row += GetBlockNum()) {
        int32_t other = indices[row];
        if (other < 0 || static_cast<uint32_t>(other) >= limit) {
            continue;
        }
        uint32_t source = (scatter ? row : other) * width;
        uint32_t target = (scatter ? other : row) * width;
        for (uint32_t col = 0; col < width; col += kWidth) {
            uint32_t size = width - col < kWidth ? width - col : kWidth;
            DataCopy(x, input[source + col], size);
            PipeBarrier<PIPE_ALL>();
            DataCopy(out[target + col], x, size);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
}  // namespace ascend_kernel
