#pragma once

#include "kernel_operator.h"

namespace ascend_kernel {
using namespace AscendC;

constexpr uint32_t kSide = 64;
constexpr uint32_t kDepth = 32;

template <class T, class Acc>
__aicore__ inline void Product(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                               uint32_t batch, uint32_t m, uint32_t n, uint32_t k) {
    constexpr uint32_t elements = kSide * kDepth;
    constexpr uint32_t repeats = kDepth * sizeof(T) / 32;
    GlobalTensor<T> a, b;
    GlobalTensor<Acc> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(left));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(right));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ Acc*>(output));
    LocalTensor<T> panelA(TPosition::A1, 0, elements);
    LocalTensor<T> panelB(TPosition::B1, elements * sizeof(T), elements);
    LocalTensor<T> operandA(TPosition::A2, 0, elements);
    LocalTensor<T> operandB(TPosition::B2, 0, elements);
    LocalTensor<Acc> accum(TPosition::CO1, 0, kSide * kSide);

    Nd2NzParams layout{};
    layout.ndNum = 1;
    layout.nValue = kSide;
    layout.dValue = kDepth;
    layout.srcDValue = k;
    layout.dstNzC0Stride = kSide;
    layout.dstNzNStride = 1;
    LoadData2DParams loadA{};
    loadA.repeatTimes = repeats;
    loadA.srcStride = kSide / 16;
    LoadData2DParams loadB{};
    loadB.repeatTimes = kSide / 16 * repeats;
    loadB.srcStride = 1;
    MmadParams shape{};
    shape.m = kSide;
    shape.n = kSide;
    shape.k = kDepth;
    shape.cmatrixSource = false;
    FixpipeParamsV220 store{};
    store.mSize = kSide;
    store.nSize = kSide;
    store.srcStride = kSide;
    store.dstStride = n;
    store.ndNum = 1;
    const uint32_t across = n / kSide;
    const uint32_t tiles = across * (m / kSide);
    for (uint32_t id = GetBlockIdx(); id < tiles * batch; id += GetBlockNum()) {
        const uint32_t z = id / tiles;
        const uint32_t row = (id % tiles) / across * kSide;
        const uint32_t col = (id % across) * kSide;
        for (uint32_t start = 0; start < k; start += kDepth) {
            // Both GM panels have a contiguous K dimension, including the NK weights.
            DataCopy(panelA, a[(z * m + row) * k + start], layout);
            DataCopy(panelB, b[(z * n + col) * k + start], layout);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t group = 0; group < kSide / 16; ++group) {
                loadA.startIndex = group;
                LoadData(operandA[group * 16 * kDepth], panelA, loadA);
            }
            LoadData(operandB, panelB, loadB);
            PipeBarrier<PIPE_ALL>();
            shape.cmatrixInitVal = (start == 0);
            Mmad(accum, operandA, operandB, shape);
            PipeBarrier<PIPE_ALL>();
        }
        Fixpipe(c[(z * m + row) * n + col], accum, store);
        PipeBarrier<PIPE_ALL>();
    }
}
}  // namespace ascend_kernel

extern "C" [[bisheng::core_ratio(1, 0)]] __global__ __aicore__
void llm_cube(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t batch, uint32_t m,
              uint32_t n, uint32_t k, uint32_t dtype) {
    if ASCEND_IS_AIC {
        AscendC::InitSocState();
        if (dtype == 0) {
            ascend_kernel::Product<half, float>(a, b, c, batch, m, n, k);
        } else if (dtype == 1) {
            ascend_kernel::Product<bfloat16_t, float>(a, b, c, batch, m, n, k);
        } else if (dtype == 2) {
            ascend_kernel::Product<float, float>(a, b, c, batch, m, n, k);
        } else {
            ascend_kernel::Product<int8_t, int32_t>(a, b, c, batch, m, n, k);
        }
    }
}
