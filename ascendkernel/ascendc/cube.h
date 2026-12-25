#pragma once

#include "kernel_operator.h"

namespace ascend_kernel {
using namespace AscendC;

template <class T, class Acc, uint32_t kSide, uint32_t kDepth, bool direct>
__aicore__ inline void Product(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                               uint32_t batch, uint32_t m, uint32_t n, uint32_t k) {
    using Output = std::conditional_t<std::is_same_v<T, int8_t>, int32_t, T>;
    constexpr uint32_t elements = kSide * kDepth;
    constexpr uint32_t repeats = kDepth * sizeof(T) / 32;
    GlobalTensor<T> a, b;
    GlobalTensor<Output> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(left));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(right));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ Output*>(output));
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
    auto rightLayout = layout;
    if constexpr (direct) {
        rightLayout.nValue = kDepth;
        rightLayout.dValue = kSide;
        rightLayout.srcDValue = n;
        rightLayout.dstNzC0Stride = kDepth;
    }
    LoadData2DParams loadA{};
    loadA.repeatTimes = repeats;
    loadA.srcStride = kSide / 16;
    LoadData2DParams loadB{};
    loadB.repeatTimes = kSide / 16 * repeats;
    loadB.srcStride = 1;
    if constexpr (direct) {
        loadB.repeatTimes = kSide / 16;
        loadB.srcStride = kDepth / 16;
        loadB.ifTranspose = true;
    }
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
    if constexpr (std::is_same_v<Output, half>) {
        store.quantPre = QuantMode_t::F322F16;
    } else if constexpr (std::is_same_v<Output, bfloat16_t>) {
        store.quantPre = QuantMode_t::F322BF16;
    }
    const uint32_t across = n / kSide;
    const uint32_t tiles = across * (m / kSide);
    for (uint32_t id = GetBlockIdx(); id < tiles * batch; id += GetBlockNum()) {
        const uint32_t z = id / tiles;
        const uint32_t row = (id % tiles) / across * kSide;
        const uint32_t col = (id % across) * kSide;
        for (uint32_t start = 0; start < k; start += kDepth) {
            DataCopy(panelA, a[(z * m + row) * k + start], layout);
            const uint32_t index = direct ? (z * k + start) * n + col : (z * n + col) * k + start;
            DataCopy(panelB, b[index], rightLayout);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t group = 0; group < kSide / 16; ++group) {
                loadA.startIndex = group;
                LoadData(operandA[group * 16 * kDepth], panelA, loadA);
            }
            if constexpr (direct) {
                // Transpose each 16x16 half-precision block inside the Cube pipeline.
                for (uint32_t group = 0; group < kDepth / 16; ++group) {
                    loadB.startIndex = group;
                    LoadData(operandB[group * 16 * kSide], panelB, loadB);
                }
            } else {
                LoadData(operandB, panelB, loadB);
            }
            PipeBarrier<PIPE_ALL>();
            shape.cmatrixInitVal = (start == 0);
            Mmad(accum, operandA, operandB, shape);
            PipeBarrier<PIPE_ALL>();
        }
        Fixpipe(c[(z * m + row) * n + col], accum, store);
        PipeBarrier<PIPE_ALL>();
    }
}

template <class T, class Acc, bool direct = false>
__aicore__ inline void SelectTile(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t batch,
                                  uint32_t m, uint32_t n, uint32_t k, bool large) {
    if (large) {
        Product<T, Acc, 128, 64, direct>(a, b, c, batch, m, n, k);
    } else {
        Product<T, Acc, 64, 32, direct>(a, b, c, batch, m, n, k);
    }
}
}  // namespace ascend_kernel

extern "C" [[bisheng::core_ratio(1, 0)]] __global__ __aicore__
void llm_cube(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t batch, uint32_t m,
              uint32_t n, uint32_t k, uint32_t dtype, uint32_t large) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        AscendC::InitSocState();
        if (dtype == 0) {
            SelectTile<half, float, true>(a, b, c, batch, m, n, k, large);
        } else if (dtype == 1) {
            SelectTile<bfloat16_t, float, true>(a, b, c, batch, m, n, k, large);
        } else if (dtype == 2) {
            SelectTile<float, float>(a, b, c, batch, m, n, k, large);
        } else if (dtype == 3) {
            ascend_kernel::Product<int8_t, int32_t, 64, 32, false>(a, b, c, batch, m, n, k);
        } else if (dtype == 4) {
            SelectTile<half, float>(a, b, c, batch, m, n, k, large);
        } else {
            SelectTile<bfloat16_t, float>(a, b, c, batch, m, n, k, large);
        }
    }
}
