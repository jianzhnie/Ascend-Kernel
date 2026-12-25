#pragma once

#include "kernel_operator.h"

namespace ascend_kernel {
using namespace AscendC;

template <class T, class Acc, uint32_t kRows, uint32_t kColumns, uint32_t kDepth, bool direct>
__aicore__ inline void Product(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                               uint32_t batch, uint32_t m, uint32_t n, uint32_t k) {
    using Output = std::conditional_t<std::is_same_v<T, int8_t>, int32_t, T>;
    constexpr uint32_t leftSize = kRows * kDepth;
    constexpr uint32_t rightSize = kColumns * kDepth;
    constexpr uint32_t repeats = kDepth * sizeof(T) / 32;
    static_assert(2 * rightSize * sizeof(T) <= 64 * 1024);
    static_assert(2 * leftSize * sizeof(T) <= 64 * 1024);
    GlobalTensor<T> a, b;
    GlobalTensor<Output> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(left));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(right));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ Output*>(output));
    LocalTensor<T> panelsA(TPosition::A1, 0, 2 * leftSize);
    LocalTensor<T> panelsB(TPosition::B1, 2 * leftSize * sizeof(T), 2 * rightSize);
    LocalTensor<T> operandsA(TPosition::A2, 0, 2 * leftSize);
    LocalTensor<T> operandsB(TPosition::B2, 0, 2 * rightSize);
    LocalTensor<Acc> accum(TPosition::CO1, 0, kRows * kColumns);

    Nd2NzParams layout{};
    layout.ndNum = 1;
    layout.srcDValue = k;
    layout.dstNzC0Stride = kRows;
    layout.dstNzNStride = 1;
    auto rightLayout = layout;
    rightLayout.srcDValue = direct ? n : k;
    rightLayout.dstNzC0Stride = direct ? kDepth : kColumns;
    LoadData2DParams loadA{};
    loadA.repeatTimes = repeats;
    loadA.srcStride = kRows / 16;
    LoadData2DParams loadB{};
    loadB.repeatTimes = direct ? kColumns / 16 : kColumns / 16 * repeats;
    loadB.srcStride = direct ? kDepth / 16 : 1;
    loadB.ifTranspose = direct;
    MmadParams shape{};
    shape.m = kRows;
    shape.n = kColumns;
    shape.k = kDepth;
    shape.cmatrixSource = false;
    FixpipeParamsV220 store{};
    store.srcStride = kRows;
    store.dstStride = n;
    store.ndNum = 1;
    if constexpr (std::is_same_v<Output, half>) {
        store.quantPre = QuantMode_t::F322F16;
    } else if constexpr (std::is_same_v<Output, bfloat16_t>) {
        store.quantPre = QuantMode_t::F322BF16;
    }
    const uint32_t across = (n + kColumns - 1) / kColumns;
    const uint32_t tiles = across * ((m + kRows - 1) / kRows);
    for (uint32_t id = GetBlockIdx(); id < tiles * batch; id += GetBlockNum()) {
        const uint32_t z = id / tiles;
        const uint32_t row = (id % tiles) / across * kRows;
        const uint32_t col = (id % across) * kColumns;
        const uint32_t rows = m - row < kRows ? m - row : kRows;
        const uint32_t columns = n - col < kColumns ? n - col : kColumns;
        store.mSize = rows;
        store.nSize = columns;
        layout.nValue = rows;
        for (uint32_t start = 0; start < k; start += kDepth) {
            // The independent L1 and L0 slots can be reused only after their readers finish.
            const uint32_t slot = (start / kDepth) & 1;
            auto panelA = panelsA[slot * leftSize];
            auto panelB = panelsB[slot * rightSize];
            auto operandA = operandsA[slot * leftSize];
            auto operandB = operandsB[slot * rightSize];
            if (start >= 2 * kDepth) {
                WaitFlag<HardEvent::MTE1_MTE2>(slot);
            }
            const uint32_t depth = k - start < kDepth ? k - start : kDepth;
            if (depth < kDepth) {
                InitConstValue(panelA, {1, static_cast<uint16_t>(leftSize * sizeof(T) / 32), 0, 0});
                InitConstValue(panelB, {1, static_cast<uint16_t>(rightSize * sizeof(T) / 32), 0, 0});
                PipeBarrier<PIPE_MTE2>();
            }
            layout.dValue = depth;
            rightLayout.nValue = direct ? depth : columns;
            rightLayout.dValue = direct ? columns : depth;
            DataCopy(panelA, a[(z * m + row) * k + start], layout);
            const uint32_t index = direct ? (z * k + start) * n + col : (z * n + col) * k + start;
            DataCopy(panelB, b[index], rightLayout);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
            if (start >= 2 * kDepth) {
                WaitFlag<HardEvent::M_MTE1>(slot);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            for (uint32_t group = 0; group < kRows / 16; ++group) {
                loadA.startIndex = group;
                LoadData(operandA[group * 16 * kDepth], panelA, loadA);
            }
            if constexpr (direct && std::is_same_v<T, float>) {
                // FP32 uses 8-wide C0 blocks. Load the KN panel as a 1 x K feature map.
                LoadData3DParamsV2<float> loadFloat{};
                loadFloat.l1H = 1;
                loadFloat.l1W = kDepth;
                loadFloat.channelSize = kColumns;
                loadFloat.mExtension = kDepth;
                loadFloat.kExtension = kColumns;
                LoadData(operandB, panelB, loadFloat);
            } else if constexpr (direct) {
                for (uint32_t group = 0; group < kDepth / 16; ++group) {
                    loadB.startIndex = group;
                    LoadData(operandB[group * 16 * kColumns], panelB, loadB);
                }
            } else {
                LoadData(operandB, panelB, loadB);
            }
            if (start + 2 * kDepth < k) {
                SetFlag<HardEvent::MTE1_MTE2>(slot);
            }
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            PipeBarrier<PIPE_M>();
            shape.cmatrixInitVal = (start == 0);
            Mmad(accum, operandA, operandB, shape);
            if (start + 2 * kDepth < k) {
                SetFlag<HardEvent::M_MTE1>(slot);
            }
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe(c[(z * m + row) * n + col], accum, store);
        PipeBarrier<PIPE_ALL>();
    }
}

template <class T, bool direct = false>
__aicore__ inline void SelectTile(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t batch,
                                  uint32_t m, uint32_t n, uint32_t k, uint32_t tileRows) {
    if (tileRows == 128) {
        // Two 128-deep FP32 panels would exceed the 64 KiB L0 operand buffer.
        if constexpr (sizeof(T) == 2) {
            if (k >= 512) {
                Product<T, float, 128, 128, 128, direct>(a, b, c, batch, m, n, k);
                return;
            }
        }
        Product<T, float, 128, 128, 64, direct>(a, b, c, batch, m, n, k);
    } else if (tileRows == 16) {
        if (k >= 512) {
            Product<T, float, 16, 64, 128, direct>(a, b, c, batch, m, n, k);
        } else {
            Product<T, float, 16, 64, 64, direct>(a, b, c, batch, m, n, k);
        }
    } else if (tileRows == 32) {
        Product<T, float, 32, 32, 128, direct>(a, b, c, batch, m, n, k);
    } else if (k >= 512) {
        Product<T, float, 64, 64, 128, direct>(a, b, c, batch, m, n, k);
    } else {
        Product<T, float, 64, 64, 32, direct>(a, b, c, batch, m, n, k);
    }
}
}  // namespace ascend_kernel

extern "C" [[bisheng::core_ratio(1, 0)]] __global__ __aicore__
void llm_cube(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t batch, uint32_t m,
              uint32_t n, uint32_t k, uint32_t dtype, uint32_t tileRows) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        AscendC::InitSocState();
        if (dtype == 0) {
            SelectTile<half, true>(a, b, c, batch, m, n, k, tileRows);
        } else if (dtype == 1) {
            SelectTile<bfloat16_t, true>(a, b, c, batch, m, n, k, tileRows);
        } else if (dtype == 2) {
            SelectTile<float>(a, b, c, batch, m, n, k, tileRows);
        } else if (dtype == 3) {
            ascend_kernel::Product<int8_t, int32_t, 64, 64, 32, false>(a, b, c, batch, m, n, k);
        } else if (dtype == 4) {
            SelectTile<half>(a, b, c, batch, m, n, k, tileRows);
        } else if (dtype == 5) {
            SelectTile<bfloat16_t>(a, b, c, batch, m, n, k, tileRows);
        } else {
            SelectTile<float, true>(a, b, c, batch, m, n, k, tileRows);
        }
    }
}
