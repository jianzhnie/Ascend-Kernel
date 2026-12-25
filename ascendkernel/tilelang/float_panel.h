#pragma once

#include "catlass/catlass.hpp"

namespace tl::ascend {

template <typename T, uint32_t rows, uint32_t columns, bool transpose>
CATLASS_DEVICE void copy_l1_to_l0b(AscendC::LocalTensor<T> destination,
                                   AscendC::LocalTensor<T> source,
                                   uint32_t depth, uint32_t width);

// A3 FP32 KN panels use eight lanes per C0, so a 16-lane fractal transpose is invalid.
template <>
CATLASS_DEVICE void copy_l1_to_l0b<float, ASCENDKERNEL_PANEL_DEPTH, ASCENDKERNEL_PANEL_COLUMNS, false>(
    AscendC::LocalTensor<float> destination, AscendC::LocalTensor<float> source,
    uint32_t depth, uint32_t columns) {
    AscendC::LoadData3DParamsV2<float> load{};
    load.l1H = 1;
    load.l1W = ASCENDKERNEL_PANEL_DEPTH;
    load.channelSize = columns;
    load.mExtension = depth;
    load.kExtension = columns;
    AscendC::LoadData(destination, source, load);
}

}  // namespace tl::ascend
