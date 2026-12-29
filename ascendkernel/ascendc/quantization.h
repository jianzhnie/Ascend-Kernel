#pragma once

#include "vector.h"

namespace ascend_kernel {
using namespace AscendC;

__aicore__ inline float QuantizedRound(float value) {
    return value >= 0.0F ? static_cast<float>(static_cast<int32_t>(value + 0.5F))
                         : static_cast<float>(static_cast<int32_t>(value - 0.5F));
}

__aicore__ inline float PowerOfTwo(int32_t exponent) {
    float result = 1.0F;
    if (exponent < 0) {
        for (int32_t index = 0; index < -exponent; ++index) {
            result *= 0.5F;
        }
    } else {
        for (int32_t index = 0; index < exponent; ++index) {
            result *= 2.0F;
        }
    }
    return result;
}

__aicore__ inline int32_t FloorLog2(float value) {
    if (value <= 0.0F) {
        return -30;
    }
    int32_t exponent = 0;
    if (value >= 1.0F) {
        while (value >= 2.0F && exponent < 30) {
            value *= 0.5F;
            ++exponent;
        }
    } else {
        while (value < 1.0F && exponent > -30) {
            value *= 2.0F;
            --exponent;
        }
    }
    return exponent;
}

__aicore__ inline void QuantizeRows(
    GM_ADDR input_address, GM_ADDR quantized_address, GM_ADDR scale_address,
    uint32_t rows, uint32_t width, uint32_t mode) {
    auto input = reinterpret_cast<__gm__ const float*>(input_address);
    auto scales = reinterpret_cast<__gm__ float*>(scale_address);
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        float maximum = 0.0F;
        for (uint32_t column = 0; column < width; ++column) {
            const float value = input[row * width + column];
            const float absolute = value < 0.0F ? -value : value;
            maximum = absolute > maximum ? absolute : maximum;
        }
        const float divisor = mode == 2 ? 448.0F : (mode == 1 ? 7.0F : 127.0F);
        const float scale = (maximum > 1e-8F ? maximum : 1e-8F) / divisor;
        scales[row] = scale;
        if (mode == 2) {
            auto output = reinterpret_cast<__gm__ float*>(quantized_address);
            for (uint32_t column = 0; column < width; ++column) {
                const float normalized = input[row * width + column] / scale;
                const float absolute = normalized < 0.0F ? -normalized : normalized;
                const int32_t exponent = FloorLog2(absolute);
                const float quantum = exponent > -6 ? PowerOfTwo(exponent - 3) : 2e-9F;
                float value = QuantizedRound(normalized / quantum) * quantum;
                value = value > 448.0F ? 448.0F : (value < -448.0F ? -448.0F : value);
                output[row * width + column] = value;
            }
        } else {
            auto output = reinterpret_cast<__gm__ int8_t*>(quantized_address);
            for (uint32_t column = 0; column < width; ++column) {
                float value = QuantizedRound(input[row * width + column] / scale);
                const float limit = mode == 1 ? 7.0F : 127.0F;
                value = value > limit ? limit : (value < -limit ? -limit : value);
                output[row * width + column] = static_cast<int8_t>(value);
            }
        }
    }
}
}  // namespace ascend_kernel
