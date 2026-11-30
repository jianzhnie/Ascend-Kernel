#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void gemm_fp32(
    GM_ADDR left,
    GM_ADDR right,
    GM_ADDR output,
    uint32_t row_count,
    uint32_t reduction_size,
    uint32_t column_count) {
    __gm__ float* left_values = reinterpret_cast<__gm__ float*>(left);
    __gm__ float* right_values = reinterpret_cast<__gm__ float*>(right);
    __gm__ float* output_values = reinterpret_cast<__gm__ float*>(output);
    for (uint32_t row = 0; row < row_count; ++row) {
        for (uint32_t column = 0; column < column_count; ++column) {
            float accumulator = 0.0f;
            for (uint32_t reduction = 0; reduction < reduction_size; ++reduction) {
                accumulator += left_values[row * reduction_size + reduction]
                    * right_values[reduction * column_count + column];
            }
            output_values[row * column_count + column] = accumulator;
        }
    }
}
