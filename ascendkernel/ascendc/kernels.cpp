#include "acl/acl.h"
#include "cube.h"
#include "packed.h"

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_vector(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e,
                GM_ADDR f, GM_ADDR g, uint32_t kind, uint32_t count, uint32_t width,
                uint32_t valid, float p, float q, float r) {
    using namespace ascend_kernel;
    using namespace AscendC;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    auto input = FloatTensor(a);
    if (kind == TRANSPOSE) {
        TransposeBlocks(input, FloatTensor(b), count, width);
        return;
    }
    if (kind == SCATTER_ROWS || kind == GATHER_ROWS) {
        MoveRows(input, b, FloatTensor(c), count, width, valid, kind == SCATTER_ROWS);
        return;
    }

    auto x = BufferAt(0);
    auto y = BufferAt(1);
    auto output = BufferAt(2);
    auto u = BufferAt(3);
    auto v = BufferAt(4);
    if (kind == RMS) {
        DataCopy(y, FloatTensor(b), width);
    }
    for (uint32_t row = GetBlockIdx(); row < count; row += GetBlockNum()) {
        uint32_t offset = row * width;
        DataCopy(x, input[offset], width);
        if (kind >= SWIGLU) {
            DataCopy(y, FloatTensor(b)[offset], width);
        }
        if (kind == WEIGHTED_PAIR || kind == ADAMW) {
            DataCopy(u, FloatTensor(c)[offset], width);
            DataCopy(v, FloatTensor(d)[offset], width);
        }
        PipeBarrier<PIPE_ALL>();
        if (kind <= ABS_MAX) {
            Normalize(kind, width, valid, p, x, y, output);
        } else if (kind <= SWIGLU) {
            Activate(kind, x, y, output);
        } else if (kind == WEIGHTED_PAIR) {
            Mul(x, x, y, width);
            Mul(u, u, v, width);
            PipeBarrier<PIPE_V>();
            Add(output, x, u, width);
        } else {
            Update(x, y, u, v, output, p, q, r);
        }
        PipeBarrier<PIPE_ALL>();
        auto result = FloatTensor(kind >= WEIGHTED_PAIR ? e : c);
        DataCopy(result[offset], output, (kind == SUM || kind == ABS_MAX) ? 8 : width);
        if (kind == ADAMW) {
            DataCopy(FloatTensor(f)[offset], u, width);
            DataCopy(FloatTensor(g)[offset], v, width);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" int launch_cube(void* stream, uint32_t grid, uint8_t* a, uint8_t* b, uint8_t* c,
                           uint32_t batch, uint32_t m, uint32_t n, uint32_t k, uint32_t dtype, uint32_t tileRows) {
    llm_cube<<<grid, nullptr, stream>>>(a, b, c, batch, m, n, k, dtype, tileRows);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_vector(void* stream, uint32_t grid, uint8_t* a, uint8_t* b,
                             uint8_t* c, uint8_t* d, uint8_t* e, uint8_t* f, uint8_t* g,
                             uint32_t kind, uint32_t count, uint32_t width,
                             uint32_t valid, float p, float q, float r) {
    llm_vector<<<grid, nullptr, stream>>>(a, b, c, d, e, f, g, kind, count, width, valid, p, q, r);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_packed(void* stream, uint32_t grid, uint8_t* x, uint8_t* w, uint8_t* y,
                             uint32_t rows, uint32_t width, uint32_t dtype, uint32_t gated,
                             float epsilon) {
    llm_packed<<<grid, nullptr, stream>>>(x, w, y, rows, width, dtype, gated, epsilon);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
