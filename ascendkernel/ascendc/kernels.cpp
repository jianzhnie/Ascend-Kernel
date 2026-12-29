#include "acl/acl.h"
#include "cube.h"
#include "extended.h"
#include "packed.h"
#include "recurrence.h"
#include "inference.h"
#include "quantization.h"
#include "normalization.h"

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

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_causal_conv(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR residual,
                     GM_ADDR output, uint32_t batch, uint32_t sequence, uint32_t channels,
                     uint32_t kernel_width, uint32_t activate) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    CausalConv(input, weight, bias, residual, output, batch, sequence, channels,
               kernel_width, activate != 0);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_causal_conv_update(GM_ADDR hidden, GM_ADDR state, GM_ADDR weight, GM_ADDR bias,
                            GM_ADDR output, GM_ADDR new_state, uint32_t batch,
                            uint32_t channels, uint32_t kernel_width, uint32_t activate) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    CausalConvUpdate(hidden, state, weight, bias, output, new_state, batch, channels,
                     kernel_width, activate != 0);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_rope(GM_ADDR input, GM_ADDR cosine, GM_ADDR sine, GM_ADDR output,
              uint32_t batch, uint32_t sequence, uint32_t heads, uint32_t hidden,
              uint32_t rotary, uint32_t interleaved) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    RotaryPositionEmbedding(input, cosine, sine, output, batch, sequence, heads, hidden,
                            rotary, interleaved != 0);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_attention(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR mask, GM_ADDR output,
                   uint32_t batch, uint32_t query_length, uint32_t key_length,
                   uint32_t query_heads, uint32_t key_heads, uint32_t query_dimension,
                   uint32_t value_dimension, float scale, uint32_t causal) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    FlashAttention(query, key, value, mask, output, batch, query_length, key_length,
                   query_heads, key_heads, query_dimension, value_dimension, scale,
                   causal != 0);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_paged_cache_read(GM_ADDR key_cache, GM_ADDR value_cache, GM_ADDR block_table,
                          GM_ADDR sequence_lengths, GM_ADDR key, GM_ADDR value,
                          GM_ADDR valid, uint32_t batch, uint32_t blocks, uint32_t heads,
                          uint32_t block_size, uint32_t head_dimension,
                          uint32_t maximum_length) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    PagedCacheRead(key_cache, value_cache, block_table, sequence_lengths, key, value,
                   valid, batch, blocks, heads, block_size, head_dimension, maximum_length);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_paged_cache_write(GM_ADDR key_cache, GM_ADDR value_cache, GM_ADDR key,
                           GM_ADDR value, GM_ADDR block_table, GM_ADDR positions,
                           uint32_t batch, uint32_t sequence, uint32_t blocks,
                           uint32_t heads, uint32_t block_size, uint32_t head_dimension) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    PagedCacheWrite(key_cache, value_cache, key, value, block_table, positions, batch,
                    sequence, blocks, heads, block_size, head_dimension);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_gated_delta_rule(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR decay, GM_ADDR beta,
    GM_ADDR initial_state, GM_ADDR output, GM_ADDR final_state, uint32_t batch,
    uint32_t sequence, uint32_t query_heads, uint32_t key_heads, uint32_t value_heads,
    uint32_t key_dimension, uint32_t value_dimension, uint32_t decay_width,
    uint32_t beta_width, float scale) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    GatedDeltaRule(query, key, value, decay, beta, initial_state, output, final_state,
                   batch, sequence, query_heads, key_heads, value_heads, key_dimension,
                   value_dimension, decay_width, beta_width, scale);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_chunk_delta_state(
    GM_ADDR key, GM_ADDR weights, GM_ADDR updated, GM_ADDR decay, GM_ADDR initial_state,
    GM_ADDR states, GM_ADDR final_state, uint32_t batch, uint32_t sequence,
    uint32_t heads, uint32_t key_dimension, uint32_t value_dimension,
    uint32_t decay_width) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    ChunkDeltaState(key, weights, updated, decay, initial_state, states, final_state,
                    batch, sequence, heads, key_dimension, value_dimension, decay_width);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_rwkv_time_mix(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR decay, GM_ADDR bonus,
    GM_ADDR initial_state, GM_ADDR output, GM_ADDR final_state, uint32_t batch,
    uint32_t sequence, uint32_t heads, uint32_t dimension, float scale) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    RwkvTimeMix(query, key, value, decay, bonus, initial_state, output, final_state,
                batch, sequence, heads, dimension, scale);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_scale_rows(GM_ADDR input, GM_ADDR output, uint32_t count, uint32_t width,
                    float factor) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    ScaleRows(input, output, count, width, factor);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_argmax_rows(GM_ADDR input, GM_ADDR output, uint32_t count, uint32_t width) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    ArgmaxRows(input, output, count, width);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_topk_rows(GM_ADDR input, GM_ADDR values, GM_ADDR indices, uint32_t rows,
                   uint32_t width, uint32_t topk) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    TopKRows(input, values, indices, rows, width, topk);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_repetition_penalty(GM_ADDR logits, GM_ADDR tokens, GM_ADDR output,
                            uint32_t rows, uint32_t width, uint32_t token_count,
                            float penalty) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    ApplyRepetitionPenalty(logits, tokens, output, rows, width, token_count, penalty);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_grammar_mask(GM_ADDR logits, GM_ADDR mask, GM_ADDR output, uint32_t rows,
                      uint32_t width, uint32_t mask_width, uint32_t packed) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    GrammarMask(logits, mask, output, rows, width, mask_width, packed);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_chunk_local_cumsum(GM_ADDR input, GM_ADDR output, uint32_t batch,
                            uint32_t sequence, uint32_t width, uint32_t chunk) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    ChunkLocalCumsum(input, output, batch, sequence, width, chunk);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_speculative_verify(GM_ADDR draft, GM_ADDR target, GM_ADDR accepted,
                            GM_ADDR correction, uint32_t rows, uint32_t width) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    SpeculativeVerify(draft, target, accepted, correction, rows, width);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_build_tree_mask(GM_ADDR parents, GM_ADDR mask, uint32_t nodes) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    BuildTreeMask(parents, mask, nodes);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_lora_scatter(GM_ADDR updates, GM_ADDR indices, GM_ADDR output,
                      uint32_t update_count, uint32_t total_tokens, uint32_t width) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    LoraScatter(updates, indices, output, update_count, total_tokens, width);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_apply_lora(GM_ADDR hidden, GM_ADDR left, GM_ADDR right, GM_ADDR adapters,
                    GM_ADDR output, uint32_t tokens, uint32_t hidden_width,
                    uint32_t rank, uint32_t adapter_count, float scaling) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    ApplyLora(hidden, left, right, adapters, output, tokens, hidden_width, rank,
              adapter_count, scaling);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_moe_unpermute(GM_ADDR permuted, GM_ADDR sorted, GM_ADDR weights,
                       GM_ADDR output, uint32_t route_count, uint32_t token_count,
                       uint32_t topk, uint32_t width, uint32_t weighted) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    MoeUnpermute(permuted, sorted, weights, output, route_count, token_count, topk, width,
                 weighted);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_moe_permute_padding(GM_ADDR hidden, GM_ADDR padded, GM_ADDR output,
                             uint32_t routes, uint32_t hidden_tokens, uint32_t topk,
                             uint32_t width) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    MoePermutePadding(hidden, padded, output, routes, hidden_tokens, topk, width);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_solve_lower_triangular(GM_ADDR coefficients, GM_ADDR rhs, GM_ADDR output,
                                uint32_t batch, uint32_t dimension, uint32_t rhs_width) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    SolveLowerTriangular(coefficients, rhs, output, batch, dimension, rhs_width);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_quantize_rows(GM_ADDR input, GM_ADDR quantized, GM_ADDR scales, uint32_t rows,
                       uint32_t width, uint32_t mode) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    QuantizeRows(input, quantized, scales, rows, width, mode);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_fused_add_rms_norm(GM_ADDR input, GM_ADDR residual, GM_ADDR weight,
                            GM_ADDR output, GM_ADDR sum, uint32_t rows, uint32_t width,
                            float epsilon) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    FusedAddRmsNorm(input, residual, weight, output, sum, rows, width, epsilon);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void llm_gated_rms_norm(GM_ADDR input, GM_ADDR gate, GM_ADDR weight, GM_ADDR output,
                        uint32_t rows, uint32_t width, float epsilon) {
    using namespace ascend_kernel;
    if ASCEND_IS_AIC {
        return;
    }
    TPipe pipe;
    GatedRmsNorm(input, gate, weight, output, rows, width, epsilon);
}

extern "C" int launch_causal_conv(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* weight, uint8_t* bias, uint8_t* residual,
                                  uint8_t* output, uint32_t batch, uint32_t sequence,
                                  uint32_t channels, uint32_t kernel_width,
                                  uint32_t activate) {
    llm_causal_conv<<<grid, nullptr, stream>>>(input, weight, bias, residual, output, batch,
                                               sequence, channels, kernel_width, activate);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_causal_conv_update(
    void* stream, uint32_t grid, uint8_t* hidden, uint8_t* state, uint8_t* weight,
    uint8_t* bias, uint8_t* output, uint8_t* new_state, uint32_t batch, uint32_t channels,
    uint32_t kernel_width, uint32_t activate) {
    llm_causal_conv_update<<<grid, nullptr, stream>>>(hidden, state, weight, bias, output,
                                                      new_state, batch, channels, kernel_width,
                                                      activate);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_rope(void* stream, uint32_t grid, uint8_t* input, uint8_t* cosine,
                            uint8_t* sine, uint8_t* output, uint32_t batch,
                            uint32_t sequence, uint32_t heads, uint32_t hidden,
                            uint32_t rotary, uint32_t interleaved) {
    llm_rope<<<grid, nullptr, stream>>>(input, cosine, sine, output, batch, sequence, heads,
                                        hidden, rotary, interleaved);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_attention(
    void* stream, uint32_t grid, uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* mask, uint8_t* output, uint32_t batch, uint32_t query_length,
    uint32_t key_length, uint32_t query_heads, uint32_t key_heads, uint32_t query_dimension,
    uint32_t value_dimension, float scale, uint32_t causal) {
    llm_attention<<<grid, nullptr, stream>>>(
        query, key, value, mask, output, batch, query_length, key_length, query_heads,
        key_heads, query_dimension, value_dimension, scale, causal);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_paged_cache_read(
    void* stream, uint32_t grid, uint8_t* key_cache, uint8_t* value_cache,
    uint8_t* block_table, uint8_t* sequence_lengths, uint8_t* key, uint8_t* value,
    uint8_t* valid, uint32_t batch, uint32_t blocks, uint32_t heads, uint32_t block_size,
    uint32_t head_dimension, uint32_t maximum_length) {
    llm_paged_cache_read<<<grid, nullptr, stream>>>(
        key_cache, value_cache, block_table, sequence_lengths, key, value, valid, batch,
        blocks, heads, block_size, head_dimension, maximum_length);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_paged_cache_write(
    void* stream, uint32_t grid, uint8_t* key_cache, uint8_t* value_cache, uint8_t* key,
    uint8_t* value, uint8_t* block_table, uint8_t* positions, uint32_t batch,
    uint32_t sequence, uint32_t blocks, uint32_t heads, uint32_t block_size,
    uint32_t head_dimension) {
    llm_paged_cache_write<<<grid, nullptr, stream>>>(
        key_cache, value_cache, key, value, block_table, positions, batch, sequence, blocks,
        heads, block_size, head_dimension);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gated_delta_rule(
    void* stream, uint32_t grid, uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* decay, uint8_t* beta, uint8_t* initial_state, uint8_t* output,
    uint8_t* final_state, uint32_t batch, uint32_t sequence, uint32_t query_heads,
    uint32_t key_heads, uint32_t value_heads, uint32_t key_dimension,
    uint32_t value_dimension, uint32_t decay_width, uint32_t beta_width, float scale) {
    llm_gated_delta_rule<<<grid, nullptr, stream>>>(
        query, key, value, decay, beta, initial_state, output, final_state, batch,
        sequence, query_heads, key_heads, value_heads, key_dimension, value_dimension,
        decay_width, beta_width, scale);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_chunk_delta_state(
    void* stream, uint32_t grid, uint8_t* key, uint8_t* weights, uint8_t* updated,
    uint8_t* decay, uint8_t* initial_state, uint8_t* states, uint8_t* final_state,
    uint32_t batch, uint32_t sequence, uint32_t heads, uint32_t key_dimension,
    uint32_t value_dimension, uint32_t decay_width) {
    llm_chunk_delta_state<<<grid, nullptr, stream>>>(
        key, weights, updated, decay, initial_state, states, final_state, batch,
        sequence, heads, key_dimension, value_dimension, decay_width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_rwkv_time_mix(
    void* stream, uint32_t grid, uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* decay, uint8_t* bonus, uint8_t* initial_state, uint8_t* output,
    uint8_t* final_state, uint32_t batch, uint32_t sequence, uint32_t heads,
    uint32_t dimension, float scale) {
    llm_rwkv_time_mix<<<grid, nullptr, stream>>>(
        query, key, value, decay, bonus, initial_state, output, final_state, batch,
        sequence, heads, dimension, scale);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_scale_rows(void* stream, uint32_t grid, uint8_t* input,
                                  uint8_t* output, uint32_t count, uint32_t width,
                                  float factor) {
    llm_scale_rows<<<grid, nullptr, stream>>>(input, output, count, width, factor);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_argmax_rows(void* stream, uint32_t grid, uint8_t* input,
                                   uint8_t* output, uint32_t count, uint32_t width) {
    llm_argmax_rows<<<grid, nullptr, stream>>>(input, output, count, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_topk_rows(void* stream, uint32_t grid, uint8_t* input,
                                 uint8_t* values, uint8_t* indices, uint32_t rows,
                                 uint32_t width, uint32_t topk) {
    llm_topk_rows<<<grid, nullptr, stream>>>(input, values, indices, rows, width, topk);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_repetition_penalty(
    void* stream, uint32_t grid, uint8_t* logits, uint8_t* tokens, uint8_t* output,
    uint32_t rows, uint32_t width, uint32_t token_count, float penalty) {
    llm_repetition_penalty<<<grid, nullptr, stream>>>(
        logits, tokens, output, rows, width, token_count, penalty);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_grammar_mask(void* stream, uint32_t grid, uint8_t* logits,
                                   uint8_t* mask, uint8_t* output, uint32_t rows,
                                   uint32_t width, uint32_t mask_width, uint32_t packed) {
    llm_grammar_mask<<<grid, nullptr, stream>>>(
        logits, mask, output, rows, width, mask_width, packed);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_chunk_local_cumsum(void* stream, uint32_t grid, uint8_t* input,
                                          uint8_t* output, uint32_t batch,
                                          uint32_t sequence, uint32_t width,
                                          uint32_t chunk) {
    llm_chunk_local_cumsum<<<grid, nullptr, stream>>>(input, output, batch, sequence, width,
                                                      chunk);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_speculative_verify(
    void* stream, uint32_t grid, uint8_t* draft, uint8_t* target, uint8_t* accepted,
    uint8_t* correction, uint32_t rows, uint32_t width) {
    llm_speculative_verify<<<grid, nullptr, stream>>>(
        draft, target, accepted, correction, rows, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_build_tree_mask(void* stream, uint32_t grid, uint8_t* parents,
                                      uint8_t* mask, uint32_t nodes) {
    llm_build_tree_mask<<<grid, nullptr, stream>>>(parents, mask, nodes);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_lora_scatter(void* stream, uint32_t grid, uint8_t* updates,
                                   uint8_t* indices, uint8_t* output,
                                   uint32_t update_count, uint32_t total_tokens,
                                   uint32_t width) {
    llm_lora_scatter<<<grid, nullptr, stream>>>(
        updates, indices, output, update_count, total_tokens, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_apply_lora(
    void* stream, uint32_t grid, uint8_t* hidden, uint8_t* left, uint8_t* right,
    uint8_t* adapters, uint8_t* output, uint32_t tokens, uint32_t hidden_width,
    uint32_t rank, uint32_t adapter_count, float scaling) {
    llm_apply_lora<<<grid, nullptr, stream>>>(
        hidden, left, right, adapters, output, tokens, hidden_width, rank, adapter_count,
        scaling);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_moe_unpermute(
    void* stream, uint32_t grid, uint8_t* permuted, uint8_t* sorted, uint8_t* weights,
    uint8_t* output, uint32_t route_count, uint32_t token_count, uint32_t topk,
    uint32_t width, uint32_t weighted) {
    llm_moe_unpermute<<<grid, nullptr, stream>>>(
        permuted, sorted, weights, output, route_count, token_count, topk, width, weighted);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_moe_permute_padding(
    void* stream, uint32_t grid, uint8_t* hidden, uint8_t* padded, uint8_t* output,
    uint32_t routes, uint32_t hidden_tokens, uint32_t topk, uint32_t width) {
    llm_moe_permute_padding<<<grid, nullptr, stream>>>(
        hidden, padded, output, routes, hidden_tokens, topk, width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_solve_lower_triangular(
    void* stream, uint32_t grid, uint8_t* coefficients, uint8_t* rhs, uint8_t* output,
    uint32_t batch, uint32_t dimension, uint32_t rhs_width) {
    llm_solve_lower_triangular<<<grid, nullptr, stream>>>(
        coefficients, rhs, output, batch, dimension, rhs_width);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_quantize_rows(void* stream, uint32_t grid, uint8_t* input,
                                    uint8_t* quantized, uint8_t* scales, uint32_t rows,
                                    uint32_t width, uint32_t mode) {
    llm_quantize_rows<<<grid, nullptr, stream>>>(input, quantized, scales, rows, width, mode);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_fused_add_rms_norm(
    void* stream, uint32_t grid, uint8_t* input, uint8_t* residual, uint8_t* weight,
    uint8_t* output, uint8_t* sum, uint32_t rows, uint32_t width, float epsilon) {
    llm_fused_add_rms_norm<<<grid, nullptr, stream>>>(
        input, residual, weight, output, sum, rows, width, epsilon);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_gated_rms_norm(
    void* stream, uint32_t grid, uint8_t* input, uint8_t* gate, uint8_t* weight,
    uint8_t* output, uint32_t rows, uint32_t width, float epsilon) {
    llm_gated_rms_norm<<<grid, nullptr, stream>>>(input, gate, weight, output, rows, width,
                                                  epsilon);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
