// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            if constexpr (K > 8) {
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    if (lane + i * 32 == expert) values[i] = -INFINITY;   // register mask: zero local-memory spill for K=16
                }
            } else {
                values[expert / 32] = -INFINITY;
            }
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
// qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 / 8 router of the q4_lite shape without the full softmax.  Top-K on the logits (exp is monotonic, the 1 / sum
// over all experts cancels in the renormalisation), then the softmax of the K selected logits only: 8 expf instead of 256.  The same experts as route_topk, the
// weights within fp32 rounding of it.  A separate kernel: route_topk (Qwen3.6, the Coder) keeps its bits.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk_logits(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                  int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = logits[lane + i * 32];
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;   // unrolled register mask: no dynamic values[expert / 32] local-memory spill
            }
            ids[rank] = expert;
        }
        if (rank == lane) sel_logit = best;
    }
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}

// Extended logit top-k router (Strata v11): supports Stock, Watch Your Norms Eq. 4 (TokenAlpha),
// GlobalAlpha, and entropy-gated adaptive pruning r(x) in [8, K] with zero extra expf and zero local spills.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk_logits_ex(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                     float* __restrict__ weights, int n_tok,
                                     int mode, float adaptive_tau, float global_alpha) {
    static_assert(NE % 32 == 0 && K >= 8 && K <= 32, "experts in whole warps, 8..32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = logits[lane + i * 32];
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
    int32_t sel_id = -1;
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;   // register mask: zero local-memory spill
            }
        }
        if (rank == lane) { sel_logit = best; sel_id = expert; }
    }
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    // Top-8 denominator: exact algebraic simplification of Watch Your Norms Eq. 4 (full 256-way Z cancels).
    const float denom8 = max(warp_sum((lane < 8) ? w_raw : 0.0f), 6.103515625e-5f);
    bool pruned = false;
    if constexpr (K > 8) {
        if (adaptive_tau > 0.0f && lane >= 8 && lane < K) {
            const float rel = w_raw / denom8;
            if (rel < adaptive_tau) pruned = true;
        }
    }
    const float w_eff = pruned ? 0.0f : w_raw;
    float w_out = 0.0f;
    if (mode == static_cast<int>(MoeNormMode::TokenAlpha)) {
        w_out = (lane < K) ? (w_eff / denom8) : 0.0f;
    } else {
        const float denom_k = max(warp_sum(w_eff), 6.103515625e-5f);
        w_out = (lane < K) ? (w_eff / denom_k) : 0.0f;
        if (mode == static_cast<int>(MoeNormMode::GlobalAlpha)) w_out *= global_alpha;
    }
    if (lane < K) {
        ids[lane] = pruned ? -1 : sel_id;
        weights[lane] = pruned ? 0.0f : w_out;
    }
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) {
    return (n_expert == 512 && k == 10) || (n_expert == 256 && (k == 8 || k == 16));
}
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    if (k == 16) {
        route_topk<256, 16><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    } else {
        route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#ifdef STRATA_Q4_OPT
void native_router_topk_logits(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 256 * 4) || !valid(ids, (size_t) n_tok * 8 * 4) ||
        !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native_router_topk_logits: a stream and aligned [n,256] / [n,8] buffers");
    route_topk_logits<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, n_tok < 8 ? n_tok : 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#endif
void native_router_topk_logits_ex(const float* logits, int32_t* ids, float* weights,
                                  int n_expert, int k, int n_tok,
                                  MoeNormMode mode, float adaptive_tau, float global_alpha,
                                  void* stream) {
    if (!stream || n_tok < 1 || n_expert != 256 || (k != 8 && k != 16) ||
        !valid(logits, (size_t) n_tok * (size_t) n_expert * 4) ||
        !valid(ids, (size_t) n_tok * (size_t) k * 4) ||
        !valid(weights, (size_t) n_tok * (size_t) k * 4))
        throw std::invalid_argument("native_router_topk_logits_ex: requires stream, n_expert=256, k in {8,16}, and aligned buffers");
    const dim3 grid((unsigned) ((n_tok + 7) / 8));
    const dim3 block(32, n_tok < 8 ? n_tok : 8);
    auto s = static_cast<cudaStream_t>(stream);
    if (k == 8) {
        if (mode == MoeNormMode::Stock || mode == MoeNormMode::TokenAlpha) {
            // Exact unchanged route_topk_logits<256, 8> kernel (0-ULP vs v10).
            route_topk_logits<256, 8><<<grid, block, 0, s>>>(logits, ids, weights, n_tok);
        } else {
            route_topk_logits_ex<256, 8><<<grid, block, 0, s>>>(
                logits, ids, weights, n_tok, static_cast<int>(mode), 0.0f, global_alpha);
        }
    } else {
        if (mode == MoeNormMode::Stock && adaptive_tau <= 0.0f) {
            route_topk_logits<256, 16><<<grid, block, 0, s>>>(logits, ids, weights, n_tok);
        } else {
            route_topk_logits_ex<256, 16><<<grid, block, 0, s>>>(
                logits, ids, weights, n_tok, static_cast<int>(mode), adaptive_tau, global_alpha);
        }
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

namespace {
// Strata v12 T05: Single-launch fused 256x16 extended router + resident_hits_plan.
// Zero local memory / zero stack spill: top-16 selection keeps 8 floats/lane in registers,
// compacts active resident hits (skipping adaptive-pruned ids=-1 and non-resident misses)
// via warp ballots before grouping, and writes bit-exact ids, weights, and plan buffers.
template <int MAX_TOK>
__launch_bounds__(MAX_TOK * 32, 1)
__global__ void route_and_plan_256x16_ex_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, int mode, float adaptive_tau, float global_alpha,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx) {
    constexpr int MAX_ENT = MAX_TOK * 16;
    constexpr int MAX_WARPS = (MAX_ENT + 31) / 32;
    __shared__ int32_t s_res_eid[MAX_ENT];
    __shared__ int32_t s_res_slot[MAX_ENT];
    __shared__ int32_t s_hit_tid[MAX_ENT];
    __shared__ int32_t s_hit_eid[MAX_ENT];
    __shared__ int32_t s_hit_slot[MAX_ENT];
    __shared__ int32_t s_excl[MAX_ENT];
    __shared__ int32_t s_wsum[MAX_WARPS];

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;

    // Phase 1: Exact 256->16 routing (bit-identical to route_topk_logits_ex<256, 16>).
    if (tk < n_tok) {
        const float* tk_logits = logits + (size_t) tk * 256;
        int32_t* tk_ids = ids + (size_t) tk * 16;
        float* tk_weights = weights + (size_t) tk * 16;
        float values[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            values[i] = tk_logits[lane + i * 32];
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float sel_logit = -FLT_MAX;
        float top0_logit = -FLT_MAX;
        int32_t sel_id = -1;
#pragma unroll 1
        for (int rank = 0; rank < 16; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if (rank == 0) top0_logit = best;
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (lane + i * 32 == expert) values[i] = -INFINITY;
                }
            }
            if (rank == lane) { sel_logit = best; sel_id = expert; }
        }
        const float w_raw = (lane < 16) ? expf(sel_logit - top0_logit) : 0.0f;
        const float denom8 = max(warp_sum((lane < 8) ? w_raw : 0.0f), 6.103515625e-5f);
        bool pruned = false;
        if (adaptive_tau > 0.0f && lane >= 8 && lane < 16) {
            const float rel = w_raw / denom8;
            if (rel < adaptive_tau) pruned = true;
        }
        const float w_eff = pruned ? 0.0f : w_raw;
        float w_out = 0.0f;
        if (mode == static_cast<int>(MoeNormMode::TokenAlpha)) {
            w_out = (lane < 16) ? (w_eff / denom8) : 0.0f;
        } else {
            const float denom_k = max(warp_sum(w_eff), 6.103515625e-5f);
            w_out = (lane < 16) ? (w_eff / denom_k) : 0.0f;
            if (mode == static_cast<int>(MoeNormMode::GlobalAlpha)) w_out *= global_alpha;
        }
        if (lane < 16) {
            const int32_t out_eid = pruned ? -1 : sel_id;
            tk_ids[lane] = out_eid;
            tk_weights[lane] = pruned ? 0.0f : w_out;
            const int32_t slot = (out_eid >= 0 && out_eid < 256) ? res[out_eid] : -1;
            s_res_eid[tk * 16 + lane] = (slot >= 0) ? out_eid : -1;
            s_res_slot[tk * 16 + lane] = slot;
        }
    }
    __syncthreads();

    // Phase 2a: Compact resident active hits (eliminating pruned -1 slots and non-resident misses)
    // in strictly ascending flat-entry order so grouping matches resident_hits_plan bit-for-bit.
    const int n = n_tok * 16;
    const int n_warps = (n + 31) >> 5;
    const int warp = tid >> 5;
    const bool is_hit = (tid < n) && (s_res_eid[tid] >= 0);
    unsigned hit_mask = 0u;
    if (warp < n_warps) {
        hit_mask = __ballot_sync(0xffffffffu, is_hit);
        if (lane == 0) s_wsum[warp] = __popc(hit_mask);
    }
    __syncthreads();

    int n_hits = 0;
    int warp_base = 0;
#pragma unroll
    for (int w = 0; w < MAX_WARPS; ++w) {
        if (w < n_warps) {
            if (w < warp) warp_base += s_wsum[w];
            n_hits += s_wsum[w];
        }
    }
    if (is_hit) {
        const int c = warp_base + __popc(hit_mask & ((1u << lane) - 1u));
        s_hit_tid[c] = tid;
        s_hit_eid[c] = s_res_eid[tid];
        s_hit_slot[c] = s_res_slot[tid];
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (n_hits == 0) {
        if (tid == 0) {
            start[0] = 0;
            start2[0] = 0;
            counts[0] = 0;
            counts[1] = 0;
            counts[2] = 0;
        }
        return;
    }

    // Phase 2b: Group compacted resident hits in first-occurrence order.
    const int hit_warps = (n_hits + 31) >> 5;
    int first_c = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool active_c = (tid < n_hits);
    if (active_c) {
        const int32_t my_eid = s_hit_eid[tid];
        for (int j = 0; j < n_hits; ++j) {
            if (s_hit_eid[j] == my_eid) {
                if (j < first_c) first_c = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = active_c && (first_c == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);

    if (warp < hit_warps) {
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (lane == 31) s_wsum[warp] = pref;
    }
    __syncthreads();

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < MAX_WARPS; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        const int32_t slot = s_hit_slot[tid];
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (active_c) {
        const int fc_warp = first_c >> 5;
        int fc_tot = s_excl[first_c];
#pragma unroll
        for (int w = 0; w < MAX_WARPS; ++w) {
            if (w < fc_warp) fc_tot += s_wsum[w];
        }
        const int out_idx = (fc_tot >> 16) + rank_in_group;
        const int flat_tid = s_hit_tid[tid];
        dst[out_idx] = flat_tid;
        tok[out_idx] = flat_tid >> 4;
    }
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < MAX_WARPS; ++w) {
            if (w < hit_warps) tot += s_wsum[w];
        }
        const int groups = tot & 0xffff;
        const int entries = tot >> 16;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}
}  // namespace

void route_and_plan_256x16_ex(const float* logits, int32_t* ids, float* weights, int n_tok,
                              MoeNormMode mode, float adaptive_tau, float global_alpha,
                              const int32_t* res_layer, const uint8_t* cache_base,
                              const unsigned long long* slot_off, long long blob,
                              int32_t* pl, long long capx, void* stream) {
    if (!stream || n_tok < 1 || n_tok > 16 || !res_layer || !pl ||
        !valid(logits, (size_t) n_tok * 256 * 4) ||
        !valid(ids, (size_t) n_tok * 16 * 4) ||
        !valid(weights, (size_t) n_tok * 16 * 4))
        throw std::invalid_argument("route_and_plan_256x16_ex: requires stream, n_tok in 1..16, and aligned buffers");
    auto s = static_cast<cudaStream_t>(stream);
    if (n_tok == 1) {
        route_and_plan_256x16_ex_kernel<1><<<1, dim3(32, 1), 0, s>>>(
            logits, ids, weights, n_tok, static_cast<int>(mode), adaptive_tau, global_alpha,
            res_layer, cache_base, slot_off, blob, pl, capx);
    } else if (n_tok <= 4) {
        route_and_plan_256x16_ex_kernel<4><<<1, dim3(32, n_tok), 0, s>>>(
            logits, ids, weights, n_tok, static_cast<int>(mode), adaptive_tau, global_alpha,
            res_layer, cache_base, slot_off, blob, pl, capx);
    } else if (n_tok <= 8) {
        route_and_plan_256x16_ex_kernel<8><<<1, dim3(32, n_tok), 0, s>>>(
            logits, ids, weights, n_tok, static_cast<int>(mode), adaptive_tau, global_alpha,
            res_layer, cache_base, slot_off, blob, pl, capx);
    } else {
        route_and_plan_256x16_ex_kernel<16><<<1, dim3(32, n_tok), 0, s>>>(
            logits, ids, weights, n_tok, static_cast<int>(mode), adaptive_tau, global_alpha,
            res_layer, cache_base, slot_off, blob, pl, capx);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
