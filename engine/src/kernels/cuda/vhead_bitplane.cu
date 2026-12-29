// src/kernels/cuda/vhead_bitplane.cu - Clean-room MIT exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 (sm_80+) and group-wise Cauchy-Schwarz interval
// bounds on exact 4-bit bit-plane decompositions (ALL types packed as 4-bit nibbles -> 242.5 MiB for 248K x 2048):
//   - Q8_0 (int8 w in [-128..127]): w = 16 * hi4 + 8 + lo_c, hi4 = w >> 4 in [-8..7], lo_c = (w & 15) - 8 in [-8..7].
//     In-place mode (STRATA_VHEAD_INPLACE=1, default ON on sm_89): partitions the caller's exact Q8_0 buffer
//     (n_out * nb32 * 34 B) into [hi_tiled (16 B/blk) | lo_tiled (16 B/blk) | d_tiled (2 B/blk)] = 0 B extra weight
//     VRAM, with exact reconstruction w = (hi4 << 4) | lo4 in native_mmvq's exact 4-thread-per-block FMA/XOR order.
//   - Q6_K / Q4_K / Q5_K (legacy out-of-place mode): 4-bit hi_tiled + d_tiled (+ m_tiled) + 8-group fp16 rho_sb.
//
// Overflow-free 2-stage tile-bound architecture (zero candidate list, zero atomic contention):
//   - Stage 1 streams ONLY the coalesced 4-bit hi_tiled + d_tiled planes (~47% less VRAM bandwidth) using INT8 Tensor
//     Cores (m16n8k32) across all T = 1..16 tokens simultaneously, computing exact 8-group Cauchy-Schwarz per-tile
//     upper bounds `d_tile_hi[t][tile] = max_{r in tile} (approx(r, t) + sum_g rho_sb[r][g] * ||x_t[g]||_2)` and
//     per-tile best approximate row `d_tile_best_r[t][tile]`.
//   - Greedy Stage 2 refines surviving tiles (`tile_hi >= d_max_lo`) in exact native_mmvq accumulation order.
//   - Sampled / Penalized Top-K Stage 2 (`vhead_bitplane_topk_sample*`) evaluates exact native_mmvq dots + exact
//     `apply_penalties` on top seed rows to compute conservative lower-bound threshold `tau_k` (k-th largest exact
//     penalized seed, k <= 64), scans surviving tiles with strict `<` skip (`!(tile_hi < tau_k)` -> 0 false negatives
//     even on ties), merges exact Top-k (lowest token ID breaks ties), and runs the exact `sampler.cu` epilogue
//     (Greedy, Standard Top-P/Min-P/Temp/Philox/Gumbel, Spec rejection, Proposal gated measure).
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/core/bw_q4.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spec_proposal.hpp"
#include "strata/cuda/blackwell_sm120_common.cuh"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace strata::kernels {

struct BitplaneHeadHandle {
    int type = 0;            // 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
    bool inplace = false;    // true: hi_tiled / lo_tiled / d_tiled partition raw_w in-place (non-owning!)
    static constexpr int kMaxT = 16;
    static constexpr int kRhoGroups = 8;
    static constexpr int kS2Blocks = 64;
    static constexpr int kSelMax = 64;
    static constexpr int kSeedCap = 256;
    const void* raw_w = nullptr;
    uint2* hi_tiled = nullptr;         // ALL types: uint2[n_tiles * nb32 * 32] (in-place: raw_w + 0)
    uint2* lo_tiled = nullptr;         // in-place Q8_0 only: uint2[n_tiles * nb32 * 32] (raw_w + hi_bytes)
    uint16_t* d_tiled = nullptr;       // ALL types: uint16_t[n_tiles * nb32 * 16] (in-place: raw_w + hi_bytes + lo_bytes)
    uint16_t* m_tiled = nullptr;       // Q4_K/Q5_K only: uint16_t[n_tiles * nb32 * 16] combined offset
    uint16_t* rho_sb = nullptr;        // uint16_t[n_out * kRhoGroups] fp16 rounded UP exact per-group residual L2 norm
    float* d_x_norm = nullptr;         // [16] total L2 norm (for finiteness check)
    float* d_x_norm_sb = nullptr;      // [16][kRhoGroups] per-group L2 norms
    float* d_x_sum = nullptr;          // [16][nb32]
    int32_t* d_max_lo = nullptr;       // [16] ordered-int32 for atomicMax
    float* d_tile_hi = nullptr;        // [16][n_tiles] (~0.95 MiB for 248K vocab x 16 tokens)
    uint8_t* d_tile_best_r = nullptr;  // [16][n_tiles] (~0.24 MiB) local row [0..15] achieving max approx logit per tile
    unsigned long long* d_seed_best = nullptr;  // [16] packed (ordered_u32(approx) << 32) | (~row)
    unsigned long long* d_best = nullptr;       // [16] packed (ordered_u32(exact_val) << 32) | (~row)
    int32_t* d_seed_rows = nullptr;    // [16][kSeedCap] selected seed row ids (16 KiB)
    float* d_seed_vals = nullptr;      // [16][kSeedCap] exact penalized seed logits (16 KiB)
    int32_t* d_seed_count = nullptr;   // [16] active seed count per token
    float* d_tau_k = nullptr;          // [16] conservative k-th exact penalized seed threshold
    int2* d_s2_cand = nullptr;         // [16][kS2Blocks][kSelMax] (~0.50 MiB) per-CTA sorted top-k lists
    uint32_t* d_fallback = nullptr;    // [16] device fallback flags (set on NaN/Inf or incomplete seed)
    uint32_t* h_fallback = nullptr;    // [16] pinned mapped host mirror written by merge epilogue
    uint32_t* m_fallback = nullptr;    // [16] device alias of h_fallback
    size_t total_bytes = 0;            // EXTRA device VRAM allocated beyond raw_w
};

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.005f;
constexpr int kRhoGroups = BitplaneHeadHandle::kRhoGroups;
constexpr int kS2Blocks = BitplaneHeadHandle::kS2Blocks;
constexpr int kSelMax = BitplaneHeadHandle::kSelMax;
constexpr int kSeedCap = BitplaneHeadHandle::kSeedCap;
constexpr int kHistCacheMax = 256;
constexpr unsigned kFullMask = 0xFFFFFFFFu;

// Exact-dot dispatch kinds (0 = in-place Q8_0, 1..4 = legacy raw weights).
constexpr int kDotQ8Inplace = 0;
constexpr int kDotQ8Raw = 1;
constexpr int kDotQ6K = 2;
constexpr int kDotQ4K = 3;
constexpr int kDotQ5K = 4;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_VHEAD_SM80 1
#else
#define STRATA_VHEAD_SM80 0
#endif

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return (uint32_t) float_to_ordered(f) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return ((unsigned long long) float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

// Bijective 4x int8 reconstruction: w = (hi4 << 4) | lo4 for all 256 two's-complement byte values.
__device__ __forceinline__ int32_t reconstruct_i8x4(uint16_t hi16, uint16_t lo16) {
    const uint32_t h = ((uint32_t) (hi16 & 0x000Fu) << 4) |
                       ((uint32_t) (hi16 & 0x00F0u) << 8) |
                       ((uint32_t) (hi16 & 0x0F00u) << 12) |
                       ((uint32_t) (hi16 & 0xF000u) << 16);
    const uint32_t l = ((uint32_t) (lo16 & 0x000Fu)) |
                       ((uint32_t) (lo16 & 0x00F0u) << 4) |
                       ((uint32_t) (lo16 & 0x0F00u) << 8) |
                       ((uint32_t) (lo16 & 0xF000u) << 12);
    return (int32_t) (h | l);
}

#if STRATA_VHEAD_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Load-time lossless tiled repack & unpack kernels ----

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__device__ __forceinline__ uint16_t pack_q8_lo4(const int8_t* qs, int k0) {
    const uint16_t l0 = (uint16_t) (qs[k0 + 0] & 0xF);
    const uint16_t l1 = (uint16_t) (qs[k0 + 1] & 0xF);
    const uint16_t l2 = (uint16_t) (qs[k0 + 2] & 0xF);
    const uint16_t l3 = (uint16_t) (qs[k0 + 3] & 0xF);
    return (uint16_t) (l0 | (l1 << 4) | (l2 << 8) | (l3 << 12));
}

// Chunked in-place Q8_0 repack: reads `chunk_tiles` raw Q8_0 tiles from `src_chunk` and writes
// [hi_tiled | lo_tiled | d_tiled] at tile offset `tile0` plus 8-group fp16 residual norms `rho_sb`.
__global__ void __launch_bounds__(256)
repack_q8_0_inplace_chunk_kernel(const uint8_t* __restrict__ src_chunk, uint2* __restrict__ hi_tiled,
                                 uint2* __restrict__ lo_tiled, uint16_t* __restrict__ d_tiled,
                                 uint16_t* __restrict__ rho_sb, int n_in, int tile0, int chunk_tiles) {
    const int local_tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (local_tile >= chunk_tiles) return;
    const int tile = tile0 + local_tile;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int lr0 = local_tile * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;

    const uint8_t* src0 = src_chunk + (size_t) lr0 * (size_t) nb * 34u;
    const uint8_t* src1 = src_chunk + (size_t) lr1 * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        double w_sq0 = 0.0, w_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const uint8_t* blk0 = src0 + (size_t) b * 34u;
            const uint16_t d_bits0 = (uint16_t) blk0[0] | ((uint16_t) blk0[1] << 8);
            const int8_t* qs0 = reinterpret_cast<const int8_t*>(blk0 + 2);
            const uint16_t h00 = pack_q8_hi4(qs0, tig * 4);
            const uint16_t h01 = pack_q8_hi4(qs0, 16 + tig * 4);
            const uint16_t l00 = pack_q8_lo4(qs0, tig * 4);
            const uint16_t l01 = pack_q8_lo4(qs0, 16 + tig * 4);
            if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits0;
            {
                const float d = __half2float(__ushort_as_half(d_bits0));
                int lsq = 0, wsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (int) qs0[tig * 4 + j];
                    const int q1 = (int) qs0[16 + tig * 4 + j];
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                    wsq += q0 * q0 + q1 * q1;
                }
                const double dd = (double) d * (double) d;
                err_sq0 += dd * (double) lsq;
                w_sq0 += dd * (double) wsq;
            }

            const uint8_t* blk1 = src1 + (size_t) b * 34u;
            const uint16_t d_bits1 = (uint16_t) blk1[0] | ((uint16_t) blk1[1] << 8);
            const int8_t* qs1 = reinterpret_cast<const int8_t*>(blk1 + 2);
            const uint16_t h10 = pack_q8_hi4(qs1, tig * 4);
            const uint16_t h11 = pack_q8_hi4(qs1, 16 + tig * 4);
            const uint16_t l10 = pack_q8_lo4(qs1, tig * 4);
            const uint16_t l11 = pack_q8_lo4(qs1, 16 + tig * 4);
            if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits1;
            {
                const float d = __half2float(__ushort_as_half(d_bits1));
                int lsq = 0, wsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (int) qs1[tig * 4 + j];
                    const int q1 = (int) qs1[16 + tig * 4 + j];
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                    wsq += q0 * q0 + q1 * q1;
                }
                const double dd = (double) d * (double) d;
                err_sq1 += dd * (double) lsq;
                w_sq1 += dd * (double) wsq;
            }

            const size_t idx = ((size_t) tile * (size_t) nb + (size_t) b) * 32u + (size_t) lane;
            hi_tiled[idx] = make_uint2((uint32_t) h00 | ((uint32_t) h10 << 16),
                                       (uint32_t) h01 | ((uint32_t) h11 << 16));
            lo_tiled[idx] = make_uint2((uint32_t) l00 | ((uint32_t) l10 << 16),
                                       (uint32_t) l01 | ((uint32_t) l11 << 16));
        }
        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 2);
        w_sq0 += __shfl_xor_sync(kFullMask, w_sq0, 1);
        w_sq0 += __shfl_xor_sync(kFullMask, w_sq0, 2);
        w_sq1 += __shfl_xor_sync(kFullMask, w_sq1, 1);
        w_sq1 += __shfl_xor_sync(kFullMask, w_sq1, 2);
        if (tig == 0) {
            // 1e-10 * w_sq floor (1e-5 * ||w_g||) guarantees FP32 cancellation slack even if lo_c == 0 identically.
            const double e0 = err_sq0 > 1e-10 * w_sq0 ? err_sq0 : 1e-10 * w_sq0;
            const double e1 = err_sq1 > 1e-10 * w_sq1 ? err_sq1 : 1e-10 * w_sq1;
            rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(e0) * kBoundSafety);
            rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(e1) * kBoundSafety);
        }
    }
}

// Lossless inverse of repack_q8_0_inplace_chunk_kernel: reconstructs original GGUF Q8_0 blocks bit-for-bit.
__global__ void __launch_bounds__(256)
unpack_q8_0_inplace_chunk_kernel(const uint2* __restrict__ hi_tiled, const uint2* __restrict__ lo_tiled,
                                 const uint16_t* __restrict__ d_tiled, uint8_t* __restrict__ dst_chunk,
                                 int n_in, int tile0, int chunk_tiles) {
    const int local_tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (local_tile >= chunk_tiles) return;
    const int tile = tile0 + local_tile;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    uint8_t* dst0 = dst_chunk + (size_t) (local_tile * 16 + g) * (size_t) nb * 34u;
    uint8_t* dst1 = dst_chunk + (size_t) (local_tile * 16 + 8 + g) * (size_t) nb * 34u;

    for (int b = 0; b < nb; ++b) {
        const size_t idx = ((size_t) tile * (size_t) nb + (size_t) b) * 32u + (size_t) lane;
        const uint2 hp = hi_tiled[idx];
        const uint2 lp = lo_tiled[idx];
        const uint32_t w00 = (uint32_t) reconstruct_i8x4((uint16_t) (hp.x & 0xFFFFu), (uint16_t) (lp.x & 0xFFFFu));
        const uint32_t w10 = (uint32_t) reconstruct_i8x4((uint16_t) (hp.x >> 16), (uint16_t) (lp.x >> 16));
        const uint32_t w01 = (uint32_t) reconstruct_i8x4((uint16_t) (hp.y & 0xFFFFu), (uint16_t) (lp.y & 0xFFFFu));
        const uint32_t w11 = (uint32_t) reconstruct_i8x4((uint16_t) (hp.y >> 16), (uint16_t) (lp.y >> 16));
        uint8_t* blk0 = dst0 + (size_t) b * 34u;
        uint8_t* blk1 = dst1 + (size_t) b * 34u;
        if (tig == 0) {
            const uint16_t d0 = d_tiled[((size_t) tile * nb + b) * 16 + g];
            const uint16_t d1 = d_tiled[((size_t) tile * nb + b) * 16 + 8 + g];
            blk0[0] = (uint8_t) (d0 & 0xFFu); blk0[1] = (uint8_t) (d0 >> 8);
            blk1[0] = (uint8_t) (d1 & 0xFFu); blk1[1] = (uint8_t) (d1 >> 8);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            blk0[2 + tig * 4 + j] = (uint8_t) ((w00 >> (8 * j)) & 0xFFu);
            blk0[2 + 16 + tig * 4 + j] = (uint8_t) ((w01 >> (8 * j)) & 0xFFu);
            blk1[2 + tig * 4 + j] = (uint8_t) ((w10 >> (8 * j)) & 0xFFu);
            blk1[2 + 16 + tig * 4 + j] = (uint8_t) ((w11 >> (8 * j)) & 0xFFu);
        }
    }
}

__global__ void __launch_bounds__(256)
repack_q8_0_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        double w_sq0 = 0.0, w_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = pack_q8_hi4(qs, tig * 4);
                p01 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0, wsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (int) qs[tig * 4 + j];
                    const int q1 = (int) qs[16 + tig * 4 + j];
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                    wsq += q0 * q0 + q1 * q1;
                }
                const double dd = (double) d * (double) d;
                err_sq0 += dd * (double) lsq;
                w_sq0 += dd * (double) wsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = pack_q8_hi4(qs, tig * 4);
                p11 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0, wsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (int) qs[tig * 4 + j];
                    const int q1 = (int) qs[16 + tig * 4 + j];
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                    wsq += q0 * q0 + q1 * q1;
                }
                const double dd = (double) d * (double) d;
                err_sq1 += dd * (double) lsq;
                w_sq1 += dd * (double) wsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }
        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 2);
        w_sq0 += __shfl_xor_sync(kFullMask, w_sq0, 1);
        w_sq0 += __shfl_xor_sync(kFullMask, w_sq0, 2);
        w_sq1 += __shfl_xor_sync(kFullMask, w_sq1, 1);
        w_sq1 += __shfl_xor_sync(kFullMask, w_sq1, 2);
        if (tig == 0) {
            const double e0 = err_sq0 > 1e-10 * w_sq0 ? err_sq0 : 1e-10 * w_sq0;
            const double e1 = err_sq1 > 1e-10 * w_sq1 ? err_sq1 : 1e-10 * w_sq1;
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(e0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(e1) * kBoundSafety);
        }
    }
}

__device__ __forceinline__ int decode_q6k_elem(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return (int) (low4 | (hi2 << 4)) - 32;
}

__global__ void __launch_bounds__(256, 2)
repack_q6_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * 210u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                float w0_0 = 0.f, w0_1 = 0.f, w0_2 = 0.f, w0_3 = 0.f;
                float w1_0 = 0.f, w1_1 = 0.f, w1_2 = 0.f, w1_3 = 0.f;
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    const uint8_t* blk = rsrc + (size_t) sb * 210u;
                    const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                    const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                    const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192)[sub1];
                    const float ds0 = d_all * (float) sc0;
                    const float ds1 = d_all * (float) sc1;
                    w0_0 = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + 0);
                    w1_0 = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + 0);
                    w0_1 = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + 1);
                    w1_1 = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + 1);
                    w0_2 = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + 2);
                    w1_2 = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + 2);
                    w0_3 = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + 3);
                    w1_3 = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + 3);
                    mn = fminf(fminf(fminf(w0_0, w1_0), fminf(w0_1, w1_1)), fminf(fminf(w0_2, w1_2), fminf(w0_3, w1_3)));
                    mx = fmaxf(fmaxf(fmaxf(w0_0, w1_0), fmaxf(w0_1, w1_1)), fmaxf(fmaxf(w0_2, w1_2), fmaxf(w0_3, w1_3)));
                }
                mn = fminf(mn, __shfl_xor_sync(kFullMask, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(kFullMask, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 2));
                if (!valid) {
                    if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    plo = 0;
                    phi = 0;
                    return;
                }
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0, o1 = 0;
                auto quant_one = [&](float a, float bv, int j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(a * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(bv * inv_d))) : 0;
                    o0 |= (uint16_t) ((q0 & 0xF) << (4 * j));
                    o1 |= (uint16_t) ((q1 & 0xF) << (4 * j));
                    const double e0 = (double) a - (double) d_q * (double) q0;
                    const double e1 = (double) bv - (double) d_q * (double) q1;
                    esq += e0 * e0 + e1 * e1;
                };
                quant_one(w0_0, w1_0, 0);
                quant_one(w0_1, w1_1, 1);
                quant_one(w0_2, w1_2, 2);
                quant_one(w0_3, w1_3, 3);
                plo = o0;
                phi = o1;
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__device__ __forceinline__ void get_scale_min_k4_u8(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
        m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
    }
}

template <bool IS_Q5K>
__global__ void __launch_bounds__(256)
repack_q45_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                          uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                          uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * kBlkBytes;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int sub = b & 7;
            const int pair = sub >> 1;
            const int sh = 4 * (sub & 1);
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                if (!valid) {
                    if (tig == 0) {
                        d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                        m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    }
                    return;
                }
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn((float) d_eff);
                const __half m_h = __float2half_rn((float) off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (tig == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                auto pack4 = [&](int base_k) -> uint16_t {
                    uint16_t out_p = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            const uint8_t* qh = blk + 16;
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            esq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            esq += e * e;
                        }
                    }
                    return out_p;
                };
                plo = pack4(tig * 4);
                phi = pack4(16 + tig * 4);
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(kFullMask, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(kFullMask, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__global__ void __launch_bounds__(128)
vhead_prep_kernel(const Q81Block* __restrict__ xq, int n_in, int T,
                  float* __restrict__ x_norm, float* __restrict__ x_norm_sb,
                  float* __restrict__ x_sum, int32_t* __restrict__ d_max_lo,
                  unsigned long long* __restrict__ d_seed_best,
                  unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int nb32 = n_in >> 5;
    const int bpg = nb32 / kRhoGroups;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }

    __shared__ double s_grp[kRhoGroups];
    if (tid < kRhoGroups) s_grp[tid] = 0.0;
    __syncthreads();

    for (int b = tid; b < nb32; b += blockDim.x) {
        const float dx = __low2float(xt[b].ds);
        const int8_t* q = xt[b].qs;
        int s = 0, q_sq = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = (int) q[j];
            s += v;
            q_sq += v * v;
        }
        x_sum[(size_t) t * nb32 + b] = (float) s * dx;
        const int grp = b / bpg;
        atomicAdd(&s_grp[grp], (double) dx * (double) dx * (double) q_sq);
    }
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int g = 0; g < kRhoGroups; ++g) {
            tot += s_grp[g];
            x_norm_sb[(size_t) t * kRhoGroups + g] = (float) sqrt(s_grp[g]);
        }
        x_norm[t] = (float) sqrt(tot);
    }
}

// ---- Stage 1 Screen: High-occupancy K-chunked INT8 m16n8k32 streaming over 4-bit hi_tiled ----
// MODE: 0 = Q8_0 (k32 + 8*x_sum), 1 = Q6_K (k32, zero-offset!), 2 = Q4_K / Q5_K (k32 + m_tiled * x_sum).
template <int MODE, int MAX_NTILES>
__global__ void __launch_bounds__(128) vhead_stage1_tc_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb, const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi, uint8_t* __restrict__ d_tile_best_r,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_VHEAD_SM80
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * 8)];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];
    if constexpr (IS_Q6K) { (void) s_xsum; }

    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = t < T ? x_norm_sb[(size_t) t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint2* hi2_base = hi_tiled + (size_t) tile * nb32 * 32u + lane;
    const uint16_t* dt_base = d_tiled + (size_t) tile * nb32 * 16u;
    const uint16_t* mt_base = HAS_OFF ? (m_tiled + (size_t) tile * nb32 * 16u) : nullptr;
    if constexpr (!HAS_OFF) { (void) mt_base; }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[idx] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[idx] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(src32[0], src32[1], src32[2], src32[3]);
                dst4[1] = make_uint4(src32[4], src32[5], src32[6], src32[7]);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
            const uint32_t a0 = unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
            const uint32_t a1 = unpack_s4x4((uint16_t) (pk.x >> 16));
            const uint32_t a2 = unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
            const uint32_t a3 = unpack_s4x4((uint16_t) (pk.y >> 16));
            const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
            const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
            const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
            float off0 = 0.0f, off1 = 0.0f;
            if constexpr (HAS_OFF) {
                const uint16_t* mb = mt_base + (size_t) (k_blk0 + b) * 16u;
                off0 = __half2float(__ushort_as_half(__ldg(mb + g)));
                off1 = __half2float(__ushort_as_half(__ldg(mb + 8 + g)));
            } else {
                (void) off0; (void) off1;
            }

#pragma unroll
            for (int nt = 0; nt < MAX_NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float f0 = strata::blackwell_sm120::i32_to_f32_fast_0x4B400000(d[0]);
                const float f1 = strata::blackwell_sm120::i32_to_f32_fast_0x4B400000(d[1]);
                const float f2 = strata::blackwell_sm120::i32_to_f32_fast_0x4B400000(d[2]);
                const float f3 = strata::blackwell_sm120::i32_to_f32_fast_0x4B400000(d[3]);
                if constexpr (IS_Q6K) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, acc[nt][3]);
                } else if constexpr (HAS_OFF) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, fmaf(off0, s_xsum[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, fmaf(off0, s_xsum[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, fmaf(off1, s_xsum[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, fmaf(off1, s_xsum[t1 * 8 + b], acc[nt][3]));
                } else {
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], f0, s_xsum[t0 * 8 + b]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], f1, s_xsum[t1 * 8 + b]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], f2, s_xsum[t0 * 8 + b]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], f3, s_xsum[t1 * 8 + b]), acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // Load 8 fp16 per-group residual norms in a single 16B coalesced transaction per row!
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r0 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r1 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

    const float kPosInf = __int_as_float(0x7f800000u);
    const float kNegInf = __int_as_float(0xff800000u);

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = tc < T;
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float rad0 = 0.0f, rad1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    rad0 = fmaf(r0_g[gg], xn, rad0);
                    rad1 = fmaf(r1_g[gg], xn, rad1);
                }
                // Guard FP32 accumulation differences across all 4 quant formats
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
            }
            const bool fin0 = isfinite(ap0) && isfinite(rad0) && isfinite(ap0 + rad0) && isfinite(ap0 - rad0);
            const bool fin1 = isfinite(ap1) && isfinite(rad1) && isfinite(ap1 + rad1) && isfinite(ap1 - rad1);
            const float lo0 = (active && v0 && fin0) ? (ap0 - rad0) : -1e30f;
            const float hi0 = (active && v0) ? (fin0 ? (ap0 + rad0) : kPosInf) : kNegInf;
            const float lo1 = (active && v1 && fin1) ? (ap1 - rad1) : -1e30f;
            const float hi1 = (active && v1) ? (fin1 ? (ap1 + rad1) : kPosInf) : kNegInf;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = (hi0 == kPosInf || hi1 == kPosInf) ? kPosInf : fmaxf(hi0, hi1);

            const float my_ap0 = (active && v0) ? (isfinite(ap0) ? ap0 : kPosInf) : kNegInf;
            const float my_ap1 = (active && v1) ? (isfinite(ap1) ? ap1 : kPosInf) : kNegInf;
            float best_ap = my_ap0;
            int32_t best_r = v0 ? r0 : r_base;
            if (v1 && (my_ap1 > best_ap || !v0)) {
                best_ap = my_ap1;
                best_r = r1;
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(kFullMask, tile_lo, o));
                const float o_hi = __shfl_xor_sync(kFullMask, tile_hi, o);
                tile_hi = (tile_hi == kPosInf || o_hi == kPosInf) ? kPosInf : fmaxf(tile_hi, o_hi);
                const float o_ap = __shfl_xor_sync(kFullMask, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(kFullMask, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && g == 0) {
                const size_t tidx = (size_t) tc * (size_t) n_tiles + (size_t) tile;
                d_tile_hi[tidx] = tile_hi;
                if (d_tile_best_r != nullptr) {
                    const int loc_r = best_r - r_base;
                    d_tile_best_r[tidx] = (uint8_t) ((loc_r >= 0 && loc_r < 16) ? loc_r : 0);
                }
                if (tile_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tc))) {
                    atomic_max_float(d_max_lo + tc, tile_lo);
                }
                if (isfinite(best_ap)) {
                    const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                    if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                        atomicMax(d_seed_best + tc, seed_cand);
                    }
                }
            }
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq; (void) x_norm_sb; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_tile_best_r; (void) d_seed_best;
#endif
}

// ---- Exact 0-ULP dot helpers matching native_mmvq (native_small_mmvq_kernel / q8_v70_kernel) bit-for-bit ----

// In-place Q8_0: reconstructs w = (hi4 << 4) | lo4 from [hi_tiled, lo_tiled, d_tiled] in exact 4-warp x 32-lane
// native_mmvq accumulation order (4 threads/block, 2 dp4a/thread, d0*d1*float(sumi), wy=0..3 sum, XOR 16..1).
__device__ __forceinline__ float exact_dot_q8_0_inplace_warp(
    const uint2* __restrict__ hi_tiled, const uint2* __restrict__ lo_tiled,
    const uint16_t* __restrict__ d_tiled, int row,
    const Q81Block* __restrict__ xt, int nb32, int lane) {
    const int tile = row >> 4;
    const int r_in_tile = row & 15;
    const int g = r_in_tile & 7;
    const int upper = (r_in_tile >> 3) & 1;
    const int kqs = 2 * (lane & 3);
    const bool use_y = (lane & 2) != 0;
    const int tig0 = 2 * (lane & 1);
    const int l0 = g * 4 + tig0;  // always even -> 16-byte aligned uint4 load in uint2[]!
    const uint2* hi_tile = hi_tiled + (size_t) tile * (size_t) nb32 * 32u;
    const uint2* lo_tile = lo_tiled + (size_t) tile * (size_t) nb32 * 32u;
    const uint16_t* d_tile = d_tiled + (size_t) tile * (size_t) nb32 * 16u;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    auto step_wy = [&](int kbx, float& acc_wy) {
        if (kbx < nb32) {
            const uint4 hi_pair = __ldg(reinterpret_cast<const uint4*>(hi_tile + (size_t) kbx * 32u + l0));
            const uint4 lo_pair = __ldg(reinterpret_cast<const uint4*>(lo_tile + (size_t) kbx * 32u + l0));
            const uint32_t hw0 = use_y ? hi_pair.y : hi_pair.x;
            const uint32_t hw1 = use_y ? hi_pair.w : hi_pair.z;
            const uint32_t lw0 = use_y ? lo_pair.y : lo_pair.x;
            const uint32_t lw1 = use_y ? lo_pair.w : lo_pair.z;
            const uint16_t h0 = upper ? (uint16_t) (hw0 >> 16) : (uint16_t) (hw0 & 0xFFFFu);
            const uint16_t h1 = upper ? (uint16_t) (hw1 >> 16) : (uint16_t) (hw1 & 0xFFFFu);
            const uint16_t l_0 = upper ? (uint16_t) (lw0 >> 16) : (uint16_t) (lw0 & 0xFFFFu);
            const uint16_t l_1 = upper ? (uint16_t) (lw1 >> 16) : (uint16_t) (lw1 & 0xFFFFu);
            const int v0 = reconstruct_i8x4(h0, l_0);
            const int v1 = reconstruct_i8x4(h1, l_1);
            const float d0 = __half2float(__ushort_as_half(__ldg(d_tile + (size_t) kbx * 16u + r_in_tile)));
            const int* x4 = reinterpret_cast<const int*>(xt[kbx].qs);
            int sumi = 0;
            sumi = STRATA_DP4A(v0, x4[kqs + 0], sumi);
            sumi = STRATA_DP4A(v1, x4[kqs + 1], sumi);
            const float d1 = __low2float(xt[kbx].ds);
            acc_wy += d0 * d1 * float(sumi);
        }
    };
    const int kbx0 = lane >> 2;
    for (int base = 0; base < nb32; base += 32) {
        step_wy(base + 0 + kbx0, t0);
        step_wy(base + 8 + kbx0, t1);
        step_wy(base + 16 + kbx0, t2);
        step_wy(base + 24 + kbx0, t3);
    }
    float acc = t0;
    acc += t1;
    acc += t2;
    acc += t3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(kFullMask, acc, o);
    return acc;
}

// Raw Q8_0 exact dot in identical native_mmvq 4-warp x 32-lane order (0-ULP match to native_small_mmvq / q8_v70).
__device__ __forceinline__ float exact_dot_q8_0_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int nb32, int lane) {
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nb32 * 34u;
    const int kqs = 2 * (lane & 3);
    float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int base = 0; base < nb32; base += 32) {
#pragma unroll
        for (int wy = 0; wy < 4; ++wy) {
            const int kbx = base + wy * 8 + (lane >> 2);
            if (kbx < nb32) {
                const uint8_t* blk = rsrc + (size_t) kbx * 34u;
                const float d0 = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float d1 = __low2float(xt[kbx].ds);
                const int* x4 = reinterpret_cast<const int*>(xt[kbx].qs);
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint8_t* p = blk + 2 + (kqs + i) * 4;
                    const int v = (int) ((uint32_t) p[0] | ((uint32_t) p[1] << 8) |
                                         ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24));
                    sumi = STRATA_DP4A(v, x4[kqs + i], sumi);
                }
                tmp[wy] += d0 * d1 * float(sumi);
            }
        }
    }
    float acc = tmp[0];
    acc += tmp[1];
    acc += tmp[2];
    acc += tmp[3];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(kFullMask, acc, o);
    return acc;
}

// Bit-exact match to native_mmvq.cu vec_dot_q6_K_q8_1 (QI6_K=32, QR6_K=2, VDR_Q6_K=1, exact same lane & FMA order).
__device__ __forceinline__ float exact_dot_q6_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nsb = n_in >> 8;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * 210u;
    float sum = 0.0f;
    const int total_items = nsb * 32;
    for (int item = lane; item < total_items; item += 32) {
        const int sb = item >> 5;
        const int iqs = item & 31;
        const uint8_t* blk = rsrc + (size_t) sb * 210u;
        const int half32 = iqs >> 4;
        const int rem16 = iqs & 15;
        const int bq8_offset = 4 * half32 + (rem16 >> 3);
        const int scale_offset = 8 * half32 + (rem16 >> 2);
        const int vh_shift = 2 * (rem16 >> 3);
        const uint8_t* ql_p = blk + iqs * 4;
        const uint8_t* qh_p = blk + 128 + (8 * half32 + (rem16 & 7)) * 4;
        const uint32_t vl = (uint32_t) ql_p[0] | ((uint32_t) ql_p[1] << 8) |
                            ((uint32_t) ql_p[2] << 16) | ((uint32_t) ql_p[3] << 24);
        const uint32_t vh_raw = (uint32_t) qh_p[0] | ((uint32_t) qh_p[1] << 8) |
                                ((uint32_t) qh_p[2] << 16) | ((uint32_t) qh_p[3] << 24);
        const uint32_t vh = vh_raw >> vh_shift;
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192) + scale_offset;
        const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
        const int u_idx = iqs & 7;
        const Q81Block* xb = xt + sb * 8;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int sc = (int) scales[4 * i];
            const uint32_t vil = (vl >> (4 * i)) & 0x0F0F0F0Fu;
            const uint32_t vih = ((vh >> (4 * i)) << 4) & 0x30303030u;
            const uint32_t u4 = vil | vih;
            const uint32_t vi = ((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const int u = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[u_idx];
            const float d8 = __low2float(xb[bq8_offset + 2 * i].ds);
            sumf += d8 * (float) (STRATA_DP4A((int) vi, u, 0) * sc);
        }
        sum += d_all * sumf;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(kFullMask, sum, o);
    return sum;
}

template <bool IS_Q5K>
__device__ __forceinline__ float exact_dot_q45_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                      const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nb32 = n_in >> 5;
    const int nsb = n_in >> 8;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * kBlkBytes;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const int sb = b >> 3;
        const int sub = b & 7;
        const int pair = sub >> 1;
        const int sh = 4 * (sub & 1);
        const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
        const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        uint8_t sc_u, mn_u;
        get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
        const float d_sub = d_all * (float) sc_u;
        const float m_sub = m_all * (float) mn_u;
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
        int dot1 = 0, sumq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t* qp = qs + j * 4;
            uint32_t ql = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16) | ((uint32_t) qp[3] << 24);
            uint32_t wv = (ql >> sh) & 0x0F0F0F0Fu;
            if constexpr (IS_Q5K) {
                const uint8_t* hp = blk + 16 + j * 4;
                uint32_t h4 = (uint32_t) hp[0] | ((uint32_t) hp[1] << 8) | ((uint32_t) hp[2] << 16) | ((uint32_t) hp[3] << 24);
                wv |= ((h4 >> sub) & 0x01010101u) << 4;
            }
            dot1 = STRATA_DP4A((int) wv, x4[j], dot1);
            sumq = STRATA_DP4A(0x01010101, x4[j], sumq);
        }
        sum = fmaf(d_sub * dx, (float) dot1, fmaf(-m_sub * dx, (float) sumq, sum));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(kFullMask, sum, o);
    return sum;
}

template <int KIND>
__device__ __forceinline__ float exact_dot_dispatch(const uint8_t* __restrict__ raw_w,
                                                    const uint2* __restrict__ hi_tiled,
                                                    const uint2* __restrict__ lo_tiled,
                                                    const uint16_t* __restrict__ d_tiled,
                                                    int row, const Q81Block* __restrict__ xt, int n_in, int lane) {
    if constexpr (KIND == kDotQ8Inplace) {
        return exact_dot_q8_0_inplace_warp(hi_tiled, lo_tiled, d_tiled, row, xt, n_in >> 5, lane);
    } else if constexpr (KIND == kDotQ6K) {
        return exact_dot_q6_k_warp(raw_w, row, xt, n_in, lane);
    } else if constexpr (KIND == kDotQ4K) {
        return exact_dot_q45_k_warp<false>(raw_w, row, xt, n_in, lane);
    } else if constexpr (KIND == kDotQ5K) {
        return exact_dot_q45_k_warp<true>(raw_w, row, xt, n_in, lane);
    } else {
        return exact_dot_q8_0_warp(raw_w, row, xt, n_in >> 5, lane);
    }
}

// ---- Exact 0-ULP Full-Logits Reconstruction Kernel for In-Place Q8_0 ----
// 4 warps (128 threads), 2 rows per CTA: exact same thread mapping, dp4a order, d0*d1*float(sumi),
// cross-warp reduction (w0+w1+w2+w3), and XOR butterfly (16, 8, 4, 2, 1) as native_small_mmvq_kernel / q8_v70_kernel.
template <int NCOLS>
__global__ void __launch_bounds__(128, 4)
vhead_q8_0_inplace_full_logits_kernel(const uint2* __restrict__ hi_tiled, const uint2* __restrict__ lo_tiled,
                                      const uint16_t* __restrict__ d_tiled, const Q81Block* __restrict__ xq,
                                      float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = 2;
    const int wx = (int) threadIdx.x;
    const int wy = (int) threadIdx.y;
    const int tid = 32 * wy + wx;
    const int row0 = ROWS * (int) blockIdx.x;
    const int nb32 = n_in >> 5;
    const int kqs = 2 * (wx & 3);
    const bool use_y = (wx & 2) != 0;
    const int tig0 = 2 * (wx & 1);

    float tmp[NCOLS][ROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        tmp[j][0] = 0.0f;
        tmp[j][1] = 0.0f;
    }

    for (int kbx = tid >> 2; kbx < nb32; kbx += 32) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            const int r = row0 + i;
            if (r < n_out) {
                const int tile = r >> 4;
                const int r_in_tile = r & 15;
                const int g = r_in_tile & 7;
                const int upper = (r_in_tile >> 3) & 1;
                const int l0 = g * 4 + tig0;
                const size_t blk_off = ((size_t) tile * (size_t) nb32 + (size_t) kbx) * 32u + (size_t) l0;
                const uint4 hi_pair = __ldg(reinterpret_cast<const uint4*>(hi_tiled + blk_off));
                const uint4 lo_pair = __ldg(reinterpret_cast<const uint4*>(lo_tiled + blk_off));
                const uint32_t hw0 = use_y ? hi_pair.y : hi_pair.x;
                const uint32_t hw1 = use_y ? hi_pair.w : hi_pair.z;
                const uint32_t lw0 = use_y ? lo_pair.y : lo_pair.x;
                const uint32_t lw1 = use_y ? lo_pair.w : lo_pair.z;
                const uint16_t h0 = upper ? (uint16_t) (hw0 >> 16) : (uint16_t) (hw0 & 0xFFFFu);
                const uint16_t h1 = upper ? (uint16_t) (hw1 >> 16) : (uint16_t) (hw1 & 0xFFFFu);
                const uint16_t l_0 = upper ? (uint16_t) (lw0 >> 16) : (uint16_t) (lw0 & 0xFFFFu);
                const uint16_t l_1 = upper ? (uint16_t) (lw1 >> 16) : (uint16_t) (lw1 & 0xFFFFu);
                const int v0 = reconstruct_i8x4(h0, l_0);
                const int v1 = reconstruct_i8x4(h1, l_1);
                const float d0 = __half2float(__ushort_as_half(
                    __ldg(d_tiled + ((size_t) tile * (size_t) nb32 + (size_t) kbx) * 16u + r_in_tile)));
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const Q81Block& xb = xq[(size_t) j * (size_t) nb32 + (size_t) kbx];
                    const int* x4 = reinterpret_cast<const int*>(xb.qs);
                    int sumi = 0;
                    sumi = STRATA_DP4A(v0, x4[kqs + 0], sumi);
                    sumi = STRATA_DP4A(v1, x4[kqs + 1], sumi);
                    const float d1 = __low2float(xb.ds);
                    tmp[j][i] += d0 * d1 * float(sumi);
                }
            }
        }
    }

    __shared__ float partial[3][NCOLS][ROWS][32];
    if (wy > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[wy - 1][j][i][wx] = tmp[j][i];
    }
    __syncthreads();
    if (wy > 0) return;

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < 3; ++l) tmp[j][i] += partial[l][j][i][wx];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tmp[j][i] += __shfl_xor_sync(kFullMask, tmp[j][i], o);
            if (wx == i && row0 + i < n_out) y[(size_t) j * (size_t) n_out + (size_t) (row0 + i)] = tmp[j][i];
        }
    }
}

// ---- Exact Greedy Seed & Stage 2 ----
template <int KIND>
__global__ void __launch_bounds__(32) vhead_eval_seed_kernel(
    const uint8_t* __restrict__ raw_w, const uint2* __restrict__ hi_tiled, const uint2* __restrict__ lo_tiled,
    const uint16_t* __restrict__ d_tiled, const Q81Block* __restrict__ xq, int n_in, int n_out,
    const unsigned long long* __restrict__ d_seed_best,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const unsigned long long seed_pk = d_seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = (int) (0xFFFFFFFFu - (uint32_t) (seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_out) return;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;
    const float val = exact_dot_dispatch<KIND>(raw_w, hi_tiled, lo_tiled, d_tiled, row, xt, n_in, lane);
    if (lane == 0 && isfinite(val)) {
        atomic_max_float(d_max_lo + t, val);
        atomicMax(d_best + t, pack_val_row(val, row));
    }
}

template <int KIND>
__global__ void __launch_bounds__(128) vhead_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const uint2* __restrict__ hi_tiled, const uint2* __restrict__ lo_tiled,
    const uint16_t* __restrict__ d_tiled, const Q81Block* __restrict__ xq, int n_in, int n_out, int n_tiles,
    const int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.y;
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int global_warp = (int) blockIdx.x * 4 + warp;
    const int total_warps = (int) gridDim.x * 4;

    const float final_lo = ordered_to_float(d_max_lo[t]);
    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    unsigned long long best = 0ull;

    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        if (th[tile] < final_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
        for (int row = r0; row < r_end; ++row) {
            const float val = exact_dot_dispatch<KIND>(raw_w, hi_tiled, lo_tiled, d_tiled, row, xt, n_in, lane);
            if (lane == 0) {
                const unsigned long long cand = pack_val_row(val, row);
                if (cand > best) best = cand;
            }
        }
    }
    if (lane == 0 && best != 0ull) {
        atomicMax(d_best + t, best);
    }
}

__global__ void __launch_bounds__(32)
vhead_extract_tokens_kernel(const unsigned long long* __restrict__ d_best,
                            const float* __restrict__ d_x_norm, int T,
                            int32_t* __restrict__ out_tokens,
                            uint32_t* __restrict__ out_nonfinite, int nf_stride) {
    const int t = (int) threadIdx.x;
    if (t < T) {
        const unsigned long long packed = d_best[t];
        out_tokens[t] = (int32_t) (0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull));
        if (out_nonfinite != nullptr && nf_stride > 0) {
            const float best_v = ordered_to_float((int32_t) ((uint32_t) (packed >> 32) ^ 0x80000000u));
            const uint32_t bad = (packed != 0ull && isfinite(d_x_norm[t]) && isfinite(best_v)) ? 0u : 1u;
            uint32_t* dst = out_nonfinite + (size_t) t * (size_t) nf_stride;
            dst[0] = bad;
            for (int b = 1; b < nf_stride; ++b) dst[b] = 0u;
        }
    }
}

// ---- Exact `sampler.cu` device math (instruction-for-instruction match, zero SASS change to sampler.cu) ----

__host__ __device__ __forceinline__ int bp_sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

__device__ __forceinline__ uint32_t bp_philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                        uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    return 0;
}

__device__ __forceinline__ float bp_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        bp_philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ double bp_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

__device__ __forceinline__ int warp_history_count(const int* __restrict__ hrow, int hlen, int v, int lane) {
    int c = 0;
    for (int i = lane; i < hlen; i += 32) {
        if (hrow[i] == v) ++c;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(kFullMask, c, o);
    return c;
}

__device__ __forceinline__ float bp_apply_penalties(float logit, int count,
                                                    float pen_repeat, float pen_freq, float pen_present) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= pen_repeat;
    else               logit /= pen_repeat;
    logit -= (float) count * pen_freq + (count > 0 ? 1.0f : 0.0f) * pen_present;
    return logit;
}

__device__ __forceinline__ void bp_take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

__device__ __forceinline__ void bp_warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, bv, off);
        const int oi = __shfl_xor_sync(kFullMask, bi, off);
        bp_take_first(bv, bi, ov, oi);
    }
}

template <typename Sink>
__device__ __forceinline__ void bp_warp_merge_lists64(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                      Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000u);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * (size_t) stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        bp_take_first(bv, bi, hv[1], hi[1]);
        bp_warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * (size_t) stride + (size_t) pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000u);
                }
            }
        }
    }
}

__device__ int bp_sampled_probs_warp(const float* sel_logit, int k, const SamplerParams& p, double* ex) {
    const int lane = (int) (threadIdx.x & 31);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        for (int i = lane; i < k; i += 32) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0)
            for (int i = 0; i < k; ++i) sum += ex[i];
        sum = __shfl_sync(kFullMask, sum, 0);
        __syncwarp();
        for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= (double) p.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(kFullMask, cut, 0);
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
        __syncwarp();
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) (sel_logit[i] * inv_t) - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    sum = __shfl_sync(kFullMask, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();
    return n_keep;
}

__device__ void bp_sampled_tail_warp(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& p, int t,
                                     int* __restrict__ out, double* ex) {
    const int lane = (int) (threadIdx.x & 31);
    const int n_keep = bp_sampled_probs_warp(sel_logit, k, p, ex);
    if (lane == 0) {
        int pi = n_keep > 0 ? n_keep - 1 : 0;
        int pick = sel_ids[pi];
        if (p.gumbel) {
            double best = -1.0;
            for (int i = 0; i < n_keep; ++i) {
                const double r = ex[i] / bp_gumbel_exp(p.seed, p.counter + (uint64_t) t, (uint32_t) sel_ids[i]);
                if (r > best) { best = r; pick = sel_ids[i]; pi = i; }
            }
        } else {
            const float u = bp_philox_uniform(p.seed, p.counter + (uint64_t) t);
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { pick = sel_ids[i]; pi = i; break; }
            }
        }
        out[t] = pick;
    }
}

template <bool Augmented>
__device__ void bp_spec_verify_epilogue(const int* sel_ids, const float* sel_logit, int k, int n_vocab,
                                        const SamplerParams& p, int t, int T, const int32_t* __restrict__ dtok,
                                        const int32_t* __restrict__ qbuf, int n_q, int* __restrict__ out,
                                        double* ex, double* rw) {
    const int lane = (int) (threadIdx.x & 31);
    const int n_keep = bp_sampled_probs_warp(sel_logit, k, p, ex);
    const uint64_t pos = p.counter + (uint64_t) t;
    const int d = t < T - 1 ? dtok[t] : -1;
    const bool has_q = t < n_q;
    const int32_t* qid = has_q ? qbuf + (size_t) t * strata::core::kSpecQStride : nullptr;
    const float* qpr = has_q ? (const float*) (qid + strata::core::kSpecQEntries) : nullptr;
    const auto kind = strata::core::proposal::rowkind(t, T, n_q);
    int dec = 0, point = 1;
    if (lane == 0 && d >= 0) {
        double pd = 0.0;
        for (int i = 0; i < n_keep; ++i)
            if (sel_ids[i] == d) { pd = ex[i]; break; }
        double qd = -1.0;
        if (has_q)
            for (int i = 0; i < strata::core::kSpecQEntries && qid[i] >= 0; ++i)
                if (qid[i] == d) { qd = (double) qpr[i]; break; }
        point = qd > 0.0 ? 0 : 1;
        const float u = bp_philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept);
        dec = (pd > 0.0 && (point ? (double) u < pd : (double) u * qd < pd)) ? 1 : 2;
        if constexpr (Augmented) {
            if (has_q && (!(qd > 0.0) || !isfinite(qd))) dec = 3;
        }
    }
    if constexpr (Augmented) {
        if (lane == 0 && kind == strata::core::proposal::RowKind::MuOffer && (d < 0 || d >= n_vocab)) dec = 3;
        if (lane == 0 && kind == strata::core::proposal::RowKind::NullTail) {
            dec = 2; point = 0;
        }
    }
    dec = __shfl_sync(kFullMask, dec, 0);
    point = __shfl_sync(kFullMask, point, 0);
    if (dec == 2) {
        for (int i = lane; i < n_keep; i += 32) {
            double wi;
            if (point) {
                wi = sel_ids[i] == d ? 0.0 : ex[i];
            } else {
                double qi = 0.0;
                for (int j = 0; j < strata::core::kSpecQEntries && qid[j] >= 0; ++j)
                    if (qid[j] == sel_ids[i]) { qi = (double) qpr[j]; break; }
                wi = ex[i] - qi;
                if (wi < 0.0) wi = 0.0;
            }
            rw[i] = wi;
        }
        __syncwarp();
    }
    if (lane == 0) {
        int tok;
        if (dec == 3) {
            tok = strata::core::proposal::kProposalSamplerErrorToken;
        } else if (dec == 0) {
            const float u = bp_philox_uniform(p.seed, pos);
            double cum = 0.0;
            tok = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { tok = sel_ids[i]; break; }
            }
        } else if (dec == 1) {
            tok = d;
        } else {
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += rw[i];
            if (!(sum > 0.0)) {
                if constexpr (Augmented) {
                    tok = kind == strata::core::proposal::RowKind::NullTail
                              ? strata::core::proposal::kProposalSamplerErrorToken
                              : d;
                } else {
                    tok = d;
                }
            } else {
                const float u = bp_philox_uniform(p.seed, pos | strata::core::kSpecCtrResid);
                double cum = 0.0;
                int last = -1;
                tok = sel_ids[0];
                bool done = false;
                for (int i = 0; i < n_keep; ++i) {
                    if (!(rw[i] > 0.0)) continue;
                    last = i;
                    cum += rw[i] / sum;
                    if ((double) u < cum) { tok = sel_ids[i]; done = true; break; }
                }
                if (!done && last >= 0) tok = sel_ids[last];
            }
        }
        out[t] = tok;
    }
}

// ---- Exact 0-False-Negative Top-K + Penalties Seed, Stage 2, and Merge Epilogue ----

__device__ __forceinline__ bool pair_better(float av, int32_t ai, float bv, int32_t bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    return (av > bv) || (av == bv && ai < bi);
}

// Step A1: Fast Seed Tile Selection (grid = T, block = 256):
// Each thread tracks its top-2 tiles (512 candidates, <0.3% bucket collision) -> 512-element bitonic sort ->
// expands into M pairwise-distinct seed rows covering >= 113 peak tiles (k <= 32, M = 128) or >= 226 peak tiles
// (33 <= k <= 64, M = 256), or all rows when n_tiles <= 16.
__global__ void __launch_bounds__(256)
vhead_topk_seed_select_kernel(const float* __restrict__ d_x_norm, const float* __restrict__ d_tile_hi,
                              const uint8_t* __restrict__ d_tile_best_r, int n_out, int n_tiles, int k,
                              int32_t* __restrict__ d_seed_rows, int32_t* __restrict__ d_seed_count,
                              float* __restrict__ d_tau_k, uint32_t* __restrict__ d_fallback) {
    constexpr int kTileSortN = 512;
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float kNegInf = __int_as_float(0xff800000u);
    const float kPosInf = __int_as_float(0x7f800000u);

    if (tid == 0) d_fallback[t] = 0u;
    __syncthreads();

    if (!isfinite(d_x_norm[t])) {
        if (tid == 0) {
            d_fallback[t] = 1u;
            d_seed_count[t] = 0;
            d_tau_k[t] = kNegInf;
        }
        return;
    }

    __shared__ float s_ap[kTileSortN];
    __shared__ int32_t s_tile[kTileSortN];

    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;
    float b0 = kNegInf, b1 = kNegInf;
    int32_t t0 = -1, t1 = -1;
    for (int tile = tid; tile < n_tiles; tile += 256) {
        const float v = __ldg(th + tile);
        const float fv = isfinite(v) ? v : kPosInf;
        if (t0 < 0 || fv > b0) {
            b1 = b0; t1 = t0;
            b0 = fv; t0 = tile;
        } else if (t1 < 0 || fv > b1) {
            b1 = fv; t1 = tile;
        }
    }
    s_ap[tid] = b0; s_tile[tid] = t0;
    s_ap[tid + 256] = b1; s_tile[tid + 256] = t1;
    __syncthreads();

    for (int size = 2; size <= kTileSortN; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int blk = tid / stride;
            const int off = tid & (stride - 1);
            const int lo = blk * (stride << 1) + off;
            const int hi = lo + stride;
            const bool want_desc = (lo & size) == 0;
            const bool lo_wins = pair_better(s_ap[lo], s_tile[lo], s_ap[hi], s_tile[hi]);
            if (want_desc ? !lo_wins : lo_wins) {
                const float tv = s_ap[lo]; s_ap[lo] = s_ap[hi]; s_ap[hi] = tv;
                const int32_t ti = s_tile[lo]; s_tile[lo] = s_tile[hi]; s_tile[hi] = ti;
            }
            __syncthreads();
        }
    }

    const int n_avail = n_tiles < kTileSortN ? n_tiles : kTileSortN;
    const int target_seeds = (k <= 32) ? 128 : kSeedCap;
    const int m_full = (n_tiles <= 16) ? n_tiles : ((k <= 32) ? 1 : 2);
    const int full_slots = m_full * 16;  // 16 (k<=32) or 32 (k<=64)
    const int rem_tiles = n_avail > m_full ? (n_avail - m_full) : 0;
    const int rem_slots = target_seeds - full_slots;
    const int m_extra = (n_tiles <= 16) ? 0 : min(rem_tiles, rem_slots);
    const int active_slots = full_slots + m_extra;  // 128 (113 peak tiles!) for k<=32, 256 (226 peak tiles!) for k<=64
    const uint8_t* tbr = d_tile_best_r + (size_t) t * (size_t) n_tiles;

    int32_t srow = -1;
    if (tid < full_slots) {
        const int ft = tid >> 4;
        const int off = tid & 15;
        const int32_t tile = s_tile[ft];
        const int32_t r = tile * 16 + off;
        if (tile >= 0 && r < n_out) srow = r;
    } else if (tid < active_slots) {
        const int et = m_full + (tid - full_slots);
        const int32_t tile = s_tile[et];
        if (tile >= 0) {
            const int br = (int) __ldg(tbr + tile);
            int32_t r = tile * 16 + br;
            if (r >= n_out) r = tile * 16;
            if (r < n_out) srow = r;
        }
    }
    d_seed_rows[(size_t) t * kSeedCap + (size_t) tid] = srow;
    if (tid == 0) d_seed_count[t] = active_slots;
}

// Step A2: Parallel Multi-CTA Exact Seed Evaluation (grid = (16, T), block = 128 = 4 warps = 64 warps/token):
// Evaluates ALL 64 (or 96) seed rows in parallel across 16 SMs (~6 us total!) using shared penalty history cache.
template <int KIND>
__global__ void __launch_bounds__(128, 4)
vhead_topk_seed_eval_kernel(const uint8_t* __restrict__ raw_w, const uint2* __restrict__ hi_tiled,
                            const uint2* __restrict__ lo_tiled, const uint16_t* __restrict__ d_tiled,
                            const Q81Block* __restrict__ xq, const int32_t* __restrict__ d_seed_rows,
                            const int32_t* __restrict__ d_seed_count, const int32_t* __restrict__ history,
                            int history_len, int pen_last_n, float pen_repeat, float pen_freq, float pen_present,
                            int n_in, float* __restrict__ d_seed_vals, uint32_t* __restrict__ d_fallback) {
    const int t = (int) blockIdx.y;
    const int bx = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = bx * 4 + warp;
    const int total_warps = (int) gridDim.x * 4;
    const int active_slots = d_seed_count[t];
    if (active_slots <= 0) return;

    const int* hrow = history ? history + (size_t) t * (size_t) history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = pen_last_n < history_len ? pen_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    const bool need_pen = hrow != nullptr && hlen > 0 &&
                          (pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f);
    __shared__ int32_t s_hist[kHistCacheMax];
    const bool use_shist = need_pen && hlen <= kHistCacheMax;
    if (use_shist) {
        for (int i = tid; i < hlen; i += 128) s_hist[i] = __ldg(hrow + i);
        __syncthreads();
    }
    const int* hptr = use_shist ? s_hist : hrow;

    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;
    const int32_t* srows = d_seed_rows + (size_t) t * kSeedCap;
    float* svals = d_seed_vals + (size_t) t * kSeedCap;
    const float kNegInf = __int_as_float(0xff800000u);

    for (int idx = global_warp; idx < active_slots; idx += total_warps) {
        const int32_t row = srows[idx];
        if (row < 0) {
            if (lane == 0) svals[idx] = kNegInf;
            continue;
        }
        const float z = exact_dot_dispatch<KIND>(raw_w, hi_tiled, lo_tiled, d_tiled, row, xt, n_in, lane);
        const int cnt = need_pen ? warp_history_count(hptr, hlen, row, lane) : 0;
        const float val = need_pen ? bp_apply_penalties(z, cnt, pen_repeat, pen_freq, pen_present) : z;
        if (lane == 0) {
            if (!isfinite(z) || !isfinite(val)) {
                atomicOr(&d_fallback[t], 1u);
                svals[idx] = kNegInf;
            } else {
                svals[idx] = val;
            }
        }
    }
}

// Step A3: Tiny Seed Threshold Sort (grid = T, block = 128): computes conservative k-th largest exact seed `d_tau_k[t]`.
__global__ void __launch_bounds__(128)
vhead_topk_seed_tau_kernel(const int32_t* __restrict__ d_seed_rows, const float* __restrict__ d_seed_vals,
                           const int32_t* __restrict__ d_seed_count, int k,
                           float* __restrict__ d_tau_k, uint32_t* __restrict__ d_fallback) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int active = d_seed_count[t];
    const float kNegInf = __int_as_float(0xff800000u);
    if (active <= 0) {
        if (tid == 0) d_tau_k[t] = kNegInf;
        return;
    }

    __shared__ int32_t s_rows[kSeedCap];
    __shared__ float s_vals[kSeedCap];
    const int32_t* srows = d_seed_rows + (size_t) t * kSeedCap;
    const float* svals = d_seed_vals + (size_t) t * kSeedCap;
    const int sort_n = (active <= 64) ? 64 : ((active <= 128) ? 128 : kSeedCap);
    for (int i = tid; i < sort_n; i += 128) {
        if (i < active) {
            s_rows[i] = srows[i];
            s_vals[i] = svals[i];
        } else {
            s_rows[i] = -1;
            s_vals[i] = kNegInf;
        }
    }
    __syncthreads();

    const int half_n = sort_n >> 1;
    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < half_n) {
                const int blk = tid / stride;
                const int off = tid & (stride - 1);
                const int lo = blk * (stride << 1) + off;
                const int hi = lo + stride;
                const bool want_desc = (lo & size) == 0;
                const bool lo_wins = pair_better(s_vals[lo], s_rows[lo], s_vals[hi], s_rows[hi]);
                if (want_desc ? !lo_wins : lo_wins) {
                    const float tv = s_vals[lo]; s_vals[lo] = s_vals[hi]; s_vals[hi] = tv;
                    const int32_t ti = s_rows[lo]; s_rows[lo] = s_rows[hi]; s_rows[hi] = ti;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int k_idx = k - 1;
        if (k_idx >= 0 && k_idx < sort_n && s_rows[k_idx] >= 0 && isfinite(s_vals[k_idx])) {
            d_tau_k[t] = s_vals[k_idx];
        } else {
            atomicOr(&d_fallback[t], 1u);
            d_tau_k[t] = kNegInf;
        }
    }
}

// Stage 2 Multi-CTA Exact Top-K Scan (grid = (kS2Blocks=64, T), block = 128 = 4 warps):
// All 4 warps cooperate on each surviving tile (4 rows/warp -> 4x lower latency!) with shared penalty history cache.
// Strict `<` skip (`if (thi < tau_k) continue;`) guarantees 0 false negatives even on exact ties!
template <int KIND>
__global__ void __launch_bounds__(128, 4)
vhead_topk_stage2_scan_kernel(const uint8_t* __restrict__ raw_w, const uint2* __restrict__ hi_tiled,
                              const uint2* __restrict__ lo_tiled, const uint16_t* __restrict__ d_tiled,
                              const Q81Block* __restrict__ xq, const float* __restrict__ d_tile_hi,
                              const float* __restrict__ d_tau_k, const int32_t* __restrict__ history,
                              int history_len, int pen_last_n, float pen_repeat, float pen_freq, float pen_present,
                              int n_in, int n_out, int n_tiles, int k,
                              int2* __restrict__ d_s2_cand, uint32_t* __restrict__ d_fallback) {
    const int t = (int) blockIdx.y;
    const int bx = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float kNegInf = __int_as_float(0xff800000u);

    const float tau_k = d_tau_k[t];
    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    const int* hrow = history ? history + (size_t) t * (size_t) history_len : nullptr;
    int hlen = 0;
    if (hrow) {
        hlen = pen_last_n < history_len ? pen_last_n : history_len;
        if (hlen < 0) hlen = 0;
        hrow += history_len - hlen;
    }
    const bool need_pen = hrow != nullptr && hlen > 0 &&
                          (pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f);

    __shared__ int2 wl[4][kSelMax];
    __shared__ int32_t s_hist[kHistCacheMax];
    __shared__ int32_t s_surv[128];
    __shared__ int32_t s_nsurv;
    const bool use_shist = need_pen && hlen <= kHistCacheMax;
    if (use_shist) {
        for (int i = tid; i < hlen; i += 128) s_hist[i] = __ldg(hrow + i);
    }
    for (int i = lane; i < k; i += 32) {
        wl[warp][i] = make_int2(n_out, (int) 0xff800000u);
    }
    __syncthreads();
    const int* hptr = use_shist ? s_hist : hrow;

    float kth_val = kNegInf;
    int kth_id = n_out;

    // 128-thread coalesced tile filter in batches of 128 contiguous tiles (only ~2 batches for 248K vocab!),
    // followed by 4-warp cooperative exact refinement (4 rows/warp) on surviving tiles only.
    for (int tbase = bx * 128; tbase < n_tiles; tbase += kS2Blocks * 128) {
        if (tid == 0) s_nsurv = 0;
        __syncthreads();
        const int cand_tile = tbase + tid;
        if (cand_tile < n_tiles) {
            const float thi = __ldg(th + cand_tile);
            if (!isfinite(thi)) atomicOr(&d_fallback[t], 1u);
            // STRICT `<` skip: ties `thi == tau_k` and non-finite ALWAYS survive (0 false negatives!).
            if (!(thi < tau_k)) {
                const int slot = atomicAdd(&s_nsurv, 1);
                s_surv[slot] = cand_tile;
            }
        }
        __syncthreads();
        const int nsurv = s_nsurv;
        for (int si = 0; si < nsurv; ++si) {
            const int tile = s_surv[si];
            const int r0 = tile << 4;
            const int r_end = min(r0 + 16, n_out);
            for (int row = r0 + warp; row < r_end; row += 4) {
                const float z = exact_dot_dispatch<KIND>(raw_w, hi_tiled, lo_tiled, d_tiled, row, xt, n_in, lane);
                const int cnt = need_pen ? warp_history_count(hptr, hlen, row, lane) : 0;
                const float val = need_pen ? bp_apply_penalties(z, cnt, pen_repeat, pen_freq, pen_present) : z;
                if (lane == 0) {
                    if (!isfinite(z) || !isfinite(val)) {
                        atomicOr(&d_fallback[t], 1u);
                    } else if (val > kNegInf && (val > kth_val || (val == kth_val && row < kth_id))) {
                        int pos = k - 1;
                        while (pos > 0) {
                            const int2 prev = wl[warp][pos - 1];
                            const float pv = __int_as_float(prev.y);
                            if (val > pv || (val == pv && row < prev.x)) {
                                wl[warp][pos] = prev;
                                --pos;
                            } else {
                                break;
                            }
                        }
                        wl[warp][pos] = make_int2(row, __float_as_int(val));
                        const int2 tail = wl[warp][k - 1];
                        kth_id = tail.x;
                        kth_val = __int_as_float(tail.y);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp == 0) {
        int2* dst = d_s2_cand + ((size_t) t * (size_t) kS2Blocks + (size_t) bx) * (size_t) k;
        bp_warp_merge_lists64(&wl[0][0], 4, kSelMax, k, n_out, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

// Final 1-warp-per-token Merge + Exact `sampler.cu` Epilogue (grid = T, block = 32).
// MODE: 0 = Greedy+Penalties, 1 = Standard Sampled, 2 = Spec (Augmented=false), 3 = Proposal (Augmented=true).
template <int MODE>
__global__ void __launch_bounds__(32)
vhead_topk_merge_epilogue_kernel(const int2* __restrict__ d_s2_cand, int n_vocab, const SamplerParams p,
                                 int k, int T, const int32_t* __restrict__ dtok, const int32_t* __restrict__ qbuf,
                                 int n_q, int32_t* __restrict__ out, const uint32_t* __restrict__ d_fallback,
                                 uint32_t* __restrict__ m_fallback) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kS2Blocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[(MODE > 0) ? kSelMax : 1];
    __shared__ double ex[(MODE > 0) ? kSelMax : 1];
    __shared__ double rw[(MODE >= 2) ? kSelMax : 1];

    const int2* src = d_s2_cand + (size_t) t * (size_t) kS2Blocks * (size_t) k;
    const int total = kS2Blocks * k;
    for (int e = lane; e < total; e += 32) lists[e] = src[e];
    __syncwarp();

    bp_warp_merge_lists64(lists, kS2Blocks, k, k, n_vocab, [&](int i, float v, int id) {
        if (lane == 0) {
            sel_ids[i] = id < n_vocab ? id : 0;
            if constexpr (MODE > 0) sel_logit[i] = v;
            else (void) v;
        }
    });
    __syncwarp();

    if constexpr (MODE == 0) {
        (void) p; (void) T; (void) dtok; (void) qbuf; (void) n_q;
        (void) sel_logit; (void) ex; (void) rw;
        if (lane == 0) out[t] = sel_ids[0];
    } else if constexpr (MODE == 1) {
        (void) T; (void) dtok; (void) qbuf; (void) n_q; (void) rw;
        bp_sampled_tail_warp(sel_ids, sel_logit, k, p, t, out, ex);
    } else if constexpr (MODE == 2) {
        bp_spec_verify_epilogue<false>(sel_ids, sel_logit, k, n_vocab, p, t, T, dtok, qbuf, n_q, out, ex, rw);
    } else {
        bp_spec_verify_epilogue<true>(sel_ids, sel_logit, k, n_vocab, p, t, T, dtok, qbuf, n_q, out, ex, rw);
    }

    if (lane == 0 && m_fallback != nullptr) {
        m_fallback[t] = d_fallback[t];
    }
}

int current_cc() {
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void) cudaGetLastError(); return 0; }
    int mj = 0, mn = 0;
    if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return strata::cc_of(mj, mn);
#endif
}

bool gumbel_env_flag() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_SPEC_GUMBEL");
        return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

bool alloc_common_scratch(BitplaneHeadHandle* h, size_t& scratch_bytes_out) {
    const size_t rho_bytes = (size_t) h->n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    const size_t scratch_xnorm = BitplaneHeadHandle::kMaxT * sizeof(float);
    const size_t scratch_xnorm_sb = (size_t) BitplaneHeadHandle::kMaxT * (size_t) kRhoGroups * sizeof(float);
    const size_t scratch_xsum = (size_t) BitplaneHeadHandle::kMaxT * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = BitplaneHeadHandle::kMaxT * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) BitplaneHeadHandle::kMaxT * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_tilebr = (size_t) BitplaneHeadHandle::kMaxT * (size_t) h->n_tiles * sizeof(uint8_t);
    const size_t scratch_seed = BitplaneHeadHandle::kMaxT * sizeof(unsigned long long);
    const size_t scratch_best = BitplaneHeadHandle::kMaxT * sizeof(unsigned long long);
    const size_t scratch_seed_rows = (size_t) BitplaneHeadHandle::kMaxT * (size_t) kSeedCap * sizeof(int32_t);
    const size_t scratch_seed_vals = (size_t) BitplaneHeadHandle::kMaxT * (size_t) kSeedCap * sizeof(float);
    const size_t scratch_seed_cnt = BitplaneHeadHandle::kMaxT * sizeof(int32_t);
    const size_t scratch_tauk = BitplaneHeadHandle::kMaxT * sizeof(float);
    const size_t scratch_s2cand = (size_t) BitplaneHeadHandle::kMaxT * (size_t) kS2Blocks * (size_t) kSelMax * sizeof(int2);
    const size_t scratch_fb = BitplaneHeadHandle::kMaxT * sizeof(uint32_t);

    const bool ok = cudaMalloc(&h->rho_sb, rho_bytes) == cudaSuccess &&
                    cudaMalloc(&h->d_x_norm, scratch_xnorm) == cudaSuccess &&
                    cudaMalloc(&h->d_x_norm_sb, scratch_xnorm_sb) == cudaSuccess &&
                    cudaMalloc(&h->d_x_sum, scratch_xsum) == cudaSuccess &&
                    cudaMalloc(&h->d_max_lo, scratch_maxlo) == cudaSuccess &&
                    cudaMalloc(&h->d_tile_hi, scratch_tilehi) == cudaSuccess &&
                    cudaMalloc(&h->d_tile_best_r, scratch_tilebr) == cudaSuccess &&
                    cudaMalloc(&h->d_seed_best, scratch_seed) == cudaSuccess &&
                    cudaMalloc(&h->d_best, scratch_best) == cudaSuccess &&
                    cudaMalloc(&h->d_seed_rows, scratch_seed_rows) == cudaSuccess &&
                    cudaMalloc(&h->d_seed_vals, scratch_seed_vals) == cudaSuccess &&
                    cudaMalloc(&h->d_seed_count, scratch_seed_cnt) == cudaSuccess &&
                    cudaMalloc(&h->d_tau_k, scratch_tauk) == cudaSuccess &&
                    cudaMalloc(&h->d_s2_cand, scratch_s2cand) == cudaSuccess &&
                    cudaMalloc(&h->d_fallback, scratch_fb) == cudaSuccess &&
                    cudaHostAlloc((void**) &h->h_fallback, scratch_fb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    cudaHostGetDevicePointer((void**) &h->m_fallback, h->h_fallback, 0) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        return false;
    }
    std::memset(h->h_fallback, 0, scratch_fb);
    scratch_bytes_out = rho_bytes + scratch_xnorm + scratch_xnorm_sb + scratch_xsum + scratch_maxlo +
                        scratch_tilehi + scratch_tilebr + scratch_seed + scratch_best +
                        scratch_seed_rows + scratch_seed_vals + scratch_seed_cnt +
                        scratch_tauk + scratch_s2cand + scratch_fb;
    return true;
}

void launch_stage1_only(BitplaneHeadHandle* h, const Q81Block* xq, int T, cudaStream_t s) {
    vhead_prep_kernel<<<(unsigned) T, 128, 0, s>>>(xq, h->n_in, T, h->d_x_norm, h->d_x_norm_sb,
                                                   h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);

    const unsigned grid_s1 = (unsigned) ((h->n_tiles + 3) / 4);
    const int ntiles = T <= 8 ? 1 : 2;
    const bool is_q6k = (h->type == kTypeQ6_K);
    const bool has_off = (h->type == kTypeQ4_K || h->type == kTypeQ5_K);

    if (is_q6k) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<1, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_tile_best_r, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<1, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_tile_best_r, h->d_seed_best);
    } else if (has_off) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<2, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_tile_best_r, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<2, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_tile_best_r, h->d_seed_best);
    } else {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<0, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_tile_best_r, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<0, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_tile_best_r, h->d_seed_best);
    }
}

template <int KIND>
void launch_topk_stage2_for_kind(BitplaneHeadHandle* h, const Q81Block* xq, int T, const int32_t* history,
                                 int history_len, const SamplerParams& p, int k, cudaStream_t s) {
    const auto* raw_u8 = reinterpret_cast<const uint8_t*>(h->raw_w);
    vhead_topk_seed_select_kernel<<<(unsigned) T, 256, 0, s>>>(
        h->d_x_norm, h->d_tile_hi, h->d_tile_best_r, h->n_out, h->n_tiles, k,
        h->d_seed_rows, h->d_seed_count, h->d_tau_k, h->d_fallback);
    const dim3 grid_eval(32u, (unsigned) T);
    vhead_topk_seed_eval_kernel<KIND><<<grid_eval, 128, 0, s>>>(
        raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->d_seed_rows, h->d_seed_count,
        history, history_len, p.penalty_last_n, p.penalty_repeat, p.penalty_freq, p.penalty_present,
        h->n_in, h->d_seed_vals, h->d_fallback);
    vhead_topk_seed_tau_kernel<<<(unsigned) T, 128, 0, s>>>(
        h->d_seed_rows, h->d_seed_vals, h->d_seed_count, k, h->d_tau_k, h->d_fallback);
    const dim3 grid_s2((unsigned) kS2Blocks, (unsigned) T);
    vhead_topk_stage2_scan_kernel<KIND><<<grid_s2, 128, 0, s>>>(
        raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->d_tile_hi, h->d_tau_k,
        history, history_len, p.penalty_last_n, p.penalty_repeat, p.penalty_freq, p.penalty_present,
        h->n_in, h->n_out, h->n_tiles, k, h->d_s2_cand, h->d_fallback);
}

bool launch_topk_from_stage1_impl(BitplaneHeadHandle* h, const void* x_q8_1, int T, const int32_t* history,
                                  int history_len, const SamplerParams& p_in, VheadSampleMode mode,
                                  const int32_t* dtok, const int32_t* qbuf, int n_q, int32_t* out_tokens,
                                  void* stream) {
    if (!vhead_bitplane_can_sample(h, T, history, history_len, p_in, mode) || x_q8_1 == nullptr || out_tokens == nullptr)
        return false;
    if (mode == VheadSampleMode::Proposal) {
        if (n_q < 0 || n_q > T || (n_q > 0 && qbuf == nullptr) || (T > 1 && dtok == nullptr)) return false;
    } else if (mode == VheadSampleMode::Spec) {
        if (n_q < 0 || (n_q > 0 && qbuf == nullptr) || (T > 1 && dtok == nullptr)) return false;
    }

    SamplerParams p = p_in;
    if (mode == VheadSampleMode::Standard) {
        p.gumbel = p_in.gumbel || gumbel_env_flag();
    }
    const int k = (mode == VheadSampleMode::Greedy) ? 1 : bp_sampled_k(p.top_k, h->n_out);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

    if (h->inplace) {
        launch_topk_stage2_for_kind<kDotQ8Inplace>(h, xq, T, history, history_len, p, k, s);
    } else if (h->type == kTypeQ6_K) {
        launch_topk_stage2_for_kind<kDotQ6K>(h, xq, T, history, history_len, p, k, s);
    } else if (h->type == kTypeQ4_K) {
        launch_topk_stage2_for_kind<kDotQ4K>(h, xq, T, history, history_len, p, k, s);
    } else if (h->type == kTypeQ5_K) {
        launch_topk_stage2_for_kind<kDotQ5K>(h, xq, T, history, history_len, p, k, s);
    } else {
        launch_topk_stage2_for_kind<kDotQ8Raw>(h, xq, T, history, history_len, p, k, s);
    }

    switch (mode) {
    case VheadSampleMode::Greedy:
        vhead_topk_merge_epilogue_kernel<0><<<(unsigned) T, 32, 0, s>>>(
            h->d_s2_cand, h->n_out, p, k, T, nullptr, nullptr, 0, out_tokens, h->d_fallback, h->m_fallback);
        break;
    case VheadSampleMode::Standard:
        vhead_topk_merge_epilogue_kernel<1><<<(unsigned) T, 32, 0, s>>>(
            h->d_s2_cand, h->n_out, p, k, T, nullptr, nullptr, 0, out_tokens, h->d_fallback, h->m_fallback);
        break;
    case VheadSampleMode::Spec:
        vhead_topk_merge_epilogue_kernel<2><<<(unsigned) T, 32, 0, s>>>(
            h->d_s2_cand, h->n_out, p, k, T, dtok, qbuf, n_q, out_tokens, h->d_fallback, h->m_fallback);
        break;
    case VheadSampleMode::Proposal:
        vhead_topk_merge_epilogue_kernel<3><<<(unsigned) T, 32, 0, s>>>(
            h->d_s2_cand, h->n_out, p, k, T, dtok, qbuf, n_q, out_tokens, h->d_fallback, h->m_fallback);
        break;
    }
    return cudaGetLastError() == cudaSuccess;
}

uint8_t* alloc_staging_tiles(size_t tile_bytes, int n_tiles, int& chunk_tiles_out) {
    const size_t caps[3] = {16u << 20, 4u << 20, 1u << 20};
    for (int i = 0; i < 3; ++i) {
        int ct = (int) (caps[i] / tile_bytes);
        if (ct < 1) ct = 1;
        if (ct > n_tiles) ct = n_tiles;
        uint8_t* ptr = nullptr;
        if (cudaMalloc(&ptr, (size_t) ct * tile_bytes) == cudaSuccess) {
            chunk_tiles_out = ct;
            return ptr;
        }
        (void) cudaGetLastError();
    }
    chunk_tiles_out = 0;
    return nullptr;
}

}  // namespace

bool vhead_bitplane_supported() {
    return current_cc() >= 80;
}

bool vhead_bitplane_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_VHEAD_BITPLANE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return vhead_bitplane_supported();
    // Auto-enable under STRATA_BW_Q4=1 (when not disabled by STRATA_BW_Q4_BITPLANE=0) on >=28 GiB Blackwell cards.
    if (strata::core::bw_q4_active() && strata::core::bw_q4_sub_enabled("STRATA_BW_Q4_BITPLANE", true) &&
        vhead_bitplane_supported()) {
        const auto prof = strata::core::bw_q4_current_profile();
        return prof.vram_bytes >= 28ULL * strata::core::kBwGiB;
    }
    return false;
}

bool vhead_bitplane_inplace_enabled() {
    static const int bp_env = [] {
        const char* v = std::getenv("STRATA_VHEAD_BITPLANE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (bp_env == 0) return false;
    static const int ip_env = [] {
        const char* v = std::getenv("STRATA_VHEAD_INPLACE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (ip_env == 0) return false;
    if (ip_env == 1) return vhead_bitplane_supported();
    return current_cc() == 89;
}

BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out) {
    if (!vhead_bitplane_supported() || d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0)
        return nullptr;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K)
        return nullptr;

    auto* h = new BitplaneHeadHandle();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = (n_out + 15) >> 4;
    h->nb32 = n_in >> 5;
    h->inplace = false;
    h->raw_w = d_weights;

    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    size_t scratch_bytes = 0;

    bool ok = cudaMalloc(&h->hi_tiled, hi_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_tiled, d_bytes) == cudaSuccess &&
              (!has_off || cudaMalloc(&h->m_tiled, m_bytes) == cudaSuccess) &&
              alloc_common_scratch(h, scratch_bytes);
    if (!ok) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + scratch_bytes;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        repack_q45_k_tiled_kernel<false><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                        h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        repack_q45_k_tiled_kernel<true><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                       h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else {
        repack_q6_k_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    return h;
}

BitplaneHeadHandle* vhead_bitplane_create_inplace(int ggml_type, void* d_weights, int n_in, int n_out) {
    if (!vhead_bitplane_supported() || ggml_type != kTypeQ8_0 || d_weights == nullptr ||
        n_in <= 0 || n_out <= 0 || (n_in & 255) != 0 || (n_out & 15) != 0)
        return nullptr;

    const int n_tiles = n_out >> 4;
    const int nb32 = n_in >> 5;
    const size_t hi_bytes = (size_t) n_tiles * (size_t) nb32 * 32u * sizeof(uint2);
    const size_t lo_bytes = hi_bytes;
    const size_t d_bytes = (size_t) n_tiles * (size_t) nb32 * 16u * sizeof(uint16_t);
    const size_t total_w_bytes = (size_t) n_out * (size_t) nb32 * 34u;
    if (hi_bytes + lo_bytes + d_bytes != total_w_bytes) return nullptr;

    auto* h = new BitplaneHeadHandle();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = n_tiles;
    h->nb32 = nb32;
    h->inplace = true;  // MUST be set before any destroy() so caller's d_weights is never freed!
    h->raw_w = d_weights;

    uint8_t* const base = reinterpret_cast<uint8_t*>(d_weights);
    h->hi_tiled = reinterpret_cast<uint2*>(base);
    h->lo_tiled = reinterpret_cast<uint2*>(base + hi_bytes);
    h->d_tiled = reinterpret_cast<uint16_t*>(base + hi_bytes + lo_bytes);

    size_t scratch_bytes = 0;
    if (!alloc_common_scratch(h, scratch_bytes)) {
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    h->total_bytes = scratch_bytes;

    // Copy original Q8_0 weights to temporary host RAM BEFORE modifying d_weights, then stream-repack via
    // a temporary <= 16 MiB device staging buffer (freed immediately) -> 0 B permanent extra weight VRAM.
    std::vector<uint8_t> h_raw;
    try {
        h_raw.resize(total_w_bytes);
    } catch (const std::bad_alloc&) {
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    if (cudaMemcpy(h_raw.data(), d_weights, total_w_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    const size_t tile_bytes = 16u * (size_t) nb32 * 34u;
    int chunk_tiles = 0;
    uint8_t* d_stage = alloc_staging_tiles(tile_bytes, n_tiles, chunk_tiles);
    if (d_stage == nullptr) {
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    bool ok = true;
    for (int t0 = 0; t0 < n_tiles && ok; t0 += chunk_tiles) {
        const int ct = std::min(chunk_tiles, n_tiles - t0);
        const size_t cb = (size_t) ct * tile_bytes;
        if (cudaMemcpy(d_stage, h_raw.data() + (size_t) t0 * tile_bytes, cb, cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            break;
        }
        const unsigned grid = (unsigned) ((ct + 7) / 8);
        repack_q8_0_inplace_chunk_kernel<<<grid, 256>>>(d_stage, h->hi_tiled, h->lo_tiled, h->d_tiled,
                                                        h->rho_sb, n_in, t0, ct);
        if (cudaGetLastError() != cudaSuccess) {
            ok = false;
            break;
        }
    }
    if (ok && cudaDeviceSynchronize() != cudaSuccess) ok = false;
    cudaFree(d_stage);

    if (!ok) {
        (void) cudaGetLastError();
        // Atomic rollback: restore original raw Q8_0 bytes into d_weights before returning nullptr.
        (void) cudaMemcpy(d_weights, h_raw.data(), total_w_bytes, cudaMemcpyHostToDevice);
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    return h;
}

BitplaneHeadHandle* vhead_bitplane_adopt_inplace(int ggml_type, void* d_weights, int n_in, int n_out) {
    if (!vhead_bitplane_supported() || ggml_type != kTypeQ8_0 || d_weights == nullptr ||
        n_in <= 0 || n_out <= 0 || (n_in & 255) != 0 || (n_out & 15) != 0)
        return nullptr;

    const int n_tiles = n_out >> 4;
    const int nb32 = n_in >> 5;
    const size_t hi_bytes = (size_t) n_tiles * (size_t) nb32 * 32u * sizeof(uint2);
    const size_t lo_bytes = hi_bytes;
    const size_t d_bytes = (size_t) n_tiles * (size_t) nb32 * 16u * sizeof(uint16_t);
    const size_t total_w_bytes = (size_t) n_out * (size_t) nb32 * 34u;
    if (hi_bytes + lo_bytes + d_bytes != total_w_bytes) return nullptr;

    auto* h = new BitplaneHeadHandle();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = n_tiles;
    h->nb32 = nb32;
    h->inplace = true;
    h->raw_w = d_weights;

    uint8_t* const base = reinterpret_cast<uint8_t*>(d_weights);
    h->hi_tiled = reinterpret_cast<uint2*>(base);
    h->lo_tiled = reinterpret_cast<uint2*>(base + hi_bytes);
    h->d_tiled = reinterpret_cast<uint16_t*>(base + hi_bytes + lo_bytes);

    size_t scratch_bytes = 0;
    if (!alloc_common_scratch(h, scratch_bytes)) {
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    h->total_bytes = scratch_bytes;
    return h;
}

bool vhead_bitplane_is_inplace(const BitplaneHeadHandle* h) {
    return h != nullptr && h->inplace;
}

bool vhead_bitplane_unpack_to_host(const BitplaneHeadHandle* h, void* host_dst, size_t dst_bytes) {
    if (h == nullptr || !h->inplace || h->type != kTypeQ8_0 || host_dst == nullptr) return false;
    const size_t total_w_bytes = (size_t) h->n_out * (size_t) h->nb32 * 34u;
    if (dst_bytes < total_w_bytes) return false;

    const size_t tile_bytes = 16u * (size_t) h->nb32 * 34u;
    int chunk_tiles = 0;
    uint8_t* d_stage = alloc_staging_tiles(tile_bytes, h->n_tiles, chunk_tiles);
    if (d_stage == nullptr) return false;

    bool ok = true;
    auto* dst = reinterpret_cast<uint8_t*>(host_dst);
    for (int t0 = 0; t0 < h->n_tiles && ok; t0 += chunk_tiles) {
        const int ct = std::min(chunk_tiles, h->n_tiles - t0);
        const unsigned grid = (unsigned) ((ct + 7) / 8);
        unpack_q8_0_inplace_chunk_kernel<<<grid, 256>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, d_stage,
                                                        h->n_in, t0, ct);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(dst + (size_t) t0 * tile_bytes, d_stage, (size_t) ct * tile_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            ok = false;
            break;
        }
    }
    cudaFree(d_stage);
    if (!ok) (void) cudaGetLastError();
    return ok;
}

void vhead_bitplane_destroy(BitplaneHeadHandle* h) {
    if (h == nullptr) return;
    if (!h->inplace) {
        if (h->hi_tiled) cudaFree(h->hi_tiled);
        if (h->d_tiled) cudaFree(h->d_tiled);
        if (h->m_tiled) cudaFree(h->m_tiled);
    }
    if (h->rho_sb) cudaFree(h->rho_sb);
    if (h->d_x_norm) cudaFree(h->d_x_norm);
    if (h->d_x_norm_sb) cudaFree(h->d_x_norm_sb);
    if (h->d_x_sum) cudaFree(h->d_x_sum);
    if (h->d_max_lo) cudaFree(h->d_max_lo);
    if (h->d_tile_hi) cudaFree(h->d_tile_hi);
    if (h->d_tile_best_r) cudaFree(h->d_tile_best_r);
    if (h->d_seed_best) cudaFree(h->d_seed_best);
    if (h->d_best) cudaFree(h->d_best);
    if (h->d_seed_rows) cudaFree(h->d_seed_rows);
    if (h->d_seed_vals) cudaFree(h->d_seed_vals);
    if (h->d_seed_count) cudaFree(h->d_seed_count);
    if (h->d_tau_k) cudaFree(h->d_tau_k);
    if (h->d_s2_cand) cudaFree(h->d_s2_cand);
    if (h->d_fallback) cudaFree(h->d_fallback);
    if (h->h_fallback) cudaFreeHost(h->h_fallback);
    delete h;
}

size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h) {
    return h ? h->total_bytes : 0;
}

bool vhead_bitplane_full_logits(const BitplaneHeadHandle* h, const void* x_q8_1, int T, float* out_logits,
                                void* stream) {
    if (h == nullptr || !h->inplace || h->type != kTypeQ8_0 || x_q8_1 == nullptr || out_logits == nullptr || T < 1)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(32, 4);
    const dim3 blocks((unsigned) ((h->n_out + 1) / 2));

    for (int c0 = 0; c0 < T; c0 += 8) {
        const int nc = std::min(8, T - c0);
        const Q81Block* xc = xq + (size_t) c0 * (size_t) h->nb32;
        float* yc = out_logits + (size_t) c0 * (size_t) h->n_out;
        switch (nc) {
        case 1: vhead_q8_0_inplace_full_logits_kernel<1><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        case 2: vhead_q8_0_inplace_full_logits_kernel<2><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        case 3: vhead_q8_0_inplace_full_logits_kernel<3><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        case 4: vhead_q8_0_inplace_full_logits_kernel<4><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        case 5: vhead_q8_0_inplace_full_logits_kernel<5><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        case 6: vhead_q8_0_inplace_full_logits_kernel<6><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        case 7: vhead_q8_0_inplace_full_logits_kernel<7><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        default: vhead_q8_0_inplace_full_logits_kernel<8><<<blocks, threads, 0, s>>>(h->hi_tiled, h->lo_tiled, h->d_tiled, xc, yc, h->n_in, h->n_out); break;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream,
                           uint32_t* out_nonfinite, int nonfinite_stride) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1 || T > BitplaneHeadHandle::kMaxT)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

    launch_stage1_only(h, xq, T, s);

    const dim3 grid_s2(32u, (unsigned) T);
    const auto* raw_u8 = reinterpret_cast<const uint8_t*>(h->raw_w);
    if (h->inplace) {
        vhead_eval_seed_kernel<kDotQ8Inplace><<<(unsigned) T, 32, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kDotQ8Inplace><<<grid_s2, 128, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ6_K) {
        vhead_eval_seed_kernel<kDotQ6K><<<(unsigned) T, 32, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kDotQ6K><<<grid_s2, 128, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ4_K) {
        vhead_eval_seed_kernel<kDotQ4K><<<(unsigned) T, 32, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kDotQ4K><<<grid_s2, 128, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ5_K) {
        vhead_eval_seed_kernel<kDotQ5K><<<(unsigned) T, 32, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kDotQ5K><<<grid_s2, 128, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else {
        vhead_eval_seed_kernel<kDotQ8Raw><<<(unsigned) T, 32, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kDotQ8Raw><<<grid_s2, 128, 0, s>>>(
            raw_u8, h->hi_tiled, h->lo_tiled, h->d_tiled, xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    }
    vhead_extract_tokens_kernel<<<1, 32, 0, s>>>(h->d_best, h->d_x_norm, T, out_tokens, out_nonfinite, nonfinite_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool vhead_bitplane_can_sample(const BitplaneHeadHandle* h, int T, const int32_t* history, int history_len,
                               const SamplerParams& p, VheadSampleMode mode) {
    if (h == nullptr || T < 1 || T > BitplaneHeadHandle::kMaxT || h->n_out < 1) return false;
    if (p.logit_bias != nullptr) return false;
    if (p.penalty_last_n > 0) {
        if (history == nullptr || history_len <= 0) return false;
        if (!std::isfinite(p.penalty_repeat) || p.penalty_repeat < 1.0f) return false;
        if (!std::isfinite(p.penalty_freq) || p.penalty_freq < 0.0f) return false;
        if (!std::isfinite(p.penalty_present) || p.penalty_present < 0.0f) return false;
    }
    if (mode != VheadSampleMode::Greedy && (p.greedy || !(p.temperature > 0.0f) || !std::isfinite(p.temperature)))
        return false;
    return true;
}

bool vhead_bitplane_topk_sample_from_stage1(BitplaneHeadHandle* h, const void* x_q8_1, int T,
                                            const int32_t* history, int history_len, const SamplerParams& p,
                                            VheadSampleMode mode, const int32_t* dtok, const int32_t* qbuf, int n_q,
                                            int32_t* out_tokens, void* stream) {
    return launch_topk_from_stage1_impl(h, x_q8_1, T, history, history_len, p, mode, dtok, qbuf, n_q, out_tokens,
                                        stream);
}

bool vhead_bitplane_topk_sample(BitplaneHeadHandle* h, const void* x_q8_1, int T, const int32_t* history,
                                int history_len, const SamplerParams& p, VheadSampleMode mode, const int32_t* dtok,
                                const int32_t* qbuf, int n_q, int32_t* out_tokens, void* stream) {
    if (!vhead_bitplane_can_sample(h, T, history, history_len, p, mode) || x_q8_1 == nullptr || out_tokens == nullptr)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    launch_stage1_only(h, xq, T, s);
    return launch_topk_from_stage1_impl(h, x_q8_1, T, history, history_len, p, mode, dtok, qbuf, n_q, out_tokens,
                                        stream);
}

bool vhead_bitplane_had_fallback(const BitplaneHeadHandle* h, int T) {
    if (h == nullptr || h->h_fallback == nullptr || T < 1) return true;
    const int n = T < BitplaneHeadHandle::kMaxT ? T : BitplaneHeadHandle::kMaxT;
    for (int t = 0; t < n; ++t) {
        if (((const volatile uint32_t*) h->h_fallback)[t] != 0u) return true;
    }
    return false;
}

}  // namespace strata::kernels
