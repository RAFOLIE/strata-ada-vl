// src/kernels/cuda/sgf_field.cu - Strata v11 Wave 2: GPU-Native Semantic Gravity Field CUDA kernels (v2 optimized).
//
// Optimizations over v1:
//   - Vectorized 128B-coalesced warp loads/stores (2x uint32_t INT8 / 2x uint2 FP16, 16-lane sub-warp INT8 quantize)
//   - Precomputed log_bias[slot] = gamma * log(max(mass, 1)) (zero logf() inside decode/prefill attention loops)
//   - Multi-token decode attention (<NT = 1..4>, 64 splits = 128 CTAs on RTX 4090, 4x less KV traffic on T=4..8,
//     ZERO inner-loop atomicAdd - at most 1 post-loop top-gist bump per split)
//   - sm_89 FP16 Tensor Core FlashAttention prefill (mma.sync.aligned.m16n8k16, BQ=4 x G=8 = 32 queries per KV tile,
//     register-direct P -> PV with zero SMEM P round-trip, supports 512/1024-token sub-chunks)
//   - Precomputed gist_inv_norm / gist_cost_bias + 8-bridge SMEM tiled __dp4a absorb search + batched frame recompute
#include "strata/kernels/sgf_field.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/rope.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kHD = kSgfHeadDim;       // 256
constexpr int kRot = kSgfNRot;         // 64
constexpr int kHalfRot = kRot / 2;     // 32
constexpr int kGrp = kSgfKvGroup;      // 64
constexpr int kNGroups = kHD / kGrp;   // 4
constexpr int kTileS = 8;              // decode SMEM KV tile width (8 slots = 16 KiB SMEM)
constexpr float kAttnScale = 0.0625f;  // 1 / sqrt(256)
constexpr float kNegInf = -1.0e30f;
constexpr float kSgfAnchorMaskedBias = -80.0f;  // finite mask for anchor slots superseded by [recalled] (NaN-safe in split-K)

inline uint64_t align_up256(uint64_t n) { return (n + 255ull) & ~255ull; }

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sgf_field: %s: %s\n", what, cudaGetErrorString(e));
    }
}

// ============================================================================
// Device Helpers: Coalesced 256-Dim Warp Quantize/Dequantize & NEOX Partial RoPE
//
// Contiguous quad lane mapping for a 32-lane warp over HD = 256:
//   lane l in [0..31] owns two float4 quads:
//     - lo: dims [4*l + 0 .. 4*l + 3]          (INT8 group g_lo = l >> 4 in {0, 1})
//     - hi: dims [128 + 4*l + 0 .. 128 + 4*l + 3] (INT8 group g_hi = 2 + (l >> 4) in {2, 3})
//   NEOX rotary dims [0..63]:
//     - lanes 0..7  hold dims [0..31]  (a)
//     - lanes 8..15 hold dims [32..63] (b)
//     - partner lane is (l ^ 8) via __shfl_xor_sync(..., 8) + coalesced float4 cos/sin loads!
// ============================================================================

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float subwarp16_max(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float quad_dot(float4 a_lo, float4 a_hi, float4 b_lo, float4 b_hi) {
    return a_lo.x * b_lo.x + a_lo.y * b_lo.y + a_lo.z * b_lo.z + a_lo.w * b_lo.w +
           a_hi.x * b_hi.x + a_hi.y * b_hi.y + a_hi.z * b_hi.z + a_hi.w * b_hi.w;
}

__device__ __forceinline__ int clamp_frame_pos(float fpos, int max_frame_pos) {
    int p = __float2int_rn(fpos);
    if (p < 0) p = 0;
    if (p >= max_frame_pos) p = max_frame_pos - 1;
    return p;
}

__device__ __forceinline__ float compute_gist_log_bias(float mass, const SgfControl& c, int anchor_cap) {
    if (mass <= 1.0f || c.gamma == 0.0f) return 0.0f;
    const float raw_log = logf(mass);
    if (c.n_gist <= 0) return c.gamma * raw_log;
    const int64_t comp = c.total_seen - (int64_t) c.n_anchor - (int64_t) c.n_window;
    const float mean_m = (comp > 0) ? ((float) comp / (float) c.n_gist) : 0.0f;
    // Preserve 100% bit-exact native gamma * log(mass) when a large [anchor] holds the working repo
    // (agent <= 105K: anchor_cap > 4096 && mean_m <= 28, covering Suite C multi-turn refactoring).
    // For gist-dominant layouts (wide/compact, anchor_cap <= 4096) from token 0, or long agent
    // contexts (mean_m > 28, full damping by mean_m >= 40 / ~131K tokens), apply per-slot sublinear
    // damping above slot mass > 40 so repetitive template mega-slots cannot inflate the softmax denominator.
    const bool large_anchor = (anchor_cap > 4096);
    constexpr float kLargeAnchorDampStart = 28.0f;
    constexpr float kLargeAnchorDampLogSpan = 0.35667494f;  // log(40.0 / 28.0)
    if (large_anchor && mean_m <= kLargeAnchorDampStart) return c.gamma * raw_log;
    const float t = (!large_anchor)
        ? 1.0f
        : fminf(1.0f, logf(mean_m / kLargeAnchorDampStart) / kLargeAnchorDampLogSpan);
    float damped_log = raw_log;
    if (mass > kSgfGistMassKnee) {
        constexpr float kLogGistMassKnee = 3.6888794541139363f;  // log(40.0)
        damped_log = kLogGistMassKnee + kSgfGistSublinearBeta * logf(mass / kSgfGistMassKnee);
    }
    return c.gamma * ((1.0f - t) * raw_log + t * damped_log);
}

__device__ __forceinline__ float compute_recalled_log_bias(
    const SgfControl& c, int n_recalled, float max_bias, float abs_override, int anchor_cap) {
    if (c.n_gist <= 0 || c.gamma == 0.0f) return 0.0f;
    if (abs_override >= 0.0f) return abs_override;
    if (c.recall_bias_scale <= 0.0f) return 0.0f;
    const int64_t comp = c.total_seen - (int64_t) c.n_anchor - (int64_t) c.n_window;
    const float comp_f = (comp > 0) ? (float) comp : 0.0f;
    if (comp_f <= 0.0f) return 0.0f;
    const float mean_gist_mass = fmaxf(1.0f, comp_f / (float) c.n_gist);
    // Short/medium gist-dominant docs (wide/compact, anchor_cap <= 4096, mean_gist_mass < 32):
    // gist keys still represent only ~5-16 tokens each and stay sharp, so multi-span semantic recalls
    // (>= 240 toks) receive up to +0.80 floor. For large-anchor layouts (agent Suite C) and long
    // contexts (mean_gist_mass >= 32, covering 128K-1M agent/wide), keep the multi-span floor at +0.45
    // so recalled blocks stay audible without triggering prompt-injection refusal.
    const bool sharp_gist_layout = (anchor_cap <= 4096) && (mean_gist_mass < 32.0f);
    const float sharp_t = sharp_gist_layout
        ? fminf(1.0f, fmaxf(0.0f, (32.0f - mean_gist_mass) / 16.0f))
        : 0.0f;
    const float floor_amp = 0.45f + 0.35f * sharp_t;
    const float multi_span_floor =
        floor_amp * fminf(1.0f, fmaxf(0.0f, ((float) n_recalled - 160.0f) / 80.0f));
    float bias = multi_span_floor;
    if (mean_gist_mass > kSgfRecallMassKnee) {
        const float long_bias =
            c.recall_bias_scale * c.gamma * kSgfRecallSublinearAlpha * logf(mean_gist_mass / kSgfRecallMassKnee);
        if (long_bias > bias) bias = long_bias;
    }
    if (n_recalled > 0 && c.n_window > 0) {
        const float share_cap = logf(fmaxf(1.0f, (float) c.n_window / (float) n_recalled)) + 1.0f;
        if (bias > share_cap) bias = share_cap;
    }
    if (max_bias >= 0.0f && bias > max_bias) bias = max_bias;
    return fmaxf(0.0f, bias);
}

inline int sgf_rehydrate_sink_cap_host() {
    if (const char* env = std::getenv("STRATA_SGF_REHYDRATE_SINK_CAP"); env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const long parsed = std::strtol(env, &endp, 10);
        if (endp != env && parsed >= 0) return static_cast<int>(parsed);
    }
    return kSgfRehydrateSinkCap;
}

inline float sgf_recall_bias_max_host() {
    if (const char* env = std::getenv("STRATA_SGF_RECALL_BIAS_MAX"); env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const float parsed = std::strtof(env, &endp);
        if (endp != env && std::isfinite(parsed) && parsed >= 0.0f) return parsed;
    }
    return kSgfRecallBiasMax;
}

inline float sgf_recall_bias_abs_host() {
    if (const char* env = std::getenv("STRATA_SGF_RECALL_BIAS_ABS"); env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const float parsed = std::strtof(env, &endp);
        if (endp != env && std::isfinite(parsed) && parsed >= 0.0f) return parsed;
    }
    return -1.0f;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint2 pack_f4_to_h4(float4 v) {
    uint2 u;
    u.x = pack_h2(v.x, v.y);
    u.y = pack_h2(v.z, v.w);
    return u;
}

__device__ __forceinline__ void apply_neox_rot_quad(float4& lo, int pos, int lane,
                                                    const float* __restrict__ cos_tab,
                                                    const float* __restrict__ sin_tab) {
    // All 32 lanes participate in warp shuffles so mask 0xffffffffu is always warp-uniform.
    const float px = __shfl_xor_sync(0xffffffffu, lo.x, 8);
    const float py = __shfl_xor_sync(0xffffffffu, lo.y, 8);
    const float pz = __shfl_xor_sync(0xffffffffu, lo.z, 8);
    const float pw = __shfl_xor_sync(0xffffffffu, lo.w, 8);
    if (lane < 16) {
        const int p4 = lane & 7;
        const float4 c = __ldg(reinterpret_cast<const float4*>(cos_tab + pos * kHalfRot) + p4);
        const float4 s = __ldg(reinterpret_cast<const float4*>(sin_tab + pos * kHalfRot) + p4);
        if (lane < 8) {
            lo.x = fmaf(lo.x, c.x, -(px * s.x));
            lo.y = fmaf(lo.y, c.y, -(py * s.y));
            lo.z = fmaf(lo.z, c.z, -(pz * s.z));
            lo.w = fmaf(lo.w, c.w, -(pw * s.w));
        } else {
            lo.x = fmaf(px, s.x, lo.x * c.x);
            lo.y = fmaf(py, s.y, lo.y * c.y);
            lo.z = fmaf(pz, s.z, lo.z * c.z);
            lo.w = fmaf(pw, s.w, lo.w * c.w);
        }
    }
}

__device__ __forceinline__ float4 unpack_i8x4(uint32_t w, float s) {
    const int b0 = (int) (int8_t) (w & 0xffu);
    const int b1 = (int) (int8_t) ((w >> 8) & 0xffu);
    const int b2 = (int) (int8_t) ((w >> 16) & 0xffu);
    const int b3 = (int) (int8_t) ((w >> 24) & 0xffu);
    return make_float4((float) b0 * s, (float) b1 * s, (float) b2 * s, (float) b3 * s);
}

__device__ __forceinline__ uint16_t hw_f32_to_f16(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ uint32_t quant_quad_i8(float4 q, uint16_t& sbits_out) {
    const float lm = fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w)));
    const float amax = subwarp16_max(lm);
    sbits_out = hw_f32_to_f16(amax / 127.0f);
    const float sf = __half2float(__ushort_as_half(sbits_out));
    int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (sf > 0.0f) {
        const float inv = 1.0f / sf;
        q0 = max(-127, min(127, __float2int_rn(q.x * inv)));
        q1 = max(-127, min(127, __float2int_rn(q.y * inv)));
        q2 = max(-127, min(127, __float2int_rn(q.z * inv)));
        q3 = max(-127, min(127, __float2int_rn(q.w * inv)));
    }
    return ((uint32_t) (uint8_t) (int8_t) q0) |
           (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
           (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
           (((uint32_t) (uint8_t) (int8_t) q3) << 24);
}

// Coalesced warp store: 2x uint32_t (INT8) or 2x uint2 (FP16) per lane
template <bool IS_FP16>
__device__ __forceinline__ void warp_store_vec(const SgfFieldDevice& f, bool is_v, int h, int slot, int lane,
                                               float4 lo, float4 hi) {
    const size_t row = (size_t) h * (size_t) f.lay.total_cap + (size_t) slot;
    if constexpr (IS_FP16) {
        uint2* dst = reinterpret_cast<uint2*>((is_v ? f.v_f16 : f.k_f16) + row * kHD);
        dst[lane] = pack_f4_to_h4(lo);
        dst[32 + lane] = pack_f4_to_h4(hi);
    } else {
        uint16_t s_lo = 0, s_hi = 0;
        const uint32_t w0 = quant_quad_i8(lo, s_lo);
        const uint32_t w1 = quant_quad_i8(hi, s_hi);
        uint32_t* dst = reinterpret_cast<uint32_t*>((is_v ? f.v_q : f.k_q) + row * kHD);
        dst[lane] = w0;
        dst[32 + lane] = w1;
        if ((lane & 15) == 0) {
            uint16_t* sc = (is_v ? f.v_scale : f.k_scale) + row * kNGroups;
            const int g_lo = lane >> 4;
            sc[g_lo] = s_lo;
            sc[2 + g_lo] = s_hi;
        }
    }
}

// Coalesced warp load: 2x uint32_t (INT8) or 2x uint2 (FP16) per lane
template <bool IS_FP16>
__device__ __forceinline__ void warp_load_vec(const SgfFieldDevice& f, bool is_v, int h, int slot, int lane,
                                              float4& lo, float4& hi) {
    const size_t row = (size_t) h * (size_t) f.lay.total_cap + (size_t) slot;
    if constexpr (IS_FP16) {
        const uint2* src = reinterpret_cast<const uint2*>((is_v ? f.v_f16 : f.k_f16) + row * kHD);
        const uint2 u0 = __ldg(src + lane);
        const uint2 u1 = __ldg(src + 32 + lane);
        const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
        const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
        const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
        lo = make_float4(f00.x, f00.y, f01.x, f01.y);
        hi = make_float4(f10.x, f10.y, f11.x, f11.y);
    } else {
        const uint32_t* src = reinterpret_cast<const uint32_t*>((is_v ? f.v_q : f.k_q) + row * kHD);
        const uint16_t* sc = (is_v ? f.v_scale : f.k_scale) + row * kNGroups;
        const uint32_t w0 = __ldg(src + lane);
        const uint32_t w1 = __ldg(src + 32 + lane);
        const int g_lo = lane >> 4;
        const float s_lo = __half2float(__ushort_as_half(__ldg(sc + g_lo)));
        const float s_hi = __half2float(__ushort_as_half(__ldg(sc + 2 + g_lo)));
        lo = unpack_i8x4(w0, s_lo);
        hi = unpack_i8x4(w1, s_hi);
    }
}

// Raw slot-to-slot copy (no requantization loss!) for moving bridge <-> anchor/window/gist.
template <bool IS_FP16>
__device__ __forceinline__ void copy_slot_raw(const SgfFieldDevice& f, int h, int dst_slot, int src_slot, int tid,
                                              int nthreads) {
    const size_t drow = (size_t) h * (size_t) f.lay.total_cap + (size_t) dst_slot;
    const size_t srow = (size_t) h * (size_t) f.lay.total_cap + (size_t) src_slot;
    if constexpr (IS_FP16) {
        const uint32_t* sk = reinterpret_cast<const uint32_t*>(f.k_f16 + srow * kHD);
        const uint32_t* sv = reinterpret_cast<const uint32_t*>(f.v_f16 + srow * kHD);
        uint32_t* dk = reinterpret_cast<uint32_t*>(f.k_f16 + drow * kHD);
        uint32_t* dv = reinterpret_cast<uint32_t*>(f.v_f16 + drow * kHD);
        for (int i = tid; i < kHD / 2; i += nthreads) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    } else {
        const uint32_t* sk = reinterpret_cast<const uint32_t*>(f.k_q + srow * kHD);
        const uint32_t* sv = reinterpret_cast<const uint32_t*>(f.v_q + srow * kHD);
        uint32_t* dk = reinterpret_cast<uint32_t*>(f.k_q + drow * kHD);
        uint32_t* dv = reinterpret_cast<uint32_t*>(f.v_q + drow * kHD);
        for (int i = tid; i < kHD / 4; i += nthreads) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        if (tid < kNGroups) {
            f.k_scale[drow * kNGroups + tid] = f.k_scale[srow * kNGroups + tid];
            f.v_scale[drow * kNGroups + tid] = f.v_scale[srow * kNGroups + tid];
        }
    }
}

// Map dense linear slot index idx in [0, n_anchor + n_gist + n_recalled + n_window + n_extra)
// to physical slot index and slot kind (0=anchor, 1=gist, 2=recalled, 3=window, 4=draft_bridge).
__device__ __forceinline__ int map_dense_slot(const SgfLayout& lay, int n_anchor, int n_gist, int n_recalled,
                                              int n_window, int win_head, int idx, int& region_out, int& local_out) {
    if (idx < n_anchor) {
        region_out = 0;
        local_out = idx;
        return lay.off_anchor + idx;
    }
    idx -= n_anchor;
    if (idx < n_gist) {
        region_out = 1;
        local_out = idx;
        return lay.off_gist + idx;
    }
    idx -= n_gist;
    if (idx < n_recalled) {
        region_out = 2;
        local_out = idx;
        return lay.off_recalled + idx;
    }
    idx -= n_recalled;
    if (idx < n_window) {
        region_out = 3;
        local_out = idx;
        int ring = win_head + idx;
        if (ring >= lay.window_cap) ring -= lay.window_cap;
        return lay.off_window + ring;
    }
    idx -= n_window;
    region_out = 4;
    local_out = idx;
    return lay.off_bridge + idx;
}

__device__ __forceinline__ void mma_m16n8k16_f32(float& d0, float& d1, float& d2, float& d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// ============================================================================
// Kernel 1: Zero / Reset Control Block
// ============================================================================

__global__ void sgf_ctrl_init_kernel(SgfControl* ctrl, float gamma, float recall_bias_scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ctrl->n_anchor = 0;
        ctrl->n_gist = 0;
        ctrl->n_recalled = 0;
        ctrl->n_window = 0;
        ctrl->win_head = 0;
        ctrl->n_bridge = 0;
        ctrl->absorb_count = 0;
        ctrl->recall_bias_scale = recall_bias_scale;
        ctrl->total_seen = 0;
        ctrl->merge_count = 0;
        ctrl->frame_gist_end = 0.0f;
        ctrl->frame_recalled_start = 0.0f;
        ctrl->frame_win_start = 0.0f;
        ctrl->gamma = gamma;
    }
}

__global__ void sgf_set_recall_bias_kernel(SgfControl* ctrl, float scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ctrl->recall_bias_scale = scale;
    }
}

// ============================================================================
// Kernel 2: Stage Speculative Drafts into bridge[tok_offset..tok_offset+n_tok-1]
// Grid: (n_tok, n_kv), Block: 64 (warp 0 = K, warp 1 = V)
// ============================================================================

template <bool IS_FP16>
__global__ void sgf_stage_drafts_kernel(SgfFieldDevice f, const float* __restrict__ k_pre,
                                        const float* __restrict__ v_cur, int n_tok, int tok_offset) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= n_tok || h >= f.lay.n_head_kv) return;

    const int tg = tok_offset + t;
    const int dst_slot = f.lay.off_bridge + tg;
    const size_t src_off = ((size_t) t * (size_t) f.lay.n_head_kv + (size_t) h) * kHD;
    const float4* src4 = reinterpret_cast<const float4*>((warp == 0 ? k_pre : v_cur) + src_off);
    const float4 lo = src4[lane];
    const float4 hi = src4[32 + lane];
    warp_store_vec<IS_FP16>(f, warp == 1, h, dst_slot, lane, lo, hi);

    if (warp == 0 && lane == 0) {
        const size_t meta_idx = (size_t) h * (size_t) f.lay.total_cap + (size_t) dst_slot;
        const SgfControl* c = f.ctrl;
        f.mass[meta_idx] = 1.0f;
        f.log_bias[meta_idx] = 0.0f;
        f.rep_pos[meta_idx] = (float) (c->total_seen + (int64_t) tg);
        f.frame_pos[meta_idx] = c->frame_win_start + (float) (c->n_window + tg);
        f.activity[meta_idx] = 0.0f;
        f.valid[meta_idx] = 1;
        if (t == 0 && h == 0) {
            f.ctrl->n_bridge = tok_offset + n_tok;
        }
    }
}

// ============================================================================
// Kernel 3: Multi-Token Split-K GQA Decode Attention (100% Graph Capturable)
// Grid: (kSgfDecodeSplits = 64, n_kv), Block: 256 (8 warps = G query heads)
// Processes NT in {1, 2, 3, 4} draft tokens in ONE KV sweep (4x less HBM/L2 traffic!)
// ZERO inner-loop atomicAdd, ZERO logf(), 128B coalesced KV loads & float4 SMEM!
// ============================================================================

template <bool IS_FP16, int NT>
__global__ void sgf_decode_attn_split_kernel(SgfFieldDevice f, const float* __restrict__ q_pre,
                                             int t_base, int tok_offset, float* __restrict__ scratch) {
    const int split_id = blockIdx.x;
    const int h = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..7 = query head within GQA group
    const int lane = threadIdx.x & 31;     // 0..31 = float4 quad index

    const int n_q = f.lay.n_head_q;
    const int n_kv = f.lay.n_head_kv;
    const int G = n_q / n_kv;              // 8 for q4_lite
    if (h >= n_kv || warp_id >= G) return;

    const SgfControl c = *f.ctrl;
    const int n_committed = c.n_anchor + c.n_gist + c.n_recalled + c.n_window;
    const int tg_base = tok_offset + t_base;
    const int n_total = n_committed + (tg_base + NT);  // visible to the last token in this NT-group

    const int chunk = (n_total + kSgfDecodeSplits - 1) / kSgfDecodeSplits;
    const int s_begin = split_id * chunk;
    const int s_end = (s_begin + chunk < n_total) ? (s_begin + chunk) : n_total;

    const int qh = h * G + warp_id;
    const size_t part_stride = (size_t) (kHD + 2);

    if (s_begin >= s_end) {
#pragma unroll
        for (int u = 0; u < NT; ++u) {
            const size_t part_base = (((size_t) (t_base + u) * (size_t) n_q + (size_t) qh) *
                                      (size_t) kSgfDecodeSplits + (size_t) split_id) * part_stride;
            if (lane == 0) {
                scratch[part_base + 0] = kNegInf;
                scratch[part_base + 1] = 0.0f;
            }
            float* po = scratch + part_base + 2;
            const int d0 = lane * 4;
            const int d1 = 128 + lane * 4;
            po[d0 + 0] = 0.0f; po[d0 + 1] = 0.0f; po[d0 + 2] = 0.0f; po[d0 + 3] = 0.0f;
            po[d1 + 0] = 0.0f; po[d1 + 1] = 0.0f; po[d1 + 2] = 0.0f; po[d1 + 3] = 0.0f;
        }
        return;
    }

    // Load & rotate all NT pre-RoPE queries into registers
    float4 q_lo[NT], q_hi[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
        const float4* qp = reinterpret_cast<const float4*>(
            q_pre + ((size_t) (t_base + u) * (size_t) n_q + (size_t) qh) * kHD);
        q_lo[u] = qp[lane];
        q_hi[u] = qp[32 + lane];
        const int q_pos = clamp_frame_pos(c.frame_win_start + (float) (c.n_window + tg_base + u), f.max_frame_pos);
        apply_neox_rot_quad(q_lo[u], q_pos, lane, f.cos_tab, f.sin_tab);
    }

    float m_i[NT];
    float l_i[NT];
    float4 o_lo[NT], o_hi[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
        m_i[u] = kNegInf;
        l_i[u] = 0.0f;
        o_lo[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o_hi[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ float4 sh_k4[kTileS][64];
    __shared__ float4 sh_v4[kTileS][64];
    __shared__ float sh_bias[kTileS];
    __shared__ int32_t sh_gist_slot[kTileS];

    const size_t h_meta_base = (size_t) h * (size_t) f.lay.total_cap;
    const bool track_gist = (c.n_gist > 0 && warp_id == 0);
    int best_gist_slot = -1;
    float best_gist_score = kNegInf;

    for (int tile_start = s_begin; tile_start < s_end; tile_start += kTileS) {
        const int tile_n = (tile_start + kTileS <= s_end) ? kTileS : (s_end - tile_start);

        if (warp_id < tile_n) {
            int region = 0, local = 0;
            const int phys = map_dense_slot(f.lay, c.n_anchor, c.n_gist, c.n_recalled, c.n_window,
                                            c.win_head, tile_start + warp_id, region, local);
            const size_t midx = h_meta_base + (size_t) phys;
            const float fpos_raw = (region == 4)
                                       ? (c.frame_win_start + (float) (c.n_window + local))
                                       : __ldg(f.frame_pos + midx);
            const int k_pos = clamp_frame_pos(fpos_raw, f.max_frame_pos);

            float4 klo, khi, vlo, vhi;
            warp_load_vec<IS_FP16>(f, false, h, phys, lane, klo, khi);
            apply_neox_rot_quad(klo, k_pos, lane, f.cos_tab, f.sin_tab);
            sh_k4[warp_id][lane] = klo;
            sh_k4[warp_id][32 + lane] = khi;

            warp_load_vec<IS_FP16>(f, true, h, phys, lane, vlo, vhi);
            sh_v4[warp_id][lane] = vlo;
            sh_v4[warp_id][32 + lane] = vhi;

            if (lane == 0) {
                sh_bias[warp_id] = (region == 4) ? 0.0f : __ldg(f.log_bias + midx);
                sh_gist_slot[warp_id] = (region == 1) ? phys : -1;
            }
        }
        __syncthreads();

        const bool all_committed = (tile_start + tile_n <= n_committed);
        for (int j = 0; j < tile_n; ++j) {
            const float4 sk_lo = sh_k4[j][lane];
            const float4 sk_hi = sh_k4[j][32 + lane];
            const float4 sv_lo = sh_v4[j][lane];
            const float4 sv_hi = sh_v4[j][32 + lane];
            const float bias = sh_bias[j];
            const int idx = tile_start + j;

#pragma unroll
            for (int u = 0; u < NT; ++u) {
                if (all_committed || (idx - n_committed) <= (tg_base + u)) {
                    const float dot = warp_sum(quad_dot(q_lo[u], q_hi[u], sk_lo, sk_hi));
                    const float score = fmaf(dot, kAttnScale, bias);
                    const float m_new = fmaxf(m_i[u], score);
                    const float alpha = (m_i[u] > kNegInf * 0.5f) ? __expf(m_i[u] - m_new) : 0.0f;
                    const float p = __expf(score - m_new);

                    l_i[u] = fmaf(l_i[u], alpha, p);
                    m_i[u] = m_new;

                    o_lo[u].x = fmaf(o_lo[u].x, alpha, p * sv_lo.x);
                    o_lo[u].y = fmaf(o_lo[u].y, alpha, p * sv_lo.y);
                    o_lo[u].z = fmaf(o_lo[u].z, alpha, p * sv_lo.z);
                    o_lo[u].w = fmaf(o_lo[u].w, alpha, p * sv_lo.w);
                    o_hi[u].x = fmaf(o_hi[u].x, alpha, p * sv_hi.x);
                    o_hi[u].y = fmaf(o_hi[u].y, alpha, p * sv_hi.y);
                    o_hi[u].z = fmaf(o_hi[u].z, alpha, p * sv_hi.z);
                    o_hi[u].w = fmaf(o_hi[u].w, alpha, p * sv_hi.w);

                    if (u == 0 && track_gist && sh_gist_slot[j] >= 0 && score > best_gist_score) {
                        best_gist_score = score;
                        best_gist_slot = sh_gist_slot[j];
                    }
                }
            }
        }
        __syncthreads();
    }

    // At most ONE lightweight post-loop activity bump per split (zero inner-loop atomics!)
    if (track_gist && lane == 0 && best_gist_slot >= 0 && best_gist_score >= m_i[0] - 0.25f) {
        atomicAdd(f.activity + h_meta_base + (size_t) best_gist_slot, 0.02f);
    }

    const int d0 = lane * 4;
    const int d1 = 128 + lane * 4;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
        const size_t part_base = (((size_t) (t_base + u) * (size_t) n_q + (size_t) qh) *
                                  (size_t) kSgfDecodeSplits + (size_t) split_id) * part_stride;
        if (lane == 0) {
            scratch[part_base + 0] = m_i[u];
            scratch[part_base + 1] = l_i[u];
        }
        float* po = scratch + part_base + 2;
        po[d0 + 0] = o_lo[u].x; po[d0 + 1] = o_lo[u].y; po[d0 + 2] = o_lo[u].z; po[d0 + 3] = o_lo[u].w;
        po[d1 + 0] = o_hi[u].x; po[d1 + 1] = o_hi[u].y; po[d1 + 2] = o_hi[u].z; po[d1 + 3] = o_hi[u].w;
    }
}

// Split-K Merge Kernel: Grid (n_head_q, n_tok), Block: 256
__global__ void sgf_decode_attn_merge_kernel(const float* __restrict__ scratch, float* __restrict__ attn_out,
                                             int n_head_q, int n_tok) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;  // 0..255
    if (qh >= n_head_q || t >= n_tok || d >= kHD) return;

    const size_t part_stride = (size_t) (kHD + 2);
    const size_t head_base = ((size_t) t * (size_t) n_head_q + (size_t) qh) * (size_t) kSgfDecodeSplits * part_stride;

    __shared__ float sh_m[kSgfDecodeSplits];
    __shared__ float sh_l[kSgfDecodeSplits];
    if (d < kSgfDecodeSplits) {
        sh_m[d] = scratch[head_base + (size_t) d * part_stride + 0];
        sh_l[d] = scratch[head_base + (size_t) d * part_stride + 1];
    }
    __syncthreads();

    float m_max = kNegInf;
#pragma unroll
    for (int s = 0; s < kSgfDecodeSplits; ++s) {
        if (sh_l[s] > 0.0f) m_max = fmaxf(m_max, sh_m[s]);
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kSgfDecodeSplits; ++s) {
        const float ls = sh_l[s];
        if (ls > 0.0f) {
            const float w = __expf(sh_m[s] - m_max);
            l_sum += ls * w;
            acc = fmaf(scratch[head_base + (size_t) s * part_stride + 2 + d], w, acc);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    attn_out[((size_t) t * (size_t) n_head_q + (size_t) qh) * kHD + d] = acc * inv_l;
}

// ============================================================================
// Kernel 4: Commit Accepted Drafts bridge[0..n_keep-1] -> anchor / window
// Grid: (n_layers), Block: 256
// ============================================================================

template <bool IS_FP16>
__device__ void commit_one_layer_body(const SgfFieldDevice& f, int n_keep) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    if (n_keep <= 0) return;

    __shared__ SgfControl sh_c;
    if (tid == 0) sh_c = *f.ctrl;
    __syncthreads();

    int n_anchor = sh_c.n_anchor;
    int n_window = sh_c.n_window;
    const int win_head = sh_c.win_head;
    const int n_gist = sh_c.n_gist;
    const int n_recalled = sh_c.n_recalled;
    int64_t total_seen = sh_c.total_seen;
    float frame_gist_end = sh_c.frame_gist_end;
    float frame_rec_start = sh_c.frame_recalled_start;
    float frame_win_start = sh_c.frame_win_start;

    for (int j = 0; j < n_keep; ++j) {
        const int src_slot = f.lay.off_bridge + j;
        int dst_slot = 0;
        float fpos = 0.0f;
        if (n_anchor < f.lay.anchor_cap) {
            dst_slot = f.lay.off_anchor + n_anchor;
            fpos = (float) n_anchor;
            ++n_anchor;
            if (n_gist == 0 && n_recalled == 0) {
                frame_gist_end = (float) n_anchor;
                frame_rec_start = (float) n_anchor;
                frame_win_start = (float) n_anchor;
            }
        } else {
            int ring = win_head + n_window;
            if (ring >= f.lay.window_cap) ring -= f.lay.window_cap;
            dst_slot = f.lay.off_window + ring;
            fpos = frame_win_start + (float) n_window;
            ++n_window;
        }
        for (int h = 0; h < f.lay.n_head_kv; ++h) {
            copy_slot_raw<IS_FP16>(f, h, dst_slot, src_slot, tid, nthreads);
            if (tid == 0) {
                const size_t dmeta = (size_t) h * (size_t) f.lay.total_cap + (size_t) dst_slot;
                f.mass[dmeta] = 1.0f;
                f.log_bias[dmeta] = 0.0f;
                f.rep_pos[dmeta] = (float) total_seen;
                f.frame_pos[dmeta] = fpos;
                f.activity[dmeta] = 0.0f;
                f.valid[dmeta] = 1;
            }
        }
        ++total_seen;
        __syncthreads();
    }

    if (tid == 0) {
        f.ctrl->n_anchor = n_anchor;
        f.ctrl->n_window = n_window;
        f.ctrl->n_bridge = 0;
        f.ctrl->total_seen = total_seen;
        f.ctrl->frame_gist_end = frame_gist_end;
        f.ctrl->frame_recalled_start = frame_rec_start;
        f.ctrl->frame_win_start = frame_win_start;
    }
}

template <bool IS_FP16>
__global__ void sgf_commit_one_kernel(SgfFieldDevice f) {
    commit_one_layer_body<IS_FP16>(f, 1);
}

template <bool IS_FP16>
__global__ void sgf_commit_layers_kernel(SgfLayerBatch batch, const int32_t* __restrict__ d_commit_ctl) {
    const int layer_idx = blockIdx.x;
    if (layer_idx >= batch.n_layers) return;
    const int n_keep = d_commit_ctl[0];
    commit_one_layer_body<IS_FP16>(batch.layers[layer_idx], n_keep);
}

// ============================================================================
// Kernel 5: Layer 2 Fast GPU Parallel Absorption & Tiled __dp4a Centroid Merge
// Step A: Drain oldest B tokens window -> gist (direct fill) / bridge
// Step B0: Precompute gist_inv_norm[h][g] & gist_cost_bias[h][g] ONCE (<5 us!)
// Step B1: 8-bridge SMEM-tiled __dp4a cosine + cost search (8x less gist traffic!)
// Step C: Exact Race-Free FP32 centroid merge + log_bias update
// Step D: GPU bitonic sort + integer minimum-spacing spread -> monotonic frame_pos
// ============================================================================

template <bool IS_FP16>
__global__ void sgf_absorb_drain_kernel(SgfFieldDevice f, int drain_req) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= f.lay.n_head_kv) return;

    const SgfControl c = *f.ctrl;
    const int drain = (drain_req < c.n_window) ? drain_req : c.n_window;
    if (b >= drain) return;

    int ring = c.win_head + b;
    if (ring >= f.lay.window_cap) ring -= f.lay.window_cap;
    const int src_slot = f.lay.off_window + ring;

    const int free_gist = f.lay.gist_cap - c.n_gist;
    const int n_direct = (drain < free_gist) ? drain : free_gist;

    const int dst_slot = (b < n_direct)
                             ? (f.lay.off_gist + c.n_gist + b)
                             : (f.lay.off_bridge + (b - n_direct));

    copy_slot_raw<IS_FP16>(f, h, dst_slot, src_slot, tid, blockDim.x);
    if (tid == 0) {
        const size_t smeta = (size_t) h * (size_t) f.lay.total_cap + (size_t) src_slot;
        const size_t dmeta = (size_t) h * (size_t) f.lay.total_cap + (size_t) dst_slot;
        const float m = f.mass[smeta];
        f.mass[dmeta] = m;
        f.log_bias[dmeta] = compute_gist_log_bias(m, c, f.lay.anchor_cap);
        f.rep_pos[dmeta] = f.rep_pos[smeta];
        f.frame_pos[dmeta] = f.frame_pos[smeta];
        f.activity[dmeta] = 0.0f;
        f.valid[dmeta] = 1;
        f.valid[smeta] = 0;
    }
}

__global__ void sgf_absorb_post_drain_ctrl_kernel(SgfFieldDevice f, int drain_req) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        SgfControl* c = f.ctrl;
        const int drain = (drain_req < c->n_window) ? drain_req : c->n_window;
        const int free_gist = f.lay.gist_cap - c->n_gist;
        const int n_direct = (drain < free_gist) ? drain : free_gist;
        const int n_merge = drain - n_direct;
        int nh = c->win_head + drain;
        if (nh >= f.lay.window_cap) nh -= f.lay.window_cap;
        c->win_head = nh;
        c->n_window -= drain;
        c->n_gist += n_direct;
        c->n_bridge = n_merge;
        c->absorb_count += 1;
        c->merge_count += (int64_t) n_merge;
    }
}

// Step B0: Precompute gist_inv_norm & gist_cost_bias ONCE per absorb
// Grid: (ceil(gist_cap / 8), n_kv), Block: 256 (8 warps = 8 gists/block)
template <bool IS_FP16>
__global__ void sgf_absorb_prep_gist_kernel(SgfFieldDevice f) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp_id;
    const int h = blockIdx.y;

    const SgfControl c = *f.ctrl;
    if (c.n_bridge <= 0 || g >= c.n_gist || h >= f.lay.n_head_kv) return;

    const int g_slot = f.lay.off_gist + g;
    float norm_sq = 0.0f;
    if constexpr (IS_FP16) {
        float4 lo, hi;
        warp_load_vec<true>(f, false, h, g_slot, lane, lo, hi);
        norm_sq = warp_sum(quad_dot(lo, hi, lo, hi));
    } else {
        const size_t row = (size_t) h * (size_t) f.lay.total_cap + (size_t) g_slot;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(f.k_q + row * kHD);
        const uint16_t* sc = f.k_scale + row * kNGroups;
        const uint32_t w0 = __ldg(src + lane);
        const uint32_t w1 = __ldg(src + 32 + lane);
        const int g_lo = lane >> 4;
        const float s0 = __half2float(__ushort_as_half(__ldg(sc + g_lo)));
        const float s1 = __half2float(__ushort_as_half(__ldg(sc + 2 + g_lo)));
        const int d0 = __dp4a((int) w0, (int) w0, 0);
        const int d1 = __dp4a((int) w1, (int) w1, 0);
        norm_sq = warp_sum((float) d0 * (s0 * s0) + (float) d1 * (s1 * s1));
    }

    if (lane == 0) {
        const size_t gmeta = (size_t) h * (size_t) f.lay.total_cap + (size_t) g_slot;
        const size_t gidx = (size_t) h * (size_t) f.lay.gist_cap + (size_t) g;
        f.gist_inv_norm[gidx] = rsqrtf(fmaxf(norm_sq, 1.0e-12f));
        f.gist_cost_bias[gidx] = 0.15f * log1pf(__ldg(f.mass + gmeta)) + 0.05f * __ldg(f.activity + gmeta);
    }
}

// Step B1: 4-Bridge SMEM-Tiled __dp4a Cosine + Cost Search (128 CTAs = 100% RTX 4090 SMs!)
// Grid: (ceil(drain_count / 4), n_kv), Block: 128 (4 warps = 4 bridge tokens sharing each 8-gist SMEM tile!)
template <bool IS_FP16>
__global__ void sgf_absorb_search_kernel(SgfFieldDevice f) {
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.y;
    const int b0 = blockIdx.x * 4;
    const int b = b0 + warp_id;

    const SgfControl c = *f.ctrl;
    const int n_merge = c.n_bridge;
    const int n_gist = c.n_gist;
    if (h >= f.lay.n_head_kv || n_merge <= 0 || n_gist <= 0 || b0 >= n_merge) return;

    const bool active_b = (b < n_merge);
    const size_t h_meta = (size_t) h * (size_t) f.lay.total_cap;
    const size_t h_gidx = (size_t) h * (size_t) f.lay.gist_cap;
    const float inv_total = 1.0f / fmaxf((float) c.total_seen, 1.0f);
    const int g_lo = lane >> 4;
    const int g_hi = 2 + g_lo;

    // Hold this warp's bridge vector in registers
    float p_b = 0.0f;
    float inv_nb = 1.0f;
    uint32_t kb_w0 = 0, kb_w1 = 0;
    float sb_lo = 0.0f, sb_hi = 0.0f;
    float4 kb_lo = make_float4(0, 0, 0, 0), kb_hi = make_float4(0, 0, 0, 0);

    if (active_b) {
        const int b_slot = f.lay.off_bridge + b;
        p_b = __ldg(f.rep_pos + h_meta + (size_t) b_slot);
        if constexpr (IS_FP16) {
            warp_load_vec<true>(f, false, h, b_slot, lane, kb_lo, kb_hi);
            const float nsq = warp_sum(quad_dot(kb_lo, kb_hi, kb_lo, kb_hi));
            inv_nb = rsqrtf(fmaxf(nsq, 1.0e-12f));
        } else {
            const size_t row = h_meta + (size_t) b_slot;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(f.k_q + row * kHD);
            const uint16_t* sc = f.k_scale + row * kNGroups;
            kb_w0 = __ldg(src + lane);
            kb_w1 = __ldg(src + 32 + lane);
            sb_lo = __half2float(__ushort_as_half(__ldg(sc + g_lo)));
            sb_hi = __half2float(__ushort_as_half(__ldg(sc + g_hi)));
            const int d0 = __dp4a((int) kb_w0, (int) kb_w0, 0);
            const int d1 = __dp4a((int) kb_w1, (int) kb_w1, 0);
            const float nsq = warp_sum((float) d0 * (sb_lo * sb_lo) + (float) d1 * (sb_hi * sb_hi));
            inv_nb = rsqrtf(fmaxf(nsq, 1.0e-12f));
        }
    }

    // SMEM tile of 8 gist slots shared across all 8 warps (8x memory traffic reduction!)
    constexpr int kGT = 8;
    __shared__ uint32_t sh_gw0[kGT][32];
    __shared__ uint32_t sh_gw1[kGT][32];
    __shared__ float sh_gsc[kGT][4];
    __shared__ float4 sh_glo[IS_FP16 ? kGT : 1][IS_FP16 ? 32 : 1];
    __shared__ float4 sh_ghi[IS_FP16 ? kGT : 1][IS_FP16 ? 32 : 1];
    __shared__ float sh_ginvn[kGT];
    __shared__ float sh_gbias[kGT];
    __shared__ float sh_grep[kGT];

    float best_cost = 1.0e30f;
    int best_g = 0;

    for (int g_tile = 0; g_tile < n_gist; g_tile += kGT) {
        const int gn = (g_tile + kGT <= n_gist) ? kGT : (n_gist - g_tile);
        for (int s = warp_id; s < gn; s += 4) {
            const int g = g_tile + s;
            const int g_slot = f.lay.off_gist + g;
            const size_t row = h_meta + (size_t) g_slot;
            if constexpr (IS_FP16) {
                float4 glo, ghi;
                warp_load_vec<true>(f, false, h, g_slot, lane, glo, ghi);
                sh_glo[s][lane] = glo;
                sh_ghi[s][lane] = ghi;
            } else {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(f.k_q + row * kHD);
                sh_gw0[s][lane] = __ldg(src + lane);
                sh_gw1[s][lane] = __ldg(src + 32 + lane);
                if (lane < 4) {
                    sh_gsc[s][lane] = __half2float(__ushort_as_half(__ldg(f.k_scale + row * kNGroups + lane)));
                }
            }
            if (lane == 0) {
                sh_ginvn[s] = __ldg(f.gist_inv_norm + h_gidx + (size_t) g);
                sh_gbias[s] = __ldg(f.gist_cost_bias + h_gidx + (size_t) g);
                sh_grep[s] = __ldg(f.rep_pos + row);
            }
        }
        __syncthreads();

        if (active_b) {
            for (int j = 0; j < gn; ++j) {
                float dot;
                if constexpr (IS_FP16) {
                    dot = warp_sum(quad_dot(kb_lo, kb_hi, sh_glo[j][lane], sh_ghi[j][lane]));
                } else {
                    const int d0 = __dp4a((int) kb_w0, (int) sh_gw0[j][lane], 0);
                    const int d1 = __dp4a((int) kb_w1, (int) sh_gw1[j][lane], 0);
                    dot = warp_sum((float) d0 * (sb_lo * sh_gsc[j][g_lo]) +
                                   (float) d1 * (sb_hi * sh_gsc[j][g_hi]));
                }
                const float cos_sim = dot * inv_nb * sh_ginvn[j];
                const float age_gap = fminf(fabsf(p_b - sh_grep[j]) * inv_total, 1.0f);
                const float cost = (1.0f - cos_sim) + sh_gbias[j] + 0.05f * age_gap;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_g = g_tile + j;
                }
            }
        }
        __syncthreads();
    }

    if (active_b && lane == 0) {
        f.best_gist[(size_t) h * (size_t) f.lay.bridge_cap + (size_t) b] = best_g;
        atomicAdd(f.gist_hits + h_gidx + (size_t) best_g, 1);
    }
}

// Step C: Exact Race-Free FP32 Mass-Weighted Centroid Merge into gist[g]
// Grid: (gist_cap, n_kv), Block: 64 (warp 0 = K, warp 1 = V)
template <bool IS_FP16>
__global__ void sgf_absorb_merge_kernel(SgfFieldDevice f) {
    const int g = blockIdx.x;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0 = K, 1 = V
    const int lane = threadIdx.x & 31;

    const SgfControl c = *f.ctrl;
    const int n_merge = c.n_bridge;
    if (n_merge <= 0 || g >= c.n_gist || h >= f.lay.n_head_kv) return;

    const size_t hit_idx = (size_t) h * (size_t) f.lay.gist_cap + (size_t) g;
    const int hits = f.gist_hits[hit_idx];
    if (hits == 0) {
        if (warp == 0 && lane == 0) {
            const size_t gmeta = (size_t) h * (size_t) f.lay.total_cap + (size_t) (f.lay.off_gist + g);
            f.activity[gmeta] *= 0.98f;
        }
        return;
    }

    const int g_slot = f.lay.off_gist + g;
    const size_t h_meta = (size_t) h * (size_t) f.lay.total_cap;
    const size_t gmeta = h_meta + (size_t) g_slot;

    float m_tot = f.mass[gmeta];
    float p_acc = m_tot * f.rep_pos[gmeta];

    float4 alo, ahi;
    warp_load_vec<IS_FP16>(f, warp == 1, h, g_slot, lane, alo, ahi);
    alo.x *= m_tot; alo.y *= m_tot; alo.z *= m_tot; alo.w *= m_tot;
    ahi.x *= m_tot; ahi.y *= m_tot; ahi.z *= m_tot; ahi.w *= m_tot;

    const int32_t* bg = f.best_gist + (size_t) h * (size_t) f.lay.bridge_cap;
    for (int b = 0; b < n_merge; ++b) {
        if (__ldg(bg + b) != g) continue;
        const int b_slot = f.lay.off_bridge + b;
        const size_t bmeta = h_meta + (size_t) b_slot;
        const float mb = __ldg(f.mass + bmeta);
        float4 blo, bhi;
        warp_load_vec<IS_FP16>(f, warp == 1, h, b_slot, lane, blo, bhi);
        alo.x = fmaf(mb, blo.x, alo.x); alo.y = fmaf(mb, blo.y, alo.y);
        alo.z = fmaf(mb, blo.z, alo.z); alo.w = fmaf(mb, blo.w, alo.w);
        ahi.x = fmaf(mb, bhi.x, ahi.x); ahi.y = fmaf(mb, bhi.y, ahi.y);
        ahi.z = fmaf(mb, bhi.z, ahi.z); ahi.w = fmaf(mb, bhi.w, ahi.w);
        m_tot += mb;
        p_acc = fmaf(mb, __ldg(f.rep_pos + bmeta), p_acc);
    }

    const float inv_m = 1.0f / fmaxf(m_tot, 1.0e-8f);
    alo.x *= inv_m; alo.y *= inv_m; alo.z *= inv_m; alo.w *= inv_m;
    ahi.x *= inv_m; ahi.y *= inv_m; ahi.z *= inv_m; ahi.w *= inv_m;
    warp_store_vec<IS_FP16>(f, warp == 1, h, g_slot, lane, alo, ahi);

    if (warp == 0 && lane == 0) {
        f.mass[gmeta] = m_tot;
        f.log_bias[gmeta] = compute_gist_log_bias(m_tot, c, f.lay.anchor_cap);
        f.rep_pos[gmeta] = p_acc * inv_m;
        f.activity[gmeta] *= 0.90f;
        f.gist_hits[hit_idx] = 0;
    }
}

// Step D: GPU Bitonic Sort + Integer Minimum-Spacing Spread for Composed RoPE Frame
// Grid: (n_kv), Block: 512 (handles gist_cap <= 2048 in 16 KiB SMEM!)
__global__ void sgf_recompute_frame_pos_kernel(SgfFieldDevice f, float max_bias, float abs_override) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= f.lay.n_head_kv) return;

    const SgfControl c = *f.ctrl;
    const int n_anchor = c.n_anchor;
    int n_gist = c.n_gist;
    if (n_gist > 2048) n_gist = 2048;
    const int n_recalled = c.n_recalled;
    const int n_window = c.n_window;
    const int win_head = c.win_head;
    const size_t h_meta = (size_t) h * (size_t) f.lay.total_cap;

    int S_gist = 0;
    if (n_gist > 0) {
        int64_t comp_span = c.total_seen - (int64_t) n_anchor - (int64_t) n_window;
        if (comp_span < (int64_t) n_gist) comp_span = n_gist;
        constexpr int kMaxGistSpan = 4096;
        S_gist = (comp_span > kMaxGistSpan) ? kMaxGistSpan : (int) comp_span;
        if (S_gist < n_gist) S_gist = n_gist;
    }

    if (n_gist > 0) {
        constexpr int kSortN = 2048;
        __shared__ float sh_pos[kSortN];
        __shared__ int32_t sh_idx[kSortN];

        for (int i = tid; i < kSortN; i += blockDim.x) {
            if (i < n_gist) {
                sh_pos[i] = f.rep_pos[h_meta + (size_t) (f.lay.off_gist + i)];
                sh_idx[i] = i;
            } else {
                sh_pos[i] = 1.0e30f;
                sh_idx[i] = i;
            }
        }
        __syncthreads();

        for (int k = 2; k <= kSortN; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < kSortN; i += blockDim.x) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool asc = ((i & k) == 0);
                        const float pi = sh_pos[i];
                        const float pj = sh_pos[ixj];
                        const int ii = sh_idx[i];
                        const int ij = sh_idx[ixj];
                        const bool do_swap = asc ? (pi > pj || (pi == pj && ii > ij))
                                                 : (pi < pj || (pi == pj && ii < ij));
                        if (do_swap) {
                            sh_pos[i] = pj;
                            sh_pos[ixj] = pi;
                            sh_idx[i] = ij;
                            sh_idx[ixj] = ii;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            const float p_min = sh_pos[0];
            const float p_max = sh_pos[n_gist - 1];
            const float denom = p_max - p_min;
            const float span_m1 = (float) (S_gist - 1);
            for (int r = 0; r < n_gist; ++r) {
                const float raw = (denom > 1.0e-6f) ? ((sh_pos[r] - p_min) / denom) * span_m1 : (float) r;
                float x = floorf(raw);
                if (r == 0) {
                    if (x < 0.0f) x = 0.0f;
                } else {
                    const float min_next = sh_pos[r - 1] + 1.0f;
                    if (x < min_next) x = min_next;
                }
                sh_pos[r] = x;
            }
            if (sh_pos[n_gist - 1] > span_m1) sh_pos[n_gist - 1] = span_m1;
            for (int r = n_gist - 2; r >= 0; --r) {
                const float max_prev = sh_pos[r + 1] - 1.0f;
                if (sh_pos[r] > max_prev) sh_pos[r] = max_prev;
            }
        }
        __syncthreads();

        for (int r = tid; r < n_gist; r += blockDim.x) {
            const int g_slot = f.lay.off_gist + sh_idx[r];
            const size_t gmeta = h_meta + (size_t) g_slot;
            f.frame_pos[gmeta] = (float) n_anchor + sh_pos[r];
            f.log_bias[gmeta] = compute_gist_log_bias(f.mass[gmeta], c, f.lay.anchor_cap);
        }
    }

    const float fg_end = (float) (n_anchor + S_gist);
    const float frec_start = fg_end;
    const float fwin_start = frec_start + (float) n_recalled;
    const float rec_bias = compute_recalled_log_bias(c, n_recalled, max_bias, abs_override, f.lay.anchor_cap);

    for (int r = tid; r < n_recalled; r += blockDim.x) {
        const size_t rmeta = h_meta + (size_t) (f.lay.off_recalled + r);
        f.frame_pos[rmeta] = frec_start + (float) r;
        f.log_bias[rmeta] = rec_bias;
    }
    for (int w = tid; w < n_window; w += blockDim.x) {
        int ring = win_head + w;
        if (ring >= f.lay.window_cap) ring -= f.lay.window_cap;
        f.frame_pos[h_meta + (size_t) (f.lay.off_window + ring)] = fwin_start + (float) w;
    }

    if (h == 0 && tid == 0) {
        f.ctrl->frame_gist_end = fg_end;
        f.ctrl->frame_recalled_start = frec_start;
        f.ctrl->frame_win_start = fwin_start;
        f.ctrl->n_bridge = 0;
    }
}

// ============================================================================
// Kernel 6: sm_89 FP16 Tensor Core FlashAttention SGF Prefill Kernel
// Grid: ((n_tok + 3) / 4, n_kv), Block: 128 (4 warps: 2 row-groups x 2 dim-halves)
// Each block processes BQ=4 tokens x G=8 heads = 32 query rows per 16-slot KV tile!
// Static SMEM: sh_q[32][264] + sh_k[16][264] + sh_vt[256][24] + sh_bias[16] = 36.8 KiB
// ============================================================================

template <bool IS_FP16>
__global__ void sgf_prefill_attn_kernel(SgfFieldDevice f, const float* __restrict__ q_pre,
                                        const float* __restrict__ k_pre, const float* __restrict__ v_cur,
                                        int n_tok, float* __restrict__ attn_out) {
    const int t0 = blockIdx.x * 4;
    const int h = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;     // 0..31

    const int n_q = f.lay.n_head_q;
    const int n_kv = f.lay.n_head_kv;
    const int G = n_q / n_kv;              // 8 for q4_lite
    if (t0 >= n_tok || h >= n_kv || G != 8) return;

    const SgfControl c = *f.ctrl;
    const int n_committed = c.n_anchor + c.n_gist + c.n_recalled + c.n_window;

    __shared__ uint16_t sh_q[32][264];
    __shared__ uint16_t sh_k[16][264];
    __shared__ uint16_t sh_vt[256][24];
    __shared__ float sh_bias[16];

    // Step 0: Cooperatively load, NEOX-rotate, and store 32 query rows (4 tokens x 8 GQA heads) into sh_q
    for (int row = warp_id; row < 32; row += 4) {
        const int lt = row >> 3;  // 0..3
        const int gh = row & 7;   // 0..7
        const int tok = t0 + lt;
        uint2* qdst = reinterpret_cast<uint2*>(&sh_q[row][0]);
        if (tok < n_tok) {
            const float4* qp = reinterpret_cast<const float4*>(
                q_pre + ((size_t) tok * (size_t) n_q + (size_t) (h * 8 + gh)) * kHD);
            float4 qlo = qp[lane];
            float4 qhi = qp[32 + lane];
            const int pos_q = clamp_frame_pos(c.frame_win_start + (float) (c.n_window + tok), f.max_frame_pos);
            apply_neox_rot_quad(qlo, pos_q, lane, f.cos_tab, f.sin_tab);
            qdst[lane] = pack_f4_to_h4(qlo);
            qdst[32 + lane] = pack_f4_to_h4(qhi);
        } else {
            qdst[lane] = make_uint2(0u, 0u);
            qdst[32 + lane] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // Warp partition: rg in {0,1} owns 16 rows (2 tokens x 8 heads), dg in {0,1} owns 128 output dims
    const int rg = warp_id & 1;
    const int dg = warp_id >> 1;
    const int gid = lane >> 2;             // 0..7 -> GQA head within token!
    const int tid4 = lane & 3;             // 0..3 -> column pair within 8-col MMA tile
    const int row0 = rg * 16 + gid;        // token (t0 + rg*2), head gid
    const int row1 = row0 + 8;             // token (t0 + rg*2 + 1), head gid
    const int my_tok0 = t0 + rg * 2;
    const int my_tok1 = my_tok0 + 1;
    const int d_base = dg * 128;

    float m0 = kNegInf, l0 = 0.0f;
    float m1 = kNegInf, l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int col0 = 2 * tid4;
    const int col1 = col0 + 1;
    const int col2 = 8 + col0;
    const int col3 = col2 + 1;

    auto mma_tile_step = [&](int tile_n, bool is_causal, int tile_start_tok) {
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[row0][k0 + col0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[row1][k0 + col0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[row0][k0 + col2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[row1][k0 + col2]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh_k[gid][k0 + col0]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh_k[gid][k0 + col2]);
            mma_m16n8k16_f32(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh_k[8 + gid][k0 + col0]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh_k[8 + gid][k0 + col2]);
            mma_m16n8k16_f32(s1[0], s1[1], s1[2], s1[3], a0, a1, a2, a3, b10, b11);
        }

        // Apply attention scale, precomputed mass bias, tile bound, and causal mask
        auto mask_score = [&](float raw, int col, int my_tok) -> float {
            if (col >= tile_n) return kNegInf;
            if (is_causal && (tile_start_tok + col > my_tok)) return kNegInf;
            return fmaf(raw, kAttnScale, sh_bias[col]);
        };

        const float r00 = mask_score(s0[0], col0, my_tok0);
        const float r01 = mask_score(s0[1], col1, my_tok0);
        const float r02 = mask_score(s1[0], col2, my_tok0);
        const float r03 = mask_score(s1[1], col3, my_tok0);

        const float r10 = mask_score(s0[2], col0, my_tok1);
        const float r11 = mask_score(s0[3], col1, my_tok1);
        const float r12 = mask_score(s1[2], col2, my_tok1);
        const float r13 = mask_score(s1[3], col3, my_tok1);

        // Online softmax row0 (4-thread butterfly max/sum over tid4 in 0..3)
        float rm0 = fmaxf(fmaxf(r00, r01), fmaxf(r02, r03));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        float al0 = 1.0f;
        float p00 = 0.0f, p01 = 0.0f, p02 = 0.0f, p03 = 0.0f;
        if (rm0 > kNegInf * 0.5f) {
            const float mn0 = fmaxf(m0, rm0);
            al0 = (m0 > kNegInf * 0.5f) ? __expf(m0 - mn0) : 0.0f;
            p00 = (r00 > kNegInf * 0.5f) ? __expf(r00 - mn0) : 0.0f;
            p01 = (r01 > kNegInf * 0.5f) ? __expf(r01 - mn0) : 0.0f;
            p02 = (r02 > kNegInf * 0.5f) ? __expf(r02 - mn0) : 0.0f;
            p03 = (r03 > kNegInf * 0.5f) ? __expf(r03 - mn0) : 0.0f;
            float ps0 = p00 + p01 + p02 + p03;
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
            l0 = fmaf(l0, al0, ps0);
            m0 = mn0;
        }

        // Online softmax row1
        float rm1 = fmaxf(fmaxf(r10, r11), fmaxf(r12, r13));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        float al1 = 1.0f;
        float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (rm1 > kNegInf * 0.5f) {
            const float mn1 = fmaxf(m1, rm1);
            al1 = (m1 > kNegInf * 0.5f) ? __expf(m1 - mn1) : 0.0f;
            p10 = (r10 > kNegInf * 0.5f) ? __expf(r10 - mn1) : 0.0f;
            p11 = (r11 > kNegInf * 0.5f) ? __expf(r11 - mn1) : 0.0f;
            p12 = (r12 > kNegInf * 0.5f) ? __expf(r12 - mn1) : 0.0f;
            p13 = (r13 > kNegInf * 0.5f) ? __expf(r13 - mn1) : 0.0f;
            float ps1 = p10 + p11 + p12 + p13;
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
            l1 = fmaf(l1, al1, ps1);
            m1 = mn1;
        }

        // Direct register-to-MMA P -> PV (zero SMEM round-trip for P!)
        const uint32_t pa0 = pack_h2(p00, p01);
        const uint32_t pa1 = pack_h2(p10, p11);
        const uint32_t pa2 = pack_h2(p02, p03);
        const uint32_t pa3 = pack_h2(p12, p13);

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o[nt][0] *= al0; o[nt][1] *= al0;
            o[nt][2] *= al1; o[nt][3] *= al1;
            const int d_row = d_base + nt * 8 + gid;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sh_vt[d_row][col0]);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sh_vt[d_row][col2]);
            mma_m16n8k16_f32(o[nt][0], o[nt][1], o[nt][2], o[nt][3], pa0, pa1, pa2, pa3, vb0, vb1);
        }
    };

    const size_t h_meta = (size_t) h * (size_t) f.lay.total_cap;
    const int d0 = lane * 4;
    const int d1 = 128 + lane * 4;

    // Phase 1: Attend over all committed field slots [anchor | gist | recalled | window] in BN=16 tiles
    for (int tile_start = 0; tile_start < n_committed; tile_start += 16) {
        const int tile_n = (tile_start + 16 <= n_committed) ? 16 : (n_committed - tile_start);
        for (int s = warp_id; s < 16; s += 4) {
            uint2* kdst = reinterpret_cast<uint2*>(&sh_k[s][0]);
            if (s < tile_n) {
                int region = 0, local = 0;
                const int phys = map_dense_slot(f.lay, c.n_anchor, c.n_gist, c.n_recalled, c.n_window,
                                                c.win_head, tile_start + s, region, local);
                const size_t midx = h_meta + (size_t) phys;
                const int k_pos = clamp_frame_pos(__ldg(f.frame_pos + midx), f.max_frame_pos);
                float4 klo, khi;
                warp_load_vec<IS_FP16>(f, false, h, phys, lane, klo, khi);
                apply_neox_rot_quad(klo, k_pos, lane, f.cos_tab, f.sin_tab);
                kdst[lane] = pack_f4_to_h4(klo);
                kdst[32 + lane] = pack_f4_to_h4(khi);

                if constexpr (IS_FP16) {
                    const size_t vrow = h_meta + (size_t) phys;
                    const uint2* vsrc = reinterpret_cast<const uint2*>(f.v_f16 + vrow * kHD);
                    const uint2 u0 = __ldg(vsrc + lane);
                    const uint2 u1 = __ldg(vsrc + 32 + lane);
                    sh_vt[d0 + 0][s] = (uint16_t) (u0.x & 0xffffu); sh_vt[d0 + 1][s] = (uint16_t) (u0.x >> 16);
                    sh_vt[d0 + 2][s] = (uint16_t) (u0.y & 0xffffu); sh_vt[d0 + 3][s] = (uint16_t) (u0.y >> 16);
                    sh_vt[d1 + 0][s] = (uint16_t) (u1.x & 0xffffu); sh_vt[d1 + 1][s] = (uint16_t) (u1.x >> 16);
                    sh_vt[d1 + 2][s] = (uint16_t) (u1.y & 0xffffu); sh_vt[d1 + 3][s] = (uint16_t) (u1.y >> 16);
                } else {
                    float4 vlo, vhi;
                    warp_load_vec<false>(f, true, h, phys, lane, vlo, vhi);
                    const uint2 u0 = pack_f4_to_h4(vlo);
                    const uint2 u1 = pack_f4_to_h4(vhi);
                    sh_vt[d0 + 0][s] = (uint16_t) (u0.x & 0xffffu); sh_vt[d0 + 1][s] = (uint16_t) (u0.x >> 16);
                    sh_vt[d0 + 2][s] = (uint16_t) (u0.y & 0xffffu); sh_vt[d0 + 3][s] = (uint16_t) (u0.y >> 16);
                    sh_vt[d1 + 0][s] = (uint16_t) (u1.x & 0xffffu); sh_vt[d1 + 1][s] = (uint16_t) (u1.x >> 16);
                    sh_vt[d1 + 2][s] = (uint16_t) (u1.y & 0xffffu); sh_vt[d1 + 3][s] = (uint16_t) (u1.y >> 16);
                }
                if (lane == 0) sh_bias[s] = __ldg(f.log_bias + midx);
            } else {
                kdst[lane] = make_uint2(0u, 0u);
                kdst[32 + lane] = make_uint2(0u, 0u);
                sh_vt[d0 + 0][s] = 0; sh_vt[d0 + 1][s] = 0; sh_vt[d0 + 2][s] = 0; sh_vt[d0 + 3][s] = 0;
                sh_vt[d1 + 0][s] = 0; sh_vt[d1 + 1][s] = 0; sh_vt[d1 + 2][s] = 0; sh_vt[d1 + 3][s] = 0;
                if (lane == 0) sh_bias[s] = 0.0f;
            }
        }
        __syncthreads();
        mma_tile_step(tile_n, false, 0);
        __syncthreads();
    }

    // Phase 2: Causal intra-sub-chunk tokens j in [0, min(t0 + 4, n_tok))
    const int n_intra = (t0 + 4 < n_tok) ? (t0 + 4) : n_tok;
    for (int tile_start = 0; tile_start < n_intra; tile_start += 16) {
        const int tile_n = (tile_start + 16 <= n_intra) ? 16 : (n_intra - tile_start);
        for (int s = warp_id; s < 16; s += 4) {
            uint2* kdst = reinterpret_cast<uint2*>(&sh_k[s][0]);
            if (s < tile_n) {
                const int j_tok = tile_start + s;
                const size_t kv_off = ((size_t) j_tok * (size_t) n_kv + (size_t) h) * kHD;
                const float4* kp = reinterpret_cast<const float4*>(k_pre + kv_off);
                const float4* vp = reinterpret_cast<const float4*>(v_cur + kv_off);
                float4 klo = kp[lane], khi = kp[32 + lane];
                const int k_pos = clamp_frame_pos(c.frame_win_start + (float) (c.n_window + j_tok), f.max_frame_pos);
                apply_neox_rot_quad(klo, k_pos, lane, f.cos_tab, f.sin_tab);
                kdst[lane] = pack_f4_to_h4(klo);
                kdst[32 + lane] = pack_f4_to_h4(khi);

                const uint2 u0 = pack_f4_to_h4(vp[lane]);
                const uint2 u1 = pack_f4_to_h4(vp[32 + lane]);
                sh_vt[d0 + 0][s] = (uint16_t) (u0.x & 0xffffu); sh_vt[d0 + 1][s] = (uint16_t) (u0.x >> 16);
                sh_vt[d0 + 2][s] = (uint16_t) (u0.y & 0xffffu); sh_vt[d0 + 3][s] = (uint16_t) (u0.y >> 16);
                sh_vt[d1 + 0][s] = (uint16_t) (u1.x & 0xffffu); sh_vt[d1 + 1][s] = (uint16_t) (u1.x >> 16);
                sh_vt[d1 + 2][s] = (uint16_t) (u1.y & 0xffffu); sh_vt[d1 + 3][s] = (uint16_t) (u1.y >> 16);
                if (lane == 0) sh_bias[s] = 0.0f;
            } else {
                kdst[lane] = make_uint2(0u, 0u);
                kdst[32 + lane] = make_uint2(0u, 0u);
                sh_vt[d0 + 0][s] = 0; sh_vt[d0 + 1][s] = 0; sh_vt[d0 + 2][s] = 0; sh_vt[d0 + 3][s] = 0;
                sh_vt[d1 + 0][s] = 0; sh_vt[d1 + 1][s] = 0; sh_vt[d1 + 2][s] = 0; sh_vt[d1 + 3][s] = 0;
                if (lane == 0) sh_bias[s] = 0.0f;
            }
        }
        __syncthreads();
        mma_tile_step(tile_n, true, tile_start);
        __syncthreads();
    }

    // Write normalized FP32 outputs (coalesced float2 stores)
    if (my_tok0 < n_tok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float* out0 = attn_out + ((size_t) my_tok0 * (size_t) n_q + (size_t) (h * 8 + gid)) * kHD + d_base;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(out0 + nt * 8 + col0) = make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
        }
    }
    if (my_tok1 < n_tok) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out1 = attn_out + ((size_t) my_tok1 * (size_t) n_q + (size_t) (h * 8 + gid)) * kHD + d_base;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(out1 + nt * 8 + col0) = make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
        }
    }
}

// ============================================================================
// Kernel 7: Prefill Append (n_tok <= window_cap tokens -> anchor / window)
// Grid: (n_tok, n_kv), Block: 64 (warp 0 = K, warp 1 = V)
// ============================================================================

template <bool IS_FP16>
__global__ void sgf_prefill_append_kernel(SgfFieldDevice f, const float* __restrict__ k_pre,
                                          const float* __restrict__ v_cur, int n_tok, int64_t pos0) {
    const int j = blockIdx.x;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (j >= n_tok || h >= f.lay.n_head_kv) return;

    const SgfControl c = *f.ctrl;
    const int anchor_room = f.lay.anchor_cap - c.n_anchor;
    const int to_anchor = (n_tok < anchor_room) ? n_tok : anchor_room;

    int dst_slot = 0;
    float fpos = 0.0f;
    if (j < to_anchor) {
        dst_slot = f.lay.off_anchor + c.n_anchor + j;
        fpos = (float) (c.n_anchor + j);
    } else {
        const int w_off = j - to_anchor;
        const float base_win_pos = (c.n_gist == 0 && c.n_recalled == 0)
                                       ? (float) (c.n_anchor + to_anchor)
                                       : c.frame_win_start;
        int ring = c.win_head + c.n_window + w_off;
        if (ring >= f.lay.window_cap) ring -= f.lay.window_cap;
        dst_slot = f.lay.off_window + ring;
        fpos = base_win_pos + (float) (c.n_window + w_off);
    }

    const size_t src_off = ((size_t) j * (size_t) f.lay.n_head_kv + (size_t) h) * kHD;
    const float4* src4 = reinterpret_cast<const float4*>((warp == 0 ? k_pre : v_cur) + src_off);
    warp_store_vec<IS_FP16>(f, warp == 1, h, dst_slot, lane, src4[lane], src4[32 + lane]);

    if (warp == 0 && lane == 0) {
        const size_t dmeta = (size_t) h * (size_t) f.lay.total_cap + (size_t) dst_slot;
        f.mass[dmeta] = 1.0f;
        f.log_bias[dmeta] = 0.0f;
        f.rep_pos[dmeta] = (float) (pos0 + (int64_t) j);
        f.frame_pos[dmeta] = fpos;
        f.activity[dmeta] = 0.0f;
        f.valid[dmeta] = 1;
    }
}

__global__ void sgf_prefill_append_ctrl_kernel(SgfFieldDevice f, int n_tok) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        SgfControl* c = f.ctrl;
        const int anchor_room = f.lay.anchor_cap - c->n_anchor;
        const int to_anchor = (n_tok < anchor_room) ? n_tok : anchor_room;
        const int to_window = n_tok - to_anchor;
        c->n_anchor += to_anchor;
        c->n_window += to_window;
        c->total_seen += (int64_t) n_tok;
        if (c->n_gist == 0 && c->n_recalled == 0) {
            c->frame_gist_end = (float) c->n_anchor;
            c->frame_recalled_start = (float) c->n_anchor;
            c->frame_win_start = (float) c->n_anchor;
        }
    }
}

// ============================================================================
// Kernel 8: Non-Mutating Orbital Memory KV Rehydration & [recalled] Control
// ============================================================================

template <bool IS_FP16>
__global__ void sgf_rehydrate_write_kernel(SgfFieldDevice f, const float* __restrict__ k_pre,
                                           const float* __restrict__ v_cur,
                                           const uint8_t* __restrict__ d_keep_mask,
                                           const int32_t* __restrict__ d_rec_dst,
                                           const int64_t* __restrict__ d_orig_pos, int n_tok) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= n_tok || h >= f.lay.n_head_kv) return;
    if (d_keep_mask[t] == 0) return;

    const int rec_idx = d_rec_dst[t];
    if (rec_idx < 0 || rec_idx >= f.lay.recalled_cap) return;
    const int dst_slot = f.lay.off_recalled + rec_idx;

    const size_t src_off = ((size_t) t * (size_t) f.lay.n_head_kv + (size_t) h) * kHD;
    const float4* src4 = reinterpret_cast<const float4*>((warp == 0 ? k_pre : v_cur) + src_off);
    warp_store_vec<IS_FP16>(f, warp == 1, h, dst_slot, lane, src4[lane], src4[32 + lane]);

    if (warp == 0 && lane == 0) {
        const size_t dmeta = (size_t) h * (size_t) f.lay.total_cap + (size_t) dst_slot;
        f.mass[dmeta] = 1.0f;
        f.log_bias[dmeta] = 0.0f;
        f.rep_pos[dmeta] = (float) d_orig_pos[t];
        f.frame_pos[dmeta] = f.ctrl->frame_recalled_start + (float) rec_idx;
        f.activity[dmeta] = 0.0f;
        f.valid[dmeta] = 1;
    }
}

// Rehydration Attention: token t attends ONLY to [anchor[0..sink_n-1]] + causal tokens j <= t in the SAME span.
// Grid: (n_tok, n_kv), Block: 256 (8 warps = 8 GQA query heads)
template <bool IS_FP16>
__global__ void sgf_rehydrate_attn_kernel(SgfFieldDevice f, const float* __restrict__ q_pre,
                                          const float* __restrict__ k_pre, const float* __restrict__ v_cur,
                                          const int32_t* __restrict__ d_span_id,
                                          const int32_t* __restrict__ d_span_pos,
                                          int n_tok, int sink_cap, float* __restrict__ attn_out) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n_q = f.lay.n_head_q;
    const int n_kv = f.lay.n_head_kv;
    const int G = n_q / n_kv;
    if (t >= n_tok || h >= n_kv || warp_id >= G) return;

    const SgfControl c = *f.ctrl;
    const int n_anchor = c.n_anchor;
    const int sink_n = (sink_cap > 0 && n_anchor > sink_cap) ? sink_cap : n_anchor;
    const int qh = h * G + warp_id;
    const int my_span = d_span_id[t];
    const int my_spos = d_span_pos[t];

    const float4* qp = reinterpret_cast<const float4*>(q_pre + ((size_t) t * (size_t) n_q + (size_t) qh) * kHD);
    float4 qlo = qp[lane], qhi = qp[32 + lane];
    const int pos_q = clamp_frame_pos((float) (sink_n + my_spos), f.max_frame_pos);
    apply_neox_rot_quad(qlo, pos_q, lane, f.cos_tab, f.sin_tab);

    float m_i = kNegInf, l_i = 0.0f;
    float4 olo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ohi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    __shared__ float4 sh_k4[kTileS][64];
    __shared__ float4 sh_v4[kTileS][64];
    __shared__ int sh_span_lo;

    if (threadIdx.x == 0) {
        int lo = t;
        while (lo > 0 && d_span_id[lo - 1] == my_span) --lo;
        sh_span_lo = lo;
    }
    __syncthreads();
    const int span_lo = sh_span_lo;

    // 1. Attend to [anchor] attention sink prefix (positions 0 .. sink_n - 1)
    for (int tile_start = 0; tile_start < sink_n; tile_start += kTileS) {
        const int tile_n = (tile_start + kTileS <= sink_n) ? kTileS : (sink_n - tile_start);
        if (warp_id < tile_n) {
            const int phys = f.lay.off_anchor + tile_start + warp_id;
            const int k_pos = clamp_frame_pos((float) (tile_start + warp_id), f.max_frame_pos);
            float4 klo, khi, vlo, vhi;
            warp_load_vec<IS_FP16>(f, false, h, phys, lane, klo, khi);
            apply_neox_rot_quad(klo, k_pos, lane, f.cos_tab, f.sin_tab);
            sh_k4[warp_id][lane] = klo;
            sh_k4[warp_id][32 + lane] = khi;

            warp_load_vec<IS_FP16>(f, true, h, phys, lane, vlo, vhi);
            sh_v4[warp_id][lane] = vlo;
            sh_v4[warp_id][32 + lane] = vhi;
        }
        __syncthreads();

        for (int j = 0; j < tile_n; ++j) {
            const float dot = warp_sum(quad_dot(qlo, qhi, sh_k4[j][lane], sh_k4[j][32 + lane]));
            const float sc = dot * kAttnScale;
            const float mn = fmaxf(m_i, sc);
            const float al = (m_i > kNegInf * 0.5f) ? __expf(m_i - mn) : 0.0f;
            const float p = __expf(sc - mn);
            l_i = fmaf(l_i, al, p);
            m_i = mn;
            const float4 svlo = sh_v4[j][lane];
            const float4 svhi = sh_v4[j][32 + lane];
            olo.x = fmaf(olo.x, al, p * svlo.x); olo.y = fmaf(olo.y, al, p * svlo.y);
            olo.z = fmaf(olo.z, al, p * svlo.z); olo.w = fmaf(olo.w, al, p * svlo.w);
            ohi.x = fmaf(ohi.x, al, p * svhi.x); ohi.y = fmaf(ohi.y, al, p * svhi.y);
            ohi.z = fmaf(ohi.z, al, p * svhi.z); ohi.w = fmaf(ohi.w, al, p * svhi.w);
        }
        __syncthreads();
    }

    // 2. Attend causally to [span_lo .. t] within the same rehydration span
    for (int tile_start = span_lo; tile_start <= t; tile_start += kTileS) {
        const int tile_n = (tile_start + kTileS <= t + 1) ? kTileS : (t + 1 - tile_start);
        if (warp_id < tile_n) {
            const int j_tok = tile_start + warp_id;
            const size_t kv_off = ((size_t) j_tok * (size_t) n_kv + (size_t) h) * kHD;
            const float4* kp = reinterpret_cast<const float4*>(k_pre + kv_off);
            const float4* vp = reinterpret_cast<const float4*>(v_cur + kv_off);
            float4 klo = kp[lane], khi = kp[32 + lane];
            const int k_pos = clamp_frame_pos((float) (sink_n + d_span_pos[j_tok]), f.max_frame_pos);
            apply_neox_rot_quad(klo, k_pos, lane, f.cos_tab, f.sin_tab);
            sh_k4[warp_id][lane] = klo;
            sh_k4[warp_id][32 + lane] = khi;
            sh_v4[warp_id][lane] = vp[lane];
            sh_v4[warp_id][32 + lane] = vp[32 + lane];
        }
        __syncthreads();

        for (int j = 0; j < tile_n; ++j) {
            const float dot = warp_sum(quad_dot(qlo, qhi, sh_k4[j][lane], sh_k4[j][32 + lane]));
            const float sc = dot * kAttnScale;
            const float mn = fmaxf(m_i, sc);
            const float al = (m_i > kNegInf * 0.5f) ? __expf(m_i - mn) : 0.0f;
            const float p = __expf(sc - mn);
            l_i = fmaf(l_i, al, p);
            m_i = mn;
            const float4 svlo = sh_v4[j][lane];
            const float4 svhi = sh_v4[j][32 + lane];
            olo.x = fmaf(olo.x, al, p * svlo.x); olo.y = fmaf(olo.y, al, p * svlo.y);
            olo.z = fmaf(olo.z, al, p * svlo.z); olo.w = fmaf(olo.w, al, p * svlo.w);
            ohi.x = fmaf(ohi.x, al, p * svhi.x); ohi.y = fmaf(ohi.y, al, p * svhi.y);
            ohi.z = fmaf(ohi.z, al, p * svhi.z); ohi.w = fmaf(ohi.w, al, p * svhi.w);
        }
        __syncthreads();
    }

    const float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float4* out4 = reinterpret_cast<float4*>(attn_out + ((size_t) t * (size_t) n_q + (size_t) qh) * kHD);
    out4[lane] = make_float4(olo.x * inv, olo.y * inv, olo.z * inv, olo.w * inv);
    out4[32 + lane] = make_float4(ohi.x * inv, ohi.y * inv, ohi.z * inv, ohi.w * inv);
}

// Realign [recalled] & [window] frame_pos after clear (n_recalled=0) or finalize (n_recalled=N),
// and deduplicate any [anchor] slots in [sink_cap, n_anchor) covered by active [recalled] spans.
__global__ void sgf_recalled_set_kernel(SgfFieldDevice f, int n_recalled, float max_bias, float abs_override,
                                        int sink_cap) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= f.lay.n_head_kv) return;

    const SgfControl c = *f.ctrl;
    const int nr = (n_recalled < 0) ? 0 : (n_recalled > f.lay.recalled_cap ? f.lay.recalled_cap : n_recalled);
    const size_t h_meta = (size_t) h * (size_t) f.lay.total_cap;
    const float frec_start = c.frame_recalled_start;
    const float fwin_start = frec_start + (float) nr;
    const float rec_bias = compute_recalled_log_bias(c, nr, max_bias, abs_override, f.lay.anchor_cap);
    const int eff_sink = (sink_cap > 0) ? sink_cap : 0;

    // 1. Always restore all active [anchor] log_bias to 0.0f before applying any new overlap mask.
    const int na = (c.n_anchor < f.lay.anchor_cap) ? c.n_anchor : f.lay.anchor_cap;
    for (int a = tid; a < na; a += blockDim.x) {
        f.log_bias[h_meta + (size_t) (f.lay.off_anchor + a)] = 0.0f;
    }
    __syncthreads();

    // 2. Populate [recalled] metadata and mask superseded [sink_cap, n_anchor) anchor duplicates
    //    with a finite large negative bias (-80.0f) so split-K / prefill softmax stays strictly NaN-free.
    for (int r = tid; r < f.lay.recalled_cap; r += blockDim.x) {
        const size_t midx = h_meta + (size_t) (f.lay.off_recalled + r);
        if (r < nr) {
            f.frame_pos[midx] = frec_start + (float) r;
            f.log_bias[midx] = rec_bias;
            f.valid[midx] = 1;
            const int opos = __float2int_rn(f.rep_pos[midx]);
            if (opos >= eff_sink && opos < na) {
                f.log_bias[h_meta + (size_t) (f.lay.off_anchor + opos)] = kSgfAnchorMaskedBias;
            }
        } else {
            f.log_bias[midx] = 0.0f;
            f.valid[midx] = 0;
        }
    }
    for (int w = tid; w < c.n_window; w += blockDim.x) {
        int ring = c.win_head + w;
        if (ring >= f.lay.window_cap) ring -= f.lay.window_cap;
        f.frame_pos[h_meta + (size_t) (f.lay.off_window + ring)] = fwin_start + (float) w;
    }
    if (h == 0 && tid == 0) {
        f.ctrl->n_recalled = nr;
        f.ctrl->frame_win_start = fwin_start;
    }
}

__global__ void sgf_mask_anchor_ranges_kernel(SgfFieldDevice f, SgfAnchorMaskRanges ranges, int sink_cap) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= f.lay.n_head_kv || ranges.count <= 0) return;

    const int n_anchor = (f.ctrl->n_anchor < f.lay.anchor_cap) ? f.ctrl->n_anchor : f.lay.anchor_cap;
    const int eff_sink = (sink_cap > 0) ? sink_cap : 0;
    const size_t h_meta = (size_t) h * (size_t) f.lay.total_cap;
    const int n_r = (ranges.count < kSgfMaxAnchorMaskRanges) ? ranges.count : kSgfMaxAnchorMaskRanges;
    for (int m = 0; m < n_r; ++m) {
        const int s = (ranges.start[m] > eff_sink) ? ranges.start[m] : eff_sink;
        const int e = (ranges.end[m] < n_anchor) ? ranges.end[m] : n_anchor;
        for (int a = s + tid; a < e; a += blockDim.x) {
            f.log_bias[h_meta + (size_t) (f.lay.off_anchor + a)] = kSgfAnchorMaskedBias;
        }
    }
}

}  // namespace

// ============================================================================
// Host API Implementations
// ============================================================================

uint64_t sgf_field_bytes(const SgfLayout& lay) {
    const uint64_t rows = (uint64_t) lay.n_head_kv * (uint64_t) lay.total_cap;
    uint64_t n = 0;
    if (lay.dtype == SgfDtype::Fp16) {
        n += align_up256(rows * (uint64_t) lay.head_dim * sizeof(uint16_t));  // k_f16
        n += align_up256(rows * (uint64_t) lay.head_dim * sizeof(uint16_t));  // v_f16
    } else {
        n += align_up256(rows * (uint64_t) lay.head_dim * sizeof(int8_t));    // k_q
        n += align_up256(rows * (uint64_t) lay.head_dim * sizeof(int8_t));    // v_q
        n += align_up256(rows * (uint64_t) (lay.head_dim / kSgfKvGroup) * sizeof(uint16_t));  // k_scale
        n += align_up256(rows * (uint64_t) (lay.head_dim / kSgfKvGroup) * sizeof(uint16_t));  // v_scale
    }
    n += align_up256(rows * sizeof(float));    // mass
    n += align_up256(rows * sizeof(float));    // log_bias
    n += align_up256(rows * sizeof(float));    // rep_pos
    n += align_up256(rows * sizeof(float));    // frame_pos
    n += align_up256(rows * sizeof(float));    // activity
    n += align_up256(rows * sizeof(int32_t));  // valid
    n += align_up256((uint64_t) lay.n_head_kv * (uint64_t) lay.bridge_cap * sizeof(int32_t));  // best_gist
    n += align_up256((uint64_t) lay.n_head_kv * (uint64_t) lay.gist_cap * sizeof(int32_t));    // gist_hits
    n += align_up256((uint64_t) lay.n_head_kv * (uint64_t) lay.gist_cap * sizeof(float));      // gist_inv_norm
    n += align_up256((uint64_t) lay.n_head_kv * (uint64_t) lay.gist_cap * sizeof(float));      // gist_cost_bias
    n += align_up256(sizeof(SgfControl));      // ctrl
    return n;
}

uint64_t sgf_field_carve(const SgfLayout& lay, void* base, const float* cos_tab, const float* sin_tab,
                         int max_frame_pos, SgfFieldDevice& f) {
    f = SgfFieldDevice{};
    f.lay = lay;
    f.cos_tab = cos_tab;
    f.sin_tab = sin_tab;
    f.max_frame_pos = max_frame_pos;

    uint8_t* ptr = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> void* {
        void* p = ptr ? (void*) (ptr + off) : nullptr;
        off += align_up256(bytes);
        return p;
    };

    const uint64_t rows = (uint64_t) lay.n_head_kv * (uint64_t) lay.total_cap;
    if (lay.dtype == SgfDtype::Fp16) {
        f.k_f16 = static_cast<uint16_t*>(take(rows * (uint64_t) lay.head_dim * sizeof(uint16_t)));
        f.v_f16 = static_cast<uint16_t*>(take(rows * (uint64_t) lay.head_dim * sizeof(uint16_t)));
    } else {
        f.k_q = static_cast<int8_t*>(take(rows * (uint64_t) lay.head_dim * sizeof(int8_t)));
        f.v_q = static_cast<int8_t*>(take(rows * (uint64_t) lay.head_dim * sizeof(int8_t)));
        f.k_scale = static_cast<uint16_t*>(take(rows * (uint64_t) (lay.head_dim / kSgfKvGroup) * sizeof(uint16_t)));
        f.v_scale = static_cast<uint16_t*>(take(rows * (uint64_t) (lay.head_dim / kSgfKvGroup) * sizeof(uint16_t)));
    }
    f.mass = static_cast<float*>(take(rows * sizeof(float)));
    f.log_bias = static_cast<float*>(take(rows * sizeof(float)));
    f.rep_pos = static_cast<float*>(take(rows * sizeof(float)));
    f.frame_pos = static_cast<float*>(take(rows * sizeof(float)));
    f.activity = static_cast<float*>(take(rows * sizeof(float)));
    f.valid = static_cast<int32_t*>(take(rows * sizeof(int32_t)));
    f.best_gist = static_cast<int32_t*>(take((uint64_t) lay.n_head_kv * (uint64_t) lay.bridge_cap * sizeof(int32_t)));
    f.gist_hits = static_cast<int32_t*>(take((uint64_t) lay.n_head_kv * (uint64_t) lay.gist_cap * sizeof(int32_t)));
    f.gist_inv_norm = static_cast<float*>(take((uint64_t) lay.n_head_kv * (uint64_t) lay.gist_cap * sizeof(float)));
    f.gist_cost_bias = static_cast<float*>(take((uint64_t) lay.n_head_kv * (uint64_t) lay.gist_cap * sizeof(float)));
    f.ctrl = static_cast<SgfControl*>(take(sizeof(SgfControl)));
    return off;
}

uint64_t sgf_rope_table_bytes(int max_frame_pos, int n_rot) {
    return align_up256((uint64_t) max_frame_pos * (uint64_t) (n_rot / 2) * sizeof(float)) * 2ull;
}

uint64_t sgf_decode_scratch_floats(int n_head_q, int head_dim, int max_t) {
    return (uint64_t) max_t * (uint64_t) n_head_q * (uint64_t) kSgfDecodeSplits * (uint64_t) (head_dim + 2);
}

void sgf_field_zero(const SgfFieldDevice& f, float gamma, void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t rows = (size_t) f.lay.n_head_kv * (size_t) f.lay.total_cap;
    if (f.lay.dtype == SgfDtype::Fp16) {
        cudaMemsetAsync(f.k_f16, 0, rows * (size_t) f.lay.head_dim * sizeof(uint16_t), cs);
        cudaMemsetAsync(f.v_f16, 0, rows * (size_t) f.lay.head_dim * sizeof(uint16_t), cs);
    } else {
        cudaMemsetAsync(f.k_q, 0, rows * (size_t) f.lay.head_dim * sizeof(int8_t), cs);
        cudaMemsetAsync(f.v_q, 0, rows * (size_t) f.lay.head_dim * sizeof(int8_t), cs);
        cudaMemsetAsync(f.k_scale, 0, rows * (size_t) (f.lay.head_dim / kSgfKvGroup) * sizeof(uint16_t), cs);
        cudaMemsetAsync(f.v_scale, 0, rows * (size_t) (f.lay.head_dim / kSgfKvGroup) * sizeof(uint16_t), cs);
    }
    cudaMemsetAsync(f.mass, 0, rows * sizeof(float), cs);
    cudaMemsetAsync(f.log_bias, 0, rows * sizeof(float), cs);
    cudaMemsetAsync(f.rep_pos, 0, rows * sizeof(float), cs);
    cudaMemsetAsync(f.frame_pos, 0, rows * sizeof(float), cs);
    cudaMemsetAsync(f.activity, 0, rows * sizeof(float), cs);
    cudaMemsetAsync(f.valid, 0, rows * sizeof(int32_t), cs);
    cudaMemsetAsync(f.best_gist, 0, (size_t) f.lay.n_head_kv * (size_t) f.lay.bridge_cap * sizeof(int32_t), cs);
    cudaMemsetAsync(f.gist_hits, 0, (size_t) f.lay.n_head_kv * (size_t) f.lay.gist_cap * sizeof(int32_t), cs);
    cudaMemsetAsync(f.gist_inv_norm, 0, (size_t) f.lay.n_head_kv * (size_t) f.lay.gist_cap * sizeof(float), cs);
    cudaMemsetAsync(f.gist_cost_bias, 0, (size_t) f.lay.n_head_kv * (size_t) f.lay.gist_cap * sizeof(float), cs);
    float recall_bias_scale = 0.5f;
    if (const char* env = std::getenv("STRATA_SGF_RECALL_BIAS_SCALE"); env != nullptr && env[0] != '\0') {
        const float parsed = std::strtof(env, nullptr);
        if (std::isfinite(parsed) && parsed >= 0.0f) recall_bias_scale = parsed;
    }
    sgf_ctrl_init_kernel<<<1, 1, 0, cs>>>(f.ctrl, gamma, recall_bias_scale);
    check_cuda("sgf_field_zero");
}

void sgf_set_recall_bias_scale(const SgfFieldDevice& f, float scale, void* stream) {
    if (!f.ctrl || !std::isfinite(scale) || scale < 0.0f) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    sgf_set_recall_bias_kernel<<<1, 1, 0, cs>>>(f.ctrl, scale);
    check_cuda("sgf_set_recall_bias_scale");
}

void sgf_stage_drafts(const SgfFieldDevice& f, const float* k_pre, const float* v_cur, int n_tok, void* stream,
                      int tok_offset) {
    if (n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned) n_tok, (unsigned) f.lay.n_head_kv);
    if (f.lay.dtype == SgfDtype::Fp16) {
        sgf_stage_drafts_kernel<true><<<grid, 64, 0, cs>>>(f, k_pre, v_cur, n_tok, tok_offset);
    } else {
        sgf_stage_drafts_kernel<false><<<grid, 64, 0, cs>>>(f, k_pre, v_cur, n_tok, tok_offset);
    }
    check_cuda("sgf_stage_drafts");
}

void sgf_decode_attn(const SgfFieldDevice& f, const float* q_pre, int n_tok, float* scratch, float* attn_out,
                     void* stream, int tok_offset) {
    if (n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int G = f.lay.n_head_q / f.lay.n_head_kv;
    const dim3 grid((unsigned) kSgfDecodeSplits, (unsigned) f.lay.n_head_kv);
    const unsigned block = (unsigned) (G * 32);

    auto launch_chunk = [&](int tb, int nt) {
        if (f.lay.dtype == SgfDtype::Fp16) {
            if (nt == 1)      sgf_decode_attn_split_kernel<true, 1><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
            else if (nt == 2) sgf_decode_attn_split_kernel<true, 2><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
            else if (nt == 3) sgf_decode_attn_split_kernel<true, 3><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
            else              sgf_decode_attn_split_kernel<true, 4><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
        } else {
            if (nt == 1)      sgf_decode_attn_split_kernel<false, 1><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
            else if (nt == 2) sgf_decode_attn_split_kernel<false, 2><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
            else if (nt == 3) sgf_decode_attn_split_kernel<false, 3><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
            else              sgf_decode_attn_split_kernel<false, 4><<<grid, block, 0, cs>>>(f, q_pre, tb, tok_offset, scratch);
        }
    };

    for (int tb = 0; tb < n_tok; tb += 4) {
        const int nt = (n_tok - tb >= 4) ? 4 : (n_tok - tb);
        launch_chunk(tb, nt);
    }

    const dim3 mgrid((unsigned) f.lay.n_head_q, (unsigned) n_tok);
    sgf_decode_attn_merge_kernel<<<mgrid, kHD, 0, cs>>>(scratch, attn_out, f.lay.n_head_q, n_tok);
    check_cuda("sgf_decode_attn");
}

void sgf_commit_drafts_one(const SgfFieldDevice& f, void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (f.lay.dtype == SgfDtype::Fp16) {
        sgf_commit_one_kernel<true><<<1, 256, 0, cs>>>(f);
    } else {
        sgf_commit_one_kernel<false><<<1, 256, 0, cs>>>(f);
    }
    check_cuda("sgf_commit_drafts_one");
}

void sgf_commit_drafts_layers(const SgfLayerBatch& batch, const int32_t* d_commit_ctl, void* stream) {
    if (batch.n_layers <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (batch.layers[0].lay.dtype == SgfDtype::Fp16) {
        sgf_commit_layers_kernel<true><<<(unsigned) batch.n_layers, 256, 0, cs>>>(batch, d_commit_ctl);
    } else {
        sgf_commit_layers_kernel<false><<<(unsigned) batch.n_layers, 256, 0, cs>>>(batch, d_commit_ctl);
    }
    check_cuda("sgf_commit_drafts_layers");
}

void sgf_absorb_batch(const SgfFieldDevice& f, int drain_count, void* stream, bool recompute_frame) {
    if (drain_count <= 0) return;
    if (drain_count > f.lay.bridge_cap) drain_count = f.lay.bridge_cap;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    const dim3 dgrid((unsigned) drain_count, (unsigned) f.lay.n_head_kv);
    const dim3 pgrid((unsigned) ((f.lay.gist_cap + 7) / 8), (unsigned) f.lay.n_head_kv);
    const dim3 sgrid((unsigned) ((drain_count + 3) / 4), (unsigned) f.lay.n_head_kv);
    const dim3 mgrid((unsigned) f.lay.gist_cap, (unsigned) f.lay.n_head_kv);

    if (f.lay.dtype == SgfDtype::Fp16) {
        sgf_absorb_drain_kernel<true><<<dgrid, 64, 0, cs>>>(f, drain_count);
        sgf_absorb_post_drain_ctrl_kernel<<<1, 1, 0, cs>>>(f, drain_count);
        sgf_absorb_prep_gist_kernel<true><<<pgrid, 256, 0, cs>>>(f);
        sgf_absorb_search_kernel<true><<<sgrid, 128, 0, cs>>>(f);
        sgf_absorb_merge_kernel<true><<<mgrid, 64, 0, cs>>>(f);
    } else {
        sgf_absorb_drain_kernel<false><<<dgrid, 64, 0, cs>>>(f, drain_count);
        sgf_absorb_post_drain_ctrl_kernel<<<1, 1, 0, cs>>>(f, drain_count);
        sgf_absorb_prep_gist_kernel<false><<<pgrid, 256, 0, cs>>>(f);
        sgf_absorb_search_kernel<false><<<sgrid, 128, 0, cs>>>(f);
        sgf_absorb_merge_kernel<false><<<mgrid, 64, 0, cs>>>(f);
    }
    if (recompute_frame) {
        sgf_recompute_frame_pos_kernel<<<(unsigned) f.lay.n_head_kv, 512, 0, cs>>>(
            f, sgf_recall_bias_max_host(), sgf_recall_bias_abs_host());
    }
    check_cuda("sgf_absorb_batch");
}

void sgf_prefill_attn(const SgfFieldDevice& f, const float* q_pre, const float* k_pre, const float* v_cur,
                      int n_tok, float* attn_out, void* stream) {
    if (n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned) ((n_tok + 3) / 4), (unsigned) f.lay.n_head_kv);
    if (f.lay.dtype == SgfDtype::Fp16) {
        sgf_prefill_attn_kernel<true><<<grid, 128, 0, cs>>>(f, q_pre, k_pre, v_cur, n_tok, attn_out);
    } else {
        sgf_prefill_attn_kernel<false><<<grid, 128, 0, cs>>>(f, q_pre, k_pre, v_cur, n_tok, attn_out);
    }
    check_cuda("sgf_prefill_attn");
}

void sgf_prefill_append(const SgfFieldDevice& f, const float* k_pre, const float* v_cur, int n_tok,
                        int64_t pos0, void* stream) {
    if (n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned) n_tok, (unsigned) f.lay.n_head_kv);
    if (f.lay.dtype == SgfDtype::Fp16) {
        sgf_prefill_append_kernel<true><<<grid, 64, 0, cs>>>(f, k_pre, v_cur, n_tok, pos0);
    } else {
        sgf_prefill_append_kernel<false><<<grid, 64, 0, cs>>>(f, k_pre, v_cur, n_tok, pos0);
    }
    sgf_prefill_append_ctrl_kernel<<<1, 1, 0, cs>>>(f, n_tok);
    check_cuda("sgf_prefill_append");
}

void sgf_recalled_clear(const SgfFieldDevice& f, void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    sgf_recalled_set_kernel<<<(unsigned) f.lay.n_head_kv, 256, 0, cs>>>(
        f, 0, sgf_recall_bias_max_host(), sgf_recall_bias_abs_host(), sgf_rehydrate_sink_cap_host());
    check_cuda("sgf_recalled_clear");
}

void sgf_rehydrate_attn_and_append(const SgfFieldDevice& f, const float* q_pre, const float* k_pre,
                                   const float* v_cur, const int32_t* d_span_id, const int32_t* d_span_pos,
                                   const uint8_t* d_keep_mask, const int32_t* d_rec_dst, const int64_t* d_orig_pos,
                                   int n_tok, float* attn_out, void* stream) {
    if (n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int G = f.lay.n_head_q / f.lay.n_head_kv;
    const int sink_cap = sgf_rehydrate_sink_cap_host();
    const dim3 wgrid((unsigned) n_tok, (unsigned) f.lay.n_head_kv);
    const dim3 agrid((unsigned) n_tok, (unsigned) f.lay.n_head_kv);
    if (f.lay.dtype == SgfDtype::Fp16) {
        sgf_rehydrate_write_kernel<true><<<wgrid, 64, 0, cs>>>(f, k_pre, v_cur, d_keep_mask, d_rec_dst, d_orig_pos, n_tok);
        sgf_rehydrate_attn_kernel<true><<<agrid, (unsigned) (G * 32), 0, cs>>>(f, q_pre, k_pre, v_cur, d_span_id, d_span_pos, n_tok, sink_cap, attn_out);
    } else {
        sgf_rehydrate_write_kernel<false><<<wgrid, 64, 0, cs>>>(f, k_pre, v_cur, d_keep_mask, d_rec_dst, d_orig_pos, n_tok);
        sgf_rehydrate_attn_kernel<false><<<agrid, (unsigned) (G * 32), 0, cs>>>(f, q_pre, k_pre, v_cur, d_span_id, d_span_pos, n_tok, sink_cap, attn_out);
    }
    check_cuda("sgf_rehydrate_attn_and_append");
}

void sgf_recalled_finalize(const SgfFieldDevice& f, int n_recalled, void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    sgf_recalled_set_kernel<<<(unsigned) f.lay.n_head_kv, 256, 0, cs>>>(
        f, n_recalled, sgf_recall_bias_max_host(), sgf_recall_bias_abs_host(), sgf_rehydrate_sink_cap_host());
    check_cuda("sgf_recalled_finalize");
}

void sgf_mask_anchor_ranges(const SgfFieldDevice& f, const SgfAnchorMaskRanges& ranges, void* stream) {
    if (ranges.count <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    sgf_mask_anchor_ranges_kernel<<<(unsigned) f.lay.n_head_kv, 256, 0, cs>>>(
        f, ranges, sgf_rehydrate_sink_cap_host());
    check_cuda("sgf_mask_anchor_ranges");
}

}  // namespace strata::kernels
