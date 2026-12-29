// include/strata/kernels/vhead_bitplane.hpp - Clean-room MIT exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Accelerates large-vocabulary (e.g., 248,320 x 2,048) greedy argmax AND exact sampled Top-K / Top-P / Min-P /
// Penalties projection for T = 1..16 tokens on sm_80+ (Ampere, Ada sm_89, Blackwell sm_120):
//   - In-place zero-extra-weight-VRAM Q8_0 mode (`STRATA_VHEAD_INPLACE=1`, default ON on sm_89): partitions the
//     caller's exact Q8_0 weight buffer (`n_out * (n_in/32) * 34 B`) in-place into
//     `[hi_tiled (16 B/blk) | lo_tiled (16 B/blk) | d_tiled (2 B/blk)]` = 0 B extra weight VRAM, with only ~5.3 MiB
//     extra VRAM for 8-group Cauchy-Schwarz residual norms `rho_sb`, per-tile upper bounds, and Top-K scratch.
//   - Stage 1: streams ONLY `hi_tiled + d_tiled` (~47% less VRAM traffic) via INT8 Tensor Cores (mma.m16n8k32),
//     producing exact per-tile upper bounds `tile_hi[t][tile] = max_{r in tile}(ap_r + rad_r) >= z_r`.
//   - Greedy Stage 2: refines only surviving tiles (`tile_hi >= max_lo`), exact 0-ULP greedy argmax.
//   - Sampled / Penalized Top-K Stage 2 (`vhead_bitplane_topk_sample*`): under monotonic penalties
//     (`logit_bias == nullptr && repeat >= 1.0 && freq >= 0.0 && present >= 0.0`), evaluates exact native_mmvq-order
//     dots + exact `apply_penalties` on top seed rows to compute conservative threshold `tau_k`, scans surviving tiles
//     with strict `<` skip (`tile_hi >= tau_k`), merges exact Top-k (k <= 64, lowest index breaks ties), and executes
//     the exact `sampler.cu` epilogue (Greedy, Standard, Spec, Proposal) with 0 false negatives and 0-ULP parity.
//   - Exact 0-ULP full-logits reconstruction (`vhead_bitplane_full_logits`) reconstructs `int8_t w = (hi4 << 4) | lo4`
//     in the exact `native_mmvq` (`native_small_mmvq_kernel` / `q8_v70_kernel`) dp4a / FMA / reduction order for
//     fallback paths (`STRATA_LOGITS_DUMP`, `window_logprobs`, `logit_bias`, negative penalties, NaN/Inf guard).
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata/kernels/sampler.hpp"

namespace strata::kernels {

struct BitplaneHeadHandle;

enum class VheadSampleMode : int {
    Greedy = 0,    // greedy argmax with penalties (k = 1)
    Standard = 1,  // top_k -> top_p -> min_p -> temperature -> Philox/Gumbel
    Spec = 2,      // sample_tokens_spec rejection sampling (Augmented = false)
    Proposal = 3,  // sample_tokens_proposal gated measure (Augmented = true)
};

/// True when the current CUDA device supports the exact bit-plane LM head (sm_80+, non-HIP).
bool vhead_bitplane_supported();

/// True when STRATA_VHEAD_BITPLANE is enabled (legacy out-of-place mode).
bool vhead_bitplane_enabled();

/// True when STRATA_VHEAD_INPLACE is enabled (default ON on sm_89 Q8_0; STRATA_VHEAD_INPLACE=0 or
/// STRATA_VHEAD_BITPLANE=0 disables).
bool vhead_bitplane_inplace_enabled();

/// Build a lossless out-of-place bit-plane view from a device Q8_0 / Q4_K / Q5_K / Q6_K output.weight
/// matrix of shape [n_out, n_in] (n_in must be a multiple of 256). Returns nullptr if unsupported or OOM.
BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out);

/// Build an in-place zero-extra-weight-VRAM bit-plane handle for a device Q8_0 (ggml_type == 8) matrix [n_out, n_in]
/// (requires n_in % 256 == 0 and n_out % 16 == 0). Stream-repacks `d_weights` in-place into
/// `[hi_tiled | lo_tiled | d_tiled]` via a temporary <= 16 MiB staging buffer (freed immediately).
/// On failure returns nullptr and leaves `d_weights` completely untouched.
BitplaneHeadHandle* vhead_bitplane_create_inplace(int ggml_type, void* d_weights, int n_in, int n_out);

/// Layer 3 (T35): Adopt an already-repacked in-place Q8_0 bit-plane weight buffer across DLL hot-swap
/// without re-running the in-place repack kernel (allocates only the transient ~5 MiB scratch handle).
BitplaneHeadHandle* vhead_bitplane_adopt_inplace(int ggml_type, void* d_weights, int n_in, int n_out);

/// True when `h` uses the in-place partitioned Q8_0 layout inside the caller's weight buffer.
bool vhead_bitplane_is_inplace(const BitplaneHeadHandle* h);

/// Losslessly unpack an in-place Q8_0 layout back into standard GGUF Q8_0 bytes (`w = (hi4 << 4) | lo4`) in
/// `host_dst` (must be at least `n_out * (n_in / 32) * 34` bytes). Used by `NativeHead::to_host()`.
bool vhead_bitplane_unpack_to_host(const BitplaneHeadHandle* h, void* host_dst, size_t dst_bytes);

/// Free all device/host buffers owned by `h` (never frees the caller's `d_weights`). Safe on nullptr.
void vhead_bitplane_destroy(BitplaneHeadHandle* h);

/// Extra device VRAM bytes held by `h` beyond `d_weights` (for diagnostics / accounting).
size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h);

/// Exact 0-ULP full-vocabulary FP32 logits reconstruction from an in-place Q8_0 bit-plane handle.
/// Matches `native_mmvq` (`native_small_mmvq_kernel` / `q8_v70_kernel`) with 0 bit_diffs, 0 ULP, KL = 0.
bool vhead_bitplane_full_logits(const BitplaneHeadHandle* h, const void* x_q8_1, int T, float* out_logits,
                                void* stream);

/// Exact greedy argmax over all `n_out` vocabulary rows for `T` tokens (`1 <= T <= 16`).
/// `x_q8_1` holds `T` contiguous rows of `n_in / 32` `block_q8_1` structs (matching `native_quantize_q8_1`).
/// Writes exact argmax token ids to `out_tokens[0..T-1]` (lowest index wins exact ties, matching `argmax_rows`).
/// When `out_nonfinite != nullptr` (`nonfinite_stride > 0`), populates `out_nonfinite[t * nonfinite_stride + 0..stride-1]`
/// with non-zero if token `t` produced a non-finite norm or winning logit (0 otherwise), matching `logits_nonfinite_rows`.
/// Also leaves Stage-1 tile bounds (`d_tile_hi`, `d_tile_best_r`, `d_x_norm`) populated in `h` for
/// `vhead_bitplane_topk_sample_from_stage1`.
/// Returns true if launched cleanly; false if fallback to full `native_mmvq` + `argmax_rows` is needed.
bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream,
                           uint32_t* out_nonfinite = nullptr, int nonfinite_stride = 0);

/// Safe-fallback guard for exact 0-ULP Top-K + Penalties + sampling pruning.
/// True iff `logit_bias == nullptr`, penalties are non-increasing (`repeat >= 1.0`, `freq >= 0.0`, `present >= 0.0`),
/// `1 <= T <= 16`, and mode/history arguments are valid.
bool vhead_bitplane_can_sample(const BitplaneHeadHandle* h, int T, const int32_t* history, int history_len,
                               const SamplerParams& p, VheadSampleMode mode);

/// Exact 0-ULP Top-K + Penalties + sampling epilogue REUSING Stage-1 outputs already populated in `h` by a preceding
/// `vhead_bitplane_argmax` call for the same `(x_q8_1, T)` on `stream` (zero Stage-1 weight re-read).
/// After synchronizing `stream`, caller MUST check `vhead_bitplane_had_fallback(h, T)`.
bool vhead_bitplane_topk_sample_from_stage1(BitplaneHeadHandle* h, const void* x_q8_1, int T,
                                            const int32_t* history, int history_len, const SamplerParams& p,
                                            VheadSampleMode mode, const int32_t* dtok, const int32_t* qbuf, int n_q,
                                            int32_t* out_tokens, void* stream);

/// Standalone exact 0-ULP Top-K + Penalties + sampling (runs Stage 1 + Seed + Stage 2 + Epilogue).
/// After synchronizing `stream`, caller MUST check `vhead_bitplane_had_fallback(h, T)`.
bool vhead_bitplane_topk_sample(BitplaneHeadHandle* h, const void* x_q8_1, int T, const int32_t* history,
                                int history_len, const SamplerParams& p, VheadSampleMode mode, const int32_t* dtok,
                                const int32_t* qbuf, int n_q, int32_t* out_tokens, void* stream);

/// Host-readable after `stream` sync: true if any token in `[0, T)` triggered the non-finite / safety fallback
/// in the most recent `vhead_bitplane_topk_sample*` call.
bool vhead_bitplane_had_fallback(const BitplaneHeadHandle* h, int T);

}  // namespace strata::kernels
