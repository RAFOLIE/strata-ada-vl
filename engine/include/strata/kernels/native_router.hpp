#pragma once
#include <cstdint>

namespace strata::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
/// The same contract for a model family's (experts, top-k): 512 / 10 (Flash-Next: the two calls above, unchanged) and
/// 256 / 8 (Qwen3.6-35B-A3B) or 256 / 16 (runtime top-16).  logits [n_tok, n_expert], ids / weights [n_tok, k].  CUDA / HIP.
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
#ifdef STRATA_Q4_OPT
/// 256 / 8 only, q4_lite builds (qwen4-opt): top-8 on the logits, softmax over the 8 selected ones.  logits [n_tok, 256], ids / weights [n_tok, 8].
void native_router_topk_logits(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
#endif
/// Normalization mode for runtime MoE top-k routing (Strata v11):
///   Stock       (0): standard top-k softmax over the selected experts
///   TokenAlpha  (1): Watch Your Norms Eq. 4 algebraic simplification (divide by top-8 denominator only; ranks 0..7 match stock k=8)
///   GlobalAlpha (2): standard top-k softmax multiplied by `global_alpha`
enum class MoeNormMode : int { Stock = 0, TokenAlpha = 1, GlobalAlpha = 2 };
/// Extended top-k logit router (n_expert == 256, k in {8, 16}) supporting Stock / TokenAlpha / GlobalAlpha and
/// entropy-gated adaptive tail pruning r(x) in [8, 16] (adaptive_tau > 0.0f; pruned tail slots receive ids[lane] = -1
/// and weights[lane] = 0.0f while ranks 0..7 are always kept).
/// Fast-path: when k == 8 && mode == MoeNormMode::Stock && adaptive_tau <= 0.0f, executes the exact unchanged
/// route_topk_logits<256, 8> kernel (0-ULP).
void native_router_topk_logits_ex(const float* logits, int32_t* ids, float* weights,
                                  int n_expert, int k, int n_tok,
                                  MoeNormMode mode, float adaptive_tau, float global_alpha,
                                  void* stream);
/// Fused sm_89 256x16 extended router + resident hits plan (Strata v12 T05):
/// Combines native_router_topk_logits_ex (n_expert=256, k=16, n_tok in 1..16) with resident_hits_plan
/// in a single kernel launch (0 B local/stack), compacting pruned (-1) and non-resident slots before grouping.
/// Output ids, weights, and plan layout are bit-for-bit identical to the two-kernel sequence.
void route_and_plan_256x16_ex(const float* logits, int32_t* ids, float* weights, int n_tok,
                              MoeNormMode mode, float adaptive_tau, float global_alpha,
                              const int32_t* res_layer, const uint8_t* cache_base,
                              const unsigned long long* slot_off, long long blob,
                              int32_t* pl, long long capx, void* stream);
/// STRATA_ROUTE_RESIDENT: swap non-resident tail-rank experts for resident ones within `margin` logits (see the .cu).
/// `stats` is nullptr or 4 device uint64 counters: tail entries seen, swaps, non-resident before, non-resident after.
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}
