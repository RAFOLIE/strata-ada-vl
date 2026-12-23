// include/strata/kernels/sgf_field.hpp - Strata v11 Wave 2: GPU-Native Semantic Gravity Field (SGF).
//
// Clean-room GPU-native fixed-VRAM memory layout and CUDA kernels for Qwen4-35B-A3B QSA layers:
//   - Pre-RoPE K (n_rot=64 rotary + 192 non-rotary) and V (256) in INT8 (per-64 FP16 scales) or FP16
//   - Fixed regions per QSA layer: [anchor | gist | recalled | bridge | window]
//   - Shared native base-theta RoPE table (max_frame_pos = 16,384, L2-resident, zero YaRN distortion)
//   - Composed RoPE Frame with integer minimum-spacing spread (strictly monotonic, head-invariant span)
//   - Split-K warp-parallel GQA decode attention (100% CUDA-Graph capturable, +gamma * log(max(mass, 1)))
//   - Fast GPU parallel chunked absorption & clean-room centroid merge (zero CPU merge loop)
//   - Fast GPU multi-query SGF prefill attention and non-mutating Orbital Memory KV rehydration
#pragma once

#include <cstdint>

namespace strata::kernels {

enum class SgfPreset : int {
    Compact = 0,  // 5,888 slots: [512 | 2048 | 1024 | 256 | 2048]
    Wide = 1,     // 8,448 slots: [1024 | 2048 | 1024 | 256 | 4096]
    Agent = 2,    // 53,504 slots: [40960 | 2048 | 2048 | 256 | 8192]
};

enum class SgfDtype : int {
    Int8 = 0,     // per-64-dim FP16 scales (matching kv_q8 precision)
    Fp16 = 1,
};

inline constexpr int kSgfHeadDim = 256;
inline constexpr int kSgfNRot = 64;
inline constexpr int kSgfKvGroup = 64;
inline constexpr int kSgfBridgeCap = 256;
inline constexpr int kSgfMaxFramePos = 65536;
inline constexpr int kSgfMaxSpecT = 16;
inline constexpr int kSgfDecodeHeadroom = 32;
inline constexpr int kSgfDecodeSplits = 64;
inline constexpr int kSgfMaxLayers = 16;
inline constexpr int kSgfRehydrateSinkCap = 512;
inline constexpr float kSgfGistMassKnee = 40.0f;
inline constexpr float kSgfGistSublinearBeta = 0.05f;
inline constexpr float kSgfRecallMassKnee = 64.0f;
inline constexpr float kSgfRecallSublinearAlpha = 0.35f;
inline constexpr float kSgfRecallBiasMax = 0.80f;
inline constexpr int kSgfMaxAnchorMaskRanges = 8;

/// Up to 8 half-open `[start, end)` anchor-slot ranges (superseded stale code/definitions in `[sink_cap, n_anchor)`)
/// masked with a finite large negative bias during the current turn and automatically restored on the next clear/finalize.
struct SgfAnchorMaskRanges {
    int32_t count = 0;
    int32_t start[kSgfMaxAnchorMaskRanges]{};
    int32_t end[kSgfMaxAnchorMaskRanges]{};
};

struct SgfLayout {
    int32_t anchor_cap = 1024;
    int32_t gist_cap = 2048;
    int32_t recalled_cap = 1024;
    int32_t bridge_cap = 256;
    int32_t window_cap = 4096;

    int32_t off_anchor = 0;
    int32_t off_gist = 1024;
    int32_t off_recalled = 3072;
    int32_t off_bridge = 4096;
    int32_t off_window = 4352;
    int32_t total_cap = 8448;

    int32_t n_head_q = 16;
    int32_t n_head_kv = 2;
    int32_t head_dim = 256;
    int32_t n_rot = 64;
    SgfDtype dtype = SgfDtype::Int8;

    static SgfLayout make(SgfPreset preset, SgfDtype dtype, int n_head_q = 16, int n_head_kv = 2,
                          int head_dim = 256, int n_rot = 64) {
        SgfLayout l;
        if (preset == SgfPreset::Compact) {
            l.anchor_cap = 512;
            l.gist_cap = 2048;
            l.recalled_cap = 1024;
            l.bridge_cap = kSgfBridgeCap;
            l.window_cap = 2048;
        } else if (preset == SgfPreset::Agent) {
            l.anchor_cap = 40960;
            l.gist_cap = 2048;
            l.recalled_cap = 2048;
            l.bridge_cap = kSgfBridgeCap;
            l.window_cap = 8192;
        } else {
            l.anchor_cap = 1024;
            l.gist_cap = 2048;
            l.recalled_cap = 1024;
            l.bridge_cap = kSgfBridgeCap;
            l.window_cap = 4096;
        }
        l.off_anchor = 0;
        l.off_gist = l.off_anchor + l.anchor_cap;
        l.off_recalled = l.off_gist + l.gist_cap;
        l.off_bridge = l.off_recalled + l.recalled_cap;
        l.off_window = l.off_bridge + l.bridge_cap;
        l.total_cap = l.off_window + l.window_cap;
        l.n_head_q = n_head_q;
        l.n_head_kv = n_head_kv;
        l.head_dim = head_dim;
        l.n_rot = n_rot;
        l.dtype = dtype;
        return l;
    }
};

/// Per-layer device-resident control block (keeps steady decode 100% CUDA-Graph capturable).
struct alignas(16) SgfControl {
    int32_t n_anchor = 0;            ///< [0, anchor_cap]
    int32_t n_gist = 0;              ///< [0, gist_cap]
    int32_t n_recalled = 0;          ///< [0, recalled_cap]
    int32_t n_window = 0;            ///< [0, window_cap]
    int32_t win_head = 0;            ///< ring buffer head in [0, window_cap)
    int32_t n_bridge = 0;            ///< transient draft count (verify) or drain count (absorb)
    int32_t absorb_count = 0;        ///< cumulative absorption batches run on this layer
    float recall_bias_scale = 0.5f;  ///< scales [recalled] log_bias vs mean gist mass (STRATA_SGF_RECALL_BIAS_SCALE)
    int64_t total_seen = 0;          ///< cumulative committed tokens
    int64_t merge_count = 0;         ///< cumulative merges into existing gist slots
    float frame_gist_end = 0.0f;     ///< end of gist frame positions (== n_anchor when n_gist == 0)
    float frame_recalled_start = 0.0f;
    float frame_win_start = 0.0f;    ///< == frame_recalled_start + n_recalled
    float gamma = 1.0f;              ///< attention mass-log bias coefficient
};

/// Plain device-pointer view of one QSA layer's SGF memory (passable by value to CUDA kernels).
struct SgfFieldDevice {
    SgfLayout lay;
    int8_t* k_q = nullptr;           ///< [n_kv][total_cap][head_dim] (Int8 mode)
    int8_t* v_q = nullptr;           ///< [n_kv][total_cap][head_dim] (Int8 mode)
    uint16_t* k_scale = nullptr;     ///< [n_kv][total_cap][head_dim/64] FP16 scales (Int8 mode)
    uint16_t* v_scale = nullptr;     ///< [n_kv][total_cap][head_dim/64] FP16 scales (Int8 mode)
    uint16_t* k_f16 = nullptr;       ///< [n_kv][total_cap][head_dim] (Fp16 mode)
    uint16_t* v_f16 = nullptr;       ///< [n_kv][total_cap][head_dim] (Fp16 mode)

    float* mass = nullptr;           ///< [n_kv][total_cap]
    float* log_bias = nullptr;       ///< [n_kv][total_cap] precomputed gamma * log(max(mass, 1))
    float* rep_pos = nullptr;        ///< [n_kv][total_cap]
    float* frame_pos = nullptr;      ///< [n_kv][total_cap]
    float* activity = nullptr;       ///< [n_kv][total_cap]
    int32_t* valid = nullptr;        ///< [n_kv][total_cap]

    int32_t* best_gist = nullptr;    ///< [n_kv][bridge_cap] absorb scratch
    int32_t* gist_hits = nullptr;    ///< [n_kv][gist_cap] absorb scratch
    float* gist_inv_norm = nullptr;  ///< [n_kv][gist_cap] precomputed 1/||k_g|| for absorb
    float* gist_cost_bias = nullptr; ///< [n_kv][gist_cap] precomputed 0.15*log1p(mass) + 0.05*act
    SgfControl* ctrl = nullptr;      ///< single device SgfControl

    const float* cos_tab = nullptr;  ///< shared [max_frame_pos][n_rot/2] native base-theta RoPE
    const float* sin_tab = nullptr;  ///< shared [max_frame_pos][n_rot/2] native base-theta RoPE
    int32_t max_frame_pos = kSgfMaxFramePos;
};

/// Compact multi-layer descriptor for 1-launch batched commit inside Verifier::capture_commit.
struct SgfLayerBatch {
    SgfFieldDevice layers[kSgfMaxLayers]{};
    int32_t n_layers = 0;
};
static_assert(sizeof(SgfLayerBatch) + 128 < 4096, "SgfLayerBatch must fit in CUDA 4 KiB kernel parameter space");

/// Device bytes needed for one QSA layer's SGF buffers (excluding the shared RoPE table).
uint64_t sgf_field_bytes(const SgfLayout& lay);

/// Carves `base` (device memory, >= sgf_field_bytes(lay)) into `f`. Returns bytes used.
uint64_t sgf_field_carve(const SgfLayout& lay, void* base, const float* cos_tab, const float* sin_tab,
                         int max_frame_pos, SgfFieldDevice& f);

/// Device bytes needed for the single shared native base-theta RoPE table (cos + sin).
uint64_t sgf_rope_table_bytes(int max_frame_pos = kSgfMaxFramePos, int n_rot = kSgfNRot);

/// Floats needed in split-K decode attention scratch for up to `max_t` speculative draft tokens.
uint64_t sgf_decode_scratch_floats(int n_head_q, int head_dim, int max_t);

/// Reset one QSA layer's SGF field and control block to an empty sequence.
void sgf_field_zero(const SgfFieldDevice& f, float gamma, void* stream);

/// Stage `n_tok` pre-RoPE K (`[n_tok, n_kv, head_dim]`) & V (`[n_tok, n_kv, head_dim]`) into `bridge[tok_offset..tok_offset+n_tok-1]`.
void sgf_stage_drafts(const SgfFieldDevice& f, const float* k_pre, const float* v_cur, int n_tok, void* stream,
                      int tok_offset = 0);

/// Split-K warp-parallel GQA decode attention (100% CUDA-Graph capturable).
/// `q_pre`: `[n_tok, n_head_q, head_dim]` pre-RoPE RMS-normed queries.
/// Attends over `[anchor | gist | recalled | window]` + causal `bridge[0..tok_offset+t]` for each `t in [0, n_tok)`.
/// `scratch`: at least `sgf_decode_scratch_floats(n_head_q, head_dim, n_tok)` device floats.
/// `attn_out`: `[n_tok, n_head_q, head_dim]` FP32 output.
void sgf_decode_attn(const SgfFieldDevice& f, const float* q_pre, int n_tok, float* scratch, float* attn_out,
                     void* stream, int tok_offset = 0);

/// Commit `bridge[0]` (`n_keep = 1`) into `anchor` or `window` (for T=1 self-commit / single-token qsa_layer).
void sgf_commit_drafts_one(const SgfFieldDevice& f, void* stream);

/// Batched commit across all QSA layers inside Verifier::capture_commit.
/// Reads `n_keep = d_commit_ctl[0]` from device memory and commits `bridge[0..n_keep-1]` into `anchor` / `window`.
void sgf_commit_drafts_layers(const SgfLayerBatch& batch, const int32_t* d_commit_ctl, void* stream);

/// Layer 2 GPU parallel batch absorption & clean-room centroid merge.
/// Drains oldest `drain_count` (`<= bridge_cap`, typically 256) tokens from `window` -> `bridge` -> `gist`,
/// merges via tiled __dp4a cosine similarity + clean-room cost, and optionally recomputes sorted monotonic
/// `frame_pos` across `gist`, `recalled`, and remaining `window`.
void sgf_absorb_batch(const SgfFieldDevice& f, int drain_count, void* stream, bool recompute_frame = true);

/// Fast GPU multi-query SGF prefill attention for a sub-chunk of `n_tok` (`<= 256`) tokens.
/// `q_pre`: `[n_tok, n_head_q, head_dim]`, `k_pre`/`v_cur`: `[n_tok, n_kv, head_dim]` (all pre-RoPE FP32).
/// Query `t` attends over all committed `[anchor | gist | recalled | window]` PLUS causal intra-chunk `j in [0, t]`.
void sgf_prefill_attn(const SgfFieldDevice& f, const float* q_pre, const float* k_pre, const float* v_cur,
                      int n_tok, float* attn_out, void* stream);

/// Append `n_tok` (`<= 256`) pre-RoPE K/V tokens into `anchor` (while `total_seen < anchor_cap`) and/or `window`.
/// Caller ensures `n_window + overflow <= window_cap` (via `sgf_absorb_batch` beforehand when needed).
void sgf_prefill_append(const SgfFieldDevice& f, const float* k_pre, const float* v_cur, int n_tok,
                        int64_t pos0, void* stream);

/// Clear `[recalled]` slots (`n_recalled = 0`) and realign `window` `frame_pos` to `frame_recalled_start`.
void sgf_recalled_clear(const SgfFieldDevice& f, void* stream);

/// Non-mutating Orbital Memory KV Rehydration attention + write-only-to-`[recalled]`.
/// Token `t` attends over `[anchor]` + causal intra-span tokens `j <= t` with `d_span_id[j] == d_span_id[t]`.
/// Tokens with `d_keep_mask[t] != 0` are quantized and written to `recalled[d_rec_dst[t]]` with `mass=1`,
/// `rep_pos=d_orig_pos[t]`. Never mutates `anchor`, `gist`, `window`, or `total_seen`.
void sgf_rehydrate_attn_and_append(const SgfFieldDevice& f, const float* q_pre, const float* k_pre,
                                   const float* v_cur, const int32_t* d_span_id, const int32_t* d_span_pos,
                                   const uint8_t* d_keep_mask, const int32_t* d_rec_dst, const int64_t* d_orig_pos,
                                   int n_tok, float* attn_out, void* stream);

/// Finalize `[recalled]` after rehydration: sets `n_recalled`, assigns contiguous `frame_pos` for `[recalled]`,
/// advances `frame_win_start`, and realigns `window` `frame_pos` to `[frame_win_start, frame_win_start + n_window)`.
void sgf_recalled_finalize(const SgfFieldDevice& f, int n_recalled, void* stream);

/// Mask superseded `[sink_cap, n_anchor)` anchor slot ranges with a finite negative bias for the current turn.
void sgf_mask_anchor_ranges(const SgfFieldDevice& f, const SgfAnchorMaskRanges& ranges, void* stream);

/// Dynamically update `ctrl->recall_bias_scale` in-place (async, non-mutating to field data).
void sgf_set_recall_bias_scale(const SgfFieldDevice& f, float scale, void* stream);

}  // namespace strata::kernels
