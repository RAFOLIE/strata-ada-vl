// include/strata/core/sgf_state.hpp - Strata v11 Wave 2: SGF runtime config, per-layer state & telemetry.
#pragma once

#include "strata/kernels/sgf_field.hpp"

#include <cstdint>

namespace strata::core {

struct QsaState;

struct SgfConfig {
    bool enabled = false;
    strata::kernels::SgfPreset preset = strata::kernels::SgfPreset::Wide;
    strata::kernels::SgfDtype dtype = strata::kernels::SgfDtype::Int8;
    float gamma = 1.0f;
    bool orbital_enabled = true;
    int64_t orbital_budget_mib = 64;
};

/// Process-wide SGF configuration (set before session_bytes() / session_init()).
/// Default: enabled = false (--kv-mode elastic remains 100% untouched default).
void sgf_set_config(const SgfConfig& cfg);
const SgfConfig& sgf_config();
bool sgf_enabled();

const char* sgf_preset_name(strata::kernels::SgfPreset preset);
const char* sgf_dtype_name(strata::kernels::SgfDtype dtype);
bool sgf_parse_preset(const char* s, strata::kernels::SgfPreset& out);
bool sgf_parse_dtype(const char* s, strata::kernels::SgfDtype& out);

/// Per-QSA-layer SGF runtime state (attached to QsaState::sgf only when --kv-mode sgf is active).
struct SgfLayerState {
    strata::kernels::SgfFieldDevice dev{};
    uint64_t vram_bytes = 0;

    // Deterministic per-layer host shadow counters (zero D2H sync during prefill or steady decode,
    // and per-layer independent so layer-major prefill works seamlessly).
    int32_t host_n_anchor = 0;
    int32_t host_n_gist = 0;
    int32_t host_n_recalled = 0;
    int32_t host_n_window = 0;
    int64_t host_total_seen = 0;
    int64_t host_merges = 0;
    int32_t host_absorbs = 0;
    double host_absorb_ms = 0.0;

    void reset_host_shadow() {
        host_n_anchor = 0;
        host_n_gist = 0;
        host_n_recalled = 0;
        host_n_window = 0;
        host_total_seen = 0;
    }

    /// Ensures room in `window` for `incoming_win_tokens` by running GPU batch absorption (drain B = 256)
    /// whenever needed, updating host shadow counters deterministically.
    void ensure_window_room(int incoming_tokens, void* stream, bool keep_decode_headroom = false);

    /// Append `n_tok` (`<= 256`) pre-RoPE K/V during prefill (absorbing beforehand if needed).
    void prefill_append(const float* k_pre, const float* v_cur, int n_tok, int64_t pos0, void* stream);

    /// Update host shadow after `n_keep` committed decode tokens, launching GPU absorption if window
    /// exceeds `window_cap - kSgfDecodeHeadroom`. Returns true if absorption was launched.
    bool note_decode_commit(int n_keep, void* stream);
};

struct SgfTelemetry {
    int64_t total_seen = 0;
    int32_t n_anchor = 0;
    int32_t n_gist = 0;
    int32_t n_recalled = 0;
    int32_t n_window = 0;
    int32_t total_slots = 0;
    int64_t merges_total = 0;
    int32_t absorbs_total = 0;
    double absorb_ms_total = 0.0;
    uint64_t vram_bytes = 0;
};

/// Build the single shared native base-theta RoPE table (zero YaRN distortion) in float64 on host and upload.
bool sgf_build_native_rope_table(float* d_cos, float* d_sin, double freq_base,
                                 int max_frame_pos = strata::kernels::kSgfMaxFramePos,
                                 int n_rot = strata::kernels::kSgfNRot);

/// Advance host shadows for all QSA layers after a decode commit (`n_keep`) and trigger GPU batch
/// absorption if `window` reaches the decode headroom threshold. Returns true if any layer absorbed.
bool sgf_maybe_absorb_all_layers(QsaState* states, int64_t n_states, int n_keep, void* stream);

/// Ensure decode headroom across all QSA layers right after prefill finishes so the first decode
/// window always has room for up to `kSgfMaxSpecT` tokens.
void sgf_ensure_decode_headroom_all(QsaState* states, int64_t n_states, void* stream);

/// Clear / finalize `[recalled]` across all QSA layers.
void sgf_recalled_clear_all(QsaState* states, int64_t n_states, void* stream);
void sgf_recalled_finalize_all(QsaState* states, int64_t n_states, int n_recalled, void* stream);

/// Collect aggregate SGF telemetry across `states[0..n_states)`.
SgfTelemetry sgf_collect_telemetry(const QsaState* states, int64_t n_states);

}  // namespace strata::core
