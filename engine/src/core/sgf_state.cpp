// src/core/sgf_state.cpp - Strata v11 Wave 2: SGF runtime config, per-layer state & telemetry.
#include "strata/core/sgf_state.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::core {
namespace {

SgfConfig g_sgf_cfg{};

bool ieq(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = *a >= 'A' && *a <= 'Z' ? (char) (*a - 'A' + 'a') : *a;
        char cb = *b >= 'A' && *b <= 'Z' ? (char) (*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

}  // namespace

void sgf_set_config(const SgfConfig& cfg) { g_sgf_cfg = cfg; }
const SgfConfig& sgf_config() { return g_sgf_cfg; }
bool sgf_enabled() { return g_sgf_cfg.enabled; }

const char* sgf_preset_name(strata::kernels::SgfPreset preset) {
    return preset == strata::kernels::SgfPreset::Compact ? "compact" : "wide";
}

const char* sgf_dtype_name(strata::kernels::SgfDtype dtype) {
    return dtype == strata::kernels::SgfDtype::Fp16 ? "fp16" : "int8";
}

bool sgf_parse_preset(const char* s, strata::kernels::SgfPreset& out) {
    if (ieq(s, "compact")) { out = strata::kernels::SgfPreset::Compact; return true; }
    if (ieq(s, "wide"))    { out = strata::kernels::SgfPreset::Wide;    return true; }
    return false;
}

bool sgf_parse_dtype(const char* s, strata::kernels::SgfDtype& out) {
    if (ieq(s, "int8") || ieq(s, "q8")) { out = strata::kernels::SgfDtype::Int8; return true; }
    if (ieq(s, "fp16") || ieq(s, "f16")) { out = strata::kernels::SgfDtype::Fp16; return true; }
    return false;
}

void SgfLayerState::ensure_window_room(int incoming_tokens, void* stream, bool keep_decode_headroom) {
    if (incoming_tokens < 0) return;
    const int anchor_room = dev.lay.anchor_cap - host_n_anchor;
    const int to_anchor = std::min(incoming_tokens, anchor_room);
    const int to_window = incoming_tokens - to_anchor;
    const int limit = keep_decode_headroom
                          ? std::max(0, dev.lay.window_cap - strata::kernels::kSgfDecodeHeadroom)
                          : dev.lay.window_cap;
    while (host_n_window + to_window > limit && host_n_window > 0) {
        const int drain = std::min(dev.lay.bridge_cap, host_n_window);
        const int next_n_window = host_n_window - drain;
        const bool is_last_drain = (next_n_window + to_window <= limit || next_n_window <= 0);
        const auto t0 = std::chrono::steady_clock::now();
        strata::kernels::sgf_absorb_batch(dev, drain, stream, is_last_drain);
        const auto t1 = std::chrono::steady_clock::now();
        host_absorb_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        const int free_gist = dev.lay.gist_cap - host_n_gist;
        const int n_direct = std::min(drain, free_gist);
        const int n_merge = drain - n_direct;
        host_n_window = next_n_window;
        host_n_gist += n_direct;
        host_merges += (int64_t) n_merge;
        host_absorbs += 1;
    }
}

void SgfLayerState::prefill_append(const float* k_pre, const float* v_cur, int n_tok, int64_t pos0, void* stream) {
    if (n_tok <= 0) return;
    ensure_window_room(n_tok, stream, false);
    strata::kernels::sgf_prefill_append(dev, k_pre, v_cur, n_tok, pos0, stream);

    const int anchor_room = dev.lay.anchor_cap - host_n_anchor;
    const int to_anchor = std::min(n_tok, anchor_room);
    const int to_window = n_tok - to_anchor;
    host_n_anchor += to_anchor;
    host_n_window += to_window;
    host_total_seen += (int64_t) n_tok;
}

bool SgfLayerState::note_decode_commit(int n_keep, void* stream) {
    if (n_keep <= 0) return false;
    const int anchor_room = dev.lay.anchor_cap - host_n_anchor;
    const int to_anchor = std::min(n_keep, anchor_room);
    const int to_window = n_keep - to_anchor;
    host_n_anchor += to_anchor;
    host_n_window += to_window;
    host_total_seen += (int64_t) n_keep;

    const int limit = std::max(0, dev.lay.window_cap - strata::kernels::kSgfDecodeHeadroom);
    if (host_n_window > limit) {
        ensure_window_room(0, stream, true);
        return true;
    }
    return false;
}

bool sgf_build_native_rope_table(float* d_cos, float* d_sin, double freq_base, int max_frame_pos, int n_rot) {
    if (!d_cos || !d_sin || max_frame_pos <= 0 || n_rot <= 0 || (n_rot % 2) != 0) return false;
    // Always use native unscaled base-theta RoPE (zero YaRN distortion since composed frame <= ~10K << 262K).
    strata::kernels::RopeScaling native_sc;
    native_sc.type = strata::kernels::RopeScalingType::None;
    native_sc.freq_base = freq_base > 1.0 ? freq_base : 10000000.0;

    const size_t elems = (size_t) max_frame_pos * (size_t) (n_rot / 2);
    std::vector<float> h_cos(elems), h_sin(elems);
    strata::kernels::build_rope_table(n_rot, native_sc, max_frame_pos, h_cos.data(), h_sin.data());
    if (cudaMemcpy(d_cos, h_cos.data(), elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_sin, h_sin.data(), elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "sgf_state: uploading shared native RoPE table failed\n");
        return false;
    }
    return true;
}

bool sgf_maybe_absorb_all_layers(QsaState* states, int64_t n_states, int n_keep, void* stream) {
    if (!states || n_states <= 0 || n_keep <= 0) return false;
    bool absorbed = false;
    for (int64_t j = 0; j < n_states; ++j) {
        if (states[j].sgf != nullptr) {
            if (states[j].sgf->note_decode_commit(n_keep, stream)) absorbed = true;
        }
    }
    return absorbed;
}

void sgf_ensure_decode_headroom_all(QsaState* states, int64_t n_states, void* stream) {
    if (!states || n_states <= 0) return;
    for (int64_t j = 0; j < n_states; ++j) {
        if (states[j].sgf != nullptr) {
            states[j].sgf->ensure_window_room(0, stream, true);
        }
    }
}

void sgf_recalled_clear_all(QsaState* states, int64_t n_states, void* stream) {
    if (!states || n_states <= 0) return;
    for (int64_t j = 0; j < n_states; ++j) {
        if (states[j].sgf != nullptr) {
            strata::kernels::sgf_recalled_clear(states[j].sgf->dev, stream);
            states[j].sgf->host_n_recalled = 0;
        }
    }
}

void sgf_recalled_finalize_all(QsaState* states, int64_t n_states, int n_recalled, void* stream) {
    if (!states || n_states <= 0) return;
    for (int64_t j = 0; j < n_states; ++j) {
        if (states[j].sgf != nullptr) {
            const int nr = std::clamp(n_recalled, 0, states[j].sgf->dev.lay.recalled_cap);
            strata::kernels::sgf_recalled_finalize(states[j].sgf->dev, nr, stream);
            states[j].sgf->host_n_recalled = nr;
        }
    }
}

SgfTelemetry sgf_collect_telemetry(const QsaState* states, int64_t n_states) {
    SgfTelemetry t;
    if (!states || n_states <= 0) return t;
    bool first = true;
    for (int64_t j = 0; j < n_states; ++j) {
        const SgfLayerState* s = states[j].sgf;
        if (!s) continue;
        if (first) {
            t.total_seen = s->host_total_seen;
            t.n_anchor = s->host_n_anchor;
            t.n_gist = s->host_n_gist;
            t.n_recalled = s->host_n_recalled;
            t.n_window = s->host_n_window;
            t.total_slots = s->dev.lay.total_cap;
            first = false;
        }
        t.merges_total += s->host_merges;
        t.absorbs_total += s->host_absorbs;
        t.absorb_ms_total += s->host_absorb_ms;
        t.vram_bytes += s->vram_bytes;
    }
    return t;
}

}  // namespace strata::core
