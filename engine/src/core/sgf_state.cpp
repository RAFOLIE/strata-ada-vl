// src/core/sgf_state.cpp - Strata v11 Wave 2: SGF runtime config, per-layer state & telemetry.
#include "strata/core/sgf_state.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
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
    if (preset == strata::kernels::SgfPreset::Compact) return "compact";
    if (preset == strata::kernels::SgfPreset::Agent)   return "agent";
    return "wide";
}

const char* sgf_dtype_name(strata::kernels::SgfDtype dtype) {
    return dtype == strata::kernels::SgfDtype::Fp16 ? "fp16" : "int8";
}

bool sgf_parse_preset(const char* s, strata::kernels::SgfPreset& out) {
    if (ieq(s, "compact")) { out = strata::kernels::SgfPreset::Compact; return true; }
    if (ieq(s, "wide"))    { out = strata::kernels::SgfPreset::Wide;    return true; }
    if (ieq(s, "agent"))   { out = strata::kernels::SgfPreset::Agent;   return true; }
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

void sgf_mask_anchor_ranges_all(QsaState* states, int64_t n_states,
                                const strata::kernels::SgfAnchorMaskRanges& ranges, void* stream) {
    if (!states || n_states <= 0 || ranges.count <= 0) return;
    for (int64_t j = 0; j < n_states; ++j) {
        if (states[j].sgf != nullptr) {
            strata::kernels::sgf_mask_anchor_ranges(states[j].sgf->dev, ranges, stream);
        }
    }
}

namespace {

// Reusable pinned host staging buffer for sparse SGF D2H/H2D transfers (avoids pageable bounce-buffer stalls).
struct SgfPinnedStage {
    std::mutex mu;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    int dev = -1;

    uint8_t* ensure(size_t need, int cur_dev) {
        if (ptr && cap >= need && dev == cur_dev) return ptr;
        if (ptr) {
            (void) cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
        }
        const size_t alloc_b = std::max<size_t>(need, size_t(8) << 20);
        if (cudaHostAlloc(reinterpret_cast<void**>(&ptr), alloc_b, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            ptr = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = alloc_b;
        dev = cur_dev;
        return ptr;
    }
};

SgfPinnedStage& sgf_pinned_stage() {
    static SgfPinnedStage st;
    return st;
}

constexpr uint32_t kSgfSparseMagic = 0x53474653u;   // "SGFS"
constexpr uint32_t kSgfSparseVersion = 1u;

struct SgfSparseHeader {
    uint32_t magic = kSgfSparseMagic;
    uint32_t version = kSgfSparseVersion;
    uint64_t expected_dev_bytes = 0;
    int32_t dtype = 0;
    int32_t n_kv = 0;
    int32_t head_dim = 0;
    int32_t total_cap = 0;
    int32_t n_spans = 0;
    int32_t n_gist = 0;
    int32_t span_off[5]{};
    int32_t span_len[5]{};
    strata::kernels::SgfControl ctrl{};
};

inline size_t sgf_slot_bytes_per_head(const strata::kernels::SgfLayout& lay) {
    const size_t hd = static_cast<size_t>(lay.head_dim);
    const size_t kv_b = (lay.dtype == strata::kernels::SgfDtype::Fp16)
                            ? (2u * hd * sizeof(uint16_t))
                            : (2u * hd * sizeof(int8_t) + 2u * (hd / strata::kernels::kSgfKvGroup) * sizeof(uint16_t));
    // 6 per-slot 4-byte metadata arrays: mass, log_bias, rep_pos, frame_pos, activity, valid
    return kv_b + 6u * sizeof(float);
}

inline size_t sgf_sparse_payload_bytes(const strata::kernels::SgfLayout& lay, int32_t total_active_slots, int32_t n_gist) {
    const size_t n_kv = static_cast<size_t>(lay.n_head_kv);
    const size_t slot_b = static_cast<size_t>(total_active_slots) * n_kv * sgf_slot_bytes_per_head(lay);
    const size_t gist_aux_b = static_cast<size_t>(n_gist) * n_kv * 2u * sizeof(float);
    return sizeof(SgfSparseHeader) + slot_b + gist_aux_b;
}

inline int sgf_collect_active_spans(const strata::kernels::SgfLayout& lay, const strata::kernels::SgfControl& ctrl,
                                    int32_t (&off)[5], int32_t (&len)[5], int32_t& total_slots) {
    int n = 0;
    total_slots = 0;
    auto push = [&](int32_t o, int32_t l) {
        if (l <= 0) return;
        off[n] = o;
        len[n] = l;
        total_slots += l;
        ++n;
    };
    const int32_t na = std::clamp(ctrl.n_anchor, 0, lay.anchor_cap);
    const int32_t ng = std::clamp(ctrl.n_gist, 0, lay.gist_cap);
    const int32_t nr = std::clamp(ctrl.n_recalled, 0, lay.recalled_cap);
    const int32_t nw = std::clamp(ctrl.n_window, 0, lay.window_cap);
    push(lay.off_anchor, na);
    push(lay.off_gist, ng);
    push(lay.off_recalled, nr);
    if (nw > 0 && lay.window_cap > 0) {
        const int32_t wh = ((ctrl.win_head % lay.window_cap) + lay.window_cap) % lay.window_cap;
        const int32_t first = std::min(nw, lay.window_cap - wh);
        const int32_t second = nw - first;
        push(lay.off_window + wh, first);
        push(lay.off_window, second);
    }
    return n;
}

inline bool sgf_sync_stream(cudaStream_t cs) {
    return (cs ? cudaStreamSynchronize(cs) : cudaDeviceSynchronize()) == cudaSuccess;
}

// Queue D2H (dir == cudaMemcpyDeviceToHost) or H2D (dir == cudaMemcpyHostToDevice) copies for one layer's
// sparse payload into/from contiguous pinned buffer `buf` starting right after SgfSparseHeader.
bool sgf_queue_sparse_transfers(const strata::kernels::SgfFieldDevice& dev, const SgfSparseHeader& hdr,
                                uint8_t* payload, cudaMemcpyKind dir, cudaStream_t cs) {
    const auto& lay = dev.lay;
    const size_t n_kv = static_cast<size_t>(lay.n_head_kv);
    const size_t tc = static_cast<size_t>(lay.total_cap);
    const size_t hd = static_cast<size_t>(lay.head_dim);
    const size_t ng_scale = hd / strata::kernels::kSgfKvGroup;
    uint8_t* cur = payload;

    auto xfer = [&](void* dev_ptr, size_t bytes) -> bool {
        if (bytes == 0) return true;
        const cudaError_t e = (dir == cudaMemcpyDeviceToHost)
                                  ? cudaMemcpyAsync(cur, dev_ptr, bytes, cudaMemcpyDeviceToHost, cs)
                                  : cudaMemcpyAsync(dev_ptr, cur, bytes, cudaMemcpyHostToDevice, cs);
        cur += bytes;
        return e == cudaSuccess;
    };

    for (int sp = 0; sp < hdr.n_spans; ++sp) {
        const size_t so = static_cast<size_t>(hdr.span_off[sp]);
        const size_t sl = static_cast<size_t>(hdr.span_len[sp]);
        for (size_t h = 0; h < n_kv; ++h) {
            const size_t base_slot = h * tc + so;
            if (lay.dtype == strata::kernels::SgfDtype::Fp16) {
                if (!xfer(dev.k_f16 + base_slot * hd, sl * hd * sizeof(uint16_t))) return false;
                if (!xfer(dev.v_f16 + base_slot * hd, sl * hd * sizeof(uint16_t))) return false;
            } else {
                if (!xfer(dev.k_q + base_slot * hd, sl * hd * sizeof(int8_t))) return false;
                if (!xfer(dev.v_q + base_slot * hd, sl * hd * sizeof(int8_t))) return false;
                if (!xfer(dev.k_scale + base_slot * ng_scale, sl * ng_scale * sizeof(uint16_t))) return false;
                if (!xfer(dev.v_scale + base_slot * ng_scale, sl * ng_scale * sizeof(uint16_t))) return false;
            }
            if (!xfer(dev.mass + base_slot, sl * sizeof(float))) return false;
            if (!xfer(dev.log_bias + base_slot, sl * sizeof(float))) return false;
            if (!xfer(dev.rep_pos + base_slot, sl * sizeof(float))) return false;
            if (!xfer(dev.frame_pos + base_slot, sl * sizeof(float))) return false;
            if (!xfer(dev.activity + base_slot, sl * sizeof(float))) return false;
            if (!xfer(dev.valid + base_slot, sl * sizeof(int32_t))) return false;
        }
    }
    if (hdr.n_gist > 0) {
        const size_t gc = static_cast<size_t>(lay.gist_cap);
        const size_t ng = static_cast<size_t>(hdr.n_gist);
        for (size_t h = 0; h < n_kv; ++h) {
            if (!xfer(dev.gist_inv_norm + h * gc, ng * sizeof(float))) return false;
            if (!xfer(dev.gist_cost_bias + h * gc, ng * sizeof(float))) return false;
        }
    }
    return true;
}

}  // namespace

size_t sgf_snapshot_estimate_bytes(const QsaState* states, int64_t n_states) {
    if (!states || n_states <= 0) return 0;
    size_t total = 0;
    for (int64_t j = 0; j < n_states; ++j) {
        const SgfLayerState* s = states[j].sgf;
        if (!s) continue;
        const int32_t active_slots = std::clamp(s->host_n_anchor, 0, s->dev.lay.anchor_cap) +
                                     std::clamp(s->host_n_gist, 0, s->dev.lay.gist_cap) +
                                     std::clamp(s->host_n_recalled, 0, s->dev.lay.recalled_cap) +
                                     std::clamp(s->host_n_window, 0, s->dev.lay.window_cap);
        total += sgf_sparse_payload_bytes(s->dev.lay, active_slots, std::clamp(s->host_n_gist, 0, s->dev.lay.gist_cap));
    }
    return total;
}

bool sgf_snapshot_all_layers(const QsaState* states, int64_t n_states, SgfSessionSnapshot& out, void* stream) {
    out.logical_pos = 0;
    out.layers.clear();
    if (!states || n_states <= 0) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!sgf_sync_stream(cs)) return false;

    int cur_dev = 0;
    (void) cudaGetDevice(&cur_dev);
    SgfPinnedStage& stage = sgf_pinned_stage();
    std::lock_guard<std::mutex> lk(stage.mu);

    // Step 1: Collect active SGF layers and fetch their 64-byte SgfControl blocks in one pinned D2H batch.
    std::vector<const SgfLayerState*> active;
    active.reserve(static_cast<size_t>(n_states));
    for (int64_t j = 0; j < n_states; ++j) {
        const SgfLayerState* s = states[j].sgf;
        if (!s) continue;
        if (!s->dev_base || s->dev_bytes == 0 || !s->dev.ctrl) {
            out.layers.clear();
            return false;
        }
        active.push_back(s);
    }
    if (active.empty()) return false;

    const size_t ctrl_batch_bytes = active.size() * sizeof(strata::kernels::SgfControl);
    uint8_t* ctrl_stage = stage.ensure(ctrl_batch_bytes, cur_dev);
    if (!ctrl_stage) return false;
    for (size_t i = 0; i < active.size(); ++i) {
        if (cudaMemcpyAsync(ctrl_stage + i * sizeof(strata::kernels::SgfControl), active[i]->dev.ctrl,
                            sizeof(strata::kernels::SgfControl), cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
            return false;
        }
    }
    if (!sgf_sync_stream(cs)) return false;

    std::vector<SgfSparseHeader> hdrs(active.size());
    std::vector<size_t> layer_sizes(active.size());
    size_t total_stage_bytes = 0;
    for (size_t i = 0; i < active.size(); ++i) {
        const SgfLayerState* s = active[i];
        SgfSparseHeader& h = hdrs[i];
        std::memcpy(&h.ctrl, ctrl_stage + i * sizeof(strata::kernels::SgfControl), sizeof(strata::kernels::SgfControl));
        h.expected_dev_bytes = s->dev_bytes;
        h.dtype = static_cast<int32_t>(s->dev.lay.dtype);
        h.n_kv = s->dev.lay.n_head_kv;
        h.head_dim = s->dev.lay.head_dim;
        h.total_cap = s->dev.lay.total_cap;
        h.n_gist = std::clamp(h.ctrl.n_gist, 0, s->dev.lay.gist_cap);
        int32_t active_slots = 0;
        h.n_spans = sgf_collect_active_spans(s->dev.lay, h.ctrl, h.span_off, h.span_len, active_slots);
        layer_sizes[i] = sgf_sparse_payload_bytes(s->dev.lay, active_slots, h.n_gist);
        total_stage_bytes += layer_sizes[i];
    }

    // Step 2: Queue all sparse D2H transfers into one contiguous pinned host staging buffer, then single sync.
    uint8_t* pin = stage.ensure(total_stage_bytes, cur_dev);
    if (!pin) return false;
    size_t offset = 0;
    for (size_t i = 0; i < active.size(); ++i) {
        std::memcpy(pin + offset, &hdrs[i], sizeof(SgfSparseHeader));
        if (!sgf_queue_sparse_transfers(active[i]->dev, hdrs[i], pin + offset + sizeof(SgfSparseHeader),
                                        cudaMemcpyDeviceToHost, cs)) {
            out.layers.clear();
            return false;
        }
        offset += layer_sizes[i];
    }
    if (!sgf_sync_stream(cs)) {
        out.layers.clear();
        return false;
    }

    // Step 3: Materialize compact per-layer vectors from pinned buffer.
    out.layers.reserve(active.size());
    offset = 0;
    int64_t pos = -1;
    for (size_t i = 0; i < active.size(); ++i) {
        const SgfLayerState* s = active[i];
        if (pos < 0) pos = s->host_total_seen;
        SgfLayerSnapshot ls;
        ls.host_n_anchor = s->host_n_anchor;
        ls.host_n_gist = s->host_n_gist;
        ls.host_n_recalled = s->host_n_recalled;
        ls.host_n_window = s->host_n_window;
        ls.host_total_seen = s->host_total_seen;
        ls.host_merges = s->host_merges;
        ls.host_absorbs = s->host_absorbs;
        ls.expected_dev_bytes = s->dev_bytes;
        ls.raw_bytes.resize(layer_sizes[i]);
        std::memcpy(ls.raw_bytes.data(), pin + offset, layer_sizes[i]);
        offset += layer_sizes[i];
        out.layers.push_back(std::move(ls));
    }
    out.logical_pos = pos >= 0 ? pos : 0;
    return !out.layers.empty();
}

bool sgf_restore_all_layers(QsaState* states, int64_t n_states, const SgfSessionSnapshot& snap, void* stream) {
    if (!states || n_states <= 0 || !snap.valid()) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    std::vector<SgfLayerState*> active;
    active.reserve(snap.layers.size());
    for (int64_t j = 0; j < n_states; ++j) {
        if (states[j].sgf) active.push_back(states[j].sgf);
    }
    if (active.size() != snap.layers.size()) return false;

    size_t total_stage_bytes = 0;
    for (size_t i = 0; i < active.size(); ++i) {
        const SgfLayerState* s = active[i];
        const SgfLayerSnapshot& ls = snap.layers[i];
        if (!s->dev_base || !s->dev.ctrl || ls.raw_bytes.size() < sizeof(SgfSparseHeader)) return false;
        SgfSparseHeader hdr{};
        std::memcpy(&hdr, ls.raw_bytes.data(), sizeof(SgfSparseHeader));
        if (hdr.magic != kSgfSparseMagic || hdr.version != kSgfSparseVersion ||
            hdr.expected_dev_bytes != s->dev_bytes ||
            hdr.dtype != static_cast<int32_t>(s->dev.lay.dtype) ||
            hdr.n_kv != s->dev.lay.n_head_kv || hdr.head_dim != s->dev.lay.head_dim ||
            hdr.total_cap != s->dev.lay.total_cap || hdr.n_spans < 0 || hdr.n_spans > 5) {
            return false;
        }
        int32_t total_slots = 0;
        for (int sp = 0; sp < hdr.n_spans; ++sp) {
            if (hdr.span_off[sp] < 0 || hdr.span_len[sp] < 0 ||
                hdr.span_off[sp] + hdr.span_len[sp] > s->dev.lay.total_cap) return false;
            total_slots += hdr.span_len[sp];
        }
        if (hdr.n_gist < 0 || hdr.n_gist > s->dev.lay.gist_cap) return false;
        if (ls.raw_bytes.size() != sgf_sparse_payload_bytes(s->dev.lay, total_slots, hdr.n_gist)) return false;
        total_stage_bytes += ls.raw_bytes.size();
    }

    int cur_dev = 0;
    (void) cudaGetDevice(&cur_dev);
    SgfPinnedStage& stage = sgf_pinned_stage();
    std::lock_guard<std::mutex> lk(stage.mu);
    uint8_t* pin = stage.ensure(total_stage_bytes, cur_dev);
    if (!pin) return false;

    size_t offset = 0;
    for (size_t i = 0; i < active.size(); ++i) {
        SgfLayerState* s = active[i];
        const SgfLayerSnapshot& ls = snap.layers[i];
        std::memcpy(pin + offset, ls.raw_bytes.data(), ls.raw_bytes.size());
        SgfSparseHeader hdr{};
        std::memcpy(&hdr, pin + offset, sizeof(SgfSparseHeader));

        // Clear all valid flags before restoring active spans so inactive/rolled-back slots can never leak.
        const size_t valid_bytes = static_cast<size_t>(s->dev.lay.n_head_kv) *
                                   static_cast<size_t>(s->dev.lay.total_cap) * sizeof(int32_t);
        if (cudaMemsetAsync(s->dev.valid, 0, valid_bytes, cs) != cudaSuccess) return false;
        if (!sgf_queue_sparse_transfers(s->dev, hdr, pin + offset + sizeof(SgfSparseHeader),
                                        cudaMemcpyHostToDevice, cs)) {
            return false;
        }
        if (cudaMemcpyAsync(s->dev.ctrl, &reinterpret_cast<SgfSparseHeader*>(pin + offset)->ctrl,
                            sizeof(strata::kernels::SgfControl), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            return false;
        }
        s->host_n_anchor = ls.host_n_anchor;
        s->host_n_gist = ls.host_n_gist;
        s->host_n_recalled = ls.host_n_recalled;
        s->host_n_window = ls.host_n_window;
        s->host_total_seen = ls.host_total_seen;
        s->host_merges = ls.host_merges;
        s->host_absorbs = ls.host_absorbs;
        offset += ls.raw_bytes.size();
    }
    return sgf_sync_stream(cs);
}

void sgf_set_recall_bias_scale_all(QsaState* states, int64_t n_states, float scale, void* stream) {
    if (!states || n_states <= 0 || !std::isfinite(scale) || scale < 0.0f) return;
    // Explicit env var always wins over dynamic per-query scaling.
    if (const char* env = std::getenv("STRATA_SGF_RECALL_BIAS_SCALE"); env != nullptr && env[0] != '\0') {
        return;
    }
    for (int64_t j = 0; j < n_states; ++j) {
        if (states[j].sgf != nullptr) {
            strata::kernels::sgf_set_recall_bias_scale(states[j].sgf->dev, scale, stream);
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
