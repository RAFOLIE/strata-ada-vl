// include/strata/core/substrate_layout.hpp - Pure-POD single-ownership substrate descriptors.
//
// Separates long-lived immutable weights, persistent session state, and transient execution
// arenas with zero vtables or STL containers so these views cross the Layer 3 C ABI boundary
// between strata-host.exe and strata-runtime.dll without ABI fragility.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strata::core {

struct WeightSubstrateView {
    const void* d_dense_trunk = nullptr;
    uint64_t d_dense_bytes = 0;
    const void* d_lm_head = nullptr;
    uint64_t d_lm_head_bytes = 0;
    const void* d_mtp_weights = nullptr;
    uint64_t d_mtp_bytes = 0;
    const void* h_shared_pack_view = nullptr;
    uint64_t h_shared_pack_bytes = 0;
    uint32_t n_layers = 0;
    uint32_t n_experts_per_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint32_t expert_topk = 0;
    uint32_t kv_mode = 0;  // 0 = elastic, 1 = sgf
};

struct SessionSubstrateView {
    void* d_main_session_base = nullptr;
    uint64_t d_main_session_bytes = 0;
    int64_t main_max_cells = 0;
    uint32_t sgf_preset = 0;
    uint32_t sgf_dtype = 0;
    uint32_t n_batch_slots = 0;
    int64_t batch_max_cells = 0;
    void* d_batch_slot_bases[8] = {nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr};
    uint64_t d_batch_slot_bytes = 0;
    void* h_batch_pinned_kv[8] = {nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr};
    uint64_t h_batch_pinned_kv_bytes = 0;
};

struct ExecutionArenaView {
    void* d_workspace_slab = nullptr;
    uint64_t d_workspace_cap_bytes = 0;
    uint64_t d_workspace_peak_bytes = 0;
    void* d_expert_cache_base = nullptr;
    uint64_t d_expert_cache_cap_bytes = 0;
    const uint64_t* h_expert_slot_offsets = nullptr;
    uint32_t expert_cache_slots = 0;
    uint32_t expert_cache_live_slots = 0;
    uint32_t eager_graphs_warmed = 0;
    uint32_t reserved = 0;
};

static_assert(std::is_standard_layout_v<WeightSubstrateView>, "WeightSubstrateView must be standard layout");
static_assert(std::is_trivially_copyable_v<WeightSubstrateView>, "WeightSubstrateView must be trivially copyable");
static_assert(std::is_standard_layout_v<SessionSubstrateView>, "SessionSubstrateView must be standard layout");
static_assert(std::is_trivially_copyable_v<SessionSubstrateView>, "SessionSubstrateView must be trivially copyable");
static_assert(std::is_standard_layout_v<ExecutionArenaView>, "ExecutionArenaView must be standard layout");
static_assert(std::is_trivially_copyable_v<ExecutionArenaView>, "ExecutionArenaView must be trivially copyable");

namespace detail {

inline uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace detail

inline uint64_t compute_weight_layout_hash(const WeightSubstrateView& v) {
    uint64_t h = 14695981039346656037ull;
    h = detail::fnv1a_mix_u64(h, 0x57545355423031ULL);  // "WTSUB01"
    h = detail::fnv1a_mix_u64(h, v.d_dense_bytes);
    h = detail::fnv1a_mix_u64(h, v.d_lm_head_bytes);
    h = detail::fnv1a_mix_u64(h, v.d_mtp_bytes);
    h = detail::fnv1a_mix_u64(h, v.h_shared_pack_bytes);
    h = detail::fnv1a_mix_u64(h, (static_cast<uint64_t>(v.n_layers) << 32) | v.n_experts_per_layer);
    h = detail::fnv1a_mix_u64(h, (static_cast<uint64_t>(v.n_embd) << 32) | v.n_vocab);
    h = detail::fnv1a_mix_u64(h, (static_cast<uint64_t>(v.expert_topk) << 32) | v.kv_mode);
    return h;
}

inline uint64_t compute_session_layout_hash(const SessionSubstrateView& v) {
    uint64_t h = 14695981039346656037ull;
    h = detail::fnv1a_mix_u64(h, 0x53535355423031ULL);  // "SSSUB01"
    h = detail::fnv1a_mix_u64(h, v.d_main_session_bytes);
    h = detail::fnv1a_mix_u64(h, static_cast<uint64_t>(v.main_max_cells));
    h = detail::fnv1a_mix_u64(h, (static_cast<uint64_t>(v.sgf_preset) << 32) | v.sgf_dtype);
    h = detail::fnv1a_mix_u64(h, static_cast<uint64_t>(v.n_batch_slots));
    h = detail::fnv1a_mix_u64(h, static_cast<uint64_t>(v.batch_max_cells));
    h = detail::fnv1a_mix_u64(h, v.d_batch_slot_bytes);
    h = detail::fnv1a_mix_u64(h, v.h_batch_pinned_kv_bytes);
    return h;
}

}  // namespace strata::core
