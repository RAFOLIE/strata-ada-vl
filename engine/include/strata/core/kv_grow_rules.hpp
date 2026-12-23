// include/strata/core/kv_grow_rules.hpp - the elastic K/V (--kv-grow) once the expert cache is known.
//
// When --kv-grow is accepted at session init, every QSA pool lives in its own VMM range with physical memory for its
// first cells only (16,384 by default; layer.cpp). From then on a request may only run once its cells are mapped, so the
// K/V must be able to grow for the whole run. It grows in two ways: the expert cache gives it the chunks of slots just
// below the prompt path's loan (the experts there are given up), and when the cache has nothing to give, new VRAM.
// The cache can give slots only with a VMM range of its own, a residency table, an expert source to compute the given-up
// experts from, and a top above its floor; without one of those the K/V still grows, from new VRAM alone. (Before, the
// whole elastic K/V was switched off in that case while its pools stayed at their first cells, and a longer prompt wrote
// past them: an illegal memory access.)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

struct KvGrowStart {
    bool on = false;          ///< the K/V grows before a request that needs more cells (the pools are elastic)
    bool from_cache = false;  ///< ... and the expert cache gives it slots; false: new VRAM only, the cache stays whole
};

/// `pools_elastic`: the session's pools were made elastic at init (qsa_kv_elastic()). `cache_vmm`: the expert cache
/// is one VMM range; `residency`: a residency table on the device and the host; `source`: an expert source; `top`: the
/// slot the K/V may take room below (the prompt path's loan starts there); `floor`: the slots the cache always keeps.
inline KvGrowStart kv_grow_start(bool pools_elastic, bool cache_vmm, bool residency, bool source, int64_t top,
                                 int64_t floor) {
    KvGrowStart s;
    s.on = pools_elastic;
    s.from_cache = pools_elastic && cache_vmm && residency && source && top > floor;
    return s;
}

/// The cells one grow maps for a request that needs `cells`: whole steps of `step` cells, at most the context.
inline int64_t kv_grow_target(int64_t cells, int64_t step, int64_t max_context) {
    return std::min<int64_t>(max_context, (cells + step - 1) / step * step);
}

// ================================ Strata v8 Hybrid Elastic 1M ================================
//
// Pure C++ VMM alignment math and ladder/hysteresis policy for single-GPU Hybrid Elastic 1M
// (Plan A: 10-layer idx_pooled + shared RoPE cos/sin VMM; Plan B: dynamic active_slots k_q/v_q VMM).
// Zero CUDA headers: unit-testable directly on CPU.

inline constexpr uint64_t kVmmGranularityDefault = 2ull << 20;   ///< 2 MiB CUDA VMM granularity
inline constexpr int64_t kHybridStepCells = 16384;               ///< 16K cells = exact 2 MiB multiple across all arrays
inline constexpr int64_t kHybridDefaultMaxVramCells = 131072;    ///< 128K default hot VRAM window
inline constexpr int64_t kHybridMaxVramCellsCap = 262144;        ///< 256K ceiling (for optional A/B)
inline constexpr int64_t kHybridMilestoneAVramCells = 32768;     ///< 32K fixed VRAM window (Milestone A smoke)

/// Total logical `idx_pooled` rows reserved in VA for `max_cells` (`max_cells / idx_block + 2`).
inline int64_t hybrid_idx_pooled_total_rows(int64_t max_cells, int64_t idx_block = 4) {
    if (max_cells <= 0 || idx_block <= 0) return 0;
    return max_cells / idx_block + 2;
}

/// Total VMM chunks reserved in VA for one layer's `idx_pooled`.
inline int64_t hybrid_idx_pooled_total_chunks(int64_t max_cells, int64_t idx_block = 4, int64_t idx_dim = 128,
                                              uint64_t gran = kVmmGranularityDefault) {
    if (max_cells <= 0 || idx_block <= 0 || idx_dim <= 0 || gran == 0) return 0;
    const uint64_t bytes = (uint64_t) hybrid_idx_pooled_total_rows(max_cells, idx_block) * (uint64_t) idx_dim * 4ull;
    return (int64_t) ((bytes + gran - 1) / gran);
}

/// Exact `idx_pooled` VMM chunks per QSA layer required so `upto <= cells` (including the moving spare row
/// `cells / idx_block`, i.e., `cells / idx_block + 1` rows) is 100% mapped.
inline int64_t hybrid_idx_pooled_chunks(int64_t cells, int64_t max_cells, int64_t idx_block = 4, int64_t idx_dim = 128,
                                        uint64_t gran = kVmmGranularityDefault) {
    if (max_cells <= 0 || idx_block <= 0 || idx_dim <= 0 || gran == 0) return 0;
    const int64_t clamped = std::clamp<int64_t>(cells, 1, max_cells);
    const int64_t max_rows = hybrid_idx_pooled_total_rows(max_cells, idx_block);
    const int64_t rows = std::min<int64_t>(max_rows, clamped / idx_block + 1);
    const uint64_t bytes = (uint64_t) rows * (uint64_t) idx_dim * 4ull;
    return (int64_t) ((bytes + gran - 1) / gran);
}

/// Exact VMM chunks for one shared RoPE table (`cos_tab` or `sin_tab`) to cover positions `[0, cells)`.
inline int64_t hybrid_rope_chunks(int64_t cells, int64_t max_cells, int64_t n_rot = 64,
                                  uint64_t gran = kVmmGranularityDefault) {
    if (max_cells <= 0 || n_rot <= 1 || gran == 0) return 0;
    const int64_t clamped = std::clamp<int64_t>(cells, 1, max_cells);
    const uint64_t bytes = (uint64_t) clamped * (uint64_t) (n_rot / 2) * 4ull;
    return (int64_t) ((bytes + gran - 1) / gran);
}

/// Exact safe cell capacity backed by `mapped_idx_chunks` (per-layer `idx_pooled`) and `mapped_rope_chunks`
/// (shared `cos_tab`/`sin_tab`). Every `upto <= result` has `pooled[0 .. upto/idx_block]` and `rope[0 .. upto-1]`
/// completely mapped. For Qwen4-35B-A3B at 2 MiB granularity: `k` chunks => `k * 16384 - 1` (e.g. `16383` @ 1 chunk,
/// `1048575` @ 64 chunks, `1048576` @ 65 `idx_pooled` + 64 RoPE chunks).
inline int64_t hybrid_meta_safe_cells(int64_t mapped_idx_chunks, int64_t mapped_rope_chunks, int64_t max_cells,
                                      int64_t idx_block = 4, int64_t idx_dim = 128, int64_t n_rot = 64,
                                      uint64_t gran = kVmmGranularityDefault) {
    if (mapped_idx_chunks <= 0 || mapped_rope_chunks <= 0 || max_cells <= 0 || idx_block <= 0 || idx_dim <= 0 ||
        n_rot <= 1 || gran == 0)
        return 0;
    const uint64_t idx_row_bytes = (uint64_t) idx_dim * 4ull;
    const int64_t mapped_idx_rows = (int64_t) (((uint64_t) mapped_idx_chunks * gran) / idx_row_bytes);
    const int64_t full_need_rows = max_cells / idx_block + 1;
    int64_t idx_safe = 0;
    if (mapped_idx_rows >= full_need_rows) idx_safe = max_cells;
    else if (mapped_idx_rows > 0) idx_safe = mapped_idx_rows * idx_block - 1;
    const uint64_t rope_row_bytes = (uint64_t) (n_rot / 2) * 4ull;
    const int64_t rope_safe = (int64_t) (((uint64_t) mapped_rope_chunks * gran) / rope_row_bytes);
    return std::min<int64_t>(max_cells, std::min<int64_t>(idx_safe, rope_safe));
}

/// Exact VMM chunks for one layer's INT8 `k_q` (or `v_q`) array to hold `slots` page slots.
inline int64_t hybrid_kv_code_chunks(int64_t slots, int64_t n_head_kv = 2, int64_t page_size = 4,
                                     int64_t head_dim = 256, uint64_t gran = kVmmGranularityDefault) {
    if (slots <= 0 || n_head_kv <= 0 || page_size <= 0 || head_dim <= 0 || gran == 0) return 0;
    const uint64_t per_slot = (uint64_t) n_head_kv * (uint64_t) page_size * (uint64_t) head_dim;
    const uint64_t bytes = (uint64_t) slots * per_slot;
    return (int64_t) ((bytes + gran - 1) / gran);
}

/// Total VMM-backed physical bytes across all `n_qsa_layers` for `(meta_cells, vram_cells)` (excludes fixed
/// `k_scale`/`v_scale` and `KvStreamMap` arena bytes). When `vram_slots_elastic == false` (Milestone A), only
/// `idx_pooled` + shared `RoPE` VMM bytes are counted.
inline uint64_t hybrid_vmm_bytes(int64_t meta_cells, int64_t vram_cells, int64_t max_cells, bool vram_slots_elastic,
                                 int64_t n_qsa_layers = 10, int64_t page_size = 4, int64_t n_head_kv = 2,
                                 int64_t head_dim = 256, int64_t idx_block = 4, int64_t idx_dim = 128,
                                 int64_t n_rot = 64, uint64_t gran = kVmmGranularityDefault) {
    if (n_qsa_layers <= 0 || page_size <= 0 || gran == 0) return 0;
    const int64_t idx_c = hybrid_idx_pooled_chunks(meta_cells, max_cells, idx_block, idx_dim, gran);
    const int64_t rope_c = hybrid_rope_chunks(meta_cells, max_cells, n_rot, gran);
    int64_t total_chunks = idx_c * n_qsa_layers + rope_c * 2;
    if (vram_slots_elastic && vram_cells > 0) {
        const int64_t slots = (vram_cells + page_size - 1) / page_size;
        const int64_t kv_c = hybrid_kv_code_chunks(slots, n_head_kv, page_size, head_dim, gran);
        total_chunks += kv_c * 2 * n_qsa_layers;
    }
    return (uint64_t) total_chunks * gran;
}

/// Parses `STRATA_HYBRID_MAX_VRAM_CELLS` (nullable env string):
/// - null/empty/invalid => default 131072 (128K), clamped to `max_context`
/// - `<= 32768` => 32768 (Milestone A smoke mode: fixed 32K KV, Plan A metadata-only VMM)
/// - else rounded down to a 16K multiple in `[32768, min(262144, max_context)]` (64K / 128K / 256K).
inline int64_t hybrid_parse_max_vram_cells(const char* env_val, int64_t max_context = 1048576) {
    const int64_t cap = std::min<int64_t>(std::max<int64_t>(max_context, kHybridStepCells), kHybridMaxVramCellsCap);
    const int64_t def = std::min<int64_t>(cap, kHybridDefaultMaxVramCells);
    if (env_val == nullptr || env_val[0] == '\0') return def;
    char* end = nullptr;
    const long long raw = std::strtoll(env_val, &end, 10);
    if (end == env_val || *end != '\0' || raw <= 0) return def;
    if (raw <= kHybridMilestoneAVramCells) return std::min<int64_t>(cap, kHybridMilestoneAVramCells);
    const int64_t clamped = std::min<int64_t>((int64_t) raw, cap);
    const int64_t aligned = (clamped / kHybridStepCells) * kHybridStepCells;
    return std::max<int64_t>(std::min<int64_t>(cap, kHybridMilestoneAVramCells), aligned);
}

/// Parses `STRATA_HYBRID_TRIM_DEBOUNCE` (nullable env string):
/// - null/empty/invalid/negative => `default_turns` (default 2)
/// - `0` => exact legacy v8 immediate trim (debounce disabled)
/// - `>= 1` => consecutive down-tier short turns required before trimming while a >=32K session is parked (clamped <=1000).
inline int hybrid_parse_trim_debounce(const char* env_val, int default_turns = 2) {
    if (env_val == nullptr || env_val[0] == '\0') return default_turns;
    char* end = nullptr;
    const long long raw = std::strtoll(env_val, &end, 10);
    if (end == env_val || *end != '\0' || raw < 0) return default_turns;
    return (int) std::min<long long>(raw, 1000);
}

struct HybridKvConfig {
    int64_t max_context = 1048576;
    int64_t max_vram_cells = kHybridDefaultMaxVramCells;   ///< 32768 (Milestone A), 131072 (default), 262144 (A/B)
    int64_t page_size = 4;
    int64_t meta_headroom = 256;       ///< guaranteed meta_cells >= req_cells + 256 (clamped to max_context)
    int64_t mtp_headroom = 64;         ///< guaranteed meta_cells >= mtp_max_pos + 64 (clamped to max_context)
    int64_t n_qsa_layers = 10;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_block = 4;
    int64_t idx_dim = 128;
    int64_t n_rot = 64;
    uint64_t vmm_gran = kVmmGranularityDefault;
    int64_t trim_min_reclaim_mib = 256;
    int trim_min_tier_drop = 2;
    int trim_debounce_turns = 2;           ///< env STRATA_HYBRID_TRIM_DEBOUNCE (default 2; 0 = legacy immediate v8 trim)
    int64_t trim_hold_min_tokens = 32768;  ///< only debounce when a parked conversation >= 32K exists
    int trim_debounce_max_tier = 4;        ///< tiers 0..4 (<=256K) eligible; 512K/1M (tiers 5..6) NEVER debounced

    /// True in Milestone A smoke mode (`STRATA_HYBRID_MAX_VRAM_CELLS=32768`): fixed 32K VRAM KV, elastic metadata VMM.
    bool fixed_vram_window() const { return max_vram_cells <= kHybridMilestoneAVramCells; }
    int64_t init_meta_cells() const {
        if (max_context <= 0) return 0;
        const int64_t one_chunk = hybrid_meta_safe_cells(1, 1, max_context, idx_block, idx_dim, n_rot, vmm_gran);
        return one_chunk > 0 ? one_chunk : std::min<int64_t>(max_context, kHybridStepCells - 1);
    }
    int64_t init_vram_cells() const {
        if (fixed_vram_window()) return std::min<int64_t>(max_context, kHybridMilestoneAVramCells);
        return std::min<int64_t>(max_context, std::min<int64_t>(max_vram_cells, kHybridStepCells));
    }
};

struct HybridKvTarget {
    int tier = 0;                ///< 0=16K, 1=32K, 2=64K, 3=128K, 4=256K, 5=512K, 6=1M
    int64_t meta_tier_cells = 0; ///< nominal power-of-2 tier (16384..1048576)
    int64_t meta_cells = 0;      ///< exact safe cell target passed to qsa_meta_grow/shrink (e.g. 16383..1048575, or 1048576)
    int64_t vram_cells = 0;      ///< target active VRAM KV window in cells
    int64_t vram_slots = 0;      ///< vram_cells / page_size
};

struct HybridKvAction {
    HybridKvTarget target;
    bool grow_meta = false;
    bool shrink_meta = false;
    bool grow_vram = false;
    bool shrink_vram = false;
    bool preserve_resident_on_vram_shrink = true;
    int64_t net_reclaim_bytes = 0;   ///< positive => bytes freed back to ExpertCache; negative => net growth
};

class HybridKvPolicy {
public:
    static constexpr int kNumTiers = 7;
    static constexpr int64_t kTierCells[kNumTiers] = {16384, 32768, 65536, 131072, 262144, 524288, 1048576};
    // Progressive 4-tier VRAM KV hot window (4,096 -> 8,192 -> 16,384 -> 32,768 slots; Strata v12 T05):
    //   16K->16K (4,096 slots), 32K/64K->32K (8,192 slots), 128K/256K->64K (16,384 slots),
    //   512K->128K (32,768 slots, clamped by max_vram_cells), 1M->32K (8,192 slots to defend ~5,300 expert slots).
    // Preserves +205 Q8 expert slots across 64K-128K coding contexts while maintaining >99% QSA Top-2048 VRAM hit rate.
    static constexpr int64_t kTierVramWanted[kNumTiers] = {16384, 32768, 32768, 65536, 65536, 131072, 32768};

    explicit HybridKvPolicy(const HybridKvConfig& cfg = {}) : cfg_(cfg) {}
    const HybridKvConfig& config() const { return cfg_; }
    void set_trim_debounce_turns(int turns) { cfg_.trim_debounce_turns = turns < 0 ? 0 : turns; }

    /// Computes `min(max_context, max(req_cells + meta_headroom, mtp_max_pos + mtp_headroom))`.
    int64_t required_with_headroom(int64_t req_cells, int64_t mtp_max_pos = 0) const {
        const int64_t a = req_cells > 0 ? req_cells + cfg_.meta_headroom : cfg_.meta_headroom;
        const int64_t b = mtp_max_pos > 0 ? mtp_max_pos + cfg_.mtp_headroom : 0;
        return std::min<int64_t>(cfg_.max_context, std::max<int64_t>(a, b));
    }

    /// Returns the safe meta_cells ceiling of nominal tier `t` when `required_cells` fits in its power-of-2 chunks.
    int64_t tier_safe_meta_cells(int tier) const {
        const int t = std::clamp(tier, 0, kNumTiers - 1);
        const int64_t nom = std::min<int64_t>(cfg_.max_context, kTierCells[t]);
        const int64_t chunks = std::max<int64_t>(1, nom / kHybridStepCells);
        return hybrid_meta_safe_cells(chunks, chunks, cfg_.max_context, cfg_.idx_block, cfg_.idx_dim, cfg_.n_rot,
                                      cfg_.vmm_gran);
    }

    /// Target VRAM KV window in cells for a given tier.
    int64_t tier_vram_cells(int tier) const {
        const int t = std::clamp(tier, 0, kNumTiers - 1);
        if (cfg_.fixed_vram_window()) return std::min<int64_t>(cfg_.max_context, kHybridMilestoneAVramCells);
        const int64_t want = std::min<int64_t>(cfg_.max_vram_cells, kTierVramWanted[t]);
        return std::min<int64_t>(cfg_.max_context, std::max<int64_t>(kHybridStepCells, want));
    }

    /// Maps `required_cells` (already including headroom) to its ladder target `(meta_cells, vram_cells, vram_slots)`.
    HybridKvTarget target_for(int64_t required_cells) const {
        const int64_t need = std::clamp<int64_t>(required_cells, 1, cfg_.max_context);
        int chosen = kNumTiers - 1;
        for (int t = 0; t < kNumTiers; ++t) {
            const int64_t safe = tier_safe_meta_cells(t);
            if (need <= safe || kTierCells[t] >= cfg_.max_context) {
                chosen = t;
                break;
            }
        }
        HybridKvTarget out{};
        out.tier = chosen;
        out.meta_tier_cells = std::min<int64_t>(cfg_.max_context, kTierCells[chosen]);
        const int64_t safe = tier_safe_meta_cells(chosen);
        // If need reaches the final 4 cells of max_context (e.g. 1,048,576 > 1,048,575), map the 65th idx_pooled chunk.
        out.meta_cells = (need > safe) ? cfg_.max_context : safe;
        out.vram_cells = tier_vram_cells(chosen);
        out.vram_slots = cfg_.page_size > 0 ? (out.vram_cells + cfg_.page_size - 1) / cfg_.page_size : 0;
        return out;
    }

    /// Maps a live `meta_cells` value back to its ladder tier index `0..6`.
    int tier_of_meta_cells(int64_t cur_meta_cells) const {
        for (int t = 0; t < kNumTiers; ++t) {
            if (cur_meta_cells <= tier_safe_meta_cells(t) || kTierCells[t] >= cfg_.max_context) return t;
        }
        return kNumTiers - 1;
    }

    /// Evaluates an ensure (grow / mid-session hot-window tighten) transition from `(cur_meta_cells, cur_vram_slots)`.
    /// Never shrinks `meta_cells`; when climbing into 512K or 1M, sets `shrink_vram = true` with
    /// `preserve_resident_on_vram_shrink = true` so callers unmap KV chunks into `spare` BEFORE growing `meta_cells`.
    HybridKvAction plan_ensure(int64_t cur_meta_cells, int64_t cur_vram_slots, int64_t req_cells,
                               int64_t mtp_max_pos = 0) const {
        const int64_t need = required_with_headroom(req_cells, mtp_max_pos);
        const HybridKvTarget req_t = target_for(need);
        const int cur_tier = tier_of_meta_cells(cur_meta_cells);
        const int eff_tier = std::max(cur_tier, req_t.tier);

        HybridKvTarget eff{};
        eff.tier = eff_tier;
        eff.meta_tier_cells = std::min<int64_t>(cfg_.max_context, kTierCells[eff_tier]);
        eff.meta_cells = std::max<int64_t>(cur_meta_cells, req_t.meta_cells);
        eff.vram_cells = tier_vram_cells(eff_tier);
        eff.vram_slots = cfg_.page_size > 0 ? (eff.vram_cells + cfg_.page_size - 1) / cfg_.page_size : 0;

        HybridKvAction act{};
        act.target = eff;
        act.grow_meta = eff.meta_cells > cur_meta_cells;
        act.shrink_meta = false;
        if (!cfg_.fixed_vram_window()) {
            act.grow_vram = eff.vram_slots > cur_vram_slots;
            act.shrink_vram = eff.vram_slots < cur_vram_slots;
        }
        act.preserve_resident_on_vram_shrink = true;
        const uint64_t cur_b = hybrid_vmm_bytes(cur_meta_cells, cur_vram_slots * cfg_.page_size, cfg_.max_context,
                                                !cfg_.fixed_vram_window(), cfg_.n_qsa_layers, cfg_.page_size,
                                                cfg_.n_head_kv, cfg_.head_dim, cfg_.idx_block, cfg_.idx_dim,
                                                cfg_.n_rot, cfg_.vmm_gran);
        const uint64_t eff_b = hybrid_vmm_bytes(eff.meta_cells, eff.vram_cells, cfg_.max_context,
                                                !cfg_.fixed_vram_window(), cfg_.n_qsa_layers, cfg_.page_size,
                                                cfg_.n_head_kv, cfg_.head_dim, cfg_.idx_block, cfg_.idx_dim,
                                                cfg_.n_rot, cfg_.vmm_gran);
        act.net_reclaim_bytes = (int64_t) cur_b - (int64_t) eff_b;
        return act;
    }

    /// Evaluates a trim (shrink + ExpertCache refill) when switching to a shorter conversation needing `req_cells`.
    /// Hysteresis triggers ONLY when `net_reclaim_bytes >= trim_min_reclaim_mib * 1 MiB` OR
    /// `(cur_tier - target.tier) >= trim_min_tier_drop` (and at least one pool actually shrinks).
    HybridKvAction plan_trim(int64_t cur_meta_cells, int64_t cur_vram_slots, int64_t req_cells,
                             bool session_reset = true) const {
        const int64_t need = required_with_headroom(req_cells, 0);
        const HybridKvTarget dst = target_for(need);
        const int cur_tier = tier_of_meta_cells(cur_meta_cells);
        const int tier_drop = cur_tier - dst.tier;

        const bool would_shrink_meta = dst.meta_cells < cur_meta_cells;
        const bool would_shrink_vram = !cfg_.fixed_vram_window() && dst.vram_slots < cur_vram_slots;
        const bool would_grow_vram = !cfg_.fixed_vram_window() && dst.vram_slots > cur_vram_slots;
        const bool any_shrink = would_shrink_meta || would_shrink_vram;

        const uint64_t cur_b = hybrid_vmm_bytes(cur_meta_cells, cur_vram_slots * cfg_.page_size, cfg_.max_context,
                                                !cfg_.fixed_vram_window(), cfg_.n_qsa_layers, cfg_.page_size,
                                                cfg_.n_head_kv, cfg_.head_dim, cfg_.idx_block, cfg_.idx_dim,
                                                cfg_.n_rot, cfg_.vmm_gran);
        const uint64_t dst_b = hybrid_vmm_bytes(dst.meta_cells, dst.vram_cells, cfg_.max_context,
                                                !cfg_.fixed_vram_window(), cfg_.n_qsa_layers, cfg_.page_size,
                                                cfg_.n_head_kv, cfg_.head_dim, cfg_.idx_block, cfg_.idx_dim,
                                                cfg_.n_rot, cfg_.vmm_gran);
        const int64_t reclaim = (int64_t) cur_b - (int64_t) dst_b;
        const int64_t min_reclaim = cfg_.trim_min_reclaim_mib * (1024ll * 1024ll);

        HybridKvAction act{};
        if (!any_shrink || (reclaim < min_reclaim && tier_drop < cfg_.trim_min_tier_drop)) {
            act.target.tier = cur_tier;
            act.target.meta_tier_cells = std::min<int64_t>(cfg_.max_context, kTierCells[cur_tier]);
            act.target.meta_cells = cur_meta_cells;
            act.target.vram_slots = cur_vram_slots;
            act.target.vram_cells = cur_vram_slots * cfg_.page_size;
            act.net_reclaim_bytes = 0;
            return act;
        }
        act.target = dst;
        act.shrink_meta = would_shrink_meta;
        act.grow_meta = false;
        act.shrink_vram = would_shrink_vram;
        act.grow_vram = would_grow_vram;
        act.preserve_resident_on_vram_shrink = !session_reset;
        act.net_reclaim_bytes = reclaim;
        return act;
    }

    /// Parked-aware debounced trim (`STAGE0_CODE_AUDIT.md §1.2`):
    /// - If `raw_tier >= cur_tier`: resets `short_streak = 0` and returns a no-op action.
    /// - Immediate bypass (no debounce) whenever `trim_debounce_turns <= 0`, OR
    ///   `parked_hold_tokens < trim_hold_min_tokens`, OR `cur_tier > trim_debounce_max_tier`
    ///   (`512K`/`1M` tiers 5..6 ALWAYS trim immediately on Turn 1 so single-user `1M -> <15K` `<100 ms` refill holds).
    /// - Otherwise (`cur_tier <= 4` and a `>=32K` conversation is parked):
    ///   - Increments `short_streak`.
    ///   - While `short_streak < trim_debounce_turns`, evaluates `plan_trim` against `max(raw_cells, parked_hold_tokens)`
    ///     (holding Tier 3 for a 70K parked session, or trimming Tier 4 256K down to Tier 3 128K).
    ///   - Once `short_streak >= trim_debounce_turns`, resets `short_streak = 0` and trims to `raw_cells`.
    HybridKvAction plan_trim_debounced(int64_t cur_meta_cells, int64_t cur_vram_slots,
                                       int64_t raw_cells, int64_t parked_hold_tokens,
                                       int& short_streak, bool session_reset = true) const {
        const int cur_tier = tier_of_meta_cells(cur_meta_cells);
        const int raw_tier = target_for(required_with_headroom(raw_cells, 0)).tier;
        if (raw_tier >= cur_tier) {
            short_streak = 0;
            HybridKvAction act{};
            act.target.tier = cur_tier;
            act.target.meta_tier_cells = std::min<int64_t>(cfg_.max_context, kTierCells[cur_tier]);
            act.target.meta_cells = cur_meta_cells;
            act.target.vram_slots = cur_vram_slots;
            act.target.vram_cells = cur_vram_slots * cfg_.page_size;
            act.net_reclaim_bytes = 0;
            return act;
        }
        if (cfg_.trim_debounce_turns <= 0 ||
            parked_hold_tokens < cfg_.trim_hold_min_tokens ||
            cur_tier > cfg_.trim_debounce_max_tier) {
            short_streak = 0;
            return plan_trim(cur_meta_cells, cur_vram_slots, raw_cells, session_reset);
        }
        if (short_streak < 0) short_streak = 0;
        ++short_streak;
        if (short_streak < cfg_.trim_debounce_turns) {
            const int64_t eff_cells = std::max<int64_t>(raw_cells, parked_hold_tokens);
            return plan_trim(cur_meta_cells, cur_vram_slots, eff_cells, session_reset);
        }
        short_streak = 0;
        return plan_trim(cur_meta_cells, cur_vram_slots, raw_cells, session_reset);
    }

private:
    HybridKvConfig cfg_;
};

}  // namespace strata::core
