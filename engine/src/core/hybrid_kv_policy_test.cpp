// src/core/hybrid_kv_policy_test.cpp - Pure-C++ CPU unit tests for Strata v8 Hybrid Elastic 1M
// (`HybridKvPolicy`, 2 MiB VMM chunk alignment math, Milestone A/B/256K ladders, hysteresis trim,
// and zero-fragmentation VmmChunk handoff conservation).
//
// Standalone CPU build (no GPU / no CUDA runtime required):
//   cl /nologo /EHsc /std:c++20 /W4 /WX /I engine\include engine\src\core\hybrid_kv_policy_test.cpp
#include "strata/core/kv_grow_rules.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

namespace {

using namespace strata::core;

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr int64_t k1M = 1048576;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void test_vmm_alignment_math() {
    // 1. Exact 2 MiB alignment for Qwen4-35B-A3B (10 QSA layers, idx_block=4, idx_dim=128, n_rot=64, n_head_kv=2, hd=256)
    CHECK(hybrid_idx_pooled_total_rows(k1M, 4) == 262146);
    CHECK(hybrid_idx_pooled_total_chunks(k1M, 4, 128, kVmmGranularityDefault) == 65);

    // Every k in [1, 64]: safe capacity is EXACTLY k * 16384 - 1, and safe + 1 crosses into chunk k + 1.
    for (int64_t k = 1; k <= 64; ++k) {
        const int64_t safe = hybrid_meta_safe_cells(k, k, k1M, 4, 128, 64, kVmmGranularityDefault);
        CHECK(safe == k * 16384 - 1);
        CHECK(hybrid_idx_pooled_chunks(safe, k1M, 4, 128, kVmmGranularityDefault) == k);
        CHECK(hybrid_rope_chunks(safe, k1M, 64, kVmmGranularityDefault) == k);
        // conversation_snapshot.cpp formula: pooled_rows = upto / 4 + 1 -> must fit inside k * 2 MiB!
        const uint64_t snap_bytes = (uint64_t) (safe / 4 + 1) * 128ull * 4ull;
        CHECK(snap_bytes == (uint64_t) k * kVmmGranularityDefault);
        // One token further MUST require chunk k + 1 so moving spare row pooled[b+1] never faults!
        CHECK(hybrid_idx_pooled_chunks(safe + 1, k1M, 4, 128, kVmmGranularityDefault) == k + 1);
    }

    // Full 1M (1,048,576 cells, pos = 1,048,575 -> pooled[262,144]): needs 65th idx_pooled chunk + 64 RoPE chunks.
    CHECK(hybrid_idx_pooled_chunks(k1M, k1M, 4, 128, kVmmGranularityDefault) == 65);
    CHECK(hybrid_rope_chunks(k1M, k1M, 64, kVmmGranularityDefault) == 64);
    CHECK(hybrid_meta_safe_cells(65, 64, k1M, 4, 128, 64, kVmmGranularityDefault) == k1M);
    CHECK((uint64_t) (k1M / 4 + 1) * 128ull * 4ull <= 65ull * kVmmGranularityDefault);

    // k_q / v_q INT8 code chunks: 4,096 slots (16K) = exact 4 chunks = 8 MiB/array = 160 MiB across 10 layers.
    CHECK(hybrid_kv_code_chunks(4096) == 4);
    CHECK(hybrid_kv_code_chunks(8192) == 8);
    CHECK(hybrid_kv_code_chunks(16384) == 16);
    CHECK(hybrid_kv_code_chunks(32768) == 32);
    CHECK(hybrid_kv_code_chunks(65536) == 64);

    // Exact PLAN_v8_ELASTIC_1M.md §2.3 VMM byte ledger (excluding 40 MiB fixed scale):
    CHECK(hybrid_vmm_bytes(16383, 16384, k1M, true) == 184ull * kMiB);     // 20 + 4 + 160
    CHECK(hybrid_vmm_bytes(32767, 32768, k1M, true) == 368ull * kMiB);     // 40 + 8 + 320
    CHECK(hybrid_vmm_bytes(65535, 65536, k1M, true) == 736ull * kMiB);     // 80 + 16 + 640
    CHECK(hybrid_vmm_bytes(131071, 131072, k1M, true) == 1472ull * kMiB);  // 160 + 32 + 1280
    CHECK(hybrid_vmm_bytes(262143, 131072, k1M, true) == 1664ull * kMiB);  // 320 + 64 + 1280
    CHECK(hybrid_vmm_bytes(262143, 262144, k1M, true) == 2944ull * kMiB);  // 320 + 64 + 2560 (256K A/B)
    CHECK(hybrid_vmm_bytes(524287, 65536, k1M, true) == 1408ull * kMiB);   // 640 + 128 + 640
    CHECK(hybrid_vmm_bytes(1048575, 32768, k1M, true) == 1856ull * kMiB);  // 1280 + 256 + 320
    CHECK(hybrid_vmm_bytes(k1M, 32768, k1M, true) == 1876ull * kMiB);      // 1300 + 256 + 320 (65th idx chunk)

    // Milestone A (vram_slots_elastic == false): metadata-only VMM ledger.
    CHECK(hybrid_vmm_bytes(16383, 32768, k1M, false) == 24ull * kMiB);
    CHECK(hybrid_vmm_bytes(32767, 32768, k1M, false) == 48ull * kMiB);
    CHECK(hybrid_vmm_bytes(65535, 32768, k1M, false) == 96ull * kMiB);
    CHECK(hybrid_vmm_bytes(131071, 32768, k1M, false) == 192ull * kMiB);
    CHECK(hybrid_vmm_bytes(262143, 32768, k1M, false) == 384ull * kMiB);
    CHECK(hybrid_vmm_bytes(524287, 32768, k1M, false) == 768ull * kMiB);
    CHECK(hybrid_vmm_bytes(1048575, 32768, k1M, false) == 1536ull * kMiB);
}

void test_env_parser() {
    CHECK(hybrid_parse_max_vram_cells(nullptr, k1M) == 131072);
    CHECK(hybrid_parse_max_vram_cells("", k1M) == 131072);
    CHECK(hybrid_parse_max_vram_cells("abc", k1M) == 131072);
    CHECK(hybrid_parse_max_vram_cells("0", k1M) == 131072);
    CHECK(hybrid_parse_max_vram_cells("-32768", k1M) == 131072);
    CHECK(hybrid_parse_max_vram_cells("131072x", k1M) == 131072);
    // Milestone A fixed 32K override
    CHECK(hybrid_parse_max_vram_cells("32768", k1M) == 32768);
    CHECK(hybrid_parse_max_vram_cells("16384", k1M) == 32768);
    // Milestone B options: 64K, 128K default, 256K A/B
    CHECK(hybrid_parse_max_vram_cells("65536", k1M) == 65536);
    CHECK(hybrid_parse_max_vram_cells("131072", k1M) == 131072);
    CHECK(hybrid_parse_max_vram_cells("262144", k1M) == 262144);
    // Non-16K aligned rounds down to 16K; >256K clamps to 256K; smaller max_context clamps cleanly.
    CHECK(hybrid_parse_max_vram_cells("200000", k1M) == 196608);
    CHECK(hybrid_parse_max_vram_cells("524288", k1M) == 262144);
    CHECK(hybrid_parse_max_vram_cells("131072", 65536) == 65536);
}

void test_default_128k_ladder_and_ensure() {
    HybridKvConfig cfg{};
    CHECK(!cfg.fixed_vram_window());
    CHECK(cfg.init_meta_cells() == 16383);
    CHECK(cfg.init_vram_cells() == 16384);
    HybridKvPolicy pol(cfg);

    // Exact ladder targets matching PLAN_v8_ELASTIC_1M.md §2.3
    struct Case {
        int64_t req_cells;
        int tier;
        int64_t meta_tier;
        int64_t meta_cells;
        int64_t vram_cells;
        int64_t vram_slots;
    };
    const Case cases[] = {
        {0, 0, 16384, 16383, 16384, 4096},
        {15000, 0, 16384, 16383, 16384, 4096},
        {15360, 0, 16384, 16383, 16384, 4096},
        {16127, 0, 16384, 16383, 16384, 4096},      // 16127 + 256 == 16383 -> stays 16K (1 chunk)
        {16128, 1, 32768, 32767, 32768, 8192},      // 16128 + 256 == 16384 -> MUST bump to 32K (2 chunks)!
        {26624, 1, 32768, 32767, 32768, 8192},      // 26K
        {61440, 2, 65536, 65535, 65536, 16384},     // 60K
        {126976, 3, 131072, 131071, 131072, 32768}, // 124K
        {249856, 4, 262144, 262143, 131072, 32768}, // 244K -> 128K default hot window
        {520192, 5, 524288, 524287, 65536, 16384},  // 508K -> auto-tighten to 64K
        {1024000, 6, k1M, 1048575, 32768, 8192},    // ~1M -> auto-tighten to 32K (exact 64 chunks = 1,536 MiB)
        {1048319, 6, k1M, 1048575, 32768, 8192},    // 1048319 + 256 == 1048575 -> 64 chunks
        {1048320, 6, k1M, k1M, 32768, 8192},        // 1048320 + 256 == 1048576 -> 65th idx_pooled chunk!
        {k1M, 6, k1M, k1M, 32768, 8192},
    };
    for (const Case& c : cases) {
        const HybridKvTarget t = pol.target_for(pol.required_with_headroom(c.req_cells));
        CHECK(t.tier == c.tier);
        CHECK(t.meta_tier_cells == c.meta_tier);
        CHECK(t.meta_cells == c.meta_cells);
        CHECK(t.vram_cells == c.vram_cells);
        CHECK(t.vram_slots == c.vram_slots);
        CHECK(t.meta_cells >= std::min<int64_t>(k1M, c.req_cells + 256));
    }

    // MTP headroom invariant: req_cells=16000 fits 16K, but mtp_max_pos=16350 (+64 = 16414) MUST bump to 32K!
    {
        const HybridKvAction a = pol.plan_ensure(16383, 4096, 16000, 16350);
        CHECK(a.grow_meta && a.grow_vram && !a.shrink_meta && !a.shrink_vram);
        CHECK(a.target.tier == 1 && a.target.meta_cells == 32767 && a.target.vram_slots == 8192);
    }

    // Step-by-step upward ensure walk: verify 256K->512K and 512K->1M trigger shrink_vram with preserve_resident=true!
    {
        const HybridKvAction a244 = pol.plan_ensure(131071, 32768, 249856);
        CHECK(a244.grow_meta && !a244.grow_vram && !a244.shrink_vram);
        CHECK(a244.target.meta_cells == 262143 && a244.target.vram_slots == 32768);

        const HybridKvAction a508 = pol.plan_ensure(262143, 32768, 520192);
        CHECK(a508.grow_meta && a508.shrink_vram && !a508.grow_vram && !a508.shrink_meta);
        CHECK(a508.preserve_resident_on_vram_shrink);
        CHECK(a508.target.meta_cells == 524287 && a508.target.vram_slots == 16384);
        CHECK(a508.net_reclaim_bytes == (int64_t) (256ull * kMiB));   // 640 MiB freed - 384 MiB meta = +256 MiB!

        const HybridKvAction a1m = pol.plan_ensure(524287, 16384, 1024000);
        CHECK(a1m.grow_meta && a1m.shrink_vram && !a1m.grow_vram && !a1m.shrink_meta);
        CHECK(a1m.preserve_resident_on_vram_shrink);
        CHECK(a1m.target.meta_cells == 1048575 && a1m.target.vram_slots == 8192);
        CHECK(a1m.net_reclaim_bytes == -(int64_t) (448ull * kMiB));   // 320 MiB freed - 768 MiB meta = -448 MiB net

        // Calling plan_ensure for a shorter 124K request while meta is still at 1M MUST be a no-op
        // (must NOT inflate vram_slots to 128K while 1M metadata still occupies 1,536 MiB!).
        const HybridKvAction short_at_1m = pol.plan_ensure(1048575, 8192, 126976);
        CHECK(!short_at_1m.grow_meta && !short_at_1m.shrink_meta && !short_at_1m.grow_vram && !short_at_1m.shrink_vram);
        CHECK(short_at_1m.target.vram_slots == 8192);
    }
}

void test_256k_ab_and_milestone_a_modes() {
    // 256K optional A/B mode
    {
        HybridKvConfig cfg{};
        cfg.max_vram_cells = hybrid_parse_max_vram_cells("262144", k1M);
        CHECK(cfg.max_vram_cells == 262144);
        CHECK(!cfg.fixed_vram_window());
        CHECK(cfg.init_vram_cells() == 16384);
        HybridKvPolicy pol(cfg);

        const HybridKvTarget t244 = pol.target_for(pol.required_with_headroom(249856));
        CHECK(t244.tier == 4 && t244.meta_cells == 262143 && t244.vram_cells == 262144 && t244.vram_slots == 65536);

        const HybridKvAction a508 = pol.plan_ensure(262143, 65536, 520192);
        CHECK(a508.grow_meta && a508.shrink_vram && a508.preserve_resident_on_vram_shrink);
        CHECK(a508.target.vram_slots == 16384);
        CHECK(a508.net_reclaim_bytes == (int64_t) (1536ull * kMiB));   // 1,920 MiB freed - 384 MiB meta
    }

    // Milestone A smoke mode (STRATA_HYBRID_MAX_VRAM_CELLS=32768 -> fixed 32K KV, Plan A metadata-only VMM)
    {
        HybridKvConfig cfg{};
        cfg.max_vram_cells = hybrid_parse_max_vram_cells("32768", k1M);
        CHECK(cfg.max_vram_cells == 32768);
        CHECK(cfg.fixed_vram_window());
        CHECK(cfg.init_meta_cells() == 16383);
        CHECK(cfg.init_vram_cells() == 32768);
        HybridKvPolicy pol(cfg);

        const int64_t probes[] = {1000, 15000, 26624, 61440, 126976, 249856, 520192, 1024000, k1M};
        for (const int64_t p : probes) {
            const HybridKvTarget t = pol.target_for(pol.required_with_headroom(p));
            CHECK(t.vram_cells == 32768 && t.vram_slots == 8192);
            const HybridKvAction a = pol.plan_ensure(16383, 8192, p);
            CHECK(!a.grow_vram && !a.shrink_vram);
        }

        // Hysteresis trim in Milestone A:
        // 32K -> 16K: tier_drop=1, reclaim=24 MiB -> holds
        const HybridKvAction hold = pol.plan_trim(32767, 8192, 10000, true);
        CHECK(!hold.shrink_meta && !hold.shrink_vram);
        // 64K -> 16K: tier_drop=2 >= 2 -> trims metadata only
        const HybridKvAction t64 = pol.plan_trim(65535, 8192, 10000, true);
        CHECK(t64.shrink_meta && !t64.shrink_vram && !t64.grow_vram);
        CHECK(t64.target.meta_cells == 16383 && t64.net_reclaim_bytes == (int64_t) (72ull * kMiB));
        // 1M -> 16K: reclaims 1,512 MiB metadata
        const HybridKvAction t1m = pol.plan_trim(1048575, 8192, 10000, true);
        CHECK(t1m.shrink_meta && !t1m.shrink_vram && !t1m.grow_vram);
        CHECK(t1m.target.meta_cells == 16383 && t1m.net_reclaim_bytes == (int64_t) (1512ull * kMiB));
    }
}

void test_hysteresis_trim() {
    HybridKvPolicy pol(HybridKvConfig{});

    // 32K -> <15K: tier_drop = 1 (<2), reclaim = 24 + 160 = 184 MiB (<256 MiB) => HOLD (anti-thrash)
    {
        const HybridKvAction a = pol.plan_trim(32767, 8192, 12000, true);
        CHECK(!a.shrink_meta && !a.shrink_vram && !a.grow_vram && a.net_reclaim_bytes == 0);
        CHECK(a.target.meta_cells == 32767 && a.target.vram_slots == 8192);
    }

    // 64K -> 26K: tier_drop = 1 (<2), reclaim = 48 + 320 = 368 MiB (>=256 MiB) => TRIM!
    {
        const HybridKvAction a = pol.plan_trim(65535, 16384, 26624, true);
        CHECK(a.shrink_meta && a.shrink_vram && !a.preserve_resident_on_vram_shrink);
        CHECK(a.target.meta_cells == 32767 && a.target.vram_slots == 8192);
        CHECK(a.net_reclaim_bytes == (int64_t) (368ull * kMiB));
    }

    // 64K -> <15K with session_reset=false (in-place rewind): preserve_resident_on_vram_shrink MUST be true!
    {
        const HybridKvAction a = pol.plan_trim(65535, 16384, 12000, false);
        CHECK(a.shrink_meta && a.shrink_vram && a.preserve_resident_on_vram_shrink);
        CHECK(a.target.meta_cells == 16383 && a.target.vram_slots == 4096);
        CHECK(a.net_reclaim_bytes == (int64_t) (552ull * kMiB));
    }

    // 1M -> <15K (fresh session): reclaims 1,672 MiB (836 2-MiB chunks) immediately!
    {
        const HybridKvAction a = pol.plan_trim(1048575, 8192, 12000, true);
        CHECK(a.shrink_meta && a.shrink_vram && !a.grow_vram && !a.preserve_resident_on_vram_shrink);
        CHECK(a.target.meta_cells == 16383 && a.target.vram_slots == 4096);
        CHECK(a.net_reclaim_bytes == (int64_t) (1672ull * kMiB));
    }

    // 1M/32K -> 124K/128K: tier_drop = 3 >= 2, shrinks meta (-1,344 MiB) and expands vram (+960 MiB), net +384 MiB!
    {
        const HybridKvAction a = pol.plan_trim(1048575, 8192, 126976, true);
        CHECK(a.shrink_meta && a.grow_vram && !a.shrink_vram);
        CHECK(a.target.meta_cells == 131071 && a.target.vram_slots == 32768);
        CHECK(a.net_reclaim_bytes == (int64_t) (384ull * kMiB));
    }
}

// Pure-CPU zero-fragmentation VmmChunk conservation simulation across full ladder + switch-back cycles.
void test_vmm_chunk_conservation_simulation(int64_t max_vram_cells) {
    HybridKvConfig cfg{};
    cfg.max_vram_cells = max_vram_cells;
    HybridKvPolicy pol(cfg);

    // 18.34 GiB shared elastic pool = 9,392 chunks of 2 MiB (no cuMemCreate/cuMemRelease after startup!).
    constexpr int64_t kTotalChunks = 9392;
    std::vector<uint64_t> expert_chunks, spare_chunks, idx_chunks, rope_chunks, kv_chunks;
    uint64_t next_handle = 1;
    auto make_chunk = [&]() -> uint64_t { return next_handle++; };

    // Initial boot allocation: 16K meta + init_vram KV; rest goes to ExpertCache.
    int64_t cur_meta = cfg.init_meta_cells();
    int64_t cur_vram_slots = cfg.init_vram_cells() / cfg.page_size;
    const int64_t init_idx_c = hybrid_idx_pooled_chunks(cur_meta, k1M) * cfg.n_qsa_layers;
    const int64_t init_rope_c = hybrid_rope_chunks(cur_meta, k1M) * 2;
    const int64_t init_kv_c = cfg.fixed_vram_window() ? 0 : hybrid_kv_code_chunks(cur_vram_slots) * 2 * cfg.n_qsa_layers;
    for (int64_t i = 0; i < init_idx_c; ++i) idx_chunks.push_back(make_chunk());
    for (int64_t i = 0; i < init_rope_c; ++i) rope_chunks.push_back(make_chunk());
    for (int64_t i = 0; i < init_kv_c; ++i) kv_chunks.push_back(make_chunk());
    while ((int64_t) (expert_chunks.size() + idx_chunks.size() + rope_chunks.size() + kv_chunks.size()) < kTotalChunks)
        expert_chunks.push_back(make_chunk());

    const size_t boot_expert_chunks = expert_chunks.size();
    const uint64_t handles_after_boot = next_handle;

    auto verify_conservation = [&]() {
        const size_t total = expert_chunks.size() + spare_chunks.size() + idx_chunks.size() + rope_chunks.size() + kv_chunks.size();
        CHECK((int64_t) total == kTotalChunks);
        CHECK(next_handle == handles_after_boot);   // ZERO cuMemCreate churn!
        CHECK(spare_chunks.empty());                // All spare chunks returned to ExpertCache after every transition!
        // Every handle across all 5 pools is unique (zero double-map / zero leak).
        std::set<uint64_t> uniq;
        for (const auto* vec : {&expert_chunks, &spare_chunks, &idx_chunks, &rope_chunks, &kv_chunks})
            for (const uint64_t h : *vec) uniq.insert(h);
        CHECK((int64_t) uniq.size() == kTotalChunks);
    };
    verify_conservation();

    auto borrow_if_needed = [&](int64_t need) {
        while ((int64_t) spare_chunks.size() < need) {
            CHECK(!expert_chunks.empty());
            spare_chunks.push_back(expert_chunks.back());
            expert_chunks.pop_back();
        }
    };
    auto take_from_spare = [&]() -> uint64_t {
        CHECK(!spare_chunks.empty());
        const uint64_t h = spare_chunks.back();
        spare_chunks.pop_back();
        return h;
    };
    auto return_spare_to_experts = [&]() {
        while (!spare_chunks.empty()) {
            expert_chunks.push_back(spare_chunks.back());
            spare_chunks.pop_back();
        }
    };

    auto apply_action = [&](const HybridKvAction& act) {
        // Mandatory execution order: SHRINK first (vram & meta -> spare), then GROW (meta & vram <- spare), then refill experts!
        if (act.shrink_vram) {
            const int64_t want_kv = hybrid_kv_code_chunks(act.target.vram_slots) * 2 * cfg.n_qsa_layers;
            while ((int64_t) kv_chunks.size() > want_kv) {
                spare_chunks.push_back(kv_chunks.back());
                kv_chunks.pop_back();
            }
            cur_vram_slots = act.target.vram_slots;
        }
        if (act.shrink_meta) {
            const int64_t want_idx = hybrid_idx_pooled_chunks(act.target.meta_cells, k1M) * cfg.n_qsa_layers;
            const int64_t want_rope = hybrid_rope_chunks(act.target.meta_cells, k1M) * 2;
            while ((int64_t) idx_chunks.size() > want_idx) {
                spare_chunks.push_back(idx_chunks.back());
                idx_chunks.pop_back();
            }
            while ((int64_t) rope_chunks.size() > want_rope) {
                spare_chunks.push_back(rope_chunks.back());
                rope_chunks.pop_back();
            }
            cur_meta = hybrid_meta_safe_cells((int64_t) idx_chunks.size() / cfg.n_qsa_layers,
                                              (int64_t) rope_chunks.size() / 2, k1M);
        }
        if (act.grow_meta) {
            const int64_t want_idx = hybrid_idx_pooled_chunks(act.target.meta_cells, k1M) * cfg.n_qsa_layers;
            const int64_t want_rope = hybrid_rope_chunks(act.target.meta_cells, k1M) * 2;
            const int64_t need = std::max<int64_t>(0, want_idx - (int64_t) idx_chunks.size()) +
                                 std::max<int64_t>(0, want_rope - (int64_t) rope_chunks.size());
            borrow_if_needed(need);
            while ((int64_t) idx_chunks.size() < want_idx) idx_chunks.push_back(take_from_spare());
            while ((int64_t) rope_chunks.size() < want_rope) rope_chunks.push_back(take_from_spare());
            cur_meta = hybrid_meta_safe_cells((int64_t) idx_chunks.size() / cfg.n_qsa_layers,
                                              (int64_t) rope_chunks.size() / 2, k1M);
        }
        if (act.grow_vram) {
            const int64_t want_kv = hybrid_kv_code_chunks(act.target.vram_slots) * 2 * cfg.n_qsa_layers;
            const int64_t need = std::max<int64_t>(0, want_kv - (int64_t) kv_chunks.size());
            borrow_if_needed(need);
            while ((int64_t) kv_chunks.size() < want_kv) kv_chunks.push_back(take_from_spare());
            cur_vram_slots = act.target.vram_slots;
        }
        return_spare_to_experts();
        verify_conservation();
    };

    // Run 3 full climb + switch-back + mid-tier switch cycles!
    for (int cycle = 0; cycle < 3; ++cycle) {
        const int64_t ramp[] = {15000, 26624, 61440, 126976, 249856, 520192, 1024000, k1M};
        for (const int64_t req : ramp) {
            const size_t experts_before = expert_chunks.size();
            const HybridKvAction a = pol.plan_ensure(cur_meta, cur_vram_slots, req);
            apply_action(a);
            CHECK(cur_meta >= std::min<int64_t>(k1M, req + 256));
            // At 256K -> 512K under 128K/256K dynamic mode, experts MUST INCREASE (zero transient eviction spike)!
            if (!cfg.fixed_vram_window() && req == 520192) CHECK(expert_chunks.size() > experts_before);
        }
        // Switch back from 1M to 124K (meta shrinks, vram grows if dynamic)
        apply_action(pol.plan_trim(cur_meta, cur_vram_slots, 126976, true));
        CHECK(cur_meta == 131071);
        CHECK(cur_vram_slots == (cfg.fixed_vram_window() ? 8192 : 32768));
        // Switch back to <15K -> MUST recover 100% of boot expert chunks!
        apply_action(pol.plan_trim(cur_meta, cur_vram_slots, 12000, true));
        CHECK(cur_meta == 16383);
        CHECK(cur_vram_slots == (cfg.fixed_vram_window() ? 8192 : 4096));
        CHECK(expert_chunks.size() == boot_expert_chunks);
    }
}

}  // namespace

int main() {
    test_vmm_alignment_math();
    test_env_parser();
    test_default_128k_ladder_and_ensure();
    test_256k_ab_and_milestone_a_modes();
    test_hysteresis_trim();
    test_vmm_chunk_conservation_simulation(131072);   // Default Milestone B (128K)
    test_vmm_chunk_conservation_simulation(262144);   // Optional A/B (256K)
    test_vmm_chunk_conservation_simulation(32768);    // Milestone A smoke (fixed 32K)

    if (g_failures != 0) {
        std::fprintf(stderr, "hybrid_kv_policy_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("hybrid_kv_policy_test: ALL CHECKS PASSED (alignment, parser, 128K/256K/32K ladders, hysteresis, 3x VmmChunk conservation)\n");
    return 0;
}
