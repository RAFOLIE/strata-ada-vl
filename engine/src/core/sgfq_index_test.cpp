#include "strata/core/sgfq_index.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace strata::core;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);        \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

static int test_bbox_needle_rescue() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    SgfqKeyIndex idx;
    const size_t n_blocks = 200;
    const size_t needle_block = 137;
    std::vector<float> tokens(64 * kSgfqKeyDim);
    std::vector<float> q(kSgfqKeyDim, 0.0f);
    for (size_t d = 0; d < 16; ++d) q[d * 16] = (d % 2 == 0) ? 4.0f : -4.0f;

    for (size_t b = 0; b < n_blocks; ++b) {
        for (float& v : tokens) v = dist(rng);
        if (b == needle_block) {
            for (size_t d = 0; d < kSgfqKeyDim; ++d) {
                tokens[29 * kSgfqKeyDim + d] = q[d];
            }
        }
        idx.ingest_block_from_tokens(1000 + b,
                                     static_cast<int64_t>(b * 64),
                                     static_cast<int64_t>((b + 1) * 64),
                                     tokens.data(), 64, 0.1f);
    }

    auto hits = idx.score_top_k(q.data(), 3);
    CHECK(!hits.empty(), "expected non-empty hits");
    CHECK(hits[0].record_id == 1000 + needle_block, "bbox failed to rescue 63:1 diluted needle block");
    std::printf("  [Test 1] PASS: bbox rescued needle block #%zu (score=%.3f, bbox=%.3f, mean=%.3f)\n",
                needle_block, hits[0].score, hits[0].bbox_score, hits[0].mean_score);
    return 0;
}

static int test_anchor_window_exclusion() {
    SgfqKeyIndex idx;
    std::vector<float> v(kSgfqKeyDim, 1.0f);
    idx.ingest_block(1, 0, 64, v.data(), v.data(), v.data());
    idx.ingest_block(2, 1024, 1088, v.data(), v.data(), v.data());
    idx.ingest_block(3, 5000, 5064, v.data(), v.data(), v.data());

    auto hits = idx.score_top_k(v.data(), 5, 1000, 4096);
    CHECK(hits.size() == 1 && hits[0].record_id == 2, "anchor/window exclusion mismatch");
    std::printf("  [Test 2] PASS: anchor/window exclusion kept only middle block #2\n");
    return 0;
}

static int test_budget_and_salience() {
    SgfqConfig cfg;
    cfg.key_budget_bytes = 64ULL << 10;  // 64 KiB tight cap
    SgfqKeyIndex idx(cfg);
    std::vector<float> v(kSgfqKeyDim, 0.5f);

    for (size_t i = 0; i < 500; ++i) {
        const bool is_needle = (i == 10 || i == 20 || i == 30 || i == 40);
        idx.ingest_block(i, static_cast<int64_t>(i * 64), static_cast<int64_t>((i + 1) * 64),
                         v.data(), v.data(), v.data(), is_needle ? 10.0f : 0.1f);
    }
    CHECK(idx.bytes_used() <= cfg.key_budget_bytes, "bytes_used exceeded hard budget");
    auto hits = idx.score_top_k(v.data(), 200);
    int survived = 0;
    for (const auto& h : hits) {
        if (h.record_id == 10 || h.record_id == 20 || h.record_id == 30 || h.record_id == 40) {
            ++survived;
        }
    }
    CHECK(survived == 4, "high-salience needles were evicted");
    std::printf("  [Test 3] PASS: bytes_used=%zu <= %zu, evicted=%llu, 4/4 needles survived\n",
                idx.bytes_used(), cfg.key_budget_bytes,
                static_cast<unsigned long long>(idx.evicted_count()));
    return 0;
}

static int test_truncate_rollback() {
    SgfqKeyIndex idx;
    std::vector<float> v(kSgfqKeyDim, 1.0f);
    idx.ingest_block(1, 0, 64, v.data(), v.data(), v.data());
    idx.ingest_block(2, 64, 128, v.data(), v.data(), v.data());
    idx.ingest_block(3, 128, 192, v.data(), v.data(), v.data());  // branch A
    idx.truncate_to(128);
    CHECK(idx.size() == 2, "truncate_to did not drop branch A");
    idx.ingest_block(4, 128, 192, v.data(), v.data(), v.data());  // branch B
    auto hits = idx.score_top_k(v.data(), 10);
    for (const auto& h : hits) {
        CHECK(h.record_id != 3, "ghost hit from rolled-back branch A");
    }
    std::printf("  [Test 4] PASS: truncate_to rollback left zero ghost hits\n");
    return 0;
}

static int test_bbox_scale_invariance_anti_bias() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    SgfqKeyIndex idx;
    std::vector<float> q(kSgfqKeyDim, 0.0f);
    for (size_t d = 0; d < 64; ++d) q[d] = (d % 2 == 0) ? 1.0f : -1.0f;

    // 50 huge-norm distractor blocks (50x magnitude, weak random overlap with q)
    std::vector<float> dmin(kSgfqKeyDim), dmax(kSgfqKeyDim), dmean(kSgfqKeyDim);
    for (size_t b = 0; b < 50; ++b) {
        for (size_t d = 0; d < kSgfqKeyDim; ++d) {
            const float c = nd(rng) * 50.0f;
            const float r = std::fabs(nd(rng)) * 15.0f;
            dmin[d] = c - r;
            dmax[d] = c + r;
            dmean[d] = c;
        }
        idx.ingest_block(100 + b, static_cast<int64_t>(b * 64), static_cast<int64_t>((b + 1) * 64),
                         dmin.data(), dmax.data(), dmean.data(), 0.5f);
    }

    // 1 tiny-norm (0.2x = 250x smaller!) aligned target block
    std::vector<float> tmin(kSgfqKeyDim), tmax(kSgfqKeyDim), tmean(kSgfqKeyDim);
    for (size_t d = 0; d < kSgfqKeyDim; ++d) {
        const float v = q[d] * 0.2f;
        tmin[d] = v - 0.01f;
        tmax[d] = v + 0.01f;
        tmean[d] = v;
    }
    const uint64_t target_id = 9999;
    idx.ingest_block(target_id, 50 * 64, 51 * 64, tmin.data(), tmax.data(), tmean.data(), 0.5f);

    auto hits = idx.score_top_k(q.data(), 5);
    CHECK(!hits.empty(), "expected hits in scale-invariance test");
    CHECK(hits[0].record_id == target_id, "high-norm 50x distractor overwhelmed low-norm 0.2x aligned target");
    CHECK(hits[0].bbox_score >= 0.90f && hits[0].bbox_score <= 1.25f, "bbox_score not dimensionless normalized");
    CHECK(hits[1].bbox_score < hits[0].bbox_score, "distractor bbox_score not strictly below aligned target");
    std::printf("  [Test 5] PASS: scale invariance (0.2x target bbox=%.3f beat 50x distractor bbox=%.3f)\n",
                hits[0].bbox_score, hits[1].bbox_score);
    return 0;
}

static int test_avx2_vs_scalar_equivalence() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    SgfqKeyIndex idx;
    std::vector<float> kmin(kSgfqKeyDim), kmax(kSgfqKeyDim), kmean(kSgfqKeyDim), q(kSgfqKeyDim);
    for (size_t d = 0; d < kSgfqKeyDim; ++d) q[d] = nd(rng);

    for (size_t b = 0; b < 512; ++b) {
        for (size_t d = 0; d < kSgfqKeyDim; ++d) {
            const float a = nd(rng);
            const float c = nd(rng);
            kmin[d] = std::min(a, c);
            kmax[d] = std::max(a, c);
            kmean[d] = 0.5f * (a + c);
        }
        idx.ingest_block(b + 1, static_cast<int64_t>(b * 64), static_cast<int64_t>((b + 1) * 64),
                         kmin.data(), kmax.data(), kmean.data(), 0.5f);
    }

    auto avx = idx.score_top_k(q.data(), 16);
    auto sca = idx.score_top_k_scalar(q.data(), 16);
    CHECK(avx.size() == sca.size() && avx.size() == 16, "AVX2 vs scalar result size mismatch");
    float max_diff = 0.0f;
    for (size_t i = 0; i < 16; ++i) {
        CHECK(avx[i].record_id == sca[i].record_id, "AVX2 vs scalar ranking mismatch");
        max_diff = std::max(max_diff, std::fabs(avx[i].score - sca[i].score));
        max_diff = std::max(max_diff, std::fabs(avx[i].bbox_score - sca[i].bbox_score));
        max_diff = std::max(max_diff, std::fabs(avx[i].mean_score - sca[i].mean_score));
    }
    CHECK(max_diff < 1e-6f, "AVX2 vs scalar numerical diff >= 1e-6");
    std::printf("  [Test 6] PASS: AVX2 vs scalar top-16 exact match (max_diff=%.2e < 1e-6)\n", max_diff);
    return 0;
}

static int test_1m_scale_bench() {
    SgfqKeyIndex idx;
    std::vector<float> v_min(kSgfqKeyDim, -0.5f);
    std::vector<float> v_max(kSgfqKeyDim, 0.5f);
    std::vector<float> v_mean(kSgfqKeyDim, 0.1f);
    std::vector<float> q(kSgfqKeyDim, 0.25f);

    const size_t n_blocks = 16384;  // 16384 * 64 = 1,048,576 tokens
    for (size_t i = 0; i < n_blocks; ++i) {
        v_max[i % kSgfqKeyDim] = 0.5f + 0.001f * static_cast<float>(i % 17);
        idx.ingest_block(i, static_cast<int64_t>(i * 64), static_cast<int64_t>((i + 1) * 64),
                         v_min.data(), v_max.data(), v_mean.data(), 0.5f);
    }
    CHECK(idx.bytes_used() <= (256ULL << 20), "1M index exceeded 256 MiB");

    // Warm once, then take median of 7 timed runs (T07 perf gate: < 1.0 ms @ 16,384 blocks)
    auto warm = idx.score_top_k(q.data(), 8, 40960, 1040384);
    CHECK(warm.size() == 8, "expected 8 top-k hits on 1M scale");

    std::vector<double> times;
    times.reserve(7);
    for (int r = 0; r < 7; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        auto hits = idx.score_top_k(q.data(), 8, 40960, 1040384);
        auto t1 = std::chrono::steady_clock::now();
        CHECK(hits.size() == 8, "expected 8 top-k hits on 1M scale");
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    const double med_ms = times[times.size() / 2];
    std::printf("  [Test 7] PASS: 1M scale (16384 blocks) bytes=%.2f MiB (<=256), score_top_k median=%.3f ms (min=%.3f max=%.3f)\n",
                static_cast<double>(idx.bytes_used()) / 1048576.0, med_ms, times.front(), times.back());
    CHECK(med_ms < 1.0, "score_top_k median >= 1.0 ms on 1M scale");
    return 0;
}

static int test_1m_6index_aggregation_and_granularity() {
    SgfqConfig cfg;
    cfg.enabled = true;
    cfg.key_budget_bytes = (256ULL << 20) / kSgfqNumIndices;
    cfg.block_tokens = 64;

    std::array<std::unique_ptr<SgfqKeyIndex>, kSgfqNumIndices> idxs;
    for (size_t i = 0; i < kSgfqNumIndices; ++i) idxs[i] = std::make_unique<SgfqKeyIndex>(cfg);

    std::vector<float> v_min(kSgfqKeyDim, -0.5f), v_max(kSgfqKeyDim, 0.5f), v_mean(kSgfqKeyDim, 0.1f);
    std::vector<float> q(kSgfqNumIndices * kSgfqKeyDim, 0.25f);
    constexpr size_t n_blocks_64 = 16384;  // 1,048,576 / 64
    for (size_t b = 0; b < n_blocks_64; ++b) {
        v_max[b % kSgfqKeyDim] = 0.5f + 0.001f * static_cast<float>(b % 17);
        for (size_t i = 0; i < kSgfqNumIndices; ++i) {
            idxs[i]->ingest_block(b, static_cast<int64_t>(b * 64), static_cast<int64_t>((b + 1) * 64),
                                  v_min.data(), v_max.data(), v_mean.data(), 0.5f);
        }
    }
    size_t total_bytes = 0;
    for (size_t i = 0; i < kSgfqNumIndices; ++i) total_bytes += idxs[i]->bytes_used();
    CHECK(total_bytes <= (256ULL << 20), "1M 6-index total RAM exceeded 256 MiB");

    const SgfqKeyIndex* raw_idxs[kSgfqNumIndices]{};
    for (size_t i = 0; i < kSgfqNumIndices; ++i) raw_idxs[i] = idxs[i].get();

    auto run_agg = [&]() {
        auto ranked = sgfq_score_and_aggregate(raw_idxs, kSgfqNumIndices, q.data(), 24, 40960, 1040384);
        return ranked.size();
    };
    CHECK(run_agg() > 0, "6-index aggregation returned empty");
    std::vector<double> times;
    for (int r = 0; r < 7; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        CHECK(run_agg() > 0, "6-index agg non-empty");
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    const double med_ms = times[times.size() / 2];
    std::printf("  [Test 8] PASS: 1M 6-index (L={2,5,8}) bytes=%.2f MiB (<=256), agg median=%.3f ms (<=2.0)\n",
                static_cast<double>(total_bytes) / 1048576.0, med_ms);
    CHECK(med_ms <= 2.0, "1M 6-index aggregation median > 2.0 ms");
    return 0;
}

int main() {
    std::printf("Running SGFQ Index whitebox tests (Normalized BBox + AVX2/FMA + Non-Shifting Budget + T16 6-Index)...\n");
    if (test_bbox_needle_rescue() != 0) return 1;
    if (test_anchor_window_exclusion() != 0) return 1;
    if (test_budget_and_salience() != 0) return 1;
    if (test_truncate_rollback() != 0) return 1;
    if (test_bbox_scale_invariance_anti_bias() != 0) return 1;
    if (test_avx2_vs_scalar_equivalence() != 0) return 1;
    if (test_1m_scale_bench() != 0) return 1;
    if (test_1m_6index_aggregation_and_granularity() != 0) return 1;
    std::printf("ALL SGFQ INDEX TESTS PASSED (8/8).\n");
    return 0;
}
