#include "strata/core/sgfq_index.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define STRATA_SGFQ_AVX2 1
#else
#define STRATA_SGFQ_AVX2 0
#endif

namespace strata::core {
namespace {

inline int8_t quant_i8(float v, float inv_scale) {
    float q = std::round(v * inv_scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return static_cast<int8_t>(q);
}

#if STRATA_SGFQ_AVX2
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

inline float score_bbox_avx2(const SgfqBlockKey& blk,
                             const float* q_unit,
                             const int8_t* q_pos_mask) {
    __m256 ab0 = _mm256_setzero_ps();
    __m256 ab1 = _mm256_setzero_ps();

    for (size_t d = 0; d < kSgfqKeyDim; d += 32) {
        const __m256i vmin = _mm256_load_si256(reinterpret_cast<const __m256i*>(blk.k_min_q + d));
        const __m256i vmax = _mm256_load_si256(reinterpret_cast<const __m256i*>(blk.k_max_q + d));
        const __m256i vmask = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pos_mask + d));
        const __m256i vsel = _mm256_blendv_epi8(vmin, vmax, vmask);

        const __m128i sel_lo = _mm256_castsi256_si128(vsel);
        const __m128i sel_hi = _mm256_extracti128_si256(vsel, 1);

        const __m256 q0 = _mm256_load_ps(q_unit + d);
        const __m256 q1 = _mm256_load_ps(q_unit + d + 8);
        const __m256 q2 = _mm256_load_ps(q_unit + d + 16);
        const __m256 q3 = _mm256_load_ps(q_unit + d + 24);

        const __m256 sb0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sel_lo));
        const __m256 sb1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sel_lo, 8)));
        const __m256 sb2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sel_hi));
        const __m256 sb3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sel_hi, 8)));

        ab0 = _mm256_fmadd_ps(q0, sb0, ab0);
        ab1 = _mm256_fmadd_ps(q1, sb1, ab1);
        ab0 = _mm256_fmadd_ps(q2, sb2, ab0);
        ab1 = _mm256_fmadd_ps(q3, sb3, ab1);
    }

    return hsum256_ps(_mm256_add_ps(ab0, ab1));
}

inline float score_mean_avx2(const SgfqBlockKey& blk, const float* q_unit) {
    __m256 am0 = _mm256_setzero_ps();
    __m256 am1 = _mm256_setzero_ps();

    for (size_t d = 0; d < kSgfqKeyDim; d += 32) {
        const __m256i vmean = _mm256_load_si256(reinterpret_cast<const __m256i*>(blk.k_mean_q + d));
        const __m128i mean_lo = _mm256_castsi256_si128(vmean);
        const __m128i mean_hi = _mm256_extracti128_si256(vmean, 1);

        const __m256 q0 = _mm256_load_ps(q_unit + d);
        const __m256 q1 = _mm256_load_ps(q_unit + d + 8);
        const __m256 q2 = _mm256_load_ps(q_unit + d + 16);
        const __m256 q3 = _mm256_load_ps(q_unit + d + 24);

        const __m256 sm0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(mean_lo));
        const __m256 sm1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(mean_lo, 8)));
        const __m256 sm2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(mean_hi));
        const __m256 sm3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(mean_hi, 8)));

        am0 = _mm256_fmadd_ps(q0, sm0, am0);
        am1 = _mm256_fmadd_ps(q1, sm1, am1);
        am0 = _mm256_fmadd_ps(q2, sm2, am0);
        am1 = _mm256_fmadd_ps(q3, sm3, am1);
    }

    return hsum256_ps(_mm256_add_ps(am0, am1));
}
#endif

}  // namespace

SgfqKeyIndex::SgfqKeyIndex(const SgfqConfig& cfg) : cfg_(cfg) {
    blocks_.reserve(1024);
}

void SgfqKeyIndex::reset() {
    blocks_.clear();
    evict_heap_ = {};
    heap_dirty_ = false;
    next_seq_ = 1;
    evicted_count_ = 0;
}

void SgfqKeyIndex::truncate_to(int64_t pos) {
    const size_t before = blocks_.size();
    blocks_.erase(
        std::remove_if(blocks_.begin(), blocks_.end(),
                       [pos](const SgfqBlockKey& b) { return b.orig_end_pos > pos; }),
        blocks_.end());
    if (blocks_.size() != before) {
        heap_dirty_ = true;
    }
}

std::unique_ptr<SgfqKeyIndex> SgfqKeyIndex::clone_state() const {
    return std::make_unique<SgfqKeyIndex>(*this);
}

void SgfqKeyIndex::rebuild_evict_heap() {
    std::vector<EvictNode> nodes;
    nodes.reserve(blocks_.size());
    for (size_t i = 0; i < blocks_.size(); ++i) {
        nodes.push_back(EvictNode{blocks_[i].salience, blocks_[i].seq, i});
    }
    evict_heap_ = std::priority_queue<EvictNode, std::vector<EvictNode>, std::greater<EvictNode>>(
        std::greater<EvictNode>{}, std::move(nodes));
    heap_dirty_ = false;
}

size_t SgfqKeyIndex::pop_evict_victim() {
    if (heap_dirty_ || evict_heap_.empty()) {
        rebuild_evict_heap();
    }
    while (!evict_heap_.empty()) {
        const EvictNode top = evict_heap_.top();
        evict_heap_.pop();
        if (top.slot < blocks_.size() && blocks_[top.slot].seq == top.seq) {
            return top.slot;
        }
    }
    // Fallback linear scan if heap became stale
    rebuild_evict_heap();
    if (!evict_heap_.empty()) {
        const size_t slot = evict_heap_.top().slot;
        evict_heap_.pop();
        return slot;
    }
    return 0;
}

void SgfqKeyIndex::ingest_block(uint64_t record_id,
                                int64_t pos0,
                                int64_t pos1,
                                const float* k_min_256,
                                const float* k_max_256,
                                const float* k_mean_256,
                                float salience) {
    if (!k_min_256 || !k_max_256 || !k_mean_256) return;
    const size_t max_blocks = cfg_.key_budget_bytes / sizeof(SgfqBlockKey);
    if (max_blocks == 0) return;

    float max_abs = 0.0f;
    for (size_t d = 0; d < kSgfqKeyDim; ++d) {
        const float a = std::fabs(k_min_256[d]);
        const float b = std::fabs(k_max_256[d]);
        const float c = std::fabs(k_mean_256[d]);
        if (a > max_abs) max_abs = a;
        if (b > max_abs) max_abs = b;
        if (c > max_abs) max_abs = c;
    }
    const float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;

    SgfqBlockKey blk;
    blk.record_id = record_id;
    blk.orig_pos = pos0;
    blk.orig_end_pos = pos1;
    blk.seq = next_seq_++;
    blk.scale = scale;
    blk.salience = salience;

    int64_t box_energy2_i = 0;
    int64_t mean_energy_i = 0;
    for (size_t d = 0; d < kSgfqKeyDim; ++d) {
        const int8_t lo = quant_i8(k_min_256[d], inv_scale);
        const int8_t hi = quant_i8(k_max_256[d], inv_scale);
        const int8_t mn = quant_i8(k_mean_256[d], inv_scale);
        blk.k_min_q[d] = lo;
        blk.k_max_q[d] = hi;
        blk.k_mean_q[d] = mn;
        box_energy2_i += static_cast<int64_t>(lo) * static_cast<int64_t>(lo) +
                         static_cast<int64_t>(hi) * static_cast<int64_t>(hi);
        mean_energy_i += static_cast<int64_t>(mn) * static_cast<int64_t>(mn);
    }
    // box_norm_q = sqrt(0.5 * sum_d(min_q[d]^2 + max_q[d]^2)).
    // Note: blk.scale cancels out cleanly in (raw_bbox * scale) / (q_norm * box_norm_q * scale)!
    const float box_energy = 0.5f * static_cast<float>(box_energy2_i);
    blk.inv_box_norm_q = (box_energy > 1e-12f) ? (1.0f / std::sqrt(box_energy)) : 0.0f;
    blk.inv_mean_norm_q = (mean_energy_i > 0) ? (1.0f / std::sqrt(static_cast<float>(mean_energy_i))) : 0.0f;

    if (blocks_.size() < max_blocks) {
        const size_t slot = blocks_.size();
        blocks_.push_back(blk);
        if (!heap_dirty_) {
            evict_heap_.push(EvictNode{blk.salience, blk.seq, slot});
        }
    } else {
        // O(log N) in-place slot reuse without O(N) std::vector::erase shifting
        const size_t victim = pop_evict_victim();
        blocks_[victim] = blk;
        evict_heap_.push(EvictNode{blk.salience, blk.seq, victim});
        ++evicted_count_;
    }
}

void SgfqKeyIndex::ingest_block_from_tokens(uint64_t record_id,
                                            int64_t pos0,
                                            int64_t pos1,
                                            const float* k_tokens_nx256,
                                            size_t n_tokens,
                                            float salience) {
    if (!k_tokens_nx256 || n_tokens == 0) return;

    float k_min[kSgfqKeyDim];
    float k_max[kSgfqKeyDim];
    float k_mean[kSgfqKeyDim];

    for (size_t d = 0; d < kSgfqKeyDim; ++d) {
        const float v = k_tokens_nx256[d];
        k_min[d] = v;
        k_max[d] = v;
        k_mean[d] = v;
    }
    for (size_t t = 1; t < n_tokens; ++t) {
        const float* row = k_tokens_nx256 + t * kSgfqKeyDim;
        for (size_t d = 0; d < kSgfqKeyDim; ++d) {
            const float v = row[d];
            if (v < k_min[d]) k_min[d] = v;
            if (v > k_max[d]) k_max[d] = v;
            k_mean[d] += v;
        }
    }
    const float inv_n = 1.0f / static_cast<float>(n_tokens);
    for (size_t d = 0; d < kSgfqKeyDim; ++d) {
        k_mean[d] *= inv_n;
    }
    ingest_block(record_id, pos0, pos1, k_min, k_max, k_mean, salience);
}

std::vector<SgfqScoredHit> SgfqKeyIndex::score_top_k_scalar(const float* q_256,
                                                            int32_t k,
                                                            int64_t anchor_end_pos,
                                                            int64_t window_start_pos) const {
    if (!q_256 || k <= 0 || blocks_.empty()) return {};

    float q_norm2 = 0.0f;
    for (size_t d = 0; d < kSgfqKeyDim; ++d) q_norm2 += q_256[d] * q_256[d];
    const float q_norm = std::sqrt(q_norm2);
    if (q_norm <= 1e-8f) return {};
    const float inv_q_norm = 1.0f / q_norm;

    float q_unit[kSgfqKeyDim];
    for (size_t d = 0; d < kSgfqKeyDim; ++d) q_unit[d] = q_256[d] * inv_q_norm;

    const float wb = cfg_.bbox_weight;
    const float wm = cfg_.semantic_weight;
    const size_t keep = static_cast<size_t>(k);

    std::vector<SgfqScoredHit> top;
    top.reserve(keep + 1);

    for (const SgfqBlockKey& blk : blocks_) {
        if (blk.orig_end_pos <= anchor_end_pos) continue;
        if (blk.orig_pos >= window_start_pos) continue;

        float raw_bbox = 0.0f;
        float raw_mean = 0.0f;
        for (size_t d = 0; d < kSgfqKeyDim; ++d) {
            const float qd = q_unit[d];
            const int8_t sel = (qd >= 0.0f) ? blk.k_max_q[d] : blk.k_min_q[d];
            raw_bbox += qd * static_cast<float>(sel);
            raw_mean += qd * static_cast<float>(blk.k_mean_q[d]);
        }

        const float bbox_norm = raw_bbox * blk.inv_box_norm_q;
        const float mean_cos = raw_mean * blk.inv_mean_norm_q;
        const float score = wb * bbox_norm + wm * mean_cos;

        if (top.size() < keep || score > top.back().score) {
            SgfqScoredHit h;
            h.record_id = blk.record_id;
            h.orig_pos = blk.orig_pos;
            h.orig_end_pos = blk.orig_end_pos;
            h.score = score;
            h.bbox_score = bbox_norm;
            h.mean_score = mean_cos;
            auto it = std::lower_bound(top.begin(), top.end(), h.score,
                                       [](const SgfqScoredHit& a, float val) { return a.score > val; });
            top.insert(it, h);
            if (top.size() > keep) top.pop_back();
        }
    }

    return top;
}

std::vector<SgfqScoredHit> SgfqKeyIndex::score_top_k(const float* q_256,
                                                     int32_t k,
                                                     int64_t anchor_end_pos,
                                                     int64_t window_start_pos) const {
#if !STRATA_SGFQ_AVX2
    return score_top_k_scalar(q_256, k, anchor_end_pos, window_start_pos);
#else
    if (!q_256 || k <= 0 || blocks_.empty()) return {};

    float q_norm2 = 0.0f;
    for (size_t d = 0; d < kSgfqKeyDim; ++d) q_norm2 += q_256[d] * q_256[d];
    const float q_norm = std::sqrt(q_norm2);
    if (q_norm <= 1e-8f) return {};
    const float inv_q_norm = 1.0f / q_norm;

    alignas(32) float q_unit[kSgfqKeyDim];
    alignas(32) int8_t q_pos_mask[kSgfqKeyDim];
    for (size_t d = 0; d < kSgfqKeyDim; ++d) {
        const float qd = q_256[d] * inv_q_norm;
        q_unit[d] = qd;
        q_pos_mask[d] = (qd >= 0.0f) ? static_cast<int8_t>(-1) : static_cast<int8_t>(0);
    }

    const float wb = cfg_.bbox_weight;
    const float wm = cfg_.semantic_weight;
    const size_t keep = static_cast<size_t>(k);

    std::vector<SgfqScoredHit> top;
    top.reserve(keep + 1);

    const float wm_cap = std::fabs(wm) * 1.0001f;
    for (const SgfqBlockKey& blk : blocks_) {
        if (blk.orig_end_pos <= anchor_end_pos) continue;
        if (blk.orig_pos >= window_start_pos) continue;

        const float raw_bbox = score_bbox_avx2(blk, q_unit, q_pos_mask);
        const float bbox_norm = raw_bbox * blk.inv_box_norm_q;
        // Exact Cauchy-Schwarz upper bound: |mean_cos| <= 1.0, so skip k_mean_q on non-candidates!
        if (top.size() >= keep && (wb * bbox_norm + wm_cap) <= top.back().score) continue;

        const float raw_mean = score_mean_avx2(blk, q_unit);
        const float mean_cos = raw_mean * blk.inv_mean_norm_q;
        const float score = wb * bbox_norm + wm * mean_cos;

        if (top.size() < keep || score > top.back().score) {
            SgfqScoredHit h;
            h.record_id = blk.record_id;
            h.orig_pos = blk.orig_pos;
            h.orig_end_pos = blk.orig_end_pos;
            h.score = score;
            h.bbox_score = bbox_norm;
            h.mean_score = mean_cos;
            auto it = std::lower_bound(top.begin(), top.end(), h.score,
                                       [](const SgfqScoredHit& a, float val) { return a.score > val; });
            top.insert(it, h);
            if (top.size() > keep) top.pop_back();
        }
    }

    return top;
#endif
}

namespace {

class SgfqFanoutPool {
public:
    static constexpr size_t kWorkers = (kSgfqNumIndices > 1) ? (kSgfqNumIndices - 1) : 0;

    SgfqFanoutPool() {
        for (size_t w = 0; w < kWorkers; ++w) {
            threads_[w] = std::thread([this, w]() { worker_loop(w); });
        }
    }

    ~SgfqFanoutPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (size_t w = 0; w < kWorkers; ++w) {
            if (threads_[w].joinable()) threads_[w].join();
        }
    }

    void run(const SgfqKeyIndex* const* idxs,
             size_t n_idx,
             const float* q_nx256,
             int32_t scan_k,
             int64_t anchor_end_pos,
             int64_t window_start_pos,
             std::vector<SgfqScoredHit>* out_hits) {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        const size_t n = std::min(n_idx, kSgfqNumIndices);
        const size_t n_workers = (n > 1) ? (n - 1) : 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            idxs_ = idxs;
            q_ = q_nx256;
            scan_k_ = scan_k;
            anchor_ = anchor_end_pos;
            window_ = window_start_pos;
            out_ = out_hits;
            active_workers_ = n_workers;
            remaining_.store(n_workers, std::memory_order_release);
            ++gen_;
        }
        if (n_workers > 0) cv_.notify_all();
        if (n > 0 && idxs[0] && idxs[0]->size() > 0) {
            out_hits[0] = idxs[0]->score_top_k(q_nx256, scan_k, anchor_end_pos, window_start_pos);
        }
        while (remaining_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

private:
    void worker_loop(size_t w) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            const size_t idx_i = w + 1;
            if (w < active_workers_) {
                if (idxs_[idx_i] && idxs_[idx_i]->size() > 0) {
                    out_[idx_i] = idxs_[idx_i]->score_top_k(
                        q_ + idx_i * kSgfqKeyDim, scan_k_, anchor_, window_);
                }
                remaining_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::array<std::thread, kWorkers> threads_{};
    uint64_t gen_ = 0;
    bool stop_ = false;
    const SgfqKeyIndex* const* idxs_ = nullptr;
    const float* q_ = nullptr;
    int32_t scan_k_ = 0;
    int64_t anchor_ = 0;
    int64_t window_ = INT64_MAX;
    std::vector<SgfqScoredHit>* out_ = nullptr;
    size_t active_workers_ = 0;
    std::atomic<size_t> remaining_{0};
};

}  // namespace

std::vector<SgfqAggHit> sgfq_score_and_aggregate(const SgfqKeyIndex* const* idxs,
                                                 size_t n_idx,
                                                 const float* q_nx256,
                                                 int32_t scan_k,
                                                 int64_t anchor_end_pos,
                                                 int64_t window_start_pos) {
    if (!idxs || !q_nx256 || n_idx == 0 || scan_k <= 0) return {};
    const size_t n = std::min(n_idx, kSgfqNumIndices);
    size_t total_blocks = 0;
    for (size_t i = 0; i < n; ++i) {
        if (idxs[i]) total_blocks += idxs[i]->size();
    }
    if (total_blocks == 0) return {};

    std::array<std::vector<SgfqScoredHit>, kSgfqNumIndices> per_idx{};
    if (total_blocks >= 4096 && n > 1) {
        static SgfqFanoutPool pool;
        pool.run(idxs, n, q_nx256, scan_k, anchor_end_pos, window_start_pos, per_idx.data());
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (idxs[i] && idxs[i]->size() > 0) {
                per_idx[i] = idxs[i]->score_top_k(q_nx256 + i * kSgfqKeyDim, scan_k, anchor_end_pos, window_start_pos);
            }
        }
    }

    std::unordered_map<int64_t, SgfqAggHit> agg;
    for (size_t i = 0; i < n; ++i) {
        for (const auto& h : per_idx[i]) {
            auto& entry = agg[h.orig_pos];
            if (entry.votes == 0) {
                entry.pos0 = h.orig_pos;
                entry.pos1 = h.orig_end_pos;
            }
            entry.score_sum += h.score;
            entry.votes += 1;
        }
    }
    if (agg.empty()) return {};

    const float inv_n = 1.0f / static_cast<float>(n);
    std::vector<SgfqAggHit> ranked;
    ranked.reserve(agg.size());
    for (const auto& kv : agg) ranked.push_back(kv.second);
    std::sort(ranked.begin(), ranked.end(), [inv_n](const SgfqAggHit& a, const SgfqAggHit& b) {
        const float sa = a.score_sum * inv_n + 0.08f * static_cast<float>(a.votes);
        const float sb = b.score_sum * inv_n + 0.08f * static_cast<float>(b.votes);
        if (sa != sb) return sa > sb;
        return a.pos0 < b.pos0;
    });
    return ranked;
}

}  // namespace strata::core
