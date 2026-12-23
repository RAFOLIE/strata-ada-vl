#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <queue>
#include <vector>

namespace strata::core {

inline constexpr size_t kSgfqKeyDim = 256;
inline constexpr size_t kSgfqNumLayers = 3;
inline constexpr size_t kSgfqNumHeads = 2;
inline constexpr size_t kSgfqNumIndices = kSgfqNumLayers * kSgfqNumHeads;

/// Configuration for host-side Quest/ArkVale-style Min/Max Bounding-Box + Mean INT8 Key Digest Index.
/// Pure CPU C++20, zero GPU dependency.
struct SgfqConfig {
    bool enabled = false;                   ///< --sgfq on|off (default off)
    size_t key_budget_bytes = 256ULL << 20; ///< Hard RAM cap for stored block digests
    int32_t block_tokens = 64;              ///< Tokens summarized per block digest
    int32_t select_layers[kSgfqNumLayers] = {2, 5, 8};  ///< Representative shallow/mid/deep QSA layers
    float lexical_bypass_score = 120.0f;    ///< Skip semantic scan only on sharp high-confidence lexical hit
    float semantic_weight = 0.35f;          ///< Weight on normalized cosine(q, k_mean)
    float bbox_weight = 0.65f;              ///< Weight on Quest/ArkVale normalized min/max bounding-box upper bound
    int32_t max_semantic_candidates = 8;    ///< Max extra blocks returned per recall pass
};

/// Quantized per-block digest storing both Quest/ArkVale per-dimension [min, max] bounds
/// and the block mean key vector for hybrid outlier-preserving + semantic recall.
/// Stores precomputed inverse quantized energy norms (`inv_box_norm_q`, `inv_mean_norm_q`) so
/// `score_top_k` computes dimensionless, scale-invariant scores with zero sqrt/div in the hot loop.
struct alignas(32) SgfqBlockKey {
    alignas(32) int8_t k_min_q[kSgfqKeyDim]{};
    alignas(32) int8_t k_max_q[kSgfqKeyDim]{};
    alignas(32) int8_t k_mean_q[kSgfqKeyDim]{};
    uint64_t record_id = 0;
    int64_t orig_pos = 0;
    int64_t orig_end_pos = 0;
    uint64_t seq = 0;
    float scale = 1.0f;                     ///< Symmetric INT8 quantization scale (max_abs / 127)
    float inv_box_norm_q = 0.0f;            ///< 1 / sqrt(0.5 * sum_d(k_min_q[d]^2 + k_max_q[d]^2))
    float inv_mean_norm_q = 0.0f;           ///< 1 / sqrt(sum_d(k_mean_q[d]^2))
    float salience = 0.0f;                  ///< Optional retention priority under tight RAM budgets
};

struct SgfqScoredHit {
    uint64_t record_id = 0;
    int64_t orig_pos = 0;
    int64_t orig_end_pos = 0;
    float score = 0.0f;
    float bbox_score = 0.0f;
    float mean_score = 0.0f;
};

struct SgfqAggHit {
    int64_t pos0 = 0;
    int64_t pos1 = 0;
    float score_sum = 0.0f;
    int votes = 0;
};

class SgfqKeyIndex {
public:
    explicit SgfqKeyIndex(const SgfqConfig& cfg = {});

    void reset();
    void truncate_to(int64_t pos);
    std::unique_ptr<SgfqKeyIndex> clone_state() const;

    void ingest_block(uint64_t record_id,
                      int64_t pos0,
                      int64_t pos1,
                      const float* k_min_256,
                      const float* k_max_256,
                      const float* k_mean_256,
                      float salience = 0.0f);

    void ingest_block_from_tokens(uint64_t record_id,
                                  int64_t pos0,
                                  int64_t pos1,
                                  const float* k_tokens_nx256,
                                  size_t n_tokens,
                                  float salience = 0.0f);

    std::vector<SgfqScoredHit> score_top_k(const float* q_256,
                                           int32_t k,
                                           int64_t anchor_end_pos = 0,
                                           int64_t window_start_pos = INT64_MAX) const;

    /// Exact scalar reference scorer (for AVX2 equivalence testing).
    std::vector<SgfqScoredHit> score_top_k_scalar(const float* q_256,
                                                  int32_t k,
                                                  int64_t anchor_end_pos = 0,
                                                  int64_t window_start_pos = INT64_MAX) const;

    size_t bytes_used() const noexcept { return blocks_.size() * sizeof(SgfqBlockKey); }
    size_t size() const noexcept { return blocks_.size(); }
    uint64_t evicted_count() const noexcept { return evicted_count_; }
    const SgfqConfig& config() const noexcept { return cfg_; }

private:
    struct EvictNode {
        float salience = 0.0f;
        uint64_t seq = 0;
        size_t slot = 0;
        // Min-heap comparator (lowest salience first, oldest seq tie-breaker)
        bool operator>(const EvictNode& o) const noexcept {
            if (salience != o.salience) return salience > o.salience;
            return seq > o.seq;
        }
    };

    void rebuild_evict_heap();
    size_t pop_evict_victim();

    SgfqConfig cfg_{};
    std::vector<SgfqBlockKey> blocks_;
    std::priority_queue<EvictNode, std::vector<EvictNode>, std::greater<EvictNode>> evict_heap_;
    bool heap_dirty_ = false;
    uint64_t next_seq_ = 1;
    uint64_t evicted_count_ = 0;
};

/// Scores `n_idx` (up to `kSgfqNumIndices`) indices concurrently using a lightweight persistent worker pool
/// and returns position-aggregated hits sorted by consensus score `(score_sum / n_idx + 0.08 * votes)`.
std::vector<SgfqAggHit> sgfq_score_and_aggregate(const SgfqKeyIndex* const* idxs,
                                                 size_t n_idx,
                                                 const float* q_nx256,
                                                 int32_t scan_k,
                                                 int64_t anchor_end_pos,
                                                 int64_t window_start_pos);

}  // namespace strata::core
