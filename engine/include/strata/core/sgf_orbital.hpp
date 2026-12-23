#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core {

/// Callback decoding a contiguous slice of token IDs `[ids, ids + n)` into raw UTF-8 text.
/// Matches `strata::spec::PackBpeCodec::decode(ids, n, out)` directly so multi-byte UTF-8 CJK
/// sequences spanning multiple BPE tokens decode cleanly.
using TokenDecodeFn = std::function<std::string(const int32_t* ids, size_t n)>;

/// Configuration for host-side Coding-Aware Orbital Memory & KV Rehydration Planner
/// (Strata v11 Wave 2, Layer 3 — pure host-side C++20, zero GPU dependency).
struct OrbitalConfig {
    size_t budget_bytes = 64ULL << 20;      ///< Hard RAM cap for records + index + graph (default 64 MiB)
    int32_t min_record_tokens = 32;         ///< Minimum atomic record size (except end-of-turn tails)
    int32_t target_record_tokens = 96;      ///< Preferred atomic record size for semantic/code segmentation
    int32_t max_record_tokens = 192;        ///< Hard upper bound per atomic record
    int32_t prefix_tokens = 32;             ///< Preceding context tokens (16..48) stored for authentic KV rehydration
    int32_t max_hops = 2;                   ///< Entity/variable/file graph expansion depth (0..2)
    int32_t max_recalled_spans = 16;        ///< Maximum distinct spans returned per plan
    float write_gate_threshold = 0.0f;      ///< Optional minimum salience to retain on ingest (0 = adaptive budget eviction)
    bool include_superseded_on_history_query = true;  ///< Pull immediate superseded predecessor on history/diff queries
    bool enabled = true;                    ///< Master enable switch (--sgf-orbital on|off)
    bool sgfq_enabled = false;              ///< T07/T16: enable SGFq semantic fallback (--sgfq on|off, default off)
    size_t sgfq_budget_bytes = 256ULL << 20;///< Hard RAM cap across SGFq key indices (default 256 MiB)
    int32_t sgfq_block_tokens = 64;         ///< Tokens summarized per SGFq block digest
    float sgfq_lexical_bypass_score = 120.0f;///< Bypass SGFq scan only on sharp high-confidence lexical hit
    int32_t sgfq_max_candidates = 8;        ///< Max extra semantic blocks fused per recall pass
};

using SgfOrbitalConfig = OrbitalConfig;

/// Structured query options for plan_rehydration(const RehydrationQuery&).
struct RehydrationQuery {
    const int32_t* query_tokens = nullptr;  ///< Query token IDs (optional if query_text is provided)
    size_t query_count = 0;                 ///< Number of tokens in query_tokens
    std::string_view query_text{};          ///< Optional UTF-8 query text (decoded from query_tokens when empty)
    int32_t max_recalled_tokens = 1024;     ///< Hard cap on sum(span.record_tokens.size())
    int64_t anchor_end_pos = 0;             ///< Exclude records already resident in GPU [anchor] = [0, anchor_end_pos)
    int64_t window_start_pos = INT64_MAX;   ///< Exclude records already resident in GPU [window] = [window_start_pos, +inf)
    int64_t current_total_pos = 0;          ///< Current logical sequence length (0 = ingested_tokens())
    bool allow_history_predecessors = true; ///< Pull immediate superseded predecessor on history/diff queries
    bool sort_chronologically = true;       ///< Order selected spans by orig_pos ascending for natural RoPE frame placement
};

/// One selected memory span ready for short non-mutating KV Rehydration prefill.
/// Caller prefills `[prefix_tokens | record_tokens]` and writes ONLY `record_tokens`' pre-RoPE K/V
/// into the GPU SGF `[recalled]` pool (leaving anchor/gist/window untouched).
struct RehydrationSpan {
    uint64_t record_id = 0;                 ///< Unique monotonic record ID
    int64_t orig_pos = 0;                   ///< Exact original logical start token position `[orig_pos, orig_end_pos)`
    int64_t orig_end_pos = 0;               ///< Exact original logical end token position (exclusive)
    int64_t prefix_orig_pos = 0;            ///< Exact original logical start position of `prefix_tokens`
    std::vector<int32_t> prefix_tokens;     ///< Preceding context tokens (16..48) for authentic KV rehydration
    std::vector<int32_t> record_tokens;     ///< Exact original token IDs (zero re-tokenization mismatch)
    float score = 0.0f;                     ///< Final hybrid retrieval score
    uint32_t hop_depth = 0;                 ///< 0 = direct retrieval hit; 1..2 = entity/file/variable graph expansion
    bool is_superseded = false;             ///< True only when explicitly pulled as predecessor for a history/diff query
};

/// Deterministic output of plan_rehydration().
struct RehydrationPlan {
    std::vector<RehydrationSpan> spans;     ///< Selected spans; sum(record_tokens.size()) <= max_recalled_tokens
    int32_t total_record_tokens = 0;        ///< Exact sum of span.record_tokens.size()
    int32_t total_prefix_tokens = 0;        ///< Exact sum of span.prefix_tokens.size()
    double recall_ms = 0.0;                 ///< Host wall time for this retrieval in milliseconds
    uint32_t candidates_scored = 0;         ///< Number of inverted-index candidate records evaluated
    uint32_t skipped_in_anchor_or_window = 0; ///< Candidates skipped because already resident in GPU anchor/window
    uint32_t skipped_superseded = 0;        ///< Candidates suppressed because superseded by a newer overwrite record
    uint32_t graph_expanded_spans = 0;      ///< Spans added via 1-2 hop entity/variable/file graph expansion
    float top_direct_score = 0.0f;          ///< Highest direct lexical retrieval score (used for SGFq fast-path bypass)
    float recommended_bias_scale = 0.5f;    ///< Adaptive [recalled] log_bias scale in [0.35, 0.85] for P3 A2
    std::vector<std::pair<int64_t, int64_t>> superseded_anchor_ranges; ///< Superseded [orig_pos, orig_end_pos) ranges to mask if resident in [anchor]
};

/// Live telemetry & bounded-memory accounting for diagnostics and acceptance logging.
struct OrbitalStats {
    uint64_t records_total = 0;             ///< Total records created since last reset()
    uint64_t records_stored = 0;            ///< Currently resident records (active + retained superseded)
    uint64_t records_active = 0;            ///< Currently resident non-superseded records
    uint64_t superseded_count = 0;          ///< Currently resident superseded records (linked in overwrite chains)
    uint64_t evicted_count = 0;             ///< Records evicted to stay within budget_bytes
    uint64_t total_ingested_tokens = 0;     ///< Highest logical token position ingested
    size_t bytes_used = 0;                  ///< Tracked RAM usage (records + inverted index + entity graph)
    size_t budget_bytes = 0;                ///< Configured hard RAM cap
    double last_ingest_ms = 0.0;            ///< Host wall time of most recent ingest call (ms)
    double last_recall_ms = 0.0;            ///< Host wall time of most recent plan_rehydration() call (ms)
    int32_t last_recalled_tokens = 0;       ///< total_record_tokens of most recent plan
    int32_t last_recalled_spans = 0;        ///< spans.size() of most recent plan
};

/// Host-side Coding-Aware Orbital Memory & KV Rehydration Planner.
/// Thread-safe across concurrent ingest/query calls; non-blocking background ingestion is available
/// via enqueue_ingest_tokens() + automatic flush before plan_rehydration() / stats() / reset().
class SgfOrbitalMemory {
public:
    explicit SgfOrbitalMemory(const OrbitalConfig& cfg = {});
    ~SgfOrbitalMemory();
    SgfOrbitalMemory(SgfOrbitalMemory&&) noexcept;
    SgfOrbitalMemory& operator=(SgfOrbitalMemory&&) noexcept;
    SgfOrbitalMemory(const SgfOrbitalMemory&) = delete;
    SgfOrbitalMemory& operator=(const SgfOrbitalMemory&) = delete;

    // ---- Configuration ----

    void configure(const OrbitalConfig& cfg);
    const OrbitalConfig& config() const noexcept;

    // ---- Vocabulary / Token Decoding ----

    /// Registers a span-level token decoder (e.g. wrapping `PackBpeCodec::decode`).
    void set_decoder(TokenDecodeFn fn);

    /// Fallback / direct vocab loader: reads `tokenizer.ggml.tokens` from a GGUF v2/v3 file (or a
    /// directory containing one) without reading tensors (<30 ms). Decodes GPT-2 / Qwen byte-level
    /// BPE pieces to exact UTF-8 bytes and detects chat turn markers (<|im_start|>, <|im_end|>).
    bool load_vocab_from_gguf(const std::string& gguf_path_or_dir, std::string* err = nullptr);

    /// Supplies an explicit token-id -> piece table (byte_level_bpe=true decodes GPT-2 BPE glyphs).
    void set_vocab(std::vector<std::string> pieces, bool byte_level_bpe = false);

    bool has_decoder() const noexcept;
    std::string decode_tokens(const int32_t* ids, size_t n) const;

    // ---- Session Lifecycle ----

    /// Clears all stored records, inverted index, overwrite chains, and ingestion cursor.
    /// Preserves configuration and loaded decoder/vocab.
    void reset();

    /// Drops any records extending past `pos` (for conversation rollback/branch; pos <= 0 resets all).
    void truncate_to(int64_t pos);

    /// Deep-clones this session's orbital memory state (config, vocab/decoder, records, index, overwrite graph)
    /// into an independent instance for multi-session park/restore isolation.
    std::unique_ptr<SgfOrbitalMemory> clone_state() const;

    /// Logical token cursor (highest tok_end ingested since last reset).
    int64_t ingested_tokens() const noexcept;

    // ---- Ingestion (Synchronous & Non-Blocking Async) ----

    /// Ingests raw token IDs starting at logical position `start_pos`.
    /// Uses `decoded_text` when non-empty; otherwise decodes via registered decoder/vocab (or falls
    /// back to token-ID lexical indexing if no decoder is registered).
    /// `surprisal` is optional (nullptr or array of `count` floats, e.g. -log p(tok)).
    /// Returns number of atomic records created.
    size_t ingest_tokens(const int32_t* tokens, size_t count, int64_t start_pos,
                         int32_t turn_id = 0, const float* surprisal = nullptr,
                         std::string_view decoded_text = {});

    /// Ingests raw token IDs paired with caller-decoded UTF-8 text and exact token->byte offsets
    /// (`token_byte_offsets` of length `count + 1` mapping token i to `utf8_text[off[i]..off[i+1])`).
    /// Rehydration always returns the exact original token IDs from `tokens`.
    size_t ingest_turn(const int32_t* tokens, size_t count, std::string_view utf8_text,
                       const int32_t* token_byte_offsets, int64_t start_pos,
                       int32_t turn_id = 0, const float* surprisal = nullptr);

    /// Non-blocking host background ingestion: copies the token slice and indexes it on a lazy
    /// background thread (zero GPU stall). Automatically flushed before plan_rehydration / stats.
    void enqueue_ingest_tokens(const int32_t* tokens, size_t count, int64_t start_pos,
                               int32_t turn_id = 0, const float* surprisal = nullptr);

    /// Blocks until all enqueued background ingestion work has completed.
    void flush_ingest() const;

    // ---- Recall & KV Rehydration Planning (<2 ms target) ----

    /// Primary entrypoint matching v11-sgf-field wiring.
    /// `const` with thread-safe mutable telemetry so stats().last_recall_ms / last_recalled_tokens
    /// are updated on every call.
    RehydrationPlan plan_rehydration(const int32_t* query_tokens, size_t query_count,
                                     int32_t max_recalled_tokens,
                                     int64_t anchor_end_pos, int64_t window_start_pos,
                                     std::string_view query_text = {}) const;

    /// Full options overload.
    RehydrationPlan plan_rehydration(const RehydrationQuery& query) const;

    /// Convenience entrypoint for generate.cpp: automatically extracts the active user query from
    /// the tail of `prompt_tokens` (stripping trailing assistant/think headers) and plans rehydration
    /// excluding tokens already resident in [0, anchor_end_pos) or [window_start_pos, prompt_len).
    RehydrationPlan plan_rehydration_from_prompt(const int32_t* prompt_tokens, size_t prompt_len,
                                                 int32_t max_recalled_tokens,
                                                 int64_t anchor_end_pos, int64_t window_start_pos) const;

    /// Extracts the tail user-query token slice from a full prompt (stripping trailing assistant
    /// header tokens and capping to `max_query_tokens`).
    std::vector<int32_t> extract_query_tokens(const int32_t* prompt_tokens, size_t prompt_len,
                                              size_t max_query_tokens = 256) const;

    /// T07/T16 SGFq: ingests pre-RoPE RMSNormed K `[n_tokens, 2, 256]` for representative QSA slot (0=L2, 1=L5, 2=L8).
    void ingest_sgfq_keys(int layer_slot, int64_t pos0, size_t n_tokens, const float* k_nx2x256);

    /// T16 SGFq: returns true when SGFq semantic probe & hybrid fusion should run for `plan`.
    /// Triggers whenever `plan.spans.empty()`, `top_direct_score < 120.0f`, lexical scores are flat,
    /// or `plan.spans` contains `hop > 0` graph-expanded spans needing semantic verification.
    bool should_run_sgfq(const RehydrationPlan& plan, int32_t max_recalled_tokens) const noexcept;

    /// T07/T16 SGFq: fuses hybrid semantic bbox+mean candidates into `plan`.
    /// `q_mean_3x2x256` holds 6 query vectors: [slot0_h0..slot2_h1] (each 256 floats across QSA layers {2, 5, 8}).
    /// Never hard-prunes `hop_depth == 0` lexical targets; only prunes unsupported `hop_depth > 0` noise.
    bool fuse_sgfq_candidates(RehydrationPlan& plan,
                              const float* q_mean_3x2x256,
                              const int32_t* all_prompt_tokens,
                              size_t prompt_len,
                              int32_t max_recalled_tokens,
                              int64_t anchor_end_pos,
                              int64_t window_start_pos) const;

    size_t sgfq_bytes_used() const noexcept;

    // ---- Telemetry ----

    OrbitalStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::core
