// include/strata/spec/persistent_ngram.hpp - 16.00 MiB cross-session self-decaying
// STRNGR01 N-gram table (bit-exact with strata-ngram-draft-verify Rust prototype).
//
// Binary layout (16,781,312 bytes total):
//   [0 .. 4096):                 PersistHeader (48 B)
//   [4096 .. 4,198,400):         1,048,576 x int32_t circular token ring (kBoundaryTok = -1)
//   [4,198,400 .. 12,587,008):   131,072 x 64 B CacheBucket64 (6-gram table)
//   [12,587,008 .. 16,781,312):  65,536 x 64 B CacheBucket64 (3-gram table)
#pragma once

#include "strata/spec/draft_source.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::spec {

inline constexpr size_t kNgramHeaderBytes = 4096;
inline constexpr size_t kNgramRingTokens = size_t{1} << 20;  // 1,048,576
inline constexpr uint64_t kNgramRingMask = static_cast<uint64_t>(kNgramRingTokens) - 1;
inline constexpr size_t kNgramBuckets6 = size_t{1} << 17;    // 131,072 x 64 B = 8 MiB
inline constexpr size_t kNgramBuckets3 = size_t{1} << 16;    // 65,536 x 64 B = 4 MiB
inline constexpr size_t kNgramProbeSteps = 4;
inline constexpr size_t kNgramBucketWays = 7;

inline constexpr int32_t kNgramBoundaryTok = -1;
inline constexpr int kNgramMinMatch = 3;
inline constexpr int kNgramMaxMatch = 32;
inline constexpr int kNgramDefaultMaxK = 8;

inline constexpr uint8_t kNgramScoreMax = 8;
inline constexpr uint8_t kNgramScoreInit = 4;
inline constexpr uint8_t kNgramScoreAcceptBoost = 2;
inline constexpr uint8_t kNgramScoreMinPropose = 2;

inline constexpr size_t kNgramRingOffset = kNgramHeaderBytes;
inline constexpr size_t kNgramTab6Offset = kNgramRingOffset + kNgramRingTokens * sizeof(int32_t);
inline constexpr size_t kNgramTab3Offset = kNgramTab6Offset + kNgramBuckets6 * 64;
inline constexpr size_t kNgramPersistImageBytes = kNgramTab3Offset + kNgramBuckets3 * 64;

static_assert(kNgramRingOffset == 4096, "STRNGR01 ring offset mismatch");
static_assert(kNgramTab6Offset == 4198400, "STRNGR01 tab6 offset mismatch");
static_assert(kNgramTab3Offset == 12587008, "STRNGR01 tab3 offset mismatch");
static_assert(kNgramPersistImageBytes == 16781312, "STRNGR01 total image size mismatch");

inline constexpr const char* kNgramHeaderMagic = "STRNGR01";
inline constexpr const char* kNgramMutexName = "Local\\StrataNgramMmapMutex_v1";

struct alignas(64) CacheBucket64 {
    uint64_t key;
    uint64_t ways[kNgramBucketWays];
};
static_assert(sizeof(CacheBucket64) == 64, "CacheBucket64 must be exactly 64 bytes");
static_assert(alignof(CacheBucket64) == 64, "CacheBucket64 must be 64-byte aligned");

struct PersistHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t write_seq;
    uint64_t total_commits;
    uint64_t total_accepts;
    uint64_t total_rejects;
};
static_assert(sizeof(PersistHeader) == 48, "PersistHeader must be exactly 48 bytes");

struct NgramTelemetry {
    uint64_t write_seq = 0;
    uint64_t total_commits = 0;
    uint64_t total_accepts = 0;
    uint64_t total_rejects = 0;
    uint64_t lock_skips = 0;
};

// Bit-exact hash & packing helpers matching Rust main.rs.
inline uint64_t ngram_mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

inline uint64_t ngram_key3_slice(int32_t t0, int32_t t1, int32_t t2) {
    const uint64_t a = static_cast<uint64_t>(static_cast<uint32_t>(t0));
    const uint64_t b = static_cast<uint64_t>(static_cast<uint32_t>(t1));
    const uint64_t c = static_cast<uint64_t>(static_cast<uint32_t>(t2));
    return ngram_mix64((a * 0x9E3779B97F4A7C15ULL) ^ ngram_mix64(b + 0x632BE59BD9B4E019ULL) ^ (c << 1)) | 1ULL;
}

inline uint64_t ngram_key6_slice(const int32_t* s6) {
    uint64_t h = 0x517cc1b727220a95ULL;
    for (int i = 0; i < 6; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(s6[i])) + 0x9E3779B97F4A7C15ULL;
        h = ngram_mix64(h ^ v);
    }
    return h | 1ULL;
}

inline uint64_t ngram_pack_way(uint64_t seq_pos, int32_t next_tok, uint8_t score) {
    const uint64_t sp = seq_pos & ((uint64_t{1} << 37) - 1);
    const uint64_t nt = (static_cast<uint64_t>(next_tok) + 1) & ((uint64_t{1} << 23) - 1);
    const uint64_t sc = static_cast<uint64_t>(score < 15 ? score : 15) & 0xFULL;
    return sp | (nt << 37) | (sc << 60);
}

inline void ngram_unpack_way(uint64_t w, uint64_t& seq_pos, int32_t& next_tok, uint8_t& score) {
    seq_pos = w & ((uint64_t{1} << 37) - 1);
    next_tok = static_cast<int32_t>((w >> 37) & ((uint64_t{1} << 23) - 1)) - 1;
    score = static_cast<uint8_t>((w >> 60) & 0xFULL);
}

/// Shared memory-mapped (or heap-backed for tests) STRNGR01 backing store.
class PersistentNgramStore {
public:
    ~PersistentNgramStore();
    PersistentNgramStore(const PersistentNgramStore&) = delete;
    PersistentNgramStore& operator=(const PersistentNgramStore&) = delete;

    /// Open or create a STRNGR01 mmap file. Returns nullptr on error (and sets `*err` if non-null).
    static std::shared_ptr<PersistentNgramStore> open_mmap(const std::string& path, bool online_update = true,
                                                           bool reset_if_new = false, std::string* err = nullptr);

    /// Create an in-memory 64-byte-aligned STRNGR01 store for unit tests.
    static std::shared_ptr<PersistentNgramStore> create_heap();

    bool is_mmap() const { return is_mmap_; }
    bool online_update() const { return online_update_; }
    void set_online_update(bool v) { online_update_ = v; }
    const std::string& path() const { return path_; }
    size_t bytes() const { return kNgramPersistImageBytes; }

    /// Flush dirty pages back to disk (no-op for heap or read-only).
    void flush();

    /// Read snapshot of header counters (returns zeros if non-blocking lock is busy).
    NgramTelemetry telemetry() const;
    uint64_t write_seq() const { return telemetry().write_seq; }
    uint64_t lock_skips() const { return lock_skips_.load(std::memory_order_relaxed); }

    /// Non-blocking RAII lock guard acquiring both in-process mutex and Win32 named mutex (timeout=0).
    class NonBlockingGuard {
    public:
        explicit NonBlockingGuard(PersistentNgramStore& store);
        ~NonBlockingGuard();
        NonBlockingGuard(const NonBlockingGuard&) = delete;
        NonBlockingGuard& operator=(const NonBlockingGuard&) = delete;
        bool locked() const { return locked_; }

    private:
        PersistentNgramStore& store_;
        bool in_proc_locked_ = false;
        bool os_locked_ = false;
        bool locked_ = false;
    };

    uint8_t* base_ptr() { return base_ptr_; }
    const uint8_t* base_ptr() const { return base_ptr_; }

    PersistHeader* header_mut() { return reinterpret_cast<PersistHeader*>(base_ptr_); }
    const PersistHeader* header_ref() const { return reinterpret_cast<const PersistHeader*>(base_ptr_); }
    int32_t* ring_mut() { return reinterpret_cast<int32_t*>(base_ptr_ + kNgramRingOffset); }
    const int32_t* ring_ref() const { return reinterpret_cast<const int32_t*>(base_ptr_ + kNgramRingOffset); }
    CacheBucket64* tab6_mut() { return reinterpret_cast<CacheBucket64*>(base_ptr_ + kNgramTab6Offset); }
    const CacheBucket64* tab6_ref() const { return reinterpret_cast<const CacheBucket64*>(base_ptr_ + kNgramTab6Offset); }
    CacheBucket64* tab3_mut() { return reinterpret_cast<CacheBucket64*>(base_ptr_ + kNgramTab3Offset); }
    const CacheBucket64* tab3_ref() const { return reinterpret_cast<const CacheBucket64*>(base_ptr_ + kNgramTab3Offset); }

    static void upsert_bucket(CacheBucket64* tab, size_t mask, uint64_t key, uint64_t prefix_seq, int32_t next_tok,
                              uint64_t write_seq, uint8_t boost);
    static void decay_rejected_in_bucket(CacheBucket64* tab, size_t mask, uint64_t key, int32_t rejected_tok);

private:
    PersistentNgramStore() = default;
    void init_or_validate_header(bool force_zero);

    std::string path_;
    bool is_mmap_ = false;
    bool online_update_ = false;
    uint8_t* base_ptr_ = nullptr;
    std::vector<uint64_t> heap_buf_;

    // Opaque Win32 HANDLEs stored as void* to avoid pulling <windows.h> into headers.
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
    void* mutex_handle_ = nullptr;

    mutable std::mutex in_proc_mu_;
    mutable std::atomic<uint64_t> lock_skips_{0};
};

/// Per-request / per-slot volatile cursor and tail buffer referencing a shared PersistentNgramStore.
class PersistentNgramSession {
public:
    explicit PersistentNgramSession(PersistentNgramStore* store = nullptr);

    void attach(PersistentNgramStore* store) {
        store_ = store;
        reset_volatile();
    }
    bool active() const { return store_ != nullptr; }
    PersistentNgramStore* store() const { return store_; }

    void start_request(const int32_t* prompt, size_t n);
    void start_request(const std::vector<int32_t>& prompt) { start_request(prompt.data(), prompt.size()); }

    /// Propose up to `max_k` tokens continuing `req_tail_`.
    /// Returns number of proposed tokens (0 if none or lock busy) and sets `*match`.
    int propose(int max_k, int32_t* out, int* match);

    /// Propose up to `max_k` tokens continuing `req_tail_` followed by unverified `pending[0..n_pending)`.
    /// Does not persist `pending` or permanently mutate `req_tail_` / cursor state.
    int propose_after(const int32_t* pending, int n_pending, int max_k, int32_t* out, int* match);

    /// Record verifier feedback:
    ///   - commits `emitted[0..accepted)` with +2 reinforcement boost
    ///   - if `accepted < offered` and `proposed != nullptr`, decays `proposed[accepted]` at mismatch prefix
    ///   - commits remaining `emitted[accepted..n_emitted)` with +2 reinforcement boost
    void observe_and_commit(const int32_t* proposed, int offered, int accepted, const int32_t* emitted,
                            size_t n_emitted);

    /// Helper for passive learning (no draft proposed).
    void commit_tokens(const int32_t* tokens, size_t n) { observe_and_commit(nullptr, 0, 0, tokens, n); }

    /// Read volatile tail length.
    size_t tail_len() const { return req_tail_.size(); }

private:
    void reset_volatile();
    void push_boundary_locked();
    void commit_token_locked(int32_t tok, uint8_t boost);
    void penalize_rejection_locked(size_t prefix_len, int32_t rejected_tok);
    int propose_inner_locked(int max_k, int32_t* out, int* match, bool update_cursor);

    PersistentNgramStore* store_ = nullptr;
    std::vector<int32_t> req_tail_;
    uint64_t cursor_ring_seq_ = 0;
    size_t cursor_req_len_ = 0;
    bool has_cursor_ = false;
};

/// DraftSource adapter registered in `strata::spec::extra_draft_sources()`.
class PersistentNgramDraftSource final : public DraftSource {
public:
    explicit PersistentNgramDraftSource(std::shared_ptr<PersistentNgramStore> store);
    const char* name() const override { return "persistent-ngram-strngr01"; }
    void reset() override;
    void append(const int32_t* tokens, size_t n) override;
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override;

    PersistentNgramStore* store() const { return store_.get(); }

private:
    std::shared_ptr<PersistentNgramStore> store_;
    PersistentNgramSession sess_;
    bool request_started_ = false;
};

}  // namespace strata::spec
