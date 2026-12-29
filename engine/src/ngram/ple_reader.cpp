// src/ngram/ple_reader.cpp - see include/strata/ngram/ple_reader.hpp.
#include "strata/ngram/ple_reader.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/progress.hpp"   // #4682: a completed table read is progress for the serve watchdog

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace strata::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

/// V10-A (STRATA_PLE_CLOCK_CACHE, default 1, 0 = legacy FIFO round-robin): 1-bit second-chance clock eviction
/// in RowCache (128 KiB metadata for 1M rows) so long 244K-1M coding sessions do not evict hot Zipfian n-grams.
bool ple_clock_cache_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLE_CLOCK_CACHE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

/// Set-associative row cache: 8 ways per set, 1-bit second-chance clock (or legacy round-robin) inside a set.
struct RowCache {
    uint64_t sets = 0;
    uint64_t set_mask = 0;
    bool pow2 = false;
    bool clock_evict = false;
    uint32_t rb = ROW_BYTES;        // bytes per row
    std::vector<uint32_t> keys;     // sets * WAYS
    std::unique_ptr<uint8_t[]> data;  // sets * WAYS * rb (uninitialized via make_unique_for_overwrite; keys[] guards validity)
    std::vector<uint8_t> next;      // per-set replacement pointer
    std::unique_ptr<std::atomic<uint8_t>[]> ref_bits;  // per-set 8-bit reference mask (1 bit/way)
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES) {
        sets = rows / WAYS;
        pow2 = sets > 0 && (sets & (sets - 1)) == 0;
        set_mask = pow2 ? (sets - 1) : 0;
        clock_evict = sets > 0 && ple_clock_cache_enabled();
        rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY);
        const size_t data_bytes = (size_t) sets * WAYS * rb;
        data = data_bytes > 0 ? std::make_unique_for_overwrite<uint8_t[]>(data_bytes) : nullptr;
        next.assign(sets, 0);
        if (clock_evict) {
            ref_bits.reset(new std::atomic<uint8_t>[sets]);
            for (uint64_t i = 0; i < sets; ++i) ref_bits[i].store(0u, std::memory_order_relaxed);
        } else {
            ref_bits.reset();
        }
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    uint64_t set_index(uint32_t row) const {
        const uint64_t h = mix(row);
        return pow2 ? (h & set_mask) : (h % sets);
    }
    void prefetch_set(uint32_t row) const {
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
        if (sets == 0) return;
        const uint64_t s = set_index(row);
        _mm_prefetch(reinterpret_cast<const char*>(&keys[s * WAYS]), _MM_HINT_T0);
        const uint32_t w = next[s];
        _mm_prefetch(reinterpret_cast<const char*>(&data[(s * WAYS + w) * rb]), _MM_HINT_T0);
#else
        (void) row;
#endif
    }
    const uint8_t* find(uint32_t row) const {
        if (sets == 0) return nullptr;
        const uint64_t s = set_index(row);
        const uint32_t* const k = &keys[s * WAYS];
        for (uint32_t w = 0; w < WAYS; ++w) {
            if (k[w] == row) {
                if (clock_evict) {
                    const uint8_t bit = (uint8_t) (1u << w);
                    if ((ref_bits[s].load(std::memory_order_relaxed) & bit) == 0u)
                        ref_bits[s].fetch_or(bit, std::memory_order_relaxed);
                }
                return &data[(s * WAYS + w) * rb];
            }
        }
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0) return;
        const uint64_t s = set_index(row);
        uint32_t* const k = &keys[s * WAYS];
        for (uint32_t w = 0; w < WAYS; ++w) {
            if (k[w] == row) {
                if (clock_evict) {
                    const uint8_t bit = (uint8_t) (1u << w);
                    const uint8_t cur = ref_bits[s].load(std::memory_order_relaxed);
                    if ((cur & bit) == 0u) ref_bits[s].store((uint8_t) (cur | bit), std::memory_order_relaxed);
                }
                return;
            }
        }
        uint32_t w = next[s];
        if (clock_evict && k[w] != EMPTY) {
            uint8_t r = ref_bits[s].load(std::memory_order_relaxed);
            for (uint32_t step = 0; step < WAYS; ++step) {
                if (k[w] == EMPTY) break;
                const uint8_t bit = (uint8_t) (1u << w);
                if ((r & bit) == 0u) break;
                r = (uint8_t) (r & (uint8_t) ~bit);
                w = (w + 1u) & (WAYS - 1u);
            }
            r = (uint8_t) (r & (uint8_t) ~(1u << w));
            ref_bits[s].store(r, std::memory_order_relaxed);
        }
        next[s] = (uint8_t) ((w + 1u) & (WAYS - 1u));
        if (k[w] == EMPTY) ++used;
        k[w] = row;
        std::memcpy(&data[(s * WAYS + w) * rb], bytes, rb);
    }
};

inline void fill_zero_iq4_row(uint8_t* dst) {
    for (int b = 0; b < 5; ++b) {
        uint8_t* blk = dst + (size_t) b * 18;
        blk[0] = 0;
        blk[1] = 0;
        std::memset(blk + 2, 0x88, 16);
    }
}

#if defined(_WIN32)
std::wstring ple_wide_path_in(const std::string& path, UINT cp) {
    const DWORD flags = cp == CP_UTF8 ? MB_ERR_INVALID_CHARS : 0;
    const int n = MultiByteToWideChar(cp, flags, path.c_str(), -1, nullptr, 0);
    if (n <= 1) return std::wstring();
    std::wstring w((size_t) n, L'\0');
    if (MultiByteToWideChar(cp, flags, path.c_str(), -1, w.data(), n) <= 0) return std::wstring();
    w.resize((size_t) n - 1);
    return w;
}

HANDLE open_unbuffered_overlapped(const std::string& path) {
    const std::wstring as_utf8 = ple_wide_path_in(path, CP_UTF8);
    std::wstring as_acp = GetACP() == CP_UTF8 ? std::wstring() : ple_wide_path_in(path, CP_ACP);
    if (as_acp == as_utf8) as_acp.clear();
    const std::wstring* const candidates[2] = {&as_utf8, &as_acp};
    for (const std::wstring* wp : candidates) {
        if (wp->empty()) continue;
        HANDLE h = CreateFileW(wp->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h != INVALID_HANDLE_VALUE) return h;
    }
    return INVALID_HANDLE_VALUE;
}

int ple_shard_count() {
    if (const char* v = std::getenv("STRATA_PLE_SHARDS"); v != nullptr && v[0] != '\0') {
        const int n = std::atoi(v);
        if (n <= 0) return 0;
        return std::clamp(n, 2, 16);
    }
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    return (int) std::clamp(hw / 2u, 4u, 12u);
}

struct BatchMiss {
    uint64_t first_page;
    uint32_t length;
    uint32_t row;
    uint32_t in_page;
    uint8_t* dst;
};

struct PageSpan {
    uint64_t offset;
    uint32_t length;
    uint32_t start;
    uint32_t count;
};

struct ShardReq {
    OVERLAPPED ov;
    uint32_t slot;
};

/// Persistent sharded direct-IO pool for Windows prompt prefill: each shard owns its own unbuffered HANDLE,
/// IOCP port, aligned 2-page slab, and worker thread — zero shared locks during NVMe I/O.
struct WinShardPool {
    struct Shard {
        HANDLE file = INVALID_HANDLE_VALUE;
        HANDLE port = nullptr;
        uint8_t* slab = nullptr;
        uint32_t qd = 0;
        std::vector<ShardReq> reqs;
        std::vector<uint32_t> slot_span;
        std::vector<uint32_t> free_slots;
        std::vector<std::vector<BatchMiss>> out_buckets;   // [K] written in phase 1
        std::vector<BatchMiss> my_misses;                  // gathered + sorted in phase 2
        std::vector<PageSpan> spans;
        uint64_t hits = 0;
        uint64_t dedup = 0;
        uint64_t reads = 0;
        uint64_t bytes = 0;
        bool ok = true;
        std::string err;
    };

    int k = 0;
    bool initialized = false;
    bool failed = false;
    std::vector<Shard> shards;
    std::vector<std::thread> threads;

    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int done_count = 0;

    // Active batch parameters (immutable while workers run)
    const uint32_t* cur_rows = nullptr;
    size_t cur_n = 0;
    uint8_t* cur_out = nullptr;
    const RowCache* cur_cache = nullptr;
    uint64_t cur_table_offset = 0;
    uint64_t cur_n_rows = 0;
    uint32_t cur_rb = 0;
    uint64_t cur_first_page = 0;
    uint64_t cur_total_pages = 1;
    bool cur_zero_iq4 = false;
    std::atomic<int> phase1_done{0};

    bool ensure_init(const std::string& path, uint32_t max_inflight) {
        if (initialized) return !failed;
        initialized = true;
        k = ple_shard_count();
        if (k < 2) { failed = true; return false; }
        const uint32_t target_qd = std::max<uint32_t>(max_inflight, 256u);
        const uint32_t qd_per = std::clamp<uint32_t>((target_qd + (uint32_t) k - 1u) / (uint32_t) k, 24u, 64u);
        shards.resize((size_t) k);
        for (int i = 0; i < k; ++i) {
            Shard& s = shards[(size_t) i];
            s.qd = qd_per;
            s.file = open_unbuffered_overlapped(path);
            if (s.file == INVALID_HANDLE_VALUE) { shutdown(); failed = true; return false; }
            s.port = CreateIoCompletionPort(s.file, nullptr, 0, 1);
            if (s.port == nullptr) { shutdown(); failed = true; return false; }
            s.slab = (uint8_t*) DirectFile::alloc_aligned((size_t) qd_per * 2 * PAGE);
            if (s.slab == nullptr) { shutdown(); failed = true; return false; }
            s.reqs.resize(qd_per);
            s.slot_span.resize(qd_per, 0);
            s.free_slots.reserve(qd_per);
            s.out_buckets.resize((size_t) k);
        }
        stop = false;
        threads.reserve((size_t) k);
        try {
            for (int i = 0; i < k; ++i) {
                threads.emplace_back([this, i] {
                    strata::aux_cpus::pin_current_thread();
                    worker_main(i);
                });
            }
        } catch (...) {
            shutdown();
            failed = true;
            return false;
        }
        return true;
    }

    void shutdown() {
        if (!threads.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_start.notify_all();
            for (auto& t : threads) if (t.joinable()) t.join();
            threads.clear();
        }
        for (auto& s : shards) {
            if (s.port != nullptr) CloseHandle(s.port);
            if (s.file != INVALID_HANDLE_VALUE) CloseHandle(s.file);
            DirectFile::free_aligned(s.slab);
        }
        shards.clear();
        k = 0;
        initialized = false;
        failed = false;
        stop = false;
    }

    ~WinShardPool() { shutdown(); }

    void worker_main(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&] { return stop || gen != my_gen; });
                if (stop) return;
                my_gen = gen;
            }
            run_shard(tid);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (++done_count == k) cv_done.notify_one();
            }
        }
    }

    void run_shard(int tid) {
        Shard& s = shards[(size_t) tid];
        const size_t lo = (cur_n * (size_t) tid) / (size_t) k;
        const size_t hi = (cur_n * (size_t) (tid + 1)) / (size_t) k;
        const uint32_t rb = cur_rb;
        const uint64_t n_rows = cur_n_rows;
        const uint64_t table_off = cur_table_offset;
        const uint64_t first_p = cur_first_page;
        const uint64_t tot_p = cur_total_pages;
        const RowCache& cache = *cur_cache;

        s.hits = 0;
        s.dedup = 0;
        s.reads = 0;
        s.bytes = 0;
        s.ok = true;
        s.err.clear();
        for (int b = 0; b < k; ++b) s.out_buckets[(size_t) b].clear();

        // Phase 1: parallel read-only RowCache lookup + LBA bucketing
        for (size_t i = lo; i < hi; ++i) {
            const uint32_t r = cur_rows[i];
            uint8_t* dst = cur_out + i * rb;
            if (r >= n_rows) {
                if (cur_zero_iq4) fill_zero_iq4_row(dst);
                else std::memset(dst, 0, rb);
                continue;
            }
            if (const uint8_t* hit = cache.find(r)) {
                std::memcpy(dst, hit, rb);
                ++s.hits;
                continue;
            }
            const uint64_t at = table_off + (uint64_t) r * rb;
            const uint64_t fp = at >> 12;
            const uint64_t ep = (at + rb - 1) >> 12;
            const uint32_t len = (uint32_t) ((ep - fp + 1) << 12);
            const uint64_t rel = fp >= first_p ? (fp - first_p) : 0;
            uint32_t b = (uint32_t) ((rel * (uint64_t) k) / tot_p);
            if (b >= (uint32_t) k) b = (uint32_t) (k - 1);
            s.out_buckets[b].push_back(BatchMiss{fp, len, r, (uint32_t) (at - (fp << 12)), dst});
        }

        // Fast barrier between phase 1 and phase 2
        if (phase1_done.fetch_add(1, std::memory_order_acq_rel) + 1 < k) {
            while (phase1_done.load(std::memory_order_acquire) < k) {
                YieldProcessor();
            }
        }

        // Phase 2: gather all misses destined for this shard's LBA range, sort, merge same-page, issue NVMe reads
        size_t total_m = 0;
        for (int src = 0; src < k; ++src) total_m += shards[(size_t) src].out_buckets[(size_t) tid].size();
        s.my_misses.clear();
        if (total_m == 0) return;
        s.my_misses.reserve(total_m);
        for (int src = 0; src < k; ++src) {
            const auto& v = shards[(size_t) src].out_buckets[(size_t) tid];
            s.my_misses.insert(s.my_misses.end(), v.begin(), v.end());
        }
        std::sort(s.my_misses.begin(), s.my_misses.end(), [](const BatchMiss& a, const BatchMiss& b) {
            return a.first_page != b.first_page ? a.first_page < b.first_page : a.row < b.row;
        });

        s.spans.clear();
        s.spans.reserve(s.my_misses.size());
        for (size_t idx = 0; idx < s.my_misses.size();) {
            const uint64_t fp = s.my_misses[idx].first_page;
            uint32_t len = s.my_misses[idx].length;
            size_t end = idx + 1;
            while (end < s.my_misses.size() && s.my_misses[end].first_page == fp) {
                if (s.my_misses[end].length > len) len = s.my_misses[end].length;
                ++s.dedup;
                ++end;
            }
            s.spans.push_back(PageSpan{fp << 12, len, (uint32_t) idx, (uint32_t) (end - idx)});
            idx = end;
        }

        s.free_slots.clear();
        for (uint32_t sl = s.qd; sl-- > 0;) s.free_slots.push_back(sl);
        size_t next_span = 0;
        uint32_t inflight = 0;
        uint32_t beat_ctr = 0;
        OVERLAPPED_ENTRY entries[32];

        while ((s.ok && next_span < s.spans.size()) || inflight > 0) {
            while (s.ok && next_span < s.spans.size() && !s.free_slots.empty()) {
                const uint32_t sl = s.free_slots.back();
                s.free_slots.pop_back();
                const uint32_t sp_idx = (uint32_t) next_span++;
                const PageSpan& sp = s.spans[sp_idx];
                ShardReq& rq = s.reqs[sl];
                std::memset(&rq.ov, 0, sizeof(OVERLAPPED));
                rq.ov.Offset = (DWORD) (sp.offset & 0xFFFFFFFFull);
                rq.ov.OffsetHigh = (DWORD) (sp.offset >> 32);
                rq.slot = sl;
                s.slot_span[sl] = sp_idx;
                uint8_t* buf = s.slab + (size_t) sl * 2 * PAGE;
                if (!ReadFile(s.file, buf, sp.length, nullptr, &rq.ov)) {
                    const DWORD e = GetLastError();
                    if (e != ERROR_IO_PENDING) {
                        s.free_slots.push_back(sl);
                        s.ok = false;
                        s.err = e == ERROR_HANDLE_EOF ? "PleReader: short read inside the table"
                                                      : ("PleReader: shard ReadFile failed (error " + std::to_string((unsigned long) e) + ")");
                        break;
                    }
                }
                ++inflight;
                ++s.reads;
            }
            if (inflight == 0) break;
            ULONG got = 0;
            if (!GetQueuedCompletionStatusEx(s.port, entries, 32, &got, INFINITE, FALSE)) {
                s.ok = false;
                s.err = "PleReader: shard IOCP wait failed";
                break;
            }
            for (ULONG g = 0; g < got; ++g) {
                ShardReq* rq = (ShardReq*) entries[g].lpOverlapped;
                const uint32_t sl = rq->slot;
                const uint32_t status = (uint32_t) rq->ov.Internal;
                const uint32_t xfer = (uint32_t) entries[g].dwNumberOfBytesTransferred;
                const bool io_ok = (status == 0 || status == 0xC0000011u);
                if (s.ok) {
                    if (!io_ok) {
                        s.ok = false;
                        s.err = "PleReader: a table read failed";
                    } else {
                        const PageSpan& sp = s.spans[s.slot_span[sl]];
                        const uint8_t* buf = s.slab + (size_t) sl * 2 * PAGE;
                        s.bytes += xfer;
                        for (uint32_t u = 0; u < sp.count; ++u) {
                            const BatchMiss& bm = s.my_misses[sp.start + u];
                            if (bm.in_page + rb > xfer) {
                                s.ok = false;
                                s.err = "PleReader: short read inside the table";
                                break;
                            }
                            std::memcpy(bm.dst, buf + bm.in_page, rb);
                        }
                    }
                }
                s.free_slots.push_back(sl);
                --inflight;
                if ((++beat_ctr & 255u) == 0u) strata::core::progress_beat();
            }
        }
    }

    bool execute(const uint32_t* rows, size_t n, uint8_t* out_raw, RowCache& cache, uint64_t table_offset,
                 uint64_t n_rows, uint32_t rb, bool zero_iq4, ReaderStats& stats, std::string& err) {
        cur_rows = rows;
        cur_n = n;
        cur_out = out_raw;
        cur_cache = &cache;
        cur_table_offset = table_offset;
        cur_n_rows = n_rows;
        cur_rb = rb;
        cur_first_page = table_offset >> 12;
        const uint64_t end_byte = table_offset + n_rows * (uint64_t) rb;
        const uint64_t end_page = end_byte > 0 ? ((end_byte - 1) >> 12) + 1 : cur_first_page + 1;
        cur_total_pages = std::max<uint64_t>(1, end_page - cur_first_page);
        cur_zero_iq4 = zero_iq4 && rb == ROW_BYTES;
        phase1_done.store(0, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(mu);
            done_count = 0;
            ++gen;
        }
        cv_start.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return done_count == k; });
        }

        for (int i = 0; i < k; ++i) {
            if (!shards[(size_t) i].ok) {
                err = shards[(size_t) i].err.empty() ? "PleReader: shard read failed" : shards[(size_t) i].err;
                return false;
            }
        }
        stats.requests += n;
        for (int i = 0; i < k; ++i) {
            const Shard& s = shards[(size_t) i];
            stats.cache_hits += s.hits;
            stats.dedup_rows += s.dedup;
            stats.reads += s.reads;
            stats.bytes += s.bytes;
        }
        // Populate RowCache with unique newly fetched rows (sorted by first_page/row inside each shard)
        if (cache.sets > 0) {
            constexpr size_t kPfDist = 8;
            for (int i = 0; i < k; ++i) {
                const auto& misses = shards[(size_t) i].my_misses;
                const size_t nm = misses.size();
                uint32_t prev_row = EMPTY;
                for (size_t m = 0; m < nm; ++m) {
                    if (m + kPfDist < nm) cache.prefetch_set(misses[m + kPfDist].row);
                    const BatchMiss& bm = misses[m];
                    if (bm.row == prev_row) continue;
                    prev_row = bm.row;
                    cache.insert(bm.row, bm.dst);
                }
            }
        }
        strata::core::progress_beat();
        return true;
    }
};
#endif

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row inside the read buffer
    uint8_t* dst;
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE or 2 * PAGE (a row that straddles a page boundary)
    uint32_t ticket = 0;
    Use inline_use{};      // inline fast path for single-row page reads (>99% of decode misses: 0 heap allocs)
    bool has_inline = false;
    std::vector<Use> extra_uses;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)

    void add_use(const Use& u) {
        if (!has_inline) {
            inline_use = u;
            has_inline = true;
        } else {
            extra_uses.push_back(u);
        }
    }
    void clear_uses() {
        has_inline = false;
        extra_uses.clear();
    }
};

struct Miss {
    uint64_t first;
    uint32_t length;
    uint32_t row;
    uint32_t in_page;
    uint32_t order;
    uint8_t* dst;
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
};

}  // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    std::string path;
    uint64_t table_offset = 0;
#if defined(_WIN32)
    WinShardPool shard_pool;
#endif
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of 2 pages
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool threaded = false;
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::thread worker;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * 2 * PAGE; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    bool pump() {
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            Job& j = inflight[s];
            j.issued_us = now_us();
            std::string kerr;             // a keep-alive read that cannot go out must not fail the reader
            if (!file.submit(j.offset, slot_buf(s), j.length, s, j.keepalive ? kerr : error)) {
                if (j.keepalive) {                 // no more of them: the SSD may sleep as before
                    keep_us = 0;
                    j.keepalive = false;
                    free_slots.push_back(s);
                    continue;
                }
                j.clear_uses();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                cancel_queued();
                return false;
            }
            last_read_us = j.issued_us;
            if (!j.keepalive) {                    // a keep-alive read counts when it completes (`finish`)
                stats.submit_us += now_us() - j.issued_us;
                ++stats.reads;
            }
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return error.empty() ? pump() : true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            j.clear_uses();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        strata::core::progress_beat();   // #4682: a slow drive that still returns rows is not a stopped engine (--ple-io direct: random 4 KiB reads, 16 a token)
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        auto short_read_fail = [&]() -> bool {
            error = "PleReader: short read inside the table";
            cancel_queued();
            j.clear_uses();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        };
        if (j.has_inline && j.inline_use.in_page + row_bytes > c.bytes) return short_read_fail();
        for (const Use& u : j.extra_uses) {
            if (u.in_page + row_bytes > c.bytes) return short_read_fail();
        }
        if (j.has_inline) {
            std::memcpy(j.inline_use.dst, buf + j.inline_use.in_page, row_bytes);
            cache.insert(j.inline_use.row, buf + j.inline_use.in_page);
        }
        for (const Use& u : j.extra_uses) {
            std::memcpy(u.dst, buf + u.in_page, row_bytes);
            cache.insert(u.row, buf + u.in_page);
        }
        auto it = tickets.find(j.ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        j.clear_uses();
        free_slots.push_back(s);
        return error.empty() ? pump() : true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Completion got[64];
        if (!delayed.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;                        // keep polling the held completions
        }
        const int n = file.wait(got, 64, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty() && !pump() && error.empty()) error = "PleReader: submit failed";
            if (!delayed.empty() && !release_delayed() && error.empty()) error = "PleReader: read failed";
            if (!error.empty()) {
                cv_done.notify_all();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { cv_done.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            lk.lock();
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (!impl_->file.open(path, err)) return false;
    impl_->row_bytes = row_bytes;
    if (table_offset + n_rows * (uint64_t) row_bytes > impl_->file.size()) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->path = path;
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * 2 * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    impl_->cache.init(cache_rows, row_bytes);
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    impl_->threaded = io_thread;
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] { strata::aux_cpus::pin_current_thread(); impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
#if defined(_WIN32)
    m.shard_pool.shutdown();
#endif
    m.path.clear();
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.cache.init(0);
    m.threaded = false;
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    TicketState& ts = m.tickets[id];
    // After a failed read the reader stays failed (`collect` reports `error` until the next `open`) and its worker has
    // parked (worker_loop). A ticket queued now would never be read and `collect` would wait for it for ever, so it
    // is not queued: it has no jobs, and `collect` returns the error at once.
    if (!m.error.empty()) {
        ts.pending = 0;
        return Ticket{id};
    }
    // The common batches -- a decode step's 1..16 rows, the prefetch of PLE_N_HEADS = 16 -- are folded in a fixed stack
    // buffer: no hash table, no temporary job vector, sorted by page offset and merged in one pass straight into the
    // queue.  A batch above kStackMisses (a prompt chunk's thousands of rows) takes the general path below: a hash by page,
    // as before.  Measured, the sort of every miss loses to the hash there when many rows share a page, so the stack path is
    // kept to the size it wins at.  Nothing here outlives the call, so concurrent issuers (they hold m.mu when threaded)
    // share no scratch.
    if (n > UINT32_MAX) {
        m.error = "PleReader: more than 2^32 rows in one issue";
        ts.pending = 0;
        return Ticket{id};
    }
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
    // SpecMoEOff++: up to 16 * 16 = 256 speculative verify rows fold in the zero-alloc stack path (dedup + sort -> 1 QD64 Direct-IO scatter batch).
    // The q4_lite shape only (cmake/strata_geometry.cmake); every other build keeps the 64 below (Flash-Next, Hy4-Flash, ...).
    constexpr size_t kStackMisses = 256;
#else
    constexpr size_t kStackMisses = 64;
#endif
    uint32_t n_jobs = 0;
    if (n <= kStackMisses) {
        Miss misses[kStackMisses];
        size_t n_miss = 0;
        const uint32_t rb = m.row_bytes;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            ++m.stats.requests;
            if (rows[i] >= m.n_rows) {
                std::memset(dst, 0, rb);
                continue;
            }
            if (const uint8_t* hit = m.cache.find(rows[i])) {
                std::memcpy(dst, hit, rb);
                ++m.stats.cache_hits;
                continue;
            }
            const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
            const uint64_t first = at / PAGE * PAGE;
            const uint32_t length = (uint32_t) ((at + rb - 1) / PAGE * PAGE - first + PAGE);
            misses[n_miss++] = Miss{first, length, rows[i], (uint32_t) (at - first), (uint32_t) i, dst};
        }
        // Sorted by offset: prefill chunks then read the SSD in near-sequential order, and equal pages sit adjacent.
        if (n_miss > 1) {
            std::sort(misses, misses + n_miss, [](const Miss& a, const Miss& b) {
                return a.first != b.first ? a.first < b.first : a.order < b.order;
            });
        }
        for (size_t k = 0; k < n_miss;) {
            const uint64_t first = misses[k].first;
            size_t end = k + 1;
            uint32_t length = misses[k].length;
            while (end < n_miss && misses[end].first == first) {
                length = std::max(length, misses[end].length);
                ++m.stats.dedup_rows;
                ++end;
            }
            Job j;
            j.offset = first;
            j.length = length;
            j.ticket = id;
            if (end - k > 1) j.extra_uses.reserve(end - k - 1);
            for (; k < end; ++k) j.add_use(Use{misses[k].row, misses[k].in_page, misses[k].dst});
            m.queue.push_back(std::move(j));
            ++n_jobs;
        }
    } else {
        std::unordered_map<uint64_t, size_t> by_page;     // aligned offset -> index in `jobs`
        std::vector<Job> jobs;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t rb = m.row_bytes;
            uint8_t* dst = out_raw + i * rb;
            ++m.stats.requests;
            if (rows[i] >= m.n_rows) {
                std::memset(dst, 0, rb);
                continue;
            }
            if (const uint8_t* hit = m.cache.find(rows[i])) {
                std::memcpy(dst, hit, rb);
                ++m.stats.cache_hits;
                continue;
            }
            const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
            const uint64_t first = at / PAGE * PAGE;
            const uint32_t length = (uint32_t) ((at + rb - 1) / PAGE * PAGE - first + PAGE);
            auto f = by_page.find(first);
            if (f != by_page.end()) {
                Job& j = jobs[f->second];
                j.length = std::max(j.length, length);
                j.add_use(Use{rows[i], (uint32_t) (at - first), dst});
                ++m.stats.dedup_rows;
                continue;
            }
            by_page.emplace(first, jobs.size());
            Job j;
            j.offset = first;
            j.length = length;
            j.ticket = id;
            j.add_use(Use{rows[i], (uint32_t) (at - first), dst});
            jobs.push_back(std::move(j));
        }
        // Sorted by offset: prefill chunks then read the SSD in near-sequential order.
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.offset < b.offset; });
        n_jobs = (uint32_t) jobs.size();
        for (Job& j : jobs) m.queue.push_back(std::move(j));
    }
    ts.pending = n_jobs;
    const bool has_jobs = ts.pending > 0;
    if (m.threaded) {
        lk.unlock();
        if (has_jobs) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (rearm) {
            m.cv_work.notify_one();                // the keep-alive had lapsed: start it again
        }
    } else if (!m.pump() && m.error.empty()) {
        m.error = "PleReader: submit failed";
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    if (m.threaded) {
        std::unique_lock<std::mutex> lk(m.mu);
        auto it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        m.cv_done.wait(lk, [&] {
            const auto current = m.tickets.find(t.id);
            return current == m.tickets.end() || current->second.pending == 0;
        });
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
        m.stats.wait_us += now_us() - start;
        m.tickets.erase(it);
        return true;
    }
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    while (it->second.pending > 0) {
        const bool drained = m.drain(-1);
        if (!drained && m.error.empty()) m.error = "PleReader: read failed";
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    }
    if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

bool PleReader::read_batch(const uint32_t* rows, size_t n, uint8_t* out_raw, std::string& err, bool fill_zero_iq4) {
    Impl& m = *impl_;
    if (n == 0) return true;
#if defined(_WIN32)
    if (n >= 1024 && m.threaded && m.file.is_open() && m.file.sector_alignment() <= PAGE) {
        std::unique_lock<std::mutex> lk(m.mu);
        if (m.delay_us == 0.0 && m.error.empty() && m.shard_pool.ensure_init(m.path, m.max_inflight)) {
            // Drain any in-flight decode/prefetch work on the single worker so RowCache is quiescent.
            m.cv_done.wait(lk, [&] { return !m.busy() && m.queue.empty(); });
            if (!m.error.empty()) { err = m.error; return false; }
            const double t0 = now_us();
            m.last_issue_us = t0;
            const bool ok = m.shard_pool.execute(rows, n, out_raw, m.cache, m.table_offset, m.n_rows, m.row_bytes,
                                                 fill_zero_iq4, m.stats, err);
            const double t1 = now_us();
            m.last_read_us = t1;
            m.stats.wait_us += t1 - t0;
            if (!ok) m.error = err;
            return ok;
        }
    }
#endif
    const Ticket t = issue(rows, n, out_raw);
    if (!collect(t, err)) return false;
    if (fill_zero_iq4 && m.row_bytes == ROW_BYTES) {
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] >= m.n_rows) fill_zero_iq4_row(out_raw + i * ROW_BYTES);
        }
    }
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = m.threaded && period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();                     // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const { return impl_->cache.used; }

}  // namespace strata::ngram
