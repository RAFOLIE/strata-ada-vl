// src/spec/persistent_ngram.cpp - STRNGR01 persistent self-decaying N-gram store.
#include "strata/spec/persistent_ngram.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::spec {

namespace {

constexpr uint32_t kHeaderVersion = 1;
constexpr uint64_t kRingFreshWindow = static_cast<uint64_t>(kNgramRingTokens) - 64;

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return std::wstring(s.begin(), s.end());
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
#endif

}  // namespace

PersistentNgramStore::~PersistentNgramStore() {
#if defined(_WIN32)
    if (is_mmap_ && base_ptr_ != nullptr) {
        if (online_update_) {
            FlushViewOfFile(base_ptr_, kNgramPersistImageBytes);
        }
        UnmapViewOfFile(base_ptr_);
        base_ptr_ = nullptr;
    }
    if (map_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    if (mutex_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mutex_handle_));
        mutex_handle_ = nullptr;
    }
#endif
}

std::shared_ptr<PersistentNgramStore> PersistentNgramStore::create_heap() {
    auto s = std::shared_ptr<PersistentNgramStore>(new PersistentNgramStore());
    const size_t u64_len = (kNgramPersistImageBytes + 64) / sizeof(uint64_t);
    s->heap_buf_.assign(u64_len, 0);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(s->heap_buf_.data());
    const uintptr_t aligned = (raw + 63u) & ~uintptr_t{63};
    s->base_ptr_ = reinterpret_cast<uint8_t*>(aligned);
    s->is_mmap_ = false;
    s->online_update_ = true;
    s->init_or_validate_header(true);
    return s;
}

std::shared_ptr<PersistentNgramStore> PersistentNgramStore::open_mmap(const std::string& path, bool online_update,
                                                                      bool reset_if_new, std::string* err) {
#if !defined(_WIN32)
    (void) path;
    (void) online_update;
    (void) reset_if_new;
    if (err) *err = "STRNGR01 Win32 mmap is only implemented on Windows";
    return nullptr;
#else
    if (path.empty()) {
        if (err) *err = "empty ngram mmap path";
        return nullptr;
    }
    const std::wstring wpath = utf8_to_wide(path);
    const std::wstring wmutex = utf8_to_wide(kNgramMutexName);

    HANDLE h_mutex = CreateMutexW(nullptr, FALSE, wmutex.c_str());

    const DWORD access = online_update ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    const DWORD disp = online_update ? OPEN_ALWAYS : OPEN_EXISTING;
    HANDLE h_file = CreateFileW(wpath.c_str(), access, share, nullptr, disp, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_file == INVALID_HANDLE_VALUE) {
        if (h_mutex) CloseHandle(h_mutex);
        if (err) *err = "CreateFileW failed for " + path + " (err=" + std::to_string(GetLastError()) + ")";
        return nullptr;
    }

    LARGE_INTEGER fsz{};
    const bool got_size = GetFileSizeEx(h_file, &fsz) != 0;
    const bool existed_valid = got_size && static_cast<uint64_t>(fsz.QuadPart) == kNgramPersistImageBytes;

    if (!existed_valid) {
        if (!online_update) {
            CloseHandle(h_file);
            if (h_mutex) CloseHandle(h_mutex);
            if (err) *err = "STRNGR01 file missing or wrong size (read-only): " + path;
            return nullptr;
        }
        LARGE_INTEGER target{};
        target.QuadPart = static_cast<LONGLONG>(kNgramPersistImageBytes);
        if (!SetFilePointerEx(h_file, target, nullptr, FILE_BEGIN) || !SetEndOfFile(h_file)) {
            const DWORD le = GetLastError();
            CloseHandle(h_file);
            if (h_mutex) CloseHandle(h_mutex);
            if (err) *err = "failed to size STRNGR01 file (err=" + std::to_string(le) + ")";
            return nullptr;
        }
    }

    const DWORD protect = online_update ? PAGE_READWRITE : PAGE_READONLY;
    const DWORD hi = static_cast<DWORD>(static_cast<uint64_t>(kNgramPersistImageBytes) >> 32);
    const DWORD lo = static_cast<DWORD>(static_cast<uint64_t>(kNgramPersistImageBytes) & 0xFFFFFFFFULL);
    HANDLE h_map = CreateFileMappingW(h_file, nullptr, protect, hi, lo, nullptr);
    if (h_map == nullptr) {
        const DWORD le = GetLastError();
        CloseHandle(h_file);
        if (h_mutex) CloseHandle(h_mutex);
        if (err) *err = "CreateFileMappingW failed (err=" + std::to_string(le) + ")";
        return nullptr;
    }

    const DWORD map_access = online_update ? FILE_MAP_ALL_ACCESS : FILE_MAP_READ;
    void* view = MapViewOfFile(h_map, map_access, 0, 0, kNgramPersistImageBytes);
    if (view == nullptr) {
        const DWORD le = GetLastError();
        CloseHandle(h_map);
        CloseHandle(h_file);
        if (h_mutex) CloseHandle(h_mutex);
        if (err) *err = "MapViewOfFile failed (err=" + std::to_string(le) + ")";
        return nullptr;
    }

    auto s = std::shared_ptr<PersistentNgramStore>(new PersistentNgramStore());
    s->path_ = path;
    s->is_mmap_ = true;
    s->online_update_ = online_update;
    s->base_ptr_ = static_cast<uint8_t*>(view);
    s->file_handle_ = h_file;
    s->map_handle_ = h_map;
    s->mutex_handle_ = h_mutex;

    if (online_update) {
        NonBlockingGuard g(*s);
        if (g.locked()) {
            s->init_or_validate_header(!existed_valid || reset_if_new);
        }
    } else {
        const PersistHeader* hdr = s->header_ref();
        if (std::memcmp(hdr->magic, kNgramHeaderMagic, 8) != 0 || hdr->version != kHeaderVersion) {
            if (err) *err = "invalid STRNGR01 magic/version in " + path;
            return nullptr;
        }
    }
    return s;
#endif
}

void PersistentNgramStore::init_or_validate_header(bool force_zero) {
    PersistHeader* hdr = header_mut();
    if (force_zero || std::memcmp(hdr->magic, kNgramHeaderMagic, 8) != 0 || hdr->version != kHeaderVersion) {
        std::memset(base_ptr_, 0, kNgramPersistImageBytes);
        std::memcpy(hdr->magic, kNgramHeaderMagic, 8);
        hdr->version = kHeaderVersion;
        hdr->flags = 0;
        hdr->write_seq = 1;  // 0 reserved for empty sentinel
        hdr->total_commits = 0;
        hdr->total_accepts = 0;
        hdr->total_rejects = 0;
    }
}

void PersistentNgramStore::flush() {
#if defined(_WIN32)
    if (is_mmap_ && online_update_ && base_ptr_ != nullptr) {
        NonBlockingGuard g(*this);
        if (g.locked()) {
            FlushViewOfFile(base_ptr_, kNgramPersistImageBytes);
        }
    }
#endif
}

NgramTelemetry PersistentNgramStore::telemetry() const {
    NgramTelemetry t{};
    t.lock_skips = lock_skips_.load(std::memory_order_relaxed);
    NonBlockingGuard g(*const_cast<PersistentNgramStore*>(this));
    if (!g.locked()) {
        return t;
    }
    const PersistHeader* hdr = header_ref();
    t.write_seq = hdr->write_seq;
    t.total_commits = hdr->total_commits;
    t.total_accepts = hdr->total_accepts;
    t.total_rejects = hdr->total_rejects;
    return t;
}

PersistentNgramStore::NonBlockingGuard::NonBlockingGuard(PersistentNgramStore& store) : store_(store) {
    in_proc_locked_ = store_.in_proc_mu_.try_lock();
    if (!in_proc_locked_) {
        store_.lock_skips_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
#if defined(_WIN32)
    if (store_.mutex_handle_ != nullptr) {
        const DWORD rc = WaitForSingleObject(static_cast<HANDLE>(store_.mutex_handle_), 0);
        if (rc == WAIT_OBJECT_0 || rc == WAIT_ABANDONED) {
            os_locked_ = true;
            locked_ = true;
        } else {
            store_.lock_skips_.fetch_add(1, std::memory_order_relaxed);
            store_.in_proc_mu_.unlock();
            in_proc_locked_ = false;
        }
        return;
    }
#endif
    locked_ = true;
}

PersistentNgramStore::NonBlockingGuard::~NonBlockingGuard() {
#if defined(_WIN32)
    if (os_locked_ && store_.mutex_handle_ != nullptr) {
        ReleaseMutex(static_cast<HANDLE>(store_.mutex_handle_));
    }
#endif
    if (in_proc_locked_) {
        store_.in_proc_mu_.unlock();
    }
}

void PersistentNgramStore::upsert_bucket(CacheBucket64* tab, size_t mask, uint64_t key, uint64_t prefix_seq,
                                         int32_t next_tok, uint64_t write_seq, uint8_t boost) {
    if (next_tok < 0) return;
    const size_t base = static_cast<size_t>(key) & mask;
    size_t empty_b = std::numeric_limits<size_t>::max();
    size_t victim_b = base;
    uint8_t victim_min_sc = std::numeric_limits<uint8_t>::max();

    for (size_t p = 0; p < kNgramProbeSteps; ++p) {
        const size_t idx = (base + p) & mask;
        CacheBucket64& b = tab[idx];
        if (b.key == key) {
            bool have_slot = false;
            size_t slot_w = 0;
            uint8_t slot_old_sc = 0;
            uint8_t min_sc = std::numeric_limits<uint8_t>::max();
            uint64_t min_seq = std::numeric_limits<uint64_t>::max();
            size_t evict_w = 0;

            for (size_t w = 0; w < kNgramBucketWays; ++w) {
                const uint64_t raw = b.ways[w];
                if (raw == 0) {
                    if (!have_slot) {
                        have_slot = true;
                        slot_w = w;
                        slot_old_sc = 0;
                    }
                    continue;
                }
                uint64_t sp = 0;
                int32_t nt = 0;
                uint8_t sc = 0;
                ngram_unpack_way(raw, sp, nt, sc);
                const uint64_t age = write_seq >= sp ? (write_seq - sp) : 0;
                if (age >= kRingFreshWindow || sc == 0) {
                    if (!have_slot) {
                        have_slot = true;
                        slot_w = w;
                        slot_old_sc = 0;
                    }
                    continue;
                }
                if (nt == next_tok) {
                    have_slot = true;
                    slot_w = w;
                    slot_old_sc = sc;
                    break;
                }
                if (sc < min_sc || (sc == min_sc && sp < min_seq)) {
                    min_sc = sc;
                    min_seq = sp;
                    evict_w = w;
                }
            }

            if (have_slot && slot_old_sc == 0) {
                b.ways[slot_w] = ngram_pack_way(prefix_seq, next_tok, std::min<uint8_t>(kNgramScoreInit, kNgramScoreMax));
            } else if (have_slot) {
                const uint8_t new_sc =
                    static_cast<uint8_t>(std::min<uint32_t>(static_cast<uint32_t>(slot_old_sc) + boost, kNgramScoreMax));
                b.ways[slot_w] = ngram_pack_way(prefix_seq, next_tok, new_sc);
            } else {
                b.ways[evict_w] =
                    ngram_pack_way(prefix_seq, next_tok, std::min<uint8_t>(kNgramScoreInit, kNgramScoreMax));
            }
            return;
        }
        if (b.key == 0 && empty_b == std::numeric_limits<size_t>::max()) {
            empty_b = idx;
        } else if (b.key != 0) {
            uint8_t max_in_b = 0;
            for (size_t w = 0; w < kNgramBucketWays; ++w) {
                const uint64_t raw = b.ways[w];
                if (raw == 0) continue;
                uint64_t sp = 0;
                int32_t nt = 0;
                uint8_t sc = 0;
                ngram_unpack_way(raw, sp, nt, sc);
                const uint64_t age = write_seq >= sp ? (write_seq - sp) : 0;
                if (age < kRingFreshWindow && sc > max_in_b) {
                    max_in_b = sc;
                }
            }
            if (max_in_b < victim_min_sc) {
                victim_min_sc = max_in_b;
                victim_b = idx;
            }
        }
    }

    const size_t target_idx = empty_b != std::numeric_limits<size_t>::max() ? empty_b : victim_b;
    CacheBucket64& b = tab[target_idx];
    b.key = key;
    for (size_t w = 0; w < kNgramBucketWays; ++w) b.ways[w] = 0;
    b.ways[0] = ngram_pack_way(prefix_seq, next_tok, std::min<uint8_t>(kNgramScoreInit, kNgramScoreMax));
}

void PersistentNgramStore::decay_rejected_in_bucket(CacheBucket64* tab, size_t mask, uint64_t key,
                                                    int32_t rejected_tok) {
    const size_t base = static_cast<size_t>(key) & mask;
    for (size_t p = 0; p < kNgramProbeSteps; ++p) {
        const size_t idx = (base + p) & mask;
        CacheBucket64& b = tab[idx];
        if (b.key == key) {
            for (size_t w = 0; w < kNgramBucketWays; ++w) {
                const uint64_t raw = b.ways[w];
                if (raw == 0) continue;
                uint64_t sp = 0;
                int32_t nt = 0;
                uint8_t sc = 0;
                ngram_unpack_way(raw, sp, nt, sc);
                if (nt == rejected_tok) {
                    const uint8_t new_sc = sc >= 5 ? uint8_t{2} : uint8_t{0};
                    b.ways[w] = new_sc == 0 ? 0ULL : ngram_pack_way(sp, nt, new_sc);
                    return;
                }
            }
            return;
        }
        if (b.key == 0) return;
    }
}

// =========================== PersistentNgramSession ===========================

PersistentNgramSession::PersistentNgramSession(PersistentNgramStore* store) : store_(store) {
    req_tail_.reserve(8192);
}

void PersistentNgramSession::reset_volatile() {
    req_tail_.clear();
    cursor_ring_seq_ = 0;
    cursor_req_len_ = 0;
    has_cursor_ = false;
}

void PersistentNgramSession::push_boundary_locked() {
    PersistHeader* hdr = store_->header_mut();
    int32_t* ring = store_->ring_mut();
    const uint64_t seq = hdr->write_seq;
    ring[static_cast<size_t>(seq & kNgramRingMask)] = kNgramBoundaryTok;
    hdr->write_seq = seq + 1;
}

void PersistentNgramSession::commit_token_locked(int32_t tok, uint8_t boost) {
    req_tail_.push_back(tok);
    const size_t n = req_tail_.size();
    bool has_k3 = false;
    bool has_k6 = false;
    uint64_t k3 = 0;
    uint64_t k6 = 0;
    if (n >= 4) {
        has_k3 = true;
        k3 = ngram_key3_slice(req_tail_[n - 4], req_tail_[n - 3], req_tail_[n - 2]);
    }
    if (n >= 7) {
        has_k6 = true;
        k6 = ngram_key6_slice(&req_tail_[n - 7]);
    }
    PersistHeader* hdr = store_->header_mut();
    int32_t* ring = store_->ring_mut();
    CacheBucket64* tab6 = store_->tab6_mut();
    CacheBucket64* tab3 = store_->tab3_mut();
    const uint64_t cur_seq = hdr->write_seq;
    ring[static_cast<size_t>(cur_seq & kNgramRingMask)] = tok;
    hdr->write_seq = cur_seq + 1;
    hdr->total_commits += 1;

    if (has_k3 && tok >= 0) {
        const uint64_t prev_seq = cur_seq - 1;
        PersistentNgramStore::upsert_bucket(tab3, kNgramBuckets3 - 1, k3, prev_seq, tok, hdr->write_seq, boost);
        if (has_k6) {
            PersistentNgramStore::upsert_bucket(tab6, kNgramBuckets6 - 1, k6, prev_seq, tok, hdr->write_seq, boost);
        }
    }
}

void PersistentNgramSession::penalize_rejection_locked(size_t prefix_len, int32_t rejected_tok) {
    if (prefix_len < 3 || prefix_len > req_tail_.size()) return;
    const uint64_t k3 = ngram_key3_slice(req_tail_[prefix_len - 3], req_tail_[prefix_len - 2], req_tail_[prefix_len - 1]);
    const bool has_k6 = prefix_len >= 6;
    const uint64_t k6 = has_k6 ? ngram_key6_slice(&req_tail_[prefix_len - 6]) : 0;

    PersistHeader* hdr = store_->header_mut();
    CacheBucket64* tab6 = store_->tab6_mut();
    CacheBucket64* tab3 = store_->tab3_mut();
    hdr->total_rejects += 1;
    PersistentNgramStore::decay_rejected_in_bucket(tab3, kNgramBuckets3 - 1, k3, rejected_tok);
    if (has_k6) {
        PersistentNgramStore::decay_rejected_in_bucket(tab6, kNgramBuckets6 - 1, k6, rejected_tok);
    }
}

void PersistentNgramSession::start_request(const int32_t* prompt, size_t n) {
    reset_volatile();
    if (!store_) return;
    if (prompt != nullptr && n > 0) {
        req_tail_.assign(prompt, prompt + n);
    }
    if (!store_->online_update()) return;

    PersistentNgramStore::NonBlockingGuard g(*store_);
    if (!g.locked()) return;

    push_boundary_locked();
    if (n == 0 || prompt == nullptr) return;
    const size_t tail_start = n > static_cast<size_t>(kNgramMaxMatch) ? (n - static_cast<size_t>(kNgramMaxMatch)) : 0;
    PersistHeader* hdr = store_->header_mut();
    int32_t* ring = store_->ring_mut();
    uint64_t seq = hdr->write_seq;
    for (size_t i = tail_start; i < n; ++i) {
        ring[static_cast<size_t>(seq & kNgramRingMask)] = prompt[i];
        ++seq;
    }
    hdr->write_seq = seq;
}

int PersistentNgramSession::propose_inner_locked(int max_k, int32_t* out, int* match, bool update_cursor) {
    *match = 0;
    const size_t n = req_tail_.size();
    if (n < static_cast<size_t>(kNgramMinMatch) || max_k <= 0 || out == nullptr) return 0;

    const PersistHeader* hdr = store_->header_ref();
    const int32_t* ring = store_->ring_ref();
    const CacheBucket64* tab6 = store_->tab6_ref();
    const CacheBucket64* tab3 = store_->tab3_ref();

    const uint64_t write_seq = hdr->write_seq;
    const uint64_t min_valid_seq =
        std::max<uint64_t>(write_seq > kRingFreshWindow ? (write_seq - kRingFreshWindow) : 0, 1);

    int64_t best_rank = -1;
    uint64_t best_seq = 0;
    int best_len = 0;

    auto eval_seq = [&](uint64_t cand_seq, bool has_expected, int32_t expected_next, uint8_t score) {
        if (cand_seq < min_valid_seq || cand_seq + 1 >= write_seq) return;
        const int32_t next_in_ring = ring[static_cast<size_t>((cand_seq + 1) & kNgramRingMask)];
        if (next_in_ring < 0) return;
        if (has_expected && next_in_ring != expected_next) return;

        size_t max_back = std::min<size_t>(static_cast<size_t>(kNgramMaxMatch), n);
        max_back = std::min<size_t>(max_back, static_cast<size_t>(cand_seq - min_valid_seq + 1));
        int mlen = 0;
        while (static_cast<size_t>(mlen) < max_back) {
            const int32_t rtok = ring[static_cast<size_t>((cand_seq - static_cast<uint64_t>(mlen)) & kNgramRingMask)];
            if (rtok < 0 || rtok != req_tail_[n - 1 - static_cast<size_t>(mlen)]) break;
            ++mlen;
        }
        if (mlen < kNgramMinMatch) return;

        const int64_t tier_bonus = mlen >= 6 ? 100 : 0;
        const int64_t rank = tier_bonus + static_cast<int64_t>(score) * 6 + std::min(mlen, 16);
        if (rank > best_rank || (rank == best_rank && mlen > best_len) ||
            (rank == best_rank && mlen == best_len && cand_seq > best_seq)) {
            best_rank = rank;
            best_len = mlen;
            best_seq = cand_seq;
        }
    };

    // 1) Sequential cursor continuation hint
    if (has_cursor_ && n > cursor_req_len_) {
        const size_t adv = n - cursor_req_len_;
        if (adv <= 256) {
            eval_seq(cursor_ring_seq_ + static_cast<uint64_t>(adv), false, 0, 7);
        }
    }

    // 2) 6-gram lookup with polymorphic variable-slot fork guard
    bool ambiguous_fork_at_cur = false;
    if (n >= 6) {
        const uint64_t k6 = ngram_key6_slice(&req_tail_[n - 6]);
        const size_t base = static_cast<size_t>(k6) & (kNgramBuckets6 - 1);
        for (size_t p = 0; p < kNgramProbeSteps; ++p) {
            const CacheBucket64& b = tab6[(base + p) & (kNgramBuckets6 - 1)];
            if (b.key == k6) {
                uint8_t top_sc = 0;
                uint8_t second_sc = 0;
                for (size_t w = 0; w < kNgramBucketWays; ++w) {
                    const uint64_t raw = b.ways[w];
                    if (raw == 0) continue;
                    uint64_t sp = 0;
                    int32_t nt = 0;
                    uint8_t sc = 0;
                    ngram_unpack_way(raw, sp, nt, sc);
                    if (sp >= min_valid_seq && sp + 1 < write_seq) {
                        if (sc >= top_sc) {
                            second_sc = top_sc;
                            top_sc = sc;
                        } else if (sc > second_sc) {
                            second_sc = sc;
                        }
                    }
                }
                if (second_sc >= 4 && top_sc <= static_cast<uint8_t>(second_sc + 1)) {
                    ambiguous_fork_at_cur = true;
                    best_rank = -1;
                    best_len = 0;
                } else {
                    for (size_t w = 0; w < kNgramBucketWays; ++w) {
                        const uint64_t raw = b.ways[w];
                        if (raw == 0) continue;
                        uint64_t sp = 0;
                        int32_t nt = 0;
                        uint8_t sc = 0;
                        ngram_unpack_way(raw, sp, nt, sc);
                        if (sc >= kNgramScoreMinPropose) {
                            eval_seq(sp, true, nt, sc);
                        }
                    }
                }
                break;
            }
            if (b.key == 0) break;
        }
    }

    if (ambiguous_fork_at_cur) {
        if (update_cursor) has_cursor_ = false;
        return 0;
    }

    // 3) 3-gram fallback if no confident 6-gram matched
    if (best_len < 6) {
        const uint64_t k3 = ngram_key3_slice(req_tail_[n - 3], req_tail_[n - 2], req_tail_[n - 1]);
        const size_t base = static_cast<size_t>(k3) & (kNgramBuckets3 - 1);
        for (size_t p = 0; p < kNgramProbeSteps; ++p) {
            const CacheBucket64& b = tab3[(base + p) & (kNgramBuckets3 - 1)];
            if (b.key == k3) {
                for (size_t w = 0; w < kNgramBucketWays; ++w) {
                    const uint64_t raw = b.ways[w];
                    if (raw == 0) continue;
                    uint64_t sp = 0;
                    int32_t nt = 0;
                    uint8_t sc = 0;
                    ngram_unpack_way(raw, sp, nt, sc);
                    if (sc >= static_cast<uint8_t>(kNgramScoreMinPropose + 1)) {
                        eval_seq(sp, true, nt, sc);
                    }
                }
                break;
            }
            if (b.key == 0) break;
        }
    }

    if (best_len < kNgramMinMatch) return 0;

    auto is_fork_6gram = [&](const int32_t s6[6], int32_t expected_tok) -> bool {
        const uint64_t k6 = ngram_key6_slice(s6);
        const size_t base = static_cast<size_t>(k6) & (kNgramBuckets6 - 1);
        for (size_t p = 0; p < kNgramProbeSteps; ++p) {
            const CacheBucket64& b = tab6[(base + p) & (kNgramBuckets6 - 1)];
            if (b.key == k6) {
                uint8_t exp_sc = 0;
                uint8_t rival_sc = 0;
                for (size_t w = 0; w < kNgramBucketWays; ++w) {
                    const uint64_t raw = b.ways[w];
                    if (raw == 0) continue;
                    uint64_t sp = 0;
                    int32_t nt = 0;
                    uint8_t sc = 0;
                    ngram_unpack_way(raw, sp, nt, sc);
                    if (sp >= min_valid_seq && sp + 1 < write_seq) {
                        if (nt == expected_tok) {
                            if (sc > exp_sc) exp_sc = sc;
                        } else {
                            if (sc > rival_sc) rival_sc = sc;
                        }
                    }
                }
                if ((exp_sc > 0 && rival_sc >= 3 && exp_sc <= static_cast<uint8_t>(rival_sc + 1)) ||
                    (rival_sc >= 4 && exp_sc < rival_sc)) {
                    return true;
                }
                return false;
            }
            if (b.key == 0) return false;
        }
        return false;
    };

    int k = 0;
    uint64_t q = best_seq + 1;
    int32_t rolling6[6] = {0, 0, 0, 0, 0, 0};
    if (n >= 6) {
        std::memcpy(rolling6, &req_tail_[n - 6], 6 * sizeof(int32_t));
    }
    while (q < write_seq && k < max_k) {
        const int32_t rtok = ring[static_cast<size_t>(q & kNgramRingMask)];
        if (rtok < 0) break;
        if (k > 0 && n + static_cast<size_t>(k) >= 6 && is_fork_6gram(rolling6, rtok)) break;
        out[k] = rtok;
        if (n + static_cast<size_t>(k) + 1 >= 6) {
            if (n >= 6 || k >= 5) {
                for (int j = 0; j < 5; ++j) rolling6[j] = rolling6[j + 1];
                rolling6[5] = rtok;
            } else {
                const size_t total = n + static_cast<size_t>(k) + 1;
                for (int j = 0; j < 6; ++j) {
                    const size_t idx = total - 6 + static_cast<size_t>(j);
                    rolling6[j] = idx < n ? req_tail_[idx] : out[idx - n];
                }
            }
        }
        ++k;
        ++q;
    }

    if (update_cursor) {
        cursor_ring_seq_ = best_seq;
        cursor_req_len_ = n;
        has_cursor_ = true;
    }
    *match = best_len;
    return k;
}

int PersistentNgramSession::propose(int max_k, int32_t* out, int* match) {
    *match = 0;
    if (!store_ || max_k <= 0 || out == nullptr) return 0;
    PersistentNgramStore::NonBlockingGuard g(*store_);
    if (!g.locked()) return 0;
    return propose_inner_locked(max_k, out, match, true);
}

int PersistentNgramSession::propose_after(const int32_t* pending, int n_pending, int max_k, int32_t* out, int* match) {
    *match = 0;
    if (!store_ || max_k <= 0 || out == nullptr) return 0;
    if (n_pending <= 0 || pending == nullptr) return propose(max_k, out, match);

    PersistentNgramStore::NonBlockingGuard g(*store_);
    if (!g.locked()) return 0;

    const size_t saved_len = req_tail_.size();
    req_tail_.insert(req_tail_.end(), pending, pending + n_pending);
    const int k = propose_inner_locked(max_k, out, match, false);
    req_tail_.resize(saved_len);
    return k;
}

void PersistentNgramSession::observe_and_commit(const int32_t* proposed, int offered, int accepted,
                                                const int32_t* emitted, size_t n_emitted) {
    if (!store_) return;
    if (accepted < 0) accepted = 0;
    if (offered < 0) offered = 0;

    const size_t acc_u = static_cast<size_t>(accepted);
    if (!store_->online_update()) {
        if (emitted != nullptr && n_emitted > 0) {
            req_tail_.insert(req_tail_.end(), emitted, emitted + n_emitted);
        }
        if (accepted < offered) has_cursor_ = false;
        return;
    }

    PersistentNgramStore::NonBlockingGuard g(*store_);
    if (!g.locked()) {
        // Still keep volatile tail aligned with the request even if concurrent writer held the mutex.
        if (emitted != nullptr && n_emitted > 0) {
            req_tail_.insert(req_tail_.end(), emitted, emitted + n_emitted);
        }
        if (accepted < offered) has_cursor_ = false;
        return;
    }

    const size_t base_len = req_tail_.size();
    const size_t acc_commit = std::min(acc_u, n_emitted);
    for (size_t i = 0; i < acc_commit; ++i) {
        commit_token_locked(emitted[i], kNgramScoreAcceptBoost);
    }
    if (acc_commit > 0) {
        store_->header_mut()->total_accepts += static_cast<uint64_t>(acc_commit);
    }
    if (accepted < offered && proposed != nullptr) {
        const size_t mismatch_prefix_len = base_len + acc_u;
        penalize_rejection_locked(mismatch_prefix_len, proposed[accepted]);
        has_cursor_ = false;
    }
    for (size_t i = acc_commit; i < n_emitted; ++i) {
        commit_token_locked(emitted[i], kNgramScoreAcceptBoost);
    }
}

// ======================== PersistentNgramDraftSource ========================

PersistentNgramDraftSource::PersistentNgramDraftSource(std::shared_ptr<PersistentNgramStore> store)
    : store_(std::move(store)), sess_(store_.get()) {}

void PersistentNgramDraftSource::reset() {
    request_started_ = false;
    sess_.attach(store_.get());
}

void PersistentNgramDraftSource::append(const int32_t* tokens, size_t n) {
    if (!store_ || n == 0 || tokens == nullptr) return;
    if (!request_started_) {
        sess_.start_request(tokens, n);
        request_started_ = true;
    } else {
        sess_.commit_tokens(tokens, n);
    }
}

int PersistentNgramDraftSource::propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out,
                                        int* match) {
    n_pending = n_pending < n_tail ? n_pending : n_tail;
    if (n_pending > 0 && tail != nullptr) {
        return sess_.propose_after(tail + (n_tail - n_pending), n_pending, max_k, out, match);
    }
    return sess_.propose(max_k, out, match);
}

}  // namespace strata::spec
