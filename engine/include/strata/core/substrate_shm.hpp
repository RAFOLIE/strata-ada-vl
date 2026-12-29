// include/strata/core/substrate_shm.hpp - Layer 2 Windows WDDM Named Shared Memory Cold Weight Substrate ("STRSUB01").
//
// Zero CUDA dependency: shared between pure-Win32 strata-substrate.exe daemon and the CUDA engine.
// Macros are kept in strict parity with proto_substrate_abi.h.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define STRATA_SUBSTRATE_MAGIC_U64 0x3130425553525453ULL /* "STRSUB01" LE */
#define STRATA_SUBSTRATE_VERSION   1u
#define STRATA_SUBSTRATE_PAGE_ALIGN 65536u
#define STRATA_EXPERT_BLOB_ALIGN    256u

/* Layer 2 Companion Pre-Baked GPU Weight Shared Section ("STRBAK01") */
#define STRATA_BAKED_MAGIC_U64     0x31304B4142525453ULL /* "STRBAK01" LE */
#define STRATA_BAKED_VERSION       1u
#define STRATA_BAKED_DEFAULT_BYTES 6442450944ULL         /* 6.00 GiB virtual ceiling (pages committed on write) */

typedef struct StrataShmExpertRankEntry {
    int16_t  layer;
    int16_t  expert;
    uint32_t rank;
    uint64_t rel_offset;
    uint64_t byte_len;
    uint64_t fnv1a_hash;
} StrataShmExpertRankEntry;

typedef struct StrataShmSubstrateHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t ready_flag;
    uint32_t holder_pid;
    uint32_t n_layers;
    uint32_t n_experts_per_layer;
    uint32_t total_experts;
    uint64_t total_shm_bytes;
    uint64_t dense_offset;
    uint64_t dense_bytes;
    uint64_t mtp_offset;
    uint64_t mtp_bytes;
    uint64_t rank_table_offset;
    uint64_t reverse_table_offset;
    uint64_t experts_base_offset;
    uint64_t experts_total_bytes;
    uint64_t expert_stride_bytes;
    uint64_t pack_fingerprint;
    uint64_t global_fnv1a_checksum;
} StrataShmSubstrateHeader;

#ifdef __cplusplus
}
#endif

namespace strata::core {

inline uint64_t shm_fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t shm_align_up(uint64_t val, uint64_t align) {
    return (val + align - 1ull) & ~(align - 1ull);
}

inline uint64_t shm_align_down(uint64_t val, uint64_t align) {
    return val & ~(align - 1ull);
}

/// L2-GAP03: Batch-populates Win32 PTEs on a newly mapped STRSUB01 / STRBAK01 view to avoid
/// ~4 million serial 4 KiB soft page faults (Working-Set PushLock contention) during DMA.
inline void shm_prefetch_range(const void* addr, size_t bytes) {
#if defined(_WIN32)
    if (!addr || bytes == 0) return;
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const PrefetchFn pPrefetch = []() -> PrefetchFn {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
    }();
    if (!pPrefetch) return;
    // Prefetch in 2 GiB chunks to stay well inside Win32 working-set batch limits.
    constexpr size_t kStep = 2ull << 30;
    const auto* p = static_cast<const uint8_t*>(addr);
    for (size_t off = 0; off < bytes; off += kStep) {
        const size_t n = (bytes - off) < kStep ? (bytes - off) : kStep;
        WIN32_MEMORY_RANGE_ENTRY entry{};
        entry.VirtualAddress = const_cast<uint8_t*>(p + off);
        entry.NumberOfBytes = n;
        (void) pPrefetch(GetCurrentProcess(), 1, &entry, 0);
    }
#else
    (void) addr; (void) bytes;
#endif
}

inline std::string normalize_substrate_path_key(const std::string& raw) {
    std::string s = raw;
    for (char& ch : s) {
        if (ch == '\\') ch = '/';
#if defined(_WIN32)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
#endif
    }
    while (s.size() > 1 && s.back() == '/') {
        if (s.size() == 3 && s[1] == ':') break;  // keep "f:/"
        s.pop_back();
    }
    return s;
}

inline uint64_t compute_substrate_fingerprint(const std::string& pack_dir,
                                              const std::string& native_gguf,
                                              const std::string& profile_path) {
    const std::string kp = normalize_substrate_path_key(pack_dir);
    const std::string kn = normalize_substrate_path_key(native_gguf);
    const std::string kpr = normalize_substrate_path_key(profile_path);
    uint64_t h = 14695981039346656037ull;
    const char sep = '|';
    h = shm_fnv1a_64(kp.data(), kp.size(), h);
    h = shm_fnv1a_64(&sep, 1, h);
    h = shm_fnv1a_64(kn.data(), kn.size(), h);
    h = shm_fnv1a_64(&sep, 1, h);
    h = shm_fnv1a_64(kpr.data(), kpr.size(), h);
    return h;
}

inline std::string compute_substrate_shm_name(const std::string& pack_dir,
                                              const std::string& native_gguf,
                                              const std::string& profile_path) {
    const uint64_t fp = compute_substrate_fingerprint(pack_dir, native_gguf, profile_path);
    char buf[96];
    std::snprintf(buf, sizeof buf, "Local\\StrataWeightSubstrate_v1_%016llx",
                  static_cast<unsigned long long>(fp));
    return std::string(buf);
}

inline std::string compute_substrate_quit_event_name(const std::string& pack_dir,
                                                     const std::string& native_gguf,
                                                     const std::string& profile_path) {
    const uint64_t fp = compute_substrate_fingerprint(pack_dir, native_gguf, profile_path);
    char buf[96];
    std::snprintf(buf, sizeof buf, "Local\\StrataWeightSubstrateQuit_v1_%016llx",
                  static_cast<unsigned long long>(fp));
    return std::string(buf);
}

inline std::string compute_substrate_baked_shm_name(const std::string& pack_dir,
                                                    const std::string& native_gguf,
                                                    const std::string& profile_path) {
    const uint64_t fp = compute_substrate_fingerprint(pack_dir, native_gguf, profile_path);
    char buf[96];
    std::snprintf(buf, sizeof buf, "Local\\StrataGpuBaked_v1_%016llx",
                  static_cast<unsigned long long>(fp));
    return std::string(buf);
}

struct StrataBakedAllocDesc {
    uint64_t shm_offset;
    uint64_t byte_len;
};

struct StrataBakedWeightReloc {
    int32_t  data_is_trunk;
    int32_t  native_alloc_idx;
    int32_t  hc_alloc_idx;
    int32_t  has_native_q8_1;
    uint64_t data_off;
    uint64_t native_off;
    uint64_t hc_off;
};

struct StrataBakedPackedReloc {
    int32_t  gguf_alloc_idx;
    int32_t  packed_alloc_idx;
    uint64_t gguf_off;
    uint64_t packed_off;
    int32_t  n_in;
    int32_t  n_out;
};

struct StrataBakedHcSoaReloc {
    int32_t  alloc_idx;
    int32_t  is_up;
    uint64_t off;
};

struct StrataGpuBakedHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t ready_flag;
    uint64_t config_hash;
    uint64_t total_cap_bytes;
    uint64_t used_bytes;

    double   pcie_probe_gbps;
    double   pcie_frac;

    uint64_t dense_trunk_shm_off;
    uint64_t dense_trunk_bytes;
    uint64_t weight_refs_shm_off;
    uint64_t weight_relocs_shm_off;
    uint32_t n_weight_refs;
    uint32_t pad0;

    uint64_t nd_alloc_descs_shm_off;
    uint32_t n_nd_allocs;
    uint32_t n_packed_relocs;
    uint32_t n_hc_soa_relocs;
    uint32_t pad1;
    uint64_t nd_scratch_bytes;
    uint64_t nd_weight_bytes;
    uint64_t nd_alloc_bytes;
    uint64_t nd_tensor_count;
    int32_t  hc_scratch_alloc_idx[4];
    uint64_t hc_scratch_off[4];
    uint64_t packed_relocs_shm_off;
    uint64_t hc_soa_relocs_shm_off;

    uint64_t embed_shm_off;
    uint64_t embed_bytes;
    uint64_t embed_row_bytes;
    int64_t  embed_n_embd;
    int64_t  embed_n_vocab;
    int32_t  embed_type;
    int32_t  pad2;

    uint64_t head_shm_off;
    uint64_t head_bytes;
    int32_t  head_n_in;
    int32_t  head_n_out;
    int32_t  head_type;
    int32_t  head_bitplane_inplace;

    uint32_t mtp_present;
    uint32_t n_mtp_tensors;
    uint64_t mtp_tensors_shm_off;
    uint64_t mtp_dense_shm_off;
    uint64_t mtp_dense_bytes;
    uint64_t mtp_dense4_shm_off;
    uint64_t mtp_dense4_bytes;
    uint64_t mtp_experts_shm_off;
    uint64_t mtp_experts_total_bytes;
    uint64_t mtp_dhead_shm_off;
    uint64_t mtp_dhead_bytes;
    uint64_t mtp_dvocab_shm_off;
    int64_t  mtp_n_dvocab;
    int32_t  mtp_dhead_type;
    int32_t  mtp_native_experts;
    int32_t  mtp_gu_type;
    int32_t  mtp_d_type;
    int32_t  mtp_q4_head;
    int32_t  pad3;
    uint64_t mtp_vram_bytes;
    uint64_t mtp_experts_blob_bytes;
};

/// Clips a requested pin span to an exact expert stride boundary so no expert blob straddles
/// page-locked and pageable memory.
inline uint64_t clip_pin_to_expert_boundary(uint64_t want_bytes, uint64_t max_bytes, uint64_t expert_stride) {
    if (expert_stride == 0) return 0;
    const uint64_t capped = want_bytes < max_bytes ? want_bytes : max_bytes;
    return (capped / expert_stride) * expert_stride;
}

/// Clips a variable-stride tail pin starting at `start_off` within the experts region to the
/// end of the last whole expert whose [rel_offset, rel_offset + byte_len) fits inside `max_pin_bytes`.
/// Returns the byte length from `start_off` to that expert boundary (0 if none fit).
inline uint64_t clip_pin_to_rank_boundary(const StrataShmExpertRankEntry* ranks,
                                          uint32_t total_experts,
                                          uint64_t start_off,
                                          uint64_t max_pin_bytes,
                                          uint32_t* out_first_rank = nullptr,
                                          uint32_t* out_end_rank = nullptr) {
    uint64_t best_end = start_off;
    uint32_t first_r = total_experts;
    uint32_t end_r = 0;
    const uint64_t limit_off = start_off + max_pin_bytes;
    for (uint32_t r = 0; r < total_experts; ++r) {
        const uint64_t lo = ranks[r].rel_offset;
        const uint64_t hi = lo + ranks[r].byte_len;
        if (lo < start_off) continue;
        if (hi > limit_off) break;
        if (first_r == total_experts) first_r = r;
        end_r = r + 1;
        if (hi > best_end) best_end = hi;
    }
    if (out_first_rank) *out_first_rank = first_r;
    if (out_end_rank) *out_end_rank = end_r;
    return best_end > start_off ? (best_end - start_off) : 0;
}

/// RAII read-only view onto a live STRSUB01 Windows named shared-memory weight substrate.
class ShmSubstrateView {
public:
    ShmSubstrateView() = default;
    ~ShmSubstrateView() { close(); }
    ShmSubstrateView(const ShmSubstrateView&) = delete;
    ShmSubstrateView& operator=(const ShmSubstrateView&) = delete;

    bool open_readonly(const std::string& shm_name, std::string& err) {
        close();
#if !defined(_WIN32)
        (void) shm_name;
        err = "ShmSubstrateView: Windows-only WDDM named shared memory";
        return false;
#else
        HANDLE hMap = OpenFileMappingA(FILE_MAP_READ, FALSE, shm_name.c_str());
        if (hMap == nullptr) {
            err = "ShmSubstrateView: shared mapping not found (" + shm_name + ")";
            return false;
        }
        // First map header page to read total_shm_bytes safely.
        void* hdr_view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, STRATA_SUBSTRATE_PAGE_ALIGN);
        if (hdr_view == nullptr) {
            const DWORD gle = GetLastError();
            CloseHandle(hMap);
            err = "ShmSubstrateView: MapViewOfFile(header) failed (err " + std::to_string(gle) + ")";
            return false;
        }
        StrataShmSubstrateHeader hdr_copy{};
        std::memcpy(&hdr_copy, hdr_view, sizeof hdr_copy);
        UnmapViewOfFile(hdr_view);

        if (hdr_copy.magic != STRATA_SUBSTRATE_MAGIC_U64 || hdr_copy.version != STRATA_SUBSTRATE_VERSION) {
            CloseHandle(hMap);
            err = "ShmSubstrateView: invalid header magic/version";
            return false;
        }
        if (hdr_copy.ready_flag != 1u) {
            CloseHandle(hMap);
            err = "ShmSubstrateView: substrate is not ready yet (ready_flag=0)";
            return false;
        }
        if (hdr_copy.total_shm_bytes < STRATA_SUBSTRATE_PAGE_ALIGN) {
            CloseHandle(hMap);
            err = "ShmSubstrateView: invalid total_shm_bytes";
            return false;
        }

        void* full_view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(hdr_copy.total_shm_bytes));
        if (full_view == nullptr) {
            const DWORD gle = GetLastError();
            CloseHandle(hMap);
            err = "ShmSubstrateView: MapViewOfFile(full) failed (err " + std::to_string(gle) + ")";
            return false;
        }
        mapping_ = hMap;
        base_ = static_cast<const uint8_t*>(full_view);
        total_bytes_ = hdr_copy.total_shm_bytes;
        shm_name_ = shm_name;

        const auto* h = header();
        const uint64_t need_ranks = static_cast<uint64_t>(h->total_experts) * sizeof(StrataShmExpertRankEntry);
        const uint64_t need_rev = static_cast<uint64_t>(h->n_layers) * static_cast<uint64_t>(h->n_experts_per_layer) * sizeof(int32_t);
        if (h->rank_table_offset + need_ranks > total_bytes_ ||
            h->reverse_table_offset + need_rev > total_bytes_ ||
            h->dense_offset + h->dense_bytes > total_bytes_ ||
            h->mtp_offset + h->mtp_bytes > total_bytes_ ||
            h->experts_base_offset + h->experts_total_bytes > total_bytes_) {
            close();
            err = "ShmSubstrateView: corrupt offset table exceeds total_shm_bytes";
            return false;
        }
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (!external_owned_) {
            if (base_ != nullptr) UnmapViewOfFile(base_);
            if (mapping_ != nullptr) CloseHandle(static_cast<HANDLE>(mapping_));
        }
        base_ = nullptr;
        mapping_ = nullptr;
#endif
        external_owned_ = false;
        total_bytes_ = 0;
        shm_name_.clear();
    }

    bool adopt_external(const void* raw_base, uint64_t total_bytes, std::string& err) {
        close();
        if (!raw_base || total_bytes < STRATA_SUBSTRATE_PAGE_ALIGN) {
            err = "ShmSubstrateView: invalid external base/size";
            return false;
        }
        base_ = static_cast<const uint8_t*>(raw_base);
        total_bytes_ = total_bytes;
        external_owned_ = true;
        const auto* h = header();
        if (h->magic != STRATA_SUBSTRATE_MAGIC_U64 || h->version != STRATA_SUBSTRATE_VERSION || h->ready_flag != 1u) {
            close();
            err = "ShmSubstrateView: invalid external header";
            return false;
        }
        return true;
    }

    void release_to_external(void*& out_mapping, const void*& out_base, uint64_t& out_bytes) {
        out_mapping = mapping_;
        out_base = base_;
        out_bytes = total_bytes_;
        external_owned_ = true;
    }

    void take_ownership_from(ShmSubstrateView& other) {
        if (this == &other) return;
        close();
        mapping_ = other.mapping_;
        base_ = other.base_;
        total_bytes_ = other.total_bytes_;
        external_owned_ = other.external_owned_;
        shm_name_ = std::move(other.shm_name_);
        other.mapping_ = nullptr;
        other.base_ = nullptr;
        other.total_bytes_ = 0;
        other.external_owned_ = false;
        other.shm_name_.clear();
    }

    bool valid() const { return base_ != nullptr; }
    const std::string& name() const { return shm_name_; }
    const uint8_t* raw_base() const { return base_; }
    uint64_t total_bytes() const { return total_bytes_; }

    const StrataShmSubstrateHeader* header() const {
        return reinterpret_cast<const StrataShmSubstrateHeader*>(base_);
    }

    const uint8_t* dense_ptr() const {
        if (!base_ || header()->dense_bytes == 0) return nullptr;
        return base_ + header()->dense_offset;
    }

    const uint8_t* mtp_ptr() const {
        if (!base_ || header()->mtp_bytes == 0) return nullptr;
        return base_ + header()->mtp_offset;
    }

    const StrataShmExpertRankEntry* rank_table() const {
        if (!base_) return nullptr;
        return reinterpret_cast<const StrataShmExpertRankEntry*>(base_ + header()->rank_table_offset);
    }

    const int32_t* reverse_table() const {
        if (!base_) return nullptr;
        return reinterpret_cast<const int32_t*>(base_ + header()->reverse_table_offset);
    }

    const uint8_t* experts_base() const {
        if (!base_) return nullptr;
        return base_ + header()->experts_base_offset;
    }

    const StrataShmExpertRankEntry* find_expert(int64_t layer, int64_t expert) const {
        if (!base_) return nullptr;
        const auto* h = header();
        if (layer < 0 || expert < 0 ||
            static_cast<uint64_t>(layer) >= h->n_layers ||
            static_cast<uint64_t>(expert) >= h->n_experts_per_layer) {
            return nullptr;
        }
        const int32_t r = reverse_table()[static_cast<size_t>(layer) * h->n_experts_per_layer + static_cast<size_t>(expert)];
        if (r < 0 || static_cast<uint32_t>(r) >= h->total_experts) return nullptr;
        return &rank_table()[static_cast<size_t>(r)];
    }

    const uint8_t* expert_blob(int64_t layer, int64_t expert, uint64_t* out_len = nullptr) const {
        const auto* e = find_expert(layer, expert);
        if (!e) return nullptr;
        if (out_len) *out_len = e->byte_len;
        return experts_base() + e->rel_offset;
    }

private:
    void* mapping_ = nullptr;
    const uint8_t* base_ = nullptr;
    uint64_t total_bytes_ = 0;
    bool external_owned_ = false;
    std::string shm_name_;
};

/// Persistent reusable worker pool for parallel host RAM -> pinned staging ring memcpy (L2-GAP02: 0 CreateThread/chunk).
class ShmMemcpyPool {
public:
    explicit ShmMemcpyPool(int n_workers = 8) {
        const int n = n_workers > 1 ? n_workers : 1;
        n_workers_ = n;
        workers_.reserve(static_cast<size_t>(n));
        for (int tid = 0; tid < n; ++tid) {
            workers_.emplace_back([this, tid] {
                uint64_t seen_epoch = 0;
                for (;;) {
                    uint8_t* dst = nullptr;
                    const uint8_t* src = nullptr;
                    uint64_t len = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_work_.wait(lk, [&] { return stop_ || epoch_ != seen_epoch; });
                        if (stop_) return;
                        seen_epoch = epoch_;
                        dst = dst_;
                        src = src_;
                        len = len_;
                    }
                    const uint64_t stripe = (len + static_cast<uint64_t>(n_workers_) - 1) / static_cast<uint64_t>(n_workers_);
                    const uint64_t lo = static_cast<uint64_t>(tid) * stripe;
                    if (lo < len) {
                        const uint64_t hi = (std::min)(len, lo + stripe);
                        std::memcpy(dst + lo, src + lo, static_cast<size_t>(hi - lo));
                    }
                    if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_workers_) {
                        std::lock_guard<std::mutex> lk(mu_);
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }

    ~ShmMemcpyPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    ShmMemcpyPool(const ShmMemcpyPool&) = delete;
    ShmMemcpyPool& operator=(const ShmMemcpyPool&) = delete;

    void copy(void* dst, const void* src, uint64_t len) {
        if (len == 0) return;
        if (len < (1ull << 20) || n_workers_ <= 1) {
            std::memcpy(dst, src, static_cast<size_t>(len));
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            dst_ = static_cast<uint8_t*>(dst);
            src_ = static_cast<const uint8_t*>(src);
            len_ = len;
            done_count_.store(0, std::memory_order_relaxed);
            ++epoch_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_count_.load(std::memory_order_acquire) == n_workers_; });
    }

private:
    int n_workers_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    std::atomic<int> done_count_{0};
    uint8_t* dst_ = nullptr;
    const uint8_t* src_ = nullptr;
    uint64_t len_ = 0;
};

}  // namespace strata::core
