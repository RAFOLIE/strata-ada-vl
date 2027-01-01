#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// Per-layer KV layout identity verified before sharing or reconstructing a delta prefix.
struct SpillKvLayerDesc {
    int format = 0;
    int64_t heads = 0, head_dim = 0, page_size = 0, idx_dim = 0;
    bool operator==(const SpillKvLayerDesc&) const = default;
};

/// Verified aligned shared prefix `[0, base_tokens)` for internal spill-only SPBAS1/SPDLT1 files.
struct SpillPrefixSpec {
    uint64_t base_id = 0;
    int64_t base_tokens = 0;
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    bool cvec = false;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0;
#endif
    std::vector<int32_t> prefix_ids;
    std::vector<ConversationImageKey> prefix_imgs;
    std::vector<SpillKvLayerDesc> layers;
    std::vector<std::array<uint64_t, 5>> keep_bytes;
    std::vector<uint64_t> prefix_hash64;
};

/// Compute per-layer, per-part byte boundaries `[0, keep_bytes[j][p])` for aligned prefix `base_tokens`.
bool spill_compute_prefix_keep(const SavedConversation& image, int64_t base_tokens,
                               std::vector<std::array<uint64_t, 5>>& keep_bytes, uint64_t& total_keep_bytes);

/// Deterministic 64-bit hash over layer layout metadata, `keep` byte counts, and raw KV prefix bytes `[0, keep[p])`.
uint64_t spill_hash_kv_prefix(const ConversationKv& layer, const std::array<uint64_t, 5>& keep);

/// Build a verified `SpillPrefixSpec` for `image` at aligned prefix `base_tokens`.
bool spill_build_prefix_spec(const SavedConversation& image, uint64_t base_id, int64_t base_tokens,
                             SpillPrefixSpec& out);

/// Write immutable ref-counted prefix base file (`SPBAS1\x01`, internal spill-only).
bool spill_base_file_write(const std::string& path, const SavedConversation& image, const SpillPrefixSpec& spec,
                           const SessionFileIdentity& id, size_t& bytes, std::string& error,
                           const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);

/// Inspect metadata header of an existing `SPBAS1\x01` prefix base file without loading KV bytes.
bool spill_base_file_inspect(const std::string& path, const SessionFileIdentity& id, SpillPrefixSpec& spec_out,
                             uint64_t& file_bytes, std::string& error);

/// Write compact shared-prefix delta file (`SPDLT1\x01`, internal spill-only; zero changes to user `STRSESS\x01`).
bool spill_delta_file_write(const std::string& path, const SavedConversation& image, const SpillPrefixSpec& spec,
                            const SessionFileIdentity& id, size_t& bytes, std::string& error,
                            const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);

/// Read compact `SPDLT1\x01` delta file: uses zero-copy CoW clone from `cow_donor` if non-null and verified against
/// `prefix_hash64[]` (admitting only `delta` peak RAM), otherwise seamlessly falls back to `base_path` + `delta_path`.
bool spill_delta_file_read(const std::string& delta_path, const std::string& base_path, const SessionFileIdentity& id,
                           SavedConversation& image, size_t& bytes, std::string& error,
                           const SessionReadLimits& limits = {}, SessionStatus* status = nullptr,
                           const SavedConversation* cow_donor = nullptr, bool* used_cow_donor = nullptr);

/// Minimum aligned shared-prefix tokens required before splitting a spill into `.base` + `.delta`.
inline int64_t spill_delta_min_prefix_tokens_env() {
    const char* v = std::getenv("STRATA_SPILL_DELTA_MIN_TOKENS");
    if (v == nullptr || v[0] == '\0') return 4096;
    const long long n = std::atoll(v);
    return n >= 4 ? (int64_t) n : 4096;
}

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    /// Short side requests (< 8K tokens: titles, summaries) are cheaper to re-prefill than to
    /// saturate the SSD tier and evict long coding sessions.
    static constexpr int64_t kMinSpillTokens = 8192;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const {
        return tokens >= kMinSpillTokens && reread_ms(tokens) > kMargin * round_trip_ms(bytes);
    }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }
    /// compact shared-prefix delta spill file (`SPDLT1\x01`, internal spill-only)
    std::filesystem::path delta_file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".delta");
    }
    /// immutable ref-counted shared-prefix base file (`SPBAS1\x01`, unlinked only when refcount == 0)
    std::filesystem::path base_file_for(uint64_t base_id) const {
        return dir_ / ("prefix-" + std::to_string(base_id) + ".base");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind; take() reads an entry back under the caller's read limits and removes it either way (a
/// file that does not read back is not tried again).
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
public:
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0;
        bool cvec = false;
        bool sgf_mode = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        bool is_delta = false;                           // true: SPDLT1 delta referencing `base_id`
        uint64_t base_id = 0;
        int64_t base_tokens = 0;
        uint32_t in_flight = 0;                          // >0 while take_serial reads outside mu_; guards entry from eviction/unlink
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
    };
    struct DeltaInfo {
        bool is_delta = false;
        uint64_t base_id = 0;
        uint64_t base_bytes = 0;
        uint64_t delta_bytes = 0;
        SpillPrefixSpec spec;
    };
    struct PrefixHint {
        std::vector<int32_t> ids;
        std::vector<ConversationImageKey> imgs;
        bool cvec = false;
        bool sgf_mode = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        bases_.clear();
        prefix_hints_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        next_base_id_ = 1;
        cow_delta_ = spill_cow_delta_env_enabled();
        min_delta_prefix_tokens_ = spill_delta_min_prefix_tokens_env();
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            try {
                const size_t n = adopt_locked(*persist);
                if (adopted) *adopted = n;
            } catch (const std::bad_alloc&) {
                // A partial directory scan cannot safely assign new serials. Leave the files intact.
                entries_.clear();
                bases_.clear();
                budget_.used = 0;
                ns_.close();
                error = "SSD index OOM";
                return false;
            }
        }
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    bool cow_delta_enabled() const { std::lock_guard<std::mutex> lk(mu_); return cow_delta_; }
    void set_cow_delta(bool on) { std::lock_guard<std::mutex> lk(mu_); cow_delta_ = on; }
    int64_t min_delta_prefix_tokens() const { std::lock_guard<std::mutex> lk(mu_); return min_delta_prefix_tokens_; }
    void set_min_delta_prefix_tokens(int64_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        min_delta_prefix_tokens_ = n >= 4 ? n : 4;
    }
    void update_prefix_hints(std::vector<PrefixHint> hints) {
        std::lock_guard<std::mutex> lk(mu_);
        prefix_hints_ = std::move(hints);
    }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    size_t base_count() const { std::lock_guard<std::mutex> lk(mu_); return bases_.size(); }
    uint32_t base_refcount(uint64_t base_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t bi = base_index_locked(base_id);
        return bi == SIZE_MAX ? 0 : bases_[bi].refcount;
    }
    /// Longest live conversation currently listed on the SSD tier (O(N) under mu_; 0 when empty).
    int64_t longest_tokens() const {
        std::lock_guard<std::mutex> lk(mu_);
        int64_t n = 0;
        for (const auto& e : entries_) n = std::max<int64_t>(n, (int64_t) e.live.ids.size());
        return n;
    }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    /// If `serial` is a SPDLT1 delta entry, returns its verified prefix spec & sizes for RAM-donor lookup.
    std::optional<DeltaInfo> delta_info(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX || !entries_[i].is_delta) return std::nullopt;
        const size_t bi = base_index_locked(entries_[i].base_id);
        if (bi == SIZE_MAX) return std::nullopt;
        DeltaInfo info;
        info.is_delta = true;
        info.base_id = entries_[i].base_id;
        info.base_bytes = bases_[bi].bytes;
        info.delta_bytes = entries_[i].bytes;
        info.spec = bases_[bi].spec;
        return info;
    }
    // Preflight a read without copying the entire (possibly corrupt) checkpoint index.
    struct Extent { size_t tokens; uint64_t bytes; };
    std::optional<Extent> extent(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return std::nullopt;
        return Extent{entries_[i].live.ids.size(), entries_[i].bytes};
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`). When STRATA_SPILL_COW_DELTA=1 and `image`
    /// shares an aligned prefix >= `min_delta_prefix_tokens` with an existing SSD base, RAM hint, or SSD entry,
    /// writes an immutable ref-counted `prefix-<base_id>.base` (if needed) + compact `conv-<serial>.delta`.
    /// False (with `error`) when the tier is off, the image is larger than the whole tier, or the write failed;
    /// nothing of this call is then left on the disk. The file is written outside the lock, under a reserved budget.
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
             uint64_t* serial_out = nullptr, const SessionWriteOptions& write_opts = {}) {
        if (try_put_delta(image, id, error, serial_out, write_opts)) return true;
        // If delta mode was eligible and failed for a hard I/O or cap error (error non-empty), propagate failure;
        // if no shared prefix matched (error empty), fall through to legacy full STRSESS session write.
        if (!error.empty()) return false;
        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20);   // the payload and the file's own tables
        uint64_t serial = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            if (!reserve_locked(need, image, error)) return false;
            serial = next_serial_++;
            f = ns_.file_for(serial);
        }
        size_t written = 0;
        const bool ok = session_file_write(f.string(), image, id, written, error, write_opts);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        }
        Entry e;
        if (ok) {
#ifdef STRATA_WITH_LOOP
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec; e.sgf_mode = image.is_sgf_conversation(); e.loop_key = image.loop_key;
#else
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec; e.sgf_mode = image.is_sgf_conversation();
#endif
            e.live = stub(image.live);
            for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? written : 0);
        if (ok && ns_.persistent() && !meta_write(f, e, id)) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            budget_.drop(written);
            error = "the entry's index file could not be written";
            return false;
        }
        if (!ok) return false;
        e.used = ++tick_;
        // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i].in_flight == 0 && superseded_by(entries_[i], image)) drop_locked(i);
        entries_.push_back(std::move(e));
        trim_over_budget_locked(serial);
        if (serial_out) *serial_out = serial;
        return true;
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0, int sgf_filter = -1) const {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, int sgf_filter = -1) const {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
            if (sgf_filter >= 0 && (e.sgf_mode != (sgf_filter != 0))) continue;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }

    /// Reads outside the lock while holding an in-flight pin on the entry (and its base, if delta).
    /// Bug 3 fix: transient `SessionError::memory` leaves the entry and its SSD file completely untouched so a later retry
    /// can succeed. Non-memory failures drop and unlink the corrupt/incompatible entry as before.
    /// When `cow_donor` is supplied for a `SPDLT1` delta entry and verified against `prefix_hash64[]`, performs zero-copy CoW
    /// prefix reconstruction reading only the delta file; otherwise seamlessly falls back to reading `.base` + `.delta`.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, SessionReadLimits limits, SavedConversation& out,
                     std::string& error, SessionStatus* status_out, const SavedConversation* cow_donor = nullptr,
                     bool* used_cow_donor = nullptr) {
        if (used_cow_donor) *used_cow_donor = false;
        std::filesystem::path f, base_f;
        bool keep = false, is_delta = false;
        uint64_t base_id = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) {
                error = "no such SSD entry";
                if (status_out) *status_out = SessionStatus{SessionError::invalid, false, false};
                return false;
            }
            f = entries_[i].file;
            keep = ns_.persistent();
            is_delta = entries_[i].is_delta;
            base_id = entries_[i].base_id;
            ++entries_[i].in_flight;
            if (is_delta) {
                const size_t bi = base_index_locked(base_id);
                if (bi != SIZE_MAX) {
                    base_f = bases_[bi].file;
                    ++bases_[bi].in_flight;
                }
            }
            if (keep) {   // the index may narrow the runtime limits but can never enlarge them
                limits.max_file_bytes = std::min(limits.max_file_bytes, entries_[i].bytes);
                limits.max_tokens = std::min<uint64_t>(limits.max_tokens, entries_[i].live.ids.size());
                limits.max_checkpoints = std::min<uint64_t>(limits.max_checkpoints, entries_[i].checkpoints.size());
                entries_[i].used = ++tick_;
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            }
        }
        SavedConversation image;
        size_t read = 0;
        SessionStatus st{};
        bool ok = false;
        try {
            if (is_delta) {
                ok = spill_delta_file_read(f.string(), base_f.string(), id, image, read, error, limits, &st,
                                           cow_donor, used_cow_donor);
            } else {
                ok = session_file_read(f.string(), id, image, read, error, limits, &st);
            }
        } catch (const std::bad_alloc&) {
            st.error = SessionError::memory;
            error = "session file: out of memory while reading " + f.string();
            ok = false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX && entries_[i].in_flight > 0) --entries_[i].in_flight;
            if (is_delta) {
                const size_t bi = base_index_locked(base_id);
                if (bi != SIZE_MAX && bases_[bi].in_flight > 0) --bases_[bi].in_flight;
            }
            if (!ok && st.error == SessionError::memory) {
                // Transient RAM refusal / OOM: keep the SSD entry and file completely intact for retry!
                if (is_delta) maybe_gc_base_locked(base_id);
                if (status_out) *status_out = st;
                return false;
            }
            if (keep) {
                if (ok && (i == SIZE_MAX || !matches(entries_[i], image, read))) {
                    error = "SSD index and session image disagree or entry was evicted";
                    st.error = SessionError::invalid;
                    ok = false;
                }
                if (!ok && i != SIZE_MAX) drop_locked(i);
            } else {
                if (i != SIZE_MAX) {
                    drop_locked(i);
                } else {
                    std::error_code ec;
                    std::filesystem::remove(f, ec);
                }
            }
            if (is_delta) maybe_gc_base_locked(base_id);
        }
        if (ok) out = std::move(image);
        if (status_out) *status_out = st;
        return ok;
    }
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, SessionReadLimits limits, SavedConversation& out,
                     std::string& error) {
        return take_serial(serial, id, std::move(limits), out, error, nullptr, nullptr, nullptr);
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error,
              SessionStatus* status_out = nullptr) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) {
                error = "no such SSD entry";
                if (status_out) *status_out = SessionStatus{SessionError::invalid, false, false};
                return false;
            }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error, status_out);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Drops entry `serial` and its file; false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
#endif
        SavedConversation image_live;   // (tokens and pictures only)
        image_live.live.ids = ids;
        image_live.live.imgs = imgs;
        image_live.cvec = cvec;
#ifdef STRATA_WITH_LOOP
        image_live.loop_key = loop_key;
#endif
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i].in_flight == 0 && superseded_by(entries_[i], image_live)) {
                out.push_back(entries_[i].live.ids.size());
                drop_locked(i);
            }
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        for (size_t i = bases_.size(); i-- > 0;)
            if (bases_[i].refcount == 0 && bases_[i].in_flight == 0) erase_base_locked(i);
        prefix_hints_.clear();
        return n;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ns_.persistent()) {
            while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
            for (size_t i = bases_.size(); i-- > 0;) erase_base_locked(i);
        }
        entries_.clear();
        bases_.clear();
        prefix_hints_.clear();
        ns_.close();
    }

private:
    struct BaseEntry {
        SpillPrefixSpec spec;
        std::filesystem::path file;
        uint64_t bytes = 0;
        uint32_t refcount = 0;
        uint32_t in_flight = 0;
    };
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    size_t base_index_locked(uint64_t base_id) const {
        for (size_t i = 0; i < bases_.size(); ++i)
            if (bases_[i].spec.base_id == base_id) return i;
        return SIZE_MAX;
    }
    void erase_base_locked(size_t bi) {
        std::error_code ec;
        std::filesystem::remove(bases_[bi].file, ec);
        budget_.drop(bases_[bi].bytes);
        bases_.erase(bases_.begin() + (std::ptrdiff_t) bi);
    }
    void maybe_gc_base_locked(uint64_t base_id) {
        const size_t bi = base_index_locked(base_id);
        if (bi != SIZE_MAX && bases_[bi].refcount == 0 && bases_[bi].in_flight == 0) erase_base_locked(bi);
    }
    static bool prefix_imgs_match(const std::vector<ConversationImageKey>& a, const std::vector<ConversationImageKey>& b,
                                  int64_t prefix_len) {
        size_t ia = 0, ib = 0;
        while (ia < a.size() && a[ia].start < prefix_len) {
            if (ib >= b.size() || b[ib].start >= prefix_len || !(a[ia] == b[ib])) return false;
            ++ia; ++ib;
        }
        return ib >= b.size() || b[ib].start >= prefix_len;
    }
    static int64_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<ConversationImageKey>& ia,
                                     const std::vector<int32_t>& b, const std::vector<ConversationImageKey>& ib) {
        const size_t n = std::min(a.size(), b.size());
        size_t same = 0;
        while (same < n && a[same] == b[same]) ++same;
        // Clamp before the first differing image start within [0, same).
        size_t ja = 0, jb = 0;
        while (ja < ia.size() && ia[ja].start < (int64_t) same && jb < ib.size() && ib[jb].start < (int64_t) same) {
            if (ia[ja] == ib[jb]) { ++ja; ++jb; continue; }
            const int64_t cut = std::min(ia[ja].start, ib[jb].start);
            if (cut < (int64_t) same) same = (size_t) std::max<int64_t>(0, cut);
            return (int64_t) same;
        }
        if (ja < ia.size() && ia[ja].start < (int64_t) same) same = (size_t) std::max<int64_t>(0, ia[ja].start);
        if (jb < ib.size() && ib[jb].start < (int64_t) same) same = (size_t) std::max<int64_t>(0, ib[jb].start);
        return (int64_t) same;
    }
    static bool image_matches_base_meta(const SavedConversation& image, const SpillPrefixSpec& spec) {
        if (!image.stage_images.empty() || image.cvec != spec.cvec ||
            image.geometry != spec.geometry || image.layer_lo != spec.layer_lo || image.layer_hi != spec.layer_hi ||
            image.kv.size() != spec.layers.size() || (int64_t) image.live.ids.size() < spec.base_tokens)
            return false;
#ifdef STRATA_WITH_LOOP
        if (image.loop_key != spec.loop_key) return false;
#endif
        if (!std::equal(spec.prefix_ids.begin(), spec.prefix_ids.end(), image.live.ids.begin())) return false;
        if (!prefix_imgs_match(spec.prefix_imgs, image.live.imgs, spec.base_tokens)) return false;
        for (size_t j = 0; j < image.kv.size(); ++j) {
            const auto& k = image.kv[j];
            const auto& d = spec.layers[j];
            if (k.format != d.format || k.heads != d.heads || k.head_dim != d.head_dim ||
                k.page_size != d.page_size || k.idx_dim != d.idx_dim || k.cells < spec.base_tokens)
                return false;
        }
        return true;
    }
    bool reserve_locked(uint64_t need, const SavedConversation& image, std::string& error) {
        while (!budget_.reserve(need)) {
            if (entries_.empty()) { error = "no room in the SSD tier"; return false; }
            size_t victim = SIZE_MAX;   // an entry this one extends goes first (it would go anyway), then the least recently used
            for (size_t i = 0; i < entries_.size() && victim == SIZE_MAX; ++i)
                if (entries_[i].in_flight == 0 && superseded_by(entries_[i], image)) victim = i;
            if (victim == SIZE_MAX) victim = lru_locked();
            if (victim == SIZE_MAX) { error = "no evictable room in the SSD tier (entries in flight)"; return false; }
            drop_locked(victim);
        }
        return true;
    }
    void trim_over_budget_locked(uint64_t protect_serial) {
        while (budget_.over() && entries_.size() > 1) {
            const size_t v = lru_locked(protect_serial);
            if (v == SIZE_MAX) break;
            drop_locked(v);
        }
    }
    /// Layer 2 delta spill attempt: returns true on success; returns false with `error` empty to fall back to
    /// standard STRSESS write, or false with `error` non-empty on a real cap/I/O error.
    bool try_put_delta(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
                       uint64_t* serial_out, const SessionWriteOptions& write_opts) {
        error.clear();
        if (!image.stage_images.empty() || image.kv.empty() || image.live.ids.empty()) return false;
        int64_t align = 0;
        for (const auto& k : image.kv) {
            if (k.page_size <= 0 || k.cells <= 0) return false;
            align = std::max(align, k.page_size);
        }
        for (const auto& k : image.kv)
            if (align % k.page_size != 0) return false;

        // 1) Try reusing an existing ref-counted prefix-<base_id>.base on SSD.
        std::vector<uint64_t> cand_base_ids;
        int64_t min_prefix = 4096;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked() || !cow_delta_) return false;
            min_prefix = min_delta_prefix_tokens_;
            std::vector<std::pair<int64_t, uint64_t>> ranked;
            for (const auto& b : bases_) {
                if (b.spec.base_tokens >= min_prefix && image_matches_base_meta(image, b.spec))
                    ranked.push_back({b.spec.base_tokens, b.spec.base_id});
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& r : ranked) cand_base_ids.push_back(r.second);
        }
        for (const uint64_t bid : cand_base_ids) {
            SpillPrefixSpec base_spec;
            {
                std::lock_guard<std::mutex> lk(mu_);
                const size_t bi = base_index_locked(bid);
                if (bi == SIZE_MAX) continue;
                ++bases_[bi].in_flight;
                base_spec = bases_[bi].spec;
            }
            std::vector<std::array<uint64_t, 5>> img_keep;
            uint64_t total_keep = 0;
            bool hash_ok = spill_compute_prefix_keep(image, base_spec.base_tokens, img_keep, total_keep) &&
                           img_keep == base_spec.keep_bytes;
            for (size_t j = 0; hash_ok && j < image.kv.size(); ++j)
                if (spill_hash_kv_prefix(image.kv[j], img_keep[j]) != base_spec.prefix_hash64[j]) hash_ok = false;
            if (!hash_ok) {
                std::lock_guard<std::mutex> lk(mu_);
                const size_t bi = base_index_locked(bid);
                if (bi != SIZE_MAX && bases_[bi].in_flight > 0) --bases_[bi].in_flight;
                maybe_gc_base_locked(bid);
                continue;
            }
            const uint64_t delta_need = (image.bytes() > total_keep ? (uint64_t) (image.bytes() - total_keep) : 0) +
                                        (uint64_t(1) << 20);
            uint64_t serial = 0;
            std::filesystem::path f;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!enabled_locked()) {
                    const size_t bi = base_index_locked(bid);
                    if (bi != SIZE_MAX && bases_[bi].in_flight > 0) --bases_[bi].in_flight;
                    maybe_gc_base_locked(bid);
                    error = "the SSD tier is off";
                    return false;
                }
                if (delta_need > budget_.cap || !reserve_locked(delta_need, image, error)) {
                    const size_t bi = base_index_locked(bid);
                    if (bi != SIZE_MAX && bases_[bi].in_flight > 0) --bases_[bi].in_flight;
                    maybe_gc_base_locked(bid);
                    if (error.empty()) error = "larger than the whole SSD tier";
                    return false;
                }
                serial = next_serial_++;
                f = ns_.delta_file_for(serial);
            }
            size_t written = 0;
            const bool ok = spill_delta_file_write(f.string(), image, base_spec, id, written, error, write_opts);
            if (!ok) {
                std::error_code ec;
                std::filesystem::remove(f, ec);
            }
            Entry e;
            if (ok) {
                e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
                e.loop_key = image.loop_key;
#endif
                e.is_delta = true; e.base_id = bid; e.base_tokens = base_spec.base_tokens;
                e.live = stub(image.live);
                for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
            }
            std::lock_guard<std::mutex> lk(mu_);
            budget_.finish(delta_need, ok ? written : 0);
            const size_t bi = base_index_locked(bid);
            if (bi != SIZE_MAX && bases_[bi].in_flight > 0) --bases_[bi].in_flight;
            if (!ok || bi == SIZE_MAX) {
                if (ok) { std::error_code ec; std::filesystem::remove(f, ec); budget_.drop(written); error = "delta base vanished"; }
                maybe_gc_base_locked(bid);
                return false;
            }
            if (ns_.persistent() && !meta_write(f, e, id)) {
                std::error_code ec;
                std::filesystem::remove(f, ec);
                budget_.drop(written);
                maybe_gc_base_locked(bid);
                error = "the entry's index file could not be written";
                return false;
            }
            ++bases_[bi].refcount;
            e.used = ++tick_;
            for (size_t i = entries_.size(); i-- > 0;)
                if (entries_[i].in_flight == 0 && superseded_by(entries_[i], image)) drop_locked(i);
            entries_.push_back(std::move(e));
            trim_over_budget_locked(serial);
            if (serial_out) *serial_out = serial;
            return true;
        }

        // 2) Otherwise check if `image` shares >= min_prefix tokens with a RAM prefix hint or another non-superseded SSD entry.
        int64_t best_common = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked() || !cow_delta_) return false;
            for (const auto& h : prefix_hints_) {
                if (h.cvec != image.cvec) continue;
#ifdef STRATA_WITH_LOOP
                if (h.loop_key != image.loop_key) continue;
#endif
                best_common = std::max(best_common, common_prefix_len(image.live.ids, image.live.imgs, h.ids, h.imgs));
            }
            for (const auto& en : entries_) {
                if (en.cvec != image.cvec || superseded_by(en, image)) continue;
#ifdef STRATA_WITH_LOOP
                if (en.loop_key != image.loop_key) continue;
#endif
                best_common = std::max(best_common, common_prefix_len(image.live.ids, image.live.imgs, en.live.ids, en.live.imgs));
            }
        }
        const int64_t safe_common = (best_common >= (int64_t) image.live.ids.size() && best_common > 0)
            ? (best_common - 1) : best_common;
        const int64_t p_aligned = (safe_common / align) * align;
        if (p_aligned < min_prefix) return false;   // no error -> fall back cleanly to standard STRSESS session write

        SpillPrefixSpec spec;
        if (!spill_build_prefix_spec(image, 0, p_aligned, spec)) return false;

        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20) +
                              (uint64_t) spec.prefix_ids.size() * sizeof(int32_t) + 65536;
        uint64_t base_id = 0, serial = 0;
        std::filesystem::path base_f, delta_f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (need > budget_.cap) return false;   // fall back cleanly to single .session cap check
            if (!reserve_locked(need, image, error)) return false;
            base_id = next_base_id_++;
            serial = next_serial_++;
            base_f = ns_.base_file_for(base_id);
            delta_f = ns_.delta_file_for(serial);
        }
        spec.base_id = base_id;
        size_t base_written = 0, delta_written = 0;
        bool ok = spill_base_file_write(base_f.string(), image, spec, id, base_written, error, write_opts);
        if (ok) ok = spill_delta_file_write(delta_f.string(), image, spec, id, delta_written, error, write_opts);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(delta_f, ec);
            std::filesystem::remove(base_f, ec);
        }
        Entry e;
        if (ok) {
            e.serial = serial; e.file = delta_f; e.bytes = delta_written; e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
            e.loop_key = image.loop_key;
#endif
            e.is_delta = true; e.base_id = base_id; e.base_tokens = p_aligned;
            e.live = stub(image.live);
            for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? (base_written + delta_written) : 0);
        if (!ok) return false;
        if (ns_.persistent() && !meta_write(delta_f, e, id)) {
            std::error_code ec;
            std::filesystem::remove(delta_f, ec);
            std::filesystem::remove(base_f, ec);
            budget_.drop(base_written + delta_written);
            error = "the entry's index file could not be written";
            return false;
        }
        bases_.push_back(BaseEntry{std::move(spec), base_f, base_written, 1, 0});
        e.used = ++tick_;
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i].in_flight == 0 && superseded_by(entries_[i], image)) drop_locked(i);
        entries_.push_back(std::move(e));
        trim_over_budget_locked(serial);
        if (serial_out) *serial_out = serial;
        return true;
    }
    static bool matches(const Entry& e, const SavedConversation& s, size_t bytes) {
        auto same = [](const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
            return a.ids == b.ids && a.imgs == b.imgs;
        };
#ifdef STRATA_WITH_LOOP
        if (e.loop_key != s.loop_key) return false;
#endif
        return e.bytes == bytes && e.cvec == s.cvec && same(e.live, s.live) &&
               std::equal(e.checkpoints.begin(), e.checkpoints.end(), s.checkpoints.begin(), s.checkpoints.end(), same);
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    size_t lru_locked(uint64_t skip_serial = 0) const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].in_flight > 0 || (skip_serial != 0 && entries_[i].serial == skip_serial)) continue;
            if (b == SIZE_MAX || entries_[i].used < entries_[b].used) b = i;
        }
        return b;
    }
    /// `e` is a prefix (equal or shorter) of `image`'s live tokens, same steering and pictures: `image` serves every resume `e` could
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
        const size_t n = e.live.ids.size();
        if (e.sgf_mode != image.is_sgf_conversation()) return false;
#ifdef STRATA_WITH_LOOP
        if (n == 0 || e.cvec != image.cvec || e.loop_key != image.loop_key || n > image.live.ids.size() ||
#else
        if (n == 0 || e.cvec != image.cvec || n > image.live.ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), image.live.ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : image.live.imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : image.live.imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static bool meta_write(const std::filesystem::path& f, const Entry& e, const SessionFileIdentity& id) {
        std::string b;
        if (e.is_delta) {
            b = "SPM3";
            put_pod(b, id.model); put_pod(b, id.config);
            put_pod(b, (uint8_t) e.cvec);
#ifdef STRATA_WITH_LOOP
            put_pod(b, e.loop_key);
#else
            put_pod(b, uint64_t(0));
#endif
            put_pod(b, e.bytes);
            put_pod(b, e.base_id);
            put_pod(b, e.base_tokens);
        } else {
#ifdef STRATA_WITH_LOOP
            b = e.loop_key != 0 ? "SPM2" : "SPM1";
#else
            b = "SPM1";
#endif
            put_pod(b, id.model); put_pod(b, id.config);
#ifdef STRATA_WITH_LOOP
            put_pod(b, (uint8_t) e.cvec);
            if (e.loop_key != 0) put_pod(b, e.loop_key);
            put_pod(b, e.bytes);
#else
            put_pod(b, (uint8_t) e.cvec); put_pod(b, e.bytes);
#endif
        }
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        const std::filesystem::path m = meta_path(f);
        std::filesystem::path t = m;
        t += ".tmp";
        {
            std::FILE* fp = std::fopen(t.string().c_str(), "wb");
            if (!fp) return false;
            const bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size();
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
        std::error_code ec;
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || !n || n > file_bytes / sizeof(int32_t) || n > (r.b.size() - r.at) / sizeof(int32_t)) return false;
        c.ids.resize((size_t) n);
        std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > n || m > (r.b.size() - r.at) / 16) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    /// Lists the entries a previous run left in the stable folder (mu_ held): a session file whose index file reads back, whose size
    /// is the one written and whose identity is `id` is adopted, oldest use (the index file's time) first; everything else in the
    /// folder - another identity, a half-written or orphaned file - is deleted.
    size_t adopt_locked(const SessionFileIdentity& id) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(ns_.dir(), ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        auto serial_of = [](const fs::path& p, uint64_t& out) {
            const std::string n = p.stem().string();   // conv-<serial>
            if (n.size() < 6 || n.compare(0, 5, "conv-") != 0) return false;
            out = 0;
            for (size_t i = 5; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
            return true;
        };
        auto base_id_of = [](const fs::path& p, uint64_t& out) {
            const std::string n = p.stem().string();   // prefix-<base_id>
            if (n.size() < 8 || n.compare(0, 7, "prefix-") != 0) return false;
            out = 0;
            for (size_t i = 7; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
            return true;
        };
        // Inspect existing prefix-<base_id>.base files first so SPM3 delta entries can bind to them.
        std::vector<BaseEntry> found_bases;
        for (const auto& p : all) {
            if (p.extension() != ".base") continue;
            uint64_t bid = 0;
            std::error_code e2;
            SpillPrefixSpec spec;
            uint64_t fbytes = 0;
            std::string berr;
            if (base_id_of(p, bid) && fs::is_regular_file(p, e2) &&
                spill_base_file_inspect(p.string(), id, spec, fbytes, berr) && spec.base_id == bid) {
                found_bases.push_back(BaseEntry{std::move(spec), p, fbytes, 0, 0});
            } else {
                fs::remove(p, e2);
            }
        }
        auto find_found_base = [&](uint64_t bid) -> BaseEntry* {
            for (auto& b : found_bases) if (b.spec.base_id == bid) return &b;
            return nullptr;
        };
        std::vector<uint64_t> seen;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            const fs::path delt = fs::path(p).replace_extension(".delta");
            bool good = serial_of(p, serial) && fs::is_regular_file(p, e2);
            Found f;
            fs::path target_file = sess;
            if (good) {
                std::string b;
                if (std::FILE* fp = std::fopen(p.string().c_str(), "rb")) {
                    const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(fp, &std::fclose);
                    char buf[65536];
                    size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) {
                        if (b.size() + n > (size_t(1) << 28)) { good = false; break; }
                        b.append(buf, n);
                    }
                    if (std::ferror(fp)) good = false;
                } else good = false;
                Rd r{b};
                const bool is_v3 = b.size() >= 4 && b.compare(0, 4, "SPM3") == 0;
#ifdef STRATA_WITH_LOOP
                const bool is_v2 = b.size() >= 4 && b.compare(0, 4, "SPM2") == 0;
                good = good && (is_v3 || is_v2 || (b.size() >= 4 && b.compare(0, 4, "SPM1") == 0));
#else
                good = good && (is_v3 || (b.size() >= 4 && b.compare(0, 4, "SPM1") == 0));
#endif
                if (good) {
                    r.at = 4;
                    const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                    const auto cvec = r.pod<uint8_t>();
                    f.e.cvec = cvec != 0;
                    if (is_v3) {
                        const uint64_t lk_val = r.pod<uint64_t>();
#ifdef STRATA_WITH_LOOP
                        f.e.loop_key = lk_val;
#else
                        (void) lk_val;
#endif
                        f.e.bytes = r.pod<uint64_t>();
                        f.e.is_delta = true;
                        f.e.base_id = r.pod<uint64_t>();
                        f.e.base_tokens = r.pod<int64_t>();
                        target_file = delt;
                        BaseEntry* be = find_found_base(f.e.base_id);
                        good = !r.bad && cvec <= 1 && model == id.model && config == id.config &&
                               be != nullptr && be->spec.base_tokens == f.e.base_tokens &&
                               fs::is_regular_file(delt, e2) && fs::file_size(delt, e2) == f.e.bytes && !e2 &&
                               get_ckpt(r, f.e.live, f.e.bytes);
                    } else {
#ifdef STRATA_WITH_LOOP
                        f.e.loop_key = is_v2 ? r.pod<uint64_t>() : 0;
#endif
                        f.e.bytes = r.pod<uint64_t>();
                        target_file = sess;
                        good = !r.bad && cvec <= 1 && model == id.model && config == id.config &&
                               fs::is_regular_file(sess, e2) && fs::file_size(sess, e2) == f.e.bytes && !e2 &&
                               get_ckpt(r, f.e.live, f.e.bytes);
                    }
                    const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                    // Even a one-token stub needs two counts and an id. Check before allocating checkpoints.
                    good = good && !r.bad && nc <= (r.b.size() - r.at) / 20;
                    for (uint64_t i = 0; good && i < nc; ++i) { ConversationCheckpoint c; good = get_ckpt(r, c, f.e.bytes); if (good) f.e.checkpoints.push_back(std::move(c)); }
                    good = good && !r.bad && r.at == b.size();
                }
                if (good) { f.e.serial = serial; f.e.file = target_file; f.t = fs::last_write_time(p, e2); good = !e2; }
            }
            if (good) {
                if (f.e.is_delta) {
                    if (BaseEntry* be = find_found_base(f.e.base_id)) ++be->refcount;
                }
                seen.push_back(serial);
                found.push_back(std::move(f));
            } else {
                std::fprintf(stderr, "strata: discarding invalid or incompatible SSD conversation index/session pair; "
                                     "requests can fall back to prefill\n");
                fs::remove(p, e2); fs::remove(sess, e2); fs::remove(delt, e2);
            }
        }
        std::vector<uint64_t> seen_bases;
        for (auto& b : found_bases) {
            if (b.refcount > 0) {
                seen_bases.push_back(b.spec.base_id);
                if (b.spec.base_id >= next_base_id_) next_base_id_ = b.spec.base_id + 1;
                budget_.used += b.bytes;
                bases_.push_back(std::move(b));
            } else {
                std::error_code e2;
                fs::remove(b.file, e2);
            }
        }
        for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session/.delta without index, orphaned .base, leftover tmp)
            if (p.filename() == ".lock") continue;
            uint64_t serial = 0, bid = 0;
            const bool listed_conv = (p.extension() == ".meta" || p.extension() == ".session" || p.extension() == ".delta") &&
                                     serial_of(p, serial) && std::find(seen.begin(), seen.end(), serial) != seen.end();
            const bool listed_base = p.extension() == ".base" && base_id_of(p, bid) &&
                                     std::find(seen_bases.begin(), seen_bases.end(), bid) != seen_bases.end();
            if (!listed_conv && !listed_base) { std::error_code e2; fs::remove_all(p, e2); }
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.used = ++tick_;
            if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
            budget_.used += f.e.bytes;
            entries_.push_back(std::move(f.e));
        }
        trim_over_budget_locked(0);
        return entries_.size();
    }
    void drop_locked(size_t i) {
        const Entry doomed = std::move(entries_.at(i));
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
        std::error_code ec;
        std::filesystem::remove(meta_path(doomed.file), ec);
        std::filesystem::remove(doomed.file, ec);
        budget_.drop(doomed.bytes);
        if (doomed.is_delta) {
            const size_t bi = base_index_locked(doomed.base_id);
            if (bi != SIZE_MAX) {
                if (bases_[bi].refcount > 0) --bases_[bi].refcount;
                if (bases_[bi].refcount == 0 && bases_[bi].in_flight == 0) erase_base_locked(bi);
            }
        }
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    SpillNamespace ns_;
    SpillBudget budget_;
    std::vector<Entry> entries_;
    std::vector<BaseEntry> bases_;
    std::vector<PrefixHint> prefix_hints_;
    uint64_t next_serial_ = 1, next_base_id_ = 1, tick_ = 0;
    bool cow_delta_ = true;
    int64_t min_delta_prefix_tokens_ = 4096;
};

/// Collect compact deduplicated shared-prefix hints across parked RAM conversations (+ optional outgoing live/incoming)
/// so the background spill writer can immediately split newly spilled conversations sharing a common prefix.
inline std::vector<ConversationSpill::PrefixHint> spill_collect_prefix_hints(
    const ConversationCache& cache, const std::vector<int32_t>& live_ids,
    const std::vector<ConversationImageKey>& live_imgs, bool live_cvec,
#ifdef STRATA_WITH_LOOP
    uint64_t live_loop_key = 0,
#endif
    const SavedConversation* incoming = nullptr) {
    struct Stub {
        const std::vector<int32_t>* ids;
        const std::vector<ConversationImageKey>* imgs;
        bool cvec;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key;
#endif
    };
    std::vector<Stub> items;
    items.reserve(cache.size() + 2);
    for (size_t i = 0; i < cache.size(); ++i) {
        const auto& e = cache.entry_at(i);
        if (e.stage_images.empty() && !e.live.ids.empty()) {
#ifdef STRATA_WITH_LOOP
            items.push_back({&e.live.ids, &e.live.imgs, e.cvec, e.loop_key});
#else
            items.push_back({&e.live.ids, &e.live.imgs, e.cvec});
#endif
        }
    }
    if (!live_ids.empty()) {
#ifdef STRATA_WITH_LOOP
        items.push_back({&live_ids, &live_imgs, live_cvec, live_loop_key});
#else
        items.push_back({&live_ids, &live_imgs, live_cvec});
#endif
    }
    if (incoming != nullptr && incoming->stage_images.empty() && !incoming->live.ids.empty()) {
#ifdef STRATA_WITH_LOOP
        items.push_back({&incoming->live.ids, &incoming->live.imgs, incoming->cvec, incoming->loop_key});
#else
        items.push_back({&incoming->live.ids, &incoming->live.imgs, incoming->cvec});
#endif
    }
    std::vector<ConversationSpill::PrefixHint> out;
    auto common_of = [](const Stub& a, const Stub& b) -> size_t {
        if (a.cvec != b.cvec) return 0;
#ifdef STRATA_WITH_LOOP
        if (a.loop_key != b.loop_key) return 0;
#endif
        const size_t n = std::min(a.ids->size(), b.ids->size());
        size_t same = 0;
        while (same < n && (*a.ids)[same] == (*b.ids)[same]) ++same;
        size_t ja = 0, jb = 0;
        while (ja < a.imgs->size() && (*a.imgs)[ja].start < (int64_t) same &&
               jb < b.imgs->size() && (*b.imgs)[jb].start < (int64_t) same) {
            if ((*a.imgs)[ja] == (*b.imgs)[jb]) { ++ja; ++jb; continue; }
            const int64_t cut = std::min((*a.imgs)[ja].start, (*b.imgs)[jb].start);
            return (size_t) std::max<int64_t>(0, cut);
        }
        if (ja < a.imgs->size() && (*a.imgs)[ja].start < (int64_t) same)
            same = (size_t) std::max<int64_t>(0, (*a.imgs)[ja].start);
        if (jb < b.imgs->size() && (*b.imgs)[jb].start < (int64_t) same)
            same = (size_t) std::max<int64_t>(0, (*b.imgs)[jb].start);
        return same;
    };
    for (size_t i = 0; i < items.size(); ++i) {
        for (size_t j = i + 1; j < items.size(); ++j) {
            const size_t c = common_of(items[i], items[j]);
            if (c < 4) continue;
            bool dup = false;
            for (const auto& existing : out) {
                if (existing.cvec == items[i].cvec &&
#ifdef STRATA_WITH_LOOP
                    existing.loop_key == items[i].loop_key &&
#endif
                    existing.ids.size() == c &&
                    std::equal(existing.ids.begin(), existing.ids.end(), items[i].ids->begin())) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            ConversationSpill::PrefixHint h;
            h.ids.assign(items[i].ids->begin(), items[i].ids->begin() + (std::ptrdiff_t) c);
            for (const auto& im : *items[i].imgs)
                if (im.start < (int64_t) c) h.imgs.push_back(im);
            h.cvec = items[i].cvec;
#ifdef STRATA_WITH_LOOP
            h.loop_key = items[i].loop_key;
#endif
            out.push_back(std::move(h));
        }
    }
    return out;
}

/// Find a parked RAM conversation in `cache` matching `info.spec` (exact ids, imgs, cvec, loop_key, geometry,
/// per-layer KV layout, and exact `prefix_hash64[]`), populating `donor_view_out` with a zero-copy CoW view
/// (independent of `cache`'s internal deque) and returning the donor's serial (0 if no matching RAM donor).
inline uint64_t spill_find_ram_cow_donor(const ConversationCache& cache, const ConversationSpill::DeltaInfo& info,
                                         SavedConversation& donor_view_out) {
    donor_view_out = {};
    if (!info.is_delta || info.spec.base_tokens <= 0 || info.spec.layers.empty()) return 0;
    const auto& spec = info.spec;
    for (size_t i = cache.size(); i-- > 0;) {
        const SavedConversation& e = cache.entry_at(i);
        if (!e.stage_images.empty() || e.cvec != spec.cvec ||
            e.geometry != spec.geometry || e.layer_lo != spec.layer_lo || e.layer_hi != spec.layer_hi ||
            e.kv.size() != spec.layers.size() || (int64_t) e.live.ids.size() < spec.base_tokens)
            continue;
#ifdef STRATA_WITH_LOOP
        if (e.loop_key != spec.loop_key) continue;
#endif
        if (!std::equal(spec.prefix_ids.begin(), spec.prefix_ids.end(), e.live.ids.begin())) continue;
        size_t ia = 0, ib = 0;
        bool imgs_ok = true;
        while (ia < spec.prefix_imgs.size() && spec.prefix_imgs[ia].start < spec.base_tokens) {
            if (ib >= e.live.imgs.size() || e.live.imgs[ib].start >= spec.base_tokens ||
                !(spec.prefix_imgs[ia] == e.live.imgs[ib])) { imgs_ok = false; break; }
            ++ia; ++ib;
        }
        if (!imgs_ok || (ib < e.live.imgs.size() && e.live.imgs[ib].start < spec.base_tokens)) continue;
        bool layers_ok = true;
        for (size_t j = 0; j < e.kv.size(); ++j) {
            const auto& k = e.kv[j];
            const auto& d = spec.layers[j];
            const auto& keep = spec.keep_bytes[j];
            if (k.format != d.format || k.heads != d.heads || k.head_dim != d.head_dim ||
                k.page_size != d.page_size || k.idx_dim != d.idx_dim || k.cells < spec.base_tokens ||
                k.k.size() < keep[0] || k.v.size() < keep[1] || k.k_scale.size() < keep[2] ||
                k.v_scale.size() < keep[3] || k.pooled.size() < keep[4]) {
                layers_ok = false;
                break;
            }
            if (spill_hash_kv_prefix(k, keep) != spec.prefix_hash64[j]) {
                layers_ok = false;
                break;
            }
        }
        if (!layers_ok) continue;
        // Build an independent zero-copy CoW view immune to deque element shifts during evict_for_ram.
        SavedConversation view;
        view.geometry = e.geometry;
        view.layer_lo = e.layer_lo;
        view.layer_hi = e.layer_hi;
        view.cvec = e.cvec;
#ifdef STRATA_WITH_LOOP
        view.loop_key = e.loop_key;
#endif
        view.live.ids.assign(e.live.ids.begin(), e.live.ids.begin() + (std::ptrdiff_t) spec.base_tokens);
        for (const auto& im : e.live.imgs)
            if (im.start < spec.base_tokens) view.live.imgs.push_back(im);
        view.kv.reserve(e.kv.size());
        for (const auto& k : e.kv) view.kv.push_back(k.share_cow());
        donor_view_out = std::move(view);
        return cache.serial_at(i);
    }
    return 0;
}

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

}  // namespace strata::core
