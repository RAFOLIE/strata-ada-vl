#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unordered_map>
#include <optional>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#endif
#include "strata/core/conversation_spill.hpp"

// Format v1 stores integers and floats as this machine holds them in memory; it is defined as little-endian with
// IEEE-754 floats, so a build where that is not the memory layout is refused rather than writing another format.
static_assert(std::endian::native == std::endian::little, "session files (format v1) are little-endian only");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "session files (format v1) need IEEE-754 floats");

namespace strata::core {
namespace {
constexpr char kMagic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};
constexpr char kEnd[8] = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x01'};
constexpr uint32_t kVersion = 1;
constexpr size_t kHeader = 64, kTrailer = 16;

// Progress for a transfer: one report after every block that was handed to (or read from) the OS, whatever its size
// - the last, partial block included - so a small file reports too, and each report follows real movement.
class Ticker {
public:
    explicit Ticker(const SessionProgress& fn) : fn_(fn) {}
    void operator()(uint64_t done, uint64_t total) { if (fn_) fn_(done, total); }
private:
    SessionProgress fn_;
};

SessionError errno_kind(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return SessionError::storage;
        case ENOMEM: return SessionError::memory;
        default: return SessionError::io;
    }
}

constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t round1(uint64_t acc, uint64_t w) { return rotl(acc + w * P2, 31) * P1; }
uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// ---- file I/O in aligned 16 MiB blocks.  Linux: O_DIRECT when the filesystem takes it (no page cache, so a
// 1.2 GB session neither evicts other files nor is charged to the engine's memory cgroup), buffered I/O otherwise
// (tmpfs, a filesystem that refuses an aligned direct transfer, or STRATA_SESSION_BUFFERED=1).  Windows and other
// systems: ordinary buffered I/O, same blocks.
constexpr size_t kAlign = 4096, kBlock = 16u << 20;
#ifdef _WIN32
struct AlignedFree { void operator()(uint8_t* p) const { _aligned_free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(_aligned_malloc(kBlock, kAlign))); }
#else
struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, kBlock))); }
#endif

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * P1;
#ifdef _WIN32
    r ^= (uint64_t) _getpid() * P2;
#else
    r ^= (uint64_t) ::getpid() * P2;
#endif
    return r;
}

// The temporary name beside the destination: hidden (a leading dot, which the server never accepts as a session
// name), unique, and short enough for any filesystem whatever the destination's length.
std::string temp_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;   // whole UTF-8 chars
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

// a test's injected failure at `step`: its errno value (0 = none)
int injected(const std::function<int(const char*)>* fault, const char* step) {
    return fault && *fault ? (*fault)(step) : 0;
}

bool split_path(const std::string& path, std::string& dir, std::string& leaf, std::string& error) {
    const size_t cut = path.find_last_of(
#ifdef _WIN32
        "/\\"
#else
        "/"
#endif
    );
    dir = cut == std::string::npos ? std::string() : path.substr(0, cut == 0 ? 1 : cut);
    leaf = cut == std::string::npos ? path : path.substr(cut + 1);
    if (leaf.empty() || leaf == "." || leaf == "..") { error = "session file: " + path + " names no file"; return false; }
    return true;
}

#ifdef _WIN32
// paths reach the engine as UTF-8 (the server writes its commands as UTF-8); invalid UTF-8 is refused, not replaced
bool wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) INT_MAX) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

SessionError win_kind(DWORD code) {
    switch (code) {
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_FILE_TOO_LARGE: return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: return SessionError::memory;
        default: return SessionError::io;
    }
}

std::string last_error(DWORD code = GetLastError()) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "error " + std::to_string(code) : s;
}

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (CREATE_NEW: never an existing file or link)
    bool create_new(const std::wstring& path) {
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        return true;
    }
    // a session to restore: the name itself is opened, never what a link or reparse point there points to; it must be
    // an ordinary disk file with one name
    bool open_session(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { refused_ = true; error_ = "a link or reparse point, not a file"; return false; }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h_) != FILE_TYPE_DISK) {
            refused_ = true;
            error_ = "not a regular file";
            return false;
        }
        if (info.nNumberOfLinks != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(h_, &s)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        size = (uint64_t) s.QuadPart;
        return true;
    }
    bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
    bool direct() const { return false; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            DWORD w = 0;
            const DWORD want = (DWORD) std::min<size_t>(n, size_t(1) << 30);
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
            p += w; n -= w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        DWORD r = 0;
        if (!ReadFile(h_, p, (DWORD) std::min<size_t>(n, size_t(1) << 30), &r, nullptr)) {
            { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
            return -1;
        }
        return (long long) r;
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) offset;
        if (!SetFilePointerEx(h_, at, nullptr, FILE_BEGIN)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        while (n) {
            const long long r = read_some(p, n);
            if (r <= 0) { if (r == 0) error_ = "file ends early"; return false; }
            p += r; n -= (size_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) n;
        if (SetFilePointerEx(h_, at, nullptr, FILE_BEGIN) && SetEndOfFile(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool sync() {
        if (FlushFileBuffers(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        if (!ok) { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    SessionError kind_ = SessionError::io;
    bool refused_ = false;
    bool missing_ = false;
    std::string error_;
};

// Where the file is published.  MoveFileExW replaces an existing destination (std::rename does not on Windows); the
// replacement is a rename on one volume, but Windows promises no transaction on every filesystem.  A directory cannot
// be flushed on Windows: the file's data was flushed (FlushFileBuffers) before the move, and the move is write-through.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir, leaf;
        if (!split_path(path, dir, leaf, error)) return false;
        std::wstring wdir, wleaf;
        if (!wide(dir, wdir) || !wide(leaf, wleaf)) { error = "session file: the path is not valid UTF-8"; return false; }
        prefix_ = wdir.empty() ? std::wstring() : (wdir.back() == L'\\' || wdir.back() == L'/' ? wdir : wdir + L"\\");
        final_ = prefix_ + wleaf;
        leaf_ = leaf;
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::wstring name;
            wide(temp_name(leaf_), name);
            temp_ = prefix_ + name;
            if (f.create_new(temp_)) { own_ = true; return true; }
            if (GetLastError() != ERROR_FILE_EXISTS && GetLastError() != ERROR_ALREADY_EXISTS) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool, SessionStatus& st, const std::function<int(const char*)>* fault) {
        if (const int e = injected(fault, "rename")) { error = std::strerror(e); st.error = errno_kind(e); return false; }
        if (MoveFileExW(temp_.c_str(), final_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            own_ = false;
            st.published = true;
            // Windows has no folder flush; a test can still make this step fail after the move
            if (const int e = injected(fault, "dir_flush")) {
                error = std::string("flushing the directory: ") + std::strerror(e);
                st.error = errno_kind(e);
                return false;
            }
            return true;
        }
        const DWORD c = GetLastError();
        st.error = win_kind(c);
        error = last_error(c);
        return false;
    }
    SessionError kind() const { return SessionError::io; }
    ~Publisher() { if (own_) DeleteFileW(temp_.c_str()); }   // only the temporary file this call created
private:
    std::wstring prefix_, final_, temp_;
    std::string leaf_;
    bool own_ = false;
};

bool free_space(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!wide(session_free_space_dir(path, true), w)) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.empty() ? nullptr : w.c_str(), &avail, nullptr, nullptr)) return false;
    out = avail.QuadPart;
    return true;
}
#else
#ifndef O_DIRECT
#define O_DIRECT 0            // not offered by this system: buffered I/O
#endif

bool buffered_forced() {
    const char* e = std::getenv("STRATA_SESSION_BUFFERED");
    return e != nullptr && e[0] == '1';
}

static_assert(sizeof(off_t) >= 8, "session files need 64-bit file offsets (large-file support)");

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (O_CREAT|O_EXCL: never an existing file or link), readable by its owner only
    bool create_new(int dirfd, const std::string& name) {
        fd_ = ::openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        try_direct();
        return true;
    }
    // a session to restore: the name itself is opened, never what a symbolic link there points to; it must be a
    // regular file with one name (no hard link to a file elsewhere).  Checked on the opened descriptor.
    bool open_session(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);   // NONBLOCK: a FIFO cannot hang
        if (fd_ < 0) {
            refused_ = errno == ELOOP;
            kind_ = errno_kind(errno);
            error_ = errno == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(errno));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { refused_ = true; error_ = "not a regular file"; return false; }
        if (st.st_nlink != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size = (uint64_t) st.st_size;
        try_direct();
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { missing_ = errno == ENOENT; kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { error_ = "not a regular file"; return false; }
        size = (uint64_t) st.st_size;
        return true;
    }
    bool is_open() const { return fd_ >= 0; }
    bool direct() const { return direct_; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            // a filesystem that took O_DIRECT at open but refuses this transfer: nothing was written, go buffered
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) { kind_ = w < 0 ? errno_kind(errno) : SessionError::io; error_ = w < 0 ? std::strerror(errno) : "short write"; return false; }
            p += w; n -= (size_t) w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (r < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
            return (long long) r;
        }
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        while (n) {
            const ssize_t r = ::pread(fd_, p, n, (off_t) offset);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { kind_ = r < 0 ? errno_kind(errno) : SessionError::io; error_ = r < 0 ? std::strerror(errno) : "file ends early"; return false; }
            p += r; n -= (size_t) r; offset += (uint64_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        if (::ftruncate(fd_, (off_t) n) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool sync() {
        if (::fsync(fd_) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        if (!ok) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
        fd_ = -1;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    // O_DIRECT is switched on the open descriptor: a filesystem that refuses it (EINVAL, e.g. tmpfs) keeps buffered
    // I/O, and the file is never opened twice
    void try_direct() {
        if (O_DIRECT == 0 || buffered_forced()) return;
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }
    bool leave_direct() {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }
    int fd_ = -1;
    bool direct_ = false, missing_ = false, refused_ = false;
    SessionError kind_ = SessionError::io;
    std::string error_;
};

// The destination directory is opened once; the temporary file is created in it exclusively, renamed over the
// final name in the same directory (a symbolic link at the final name is replaced, never written through), and the
// directory is flushed after the rename so the new name survives a power loss.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir;
        if (!split_path(path, dir, leaf_, error)) return false;
        dirfd_ = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd_ < 0) {
            kind_ = errno_kind(errno);
            error = "session file: cannot open the directory of " + path + ": " + std::strerror(errno);
            return false;
        }
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            temp_ = temp_name(leaf_);
            if (f.create_new(dirfd_, temp_)) { own_ = true; return true; }
            if (errno != EEXIST) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool durable, SessionStatus& st, const std::function<int(const char*)>* fault) {
        int e = injected(fault, "rename");
        if (e || ::renameat(dirfd_, temp_.c_str(), dirfd_, leaf_.c_str()) != 0) {
            if (!e) e = errno;
            error = std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        own_ = false;
        st.published = true;   // the new file is at its name now: a failure below cannot bring the old one back
        if (!durable) return true;
        e = injected(fault, "dir_flush");
        if (!e && ::fsync(dirfd_) != 0) e = errno;
        if (e == EINVAL) { st.dir_flush_unsupported = true; return true; }   // this filesystem cannot flush a folder
        if (e) {
            error = std::string("flushing the directory: ") + std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        return true;
    }
    SessionError kind() const { return kind_; }
    ~Publisher() {
        if (own_) ::unlinkat(dirfd_, temp_.c_str(), 0);   // only the temporary file this call created
        if (dirfd_ >= 0) ::close(dirfd_);
    }
private:
    int dirfd_ = -1;
    std::string leaf_, temp_;
    bool own_ = false;
    SessionError kind_ = SessionError::io;
};

bool free_space(const std::string& path, uint64_t& out) {
    struct statvfs s {};
    if (::statvfs(session_free_space_dir(path, false).c_str(), &s) != 0) return false;
    out = (uint64_t) s.f_bavail * (uint64_t) s.f_frsize;
    return true;
}
#endif

class FileSink {
public:
    explicit FileSink(RawFile& f) : buf_(aligned_block()), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the write buffer";
        return fault_ ? fault_msg_ : f_.error();
    }
    SessionError kind() const { return buf_ ? (fault_ ? fault_kind_ : f_.kind()) : SessionError::memory; }
    // room in the block for in-place production (avoids a staging copy)
    uint8_t* span(size_t& room) { room = kBlock - used_; return buf_.get() + used_; }
    bool commit(size_t n) { used_ += n; total_ += n; return used_ < kBlock || drain(); }
    bool write(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            size_t room = 0;
            uint8_t* d = span(room);
            const size_t c = std::min(room, n);
            std::memcpy(d, s, c);
            if (!commit(c)) return false;
            s += c; n -= c;
        }
        return true;
    }
    // last block padded to the alignment for direct I/O, then the file cut back to its exact size and flushed
    bool finish(bool durable) {
        if (!f_.is_open()) return false;
        if (fault_) { f_.close(); return false; }
        const size_t padded = f_.direct() ? (used_ + kAlign - 1) / kAlign * kAlign : used_;
        std::memset(buf_.get() + used_, 0, padded - used_);
        bool ok = f_.write_all(buf_.get(), padded);
        if (ok && used_ && progress) (*progress)(total_, expected);   // the last, partial block
        ok = ok && (padded == used_ || f_.truncate(total_));
        if (ok && durable && phase) phase("flush", total_);
        if (ok && durable && flush_fault) { fail_with(flush_fault); ok = false; }
        ok = ok && (!durable || f_.sync());
        ok = f_.close() && ok;
        return ok;
    }
    std::optional<Ticker> progress;
    SessionPhase phase;
    uint64_t expected = 0;
    int write_fault = 0, flush_fault = 0;   // tests: errno values injected at the first block write / the file flush
private:
    void fail_with(int e) { fault_ = true; fault_kind_ = errno_kind(e); fault_msg_ = std::strerror(e); }
    bool drain() {
        if (write_fault) { fail_with(write_fault); return false; }
        if (!f_.write_all(buf_.get(), used_)) return false;
        used_ = 0;
        if (progress) (*progress)(total_, expected);
        return true;
    }
    Aligned buf_;
    RawFile& f_;
    bool fault_ = false;
    SessionError fault_kind_ = SessionError::io;
    std::string fault_msg_;
    size_t used_ = 0;
    uint64_t total_ = 0;
};

class FileSource {
public:
    explicit FileSource(RawFile& f) : buf_(aligned_block()), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const { return buf_ ? f_.error() : std::string("out of memory for the read buffer"); }
    SessionError kind() const { return buf_ ? f_.kind() : SessionError::memory; }
    bool read(void* p, size_t n) {
        uint8_t* d = static_cast<uint8_t*>(p);
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            std::memcpy(d, buf_.get() + at_, c);
            at_ += c; d += c; n -= c;
        }
        return true;
    }
    std::optional<Ticker> progress;
    uint64_t expected = 0;
private:
    bool fill() {
        at_ = have_ = 0;
        while (have_ < kBlock) {
            const long long r = f_.read_some(buf_.get() + have_, kBlock - have_);
            if (r < 0) return false;
            if (r == 0) break;
            have_ += (size_t) r;
            if (f_.direct() && have_ % kAlign) break;   // short aligned read: end of file
        }
        const uint64_t before = total_;
        total_ += have_;
        if (progress && total_ > before) (*progress)(total_, expected);
        return have_ > 0;
    }
    Aligned buf_;
    RawFile& f_;
    size_t at_ = 0, have_ = 0;
    uint64_t total_ = 0;
};

// ---- serialization: the same walk counts (f == nullptr) and writes
struct Out {
    FileSink* f = nullptr;
    SessionHasher* hash = nullptr;
    uint64_t n = 0;
    bool ok = true, overflow = false;
    void count(uint64_t c) {
        if (c > UINT64_MAX - n) { overflow = true; ok = false; return; }
        n += c;
    }
    void raw(const void* p, size_t c) {
        count(c);
        if (!f || !ok || !c) return;
        if (hash) hash->update(p, c);
        ok = f->write(p, c);
    }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    template<class T> void vec(const std::vector<T>& v) { u64(v.size()); raw(v.data(), v.size() * sizeof(T)); }
    void buffer(const ConversationBuffer& b) {
        u64(b.size());
        b.visit(0, b.size(), [&](const uint8_t* p, size_t c, size_t) { raw(p, c); return ok; });
    }
    // a K/V part pulled from its owner straight into the file block (sizing pass: counted, never read)
    void source(const SessionKvSource& s, size_t part) {
        const size_t size = s.sizes[part];
        u64(size);
        if (!f) { count(size); return; }
        for (size_t at = 0; at < size && ok;) {
            size_t room = 0;
            uint8_t* d = f->span(room);
            const size_t c = std::min(room, size - at);
            if (!s.read || !s.read(part, at, d, c)) {
                ok = false;
                read_failed = true;
                if (s.error) read_error = s.error();
                return;
            }
            if (hash) hash->update(d, c);
            count(c);
            ok = ok && f->commit(c);
            at += c;
        }
    }
    bool read_failed = false;
    std::string read_error;
};

void put_kv_header(Out& o, int format, int64_t cells, int64_t heads, int64_t head_dim, int64_t page_size,
                   int64_t pooled_rows, int64_t idx_dim) {
    for (int64_t v : {int64_t(format), cells, heads, head_dim, page_size, pooled_rows, idx_dim}) o.i64(v);
}

void put_checkpoint(Out& o, const ConversationCheckpoint& c) {
    o.vec(c.ids);
    o.u64(c.imgs.size());
    for (const auto& k : c.imgs) { o.i64(k.start); o.u64(k.hash); }
    o.vec(c.gdn); o.vec(c.ple); o.vec(c.tails); o.vec(c.dead); o.vec(c.block_pos);
    o.u64(c.used);
}

constexpr uint64_t kSgfSnapMagic = 0x534746534E415031ull;   // "SGFSNAP1"
constexpr uint64_t kMaxSgfLayerRawBytes = uint64_t(128) << 20;

bool has_any_sgf(const SavedConversation& s) {
    if (s.live.sgf.valid()) return true;
    for (const auto& c : s.checkpoints) if (c.sgf.valid()) return true;
    return false;
}

void put_sgf_snapshot(Out& o, const SgfSessionSnapshot& snap) {
    o.i64(snap.logical_pos);
    o.u64(snap.layers.size());
    for (const auto& ls : snap.layers) {
        o.i64(ls.host_n_anchor);
        o.i64(ls.host_n_gist);
        o.i64(ls.host_n_recalled);
        o.i64(ls.host_n_window);
        o.i64(ls.host_total_seen);
        o.i64(ls.host_merges);
        o.i64(ls.host_absorbs);
        o.u64(ls.expected_dev_bytes);
        o.vec(ls.raw_bytes);
    }
}

void put_sgf_extension(Out& o, const SavedConversation& s) {
    o.u64(kSgfSnapMagic);
    put_sgf_snapshot(o, s.live.sgf);
    o.u64(s.checkpoints.size());
    for (const auto& c : s.checkpoints) put_sgf_snapshot(o, c.sgf);
}

void put_payload(Out& o, const SavedConversation& s, const std::vector<SessionKvSource>* sources = nullptr) {
    for (int64_t g : s.geometry) o.i64(g);
    o.i64(s.layer_lo); o.i64(s.layer_hi); o.u64(s.cvec ? 1 : 0);
    put_checkpoint(o, s.live);
    o.u64(s.checkpoints.size());
    for (const auto& c : s.checkpoints) put_checkpoint(o, c);
#ifdef STRATA_WITH_LOOP
    constexpr uint64_t kLoopKeyMagic = 0x4c4f4f504b455931ull;   // "LOOPKEY1"
#endif
    if (sources) {
        o.u64(sources->size());
        for (const auto& k : *sources) {
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            for (size_t part = 0; part < 5; ++part) o.source(k, part);
        }
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
        if (has_any_sgf(s)) put_sgf_extension(o, s);
        return;
    }
    o.u64(s.kv.size());
    for (const auto& k : s.kv) {
        put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        o.buffer(k.k); o.buffer(k.v); o.buffer(k.k_scale); o.buffer(k.v_scale); o.buffer(k.pooled);
    }
#ifdef STRATA_WITH_LOOP
    if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
    if (has_any_sgf(s)) put_sgf_extension(o, s);
}

// ---- parsing: every count is checked against the bytes left and the caller's limits before anything is allocated
struct In {
    FileSource* f;
    SessionHasher hash;
    uint64_t left;
    std::string& error;
    const SessionReadLimits& limits;
    SessionError kind = SessionError::invalid;
    size_t kv_layer = 0;
    bool fail(const std::string& m) { if (error.empty()) error = "session file: " + m; return false; }
    bool raw(void* p, size_t c) {
        if (c > left) return fail("payload ends early");
        if (c && !f->read(p, c)) { kind = f->kind(); return fail("read error: " + f->error()); }
        hash.update(p, c);
        left -= c;
        return true;
    }
    bool u64(uint64_t& v) { return raw(&v, 8); }
    bool i64(int64_t& v) { return raw(&v, 8); }
    // `elem`: the fewest file bytes one element takes; `limit`: the most elements the caller accepts
    bool count(uint64_t& n, size_t elem, uint64_t limit = UINT64_MAX) {
        if (!u64(n)) return false;
        if (elem && n > left / elem) return fail("element count exceeds the payload");
        if (n > limit) return fail("element count " + std::to_string(n) + " exceeds this engine's limit " +
                                   std::to_string(limit));
        if (n > (uint64_t) std::numeric_limits<size_t>::max() / (elem ? elem : 1)) return fail("element count too large");
        return true;
    }
    template<class T> bool vec(std::vector<T>& v, uint64_t limit = UINT64_MAX) {
        uint64_t n = 0;
        if (!count(n, sizeof(T), limit)) return false;
        v.resize((size_t) n);
        return raw(v.data(), (size_t) n * sizeof(T));
    }
    bool buffer(ConversationBuffer& b, size_t part) {
        uint64_t n = 0;
        const uint64_t limit = kv_layer < limits.max_kv_bytes.size() ? limits.max_kv_bytes[kv_layer][part] : UINT64_MAX;
        if (!count(n, 1, limit)) return false;
        b = {};
        b.resize_for_overwrite((size_t) n);
        return b.visit(0, b.size(), [&](uint8_t* p, size_t c, size_t) { return raw(p, c); });
    }
};

bool get_checkpoint(In& in, ConversationCheckpoint& c) {
    if (!in.vec(c.ids, in.limits.max_tokens)) return false;
    uint64_t n = 0;
    if (!in.count(n, 16, in.limits.max_tokens)) return false;
    c.imgs.resize((size_t) n);
    for (auto& k : c.imgs) if (!in.i64(k.start) || !in.u64(k.hash)) return false;
    const auto& m = in.limits.max_state_bytes;   // byte arrays: element and byte counts are the same
    return in.vec(c.gdn, m[0]) && in.vec(c.ple, m[1]) && in.vec(c.tails, m[2]) && in.vec(c.dead, m[3]) &&
           in.vec(c.block_pos, m[4]) && in.u64(c.used);
}

bool get_sgf_snapshot(In& in, SgfSessionSnapshot& snap) {
    snap = {};
    if (!in.i64(snap.logical_pos)) return false;
    uint64_t n_layers = 0;
    const uint64_t layer_cap = std::min(in.limits.max_sgf_layers, in.limits.max_kv_layers);
    const uint64_t raw_cap = std::min(in.limits.max_sgf_layer_bytes, kMaxSgfLayerRawBytes);
    // Each SgfLayerSnapshot encodes 8 * 8-byte scalars + 8-byte raw_bytes count = 72 bytes minimum.
    if (!in.count(n_layers, 72, layer_cap)) return false;
    snap.layers.resize((size_t) n_layers);
    for (auto& ls : snap.layers) {
        int64_t n_anchor = 0, n_gist = 0, n_recalled = 0, n_window = 0, absorbs = 0;
        if (!in.i64(n_anchor) || !in.i64(n_gist) || !in.i64(n_recalled) || !in.i64(n_window) ||
            !in.i64(ls.host_total_seen) || !in.i64(ls.host_merges) || !in.i64(absorbs) ||
            !in.u64(ls.expected_dev_bytes))
            return false;
        if (n_anchor < INT32_MIN || n_anchor > INT32_MAX ||
            n_gist < INT32_MIN || n_gist > INT32_MAX ||
            n_recalled < INT32_MIN || n_recalled > INT32_MAX ||
            n_window < INT32_MIN || n_window > INT32_MAX ||
            absorbs < INT32_MIN || absorbs > INT32_MAX)
            return in.fail("invalid SGF layer snapshot counters");
        ls.host_n_anchor = (int32_t) n_anchor;
        ls.host_n_gist = (int32_t) n_gist;
        ls.host_n_recalled = (int32_t) n_recalled;
        ls.host_n_window = (int32_t) n_window;
        ls.host_absorbs = (int32_t) absorbs;
        if (!in.vec(ls.raw_bytes, raw_cap)) return false;
    }
    return true;
}

bool get_sgf_extension(In& in, SavedConversation& s) {
    if (!get_sgf_snapshot(in, s.live.sgf)) return false;
    uint64_t n_ckpts = 0;
    if (!in.u64(n_ckpts)) return false;
    if (n_ckpts != s.checkpoints.size())
        return in.fail("SGF extension checkpoint count disagrees with payload");
    for (auto& c : s.checkpoints) {
        if (!get_sgf_snapshot(in, c.sgf)) return false;
    }
    return true;
}

bool get_payload(In& in, SavedConversation& s) {
    for (auto& g : s.geometry) if (!in.i64(g)) return false;
    // checked before any state array is read: a file of another geometry allocates nothing
    if (in.limits.geometry && *in.limits.geometry != s.geometry)
        return in.fail("saved with another model geometry than this runtime's");
    uint64_t cvec = 0;
    if (!in.i64(s.layer_lo) || !in.i64(s.layer_hi) || !in.u64(cvec)) return false;
    if (in.limits.layer_range &&
        (in.limits.layer_range->first != s.layer_lo || in.limits.layer_range->second != s.layer_hi))
        return in.fail("saved with another layer range than this runtime's");
    if (cvec > 1) return in.fail("invalid cvec flag");
    s.cvec = cvec == 1;
    if (!get_checkpoint(in, s.live)) return false;
    uint64_t n = 0;
    // a checkpoint is at least 8 counts + used = 72 bytes; a K/V layer at least 7 + 5 = 96
    if (!in.count(n, 72, in.limits.max_checkpoints)) return false;
    s.checkpoints.resize((size_t) n);
    for (auto& c : s.checkpoints) if (!get_checkpoint(in, c)) return false;
    if (!in.count(n, 96, in.limits.max_kv_layers)) return false;
    s.kv.resize((size_t) n);
    for (auto& k : s.kv) {
        in.kv_layer = (size_t) (&k - s.kv.data());
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(k.cells) || !in.i64(k.heads) || !in.i64(k.head_dim) ||
            !in.i64(k.page_size) || !in.i64(k.pooled_rows) || !in.i64(k.idx_dim)) return false;
        if (format < INT32_MIN || format > INT32_MAX) return in.fail("invalid K/V format");
        k.format = (int) format;
        if (!in.buffer(k.k, 0) || !in.buffer(k.v, 1) || !in.buffer(k.k_scale, 2) || !in.buffer(k.v_scale, 3) ||
            !in.buffer(k.pooled, 4)) return false;
    }
#ifdef STRATA_WITH_LOOP
    s.loop_key = 0;
    bool saw_loop = false;
#endif
    bool saw_sgf = false;
    while (in.left > 0) {
        uint64_t magic = 0;
        if (!in.u64(magic)) return false;
#ifdef STRATA_WITH_LOOP
        if (magic == 0x4c4f4f504b455931ull && !saw_loop) {
            saw_loop = true;
            if (!in.u64(s.loop_key)) return false;
            continue;
        }
#endif
        if (magic == kSgfSnapMagic && !saw_sgf) {
            saw_sgf = true;
            if (!get_sgf_extension(in, s)) return false;
            continue;
        }
        return in.fail("invalid trailing payload bytes");
    }
    return true;
}

bool has_stage_parts(const SavedConversation& s) {
    if (!s.live.stage_parts.empty()) return true;
    for (const auto& c : s.checkpoints) if (!c.stage_parts.empty()) return true;
    return false;
}

// header v1, little-endian: magic[8] version:u32 header_size:u32 model:u64 config:u64 payload:u64 reserved:u64[2]
// header_hash:u64 (session_hash64 of bytes 0..55, seed 0)
void header_bytes(uint8_t* h, const SessionFileIdentity& id, uint64_t payload) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, kMagic, 8);
    const uint32_t version = kVersion, size = kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}
} // namespace

SessionHasher::SessionHasher(uint64_t seed)
    : lane_{seed + P1 + P2, seed + P2, seed, seed - P1}, pending_{} {}

void SessionHasher::block(const uint8_t* p) {
    for (int i = 0; i < 4; ++i) lane_[i] = round1(lane_[i], load64(p + 8 * i));
}

void SessionHasher::update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    if (npending_) {
        const size_t take = std::min(n, sizeof pending_ - npending_);
        std::memcpy(pending_ + npending_, p, take);
        npending_ += take; p += take; n -= take;
        if (npending_ < sizeof pending_) return;
        block(pending_);
        npending_ = 0;
    }
    for (; n >= 32; p += 32, n -= 32) block(p);
    if (n) std::memcpy(pending_, p, n);
    npending_ = n;
}

uint64_t SessionHasher::digest() const {
    uint64_t h = rotl(lane_[0], 1) + rotl(lane_[1], 7) + rotl(lane_[2], 12) + rotl(lane_[3], 18);
    for (uint64_t l : lane_) { h ^= round1(0, l); h = h * P1 + P4; }
    h += total_;
    size_t i = 0;
    for (; i + 8 <= npending_; i += 8) { h ^= round1(0, load64(pending_ + i)); h = rotl(h, 27) * P1 + P4; }
    for (; i < npending_; ++i) { h ^= pending_[i] * P5; h = rotl(h, 11) * P1; }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

uint64_t session_hash64(const void* data, size_t n, uint64_t seed) {
    SessionHasher h(seed);
    h.update(data, n);
    return h.digest();
}

void SessionIdentityBuilder::field(const std::string& tag, uint8_t type, const void* data, uint64_t n) {
    const uint64_t tn = tag.size();
    hash_.update(&tn, 8);
    hash_.update(tag.data(), tag.size());
    hash_.update(&type, 1);
    hash_.update(&n, 8);
    if (n) hash_.update(data, (size_t) n);
}
void SessionIdentityBuilder::str(const std::string& tag, const std::string& v) { field(tag, 's', v.data(), v.size()); }
void SessionIdentityBuilder::i64(const std::string& tag, int64_t v) { field(tag, 'i', &v, 8); }
void SessionIdentityBuilder::u64(const std::string& tag, uint64_t v) { field(tag, 'u', &v, 8); }
void SessionIdentityBuilder::f64(const std::string& tag, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    field(tag, 'f', &bits, 8);
}
void SessionIdentityBuilder::bytes(const std::string& tag, const void* data, size_t n) { field(tag, 'b', data, n); }

uint64_t session_config_fingerprint(const SessionConfig& c) {
    SessionIdentityBuilder b(0x434f4e4649473031ull);   // "CONFIG01"
    b.str("engine", c.engine_version);
    b.str("backend", c.backend);
    b.str("kv", c.kv);
    b.i64("max_context", c.max_context);
    b.i64("kv_resident", c.kv_resident);
    b.i64("mtp_window", c.mtp_window);
    b.i64("kv_rot", c.kv_rot ? 1 : 0);
    b.i64("rope.type", c.rope.type);
    b.f64("rope.freq_base", c.rope.freq_base);
    b.f64("rope.factor", c.rope.factor);
    b.f64("rope.freq_scale", c.rope.freq_scale);
    b.f64("rope.orig_ctx", c.rope.orig_ctx);
    b.f64("rope.ext_factor", c.rope.ext_factor);
    b.f64("rope.attn_factor", c.rope.attn_factor);
    b.f64("rope.beta_fast", c.rope.beta_fast);
    b.f64("rope.beta_slow", c.rope.beta_slow);
    b.u64("cvec", c.cvec);
    b.u64("switches", c.switches.size());
    for (const auto& [name, value] : c.switches) b.i64("switch." + name, value);
    return b.digest();
}

const char* session_error_name(SessionError e) {
    switch (e) {
        case SessionError::none: return "none";
        case SessionError::invalid: return "invalid";
        case SessionError::storage: return "storage";
        case SessionError::memory: return "memory";
        case SessionError::io: return "io";
    }
    return "io";
}

std::string session_free_space_dir(const std::string& path, bool windows_rules) {
    if (!windows_rules) {
        const size_t cut = path.find_last_of('/');
        if (cut == std::string::npos) return ".";
        return path.substr(0, cut == 0 ? 1 : cut);
    }
    std::string p = path;
    for (char& c : p) if (c == '/') c = '\\';
    const size_t cut = p.find_last_of('\\');
    if (cut == std::string::npos) {
        // "C:chat.bin" (drive-relative): the drive root answers for the same volume
        if (p.size() >= 2 && p[1] == ':') return p.substr(0, 2) + "\\";
        return std::string();   // the current folder
    }
    return p.substr(0, cut + 1);   // with its trailing backslash: "\\server\share\dir\", "C:\"
}

std::vector<SessionModelFile> session_model_inputs(const SessionInputs& in) {
    std::vector<SessionModelFile> f;
    for (size_t i = 0; i < in.native_shards.size(); ++i) f.push_back({"native shard " + std::to_string(i), in.native_shards[i]});
    for (size_t i = 0; i < in.native_dense.size(); ++i) f.push_back({"native dense " + std::to_string(i), in.native_dense[i]});
    for (size_t i = 0; i < in.native_head.size(); ++i) f.push_back({"native head " + std::to_string(i), in.native_head[i]});
    if (!in.embedding.empty()) f.push_back({"embedding", in.embedding});
    if (!in.ple.empty()) f.push_back({"ple", in.ple});
    // the drafter's files come from session_mtp_pack_files below, resolved like the loaders resolve them;
    // nothing is listed here (a directory without dense.bin is an rt directory, not a missing pack file)
    if (!in.pack.empty()) f.push_back({"pack native_experts.txt", in.pack + "/native_experts.txt", true});
    for (const auto& [role, path] : in.experts) f.push_back({role, path});
    return f;
}

std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab,
                                                     const std::string& mtp_gguf) {
    std::vector<SessionModelFile> f;
    if (mtp.empty()) return f;   // no drafter loaded (--draft-fallback none clears --mtp): nothing to hash
    std::error_code ec;
    if (!draft_vocab.empty()) f.push_back({"mtp draft_vocab", draft_vocab});   // --mtp-draft-vocab FILE, always the given file
    if (std::filesystem::is_regular_file(mtp, ec)) {   // --mtp names the drafter's GGUF itself: that is the whole drafter.
        f.insert(f.begin(), {"mtp gguf", mtp});
        // its draft-head subset sits in the rt folder beside it (window.cpp reads <gguf dir>/rt/draft_vocab.bin)
        if (draft_vocab.empty()) {
            const std::string beside = (std::filesystem::path(mtp).parent_path() / "rt" / "draft_vocab.bin").string();
            if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
        }
        return f;
    }
    // a directory.  The CUDA/HIP loader (mtp.cpp) reads dense.txt + dense.bin + experts.bin from it; when those are
    // absent it is an rt directory (tools/mtp_rt.py, draft_vocab.bin only) and the Metal engine (window.cpp) opens the
    // GGUF beside it instead - STRATA_METAL_MTP_GGUF, else <parent>/mtp-q2_0.gguf.  Hash what is opened, nothing else.
    const bool pack_dir = std::filesystem::is_regular_file(mtp + "/dense.bin", ec) ||
                          std::filesystem::is_regular_file(mtp + "/experts.bin", ec);
    if (pack_dir) {
        f.push_back({"mtp dense.txt", mtp + "/dense.txt"});
        if (std::filesystem::is_regular_file(mtp + "/dense.bin", ec)) f.push_back({"mtp dense.bin", mtp + "/dense.bin"});
        if (std::filesystem::is_regular_file(mtp + "/experts.bin", ec)) f.push_back({"mtp experts.bin", mtp + "/experts.bin"});
        // the pack folder's own subset, when it has one
        if (draft_vocab.empty() && std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
            f.push_back({"mtp draft_vocab.bin", mtp + "/draft_vocab.bin"});
        return f;
    }
    if (mtp_gguf.empty() && !std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
        return f;   // neither a pack folder nor an rt folder: nothing is opened, and a name that resolves to no
                    // drafter must not kill the fingerprint either
    std::string gguf = mtp_gguf;
    if (gguf.empty()) {   // the same path window.cpp resolves: strip trailing slashes, cut at the last '/'
        std::string d = mtp;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
#if defined(_WIN32)
        const size_t w = d.rfind('\\');
        gguf = (w == std::string::npos ? std::string(".") : d.substr(0, w)) + "\\mtp-q2_0.gguf";
        if (s != std::string::npos && (w == std::string::npos || s > w))
            gguf = d.substr(0, s) + "/mtp-q2_0.gguf";
#else
        gguf = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
#endif
    }
    f.push_back({"mtp gguf", gguf});
    // an rt directory: window.cpp reads the draft head's subset from <gguf dir>/rt/draft_vocab.bin beside the
    // GGUF it opened (its own default when that is absent hashes as nothing); a --mtp-draft-vocab FILE above wins.
    if (draft_vocab.empty()) {
        const std::string beside = (std::filesystem::path(gguf).parent_path() / "rt" / "draft_vocab.bin").string();
        if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
    }
    return f;
}

bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat) {
    SessionIdentityBuilder h(0x5354524154414d44ull);
    std::vector<uint8_t> buf(1u << 20);
    // a file in several roles is read once; its sample enters the fingerprint under every role
    std::unordered_map<std::string, std::pair<bool, uint64_t>> seen;   // path -> (present, sample digest)
    h.u64("files", files.size());
    for (const auto& file : files) {
        auto it = seen.find(file.path);
        if (it == seen.end()) {
            RawFile f;
            uint64_t size = 0;
            std::pair<bool, uint64_t> d{false, 0};
            if (!f.open_model(file.path, size)) {
                if (!(file.optional && f.missing())) {
                    error = "session fingerprint: " + file.role + " " + file.path + ": " + f.error();
                    return false;
                }
            } else {
                SessionIdentityBuilder one(0x46494c4553414d50ull);   // "FILESAMP"
                one.u64("size", size);
                const uint64_t head = std::min<uint64_t>(size, buf.size());
                if (!f.read_at(0, buf.data(), (size_t) head)) {
                    error = "session fingerprint: reading " + file.path + ": " + f.error();
                    return false;
                }
                one.bytes("head", buf.data(), (size_t) head);
                if (size > buf.size()) {
                    const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
                    if (!f.read_at(size - tail, buf.data(), (size_t) tail)) {
                        error = "session fingerprint: reading " + file.path + ": " + f.error();
                        return false;
                    }
                    one.bytes("tail", buf.data(), (size_t) tail);
                }
                d = {true, one.digest()};
            }
            it = seen.emplace(file.path, d).first;
            if (beat) beat();
        }
        if (!it->second.first) {
            if (!file.optional) { error = "session fingerprint: " + file.role + " " + file.path + " is missing"; return false; }
            h.str("absent", file.role);
            continue;
        }
        h.str("role", file.role);
        h.u64("sample", it->second.second);
    }
    fingerprint = h.digest();
    return true;
}

namespace {
uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return a && b > UINT64_MAX / a ? UINT64_MAX : a * b; }
} // namespace

uint64_t session_read_max_file_bytes(const SessionReadLimits& l) {
    const uint64_t open = UINT64_MAX;
    if (l.max_tokens == open || l.max_checkpoints == open || l.max_kv_layers == open) return l.max_file_bytes;
    for (uint64_t b : l.max_state_bytes) if (b == open) return l.max_file_bytes;
    if (l.max_kv_bytes.size() < l.max_kv_layers) return l.max_file_bytes;
    // one checkpoint: ids (8 + 4 per token), images (8 + 16 per image), five state arrays (8 + bytes), used (8)
    uint64_t cp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));
    for (uint64_t b : l.max_state_bytes) cp = sat_add(cp, sat_add(8, b));
    cp = sat_add(cp, 8);
    uint64_t n = kHeader + kTrailer + 18 * 8 + 3 * 8;             // geometry, layer range, cvec
    n = sat_add(n, cp);                                            // live
    n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, cp)));    // checkpoints
    n = sat_add(n, 8);
    for (uint64_t i = 0; i < l.max_kv_layers; ++i) {
        n = sat_add(n, 7 * 8);
        for (uint64_t b : l.max_kv_bytes[(size_t) i]) n = sat_add(n, sat_add(8, b));
    }
#ifdef STRATA_WITH_LOOP
    n = sat_add(n, 16);
#endif
    if (l.max_sgf_layers != open && l.max_sgf_layers > 0) {
        const uint64_t raw_cap = std::min(l.max_sgf_layer_bytes, kMaxSgfLayerRawBytes);
        const uint64_t per_layer = sat_add(72, raw_cap);
        const uint64_t per_snap = sat_add(16, sat_mul(l.max_sgf_layers, per_layer));
        const uint64_t snaps = sat_add(1, l.max_checkpoints);
        n = sat_add(n, sat_add(16, sat_mul(snaps, per_snap)));
    }
    return std::min(n, l.max_file_bytes);
}

uint64_t session_read_peak_bytes(uint64_t file_bytes) {
    const uint64_t segments = file_bytes / kBlock + 1;
    // the parsed image (about the payload), the read buffer, a page per buffer segment, the small vectors
    return sat_add(sat_add(sat_add(file_bytes, kBlock), sat_mul(segments, 4096)), uint64_t(1) << 20);
}

namespace {
bool write_impl(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                SessionStatus& st) {
    st = {};
    st.error = SessionError::invalid;   // refusals before any disk access
    if (has_stage_parts(image)) { error = "session file: layer-split state cannot be saved"; return false; }
    if (sources && !image.kv.empty()) { error = "session file: K/V given both in the image and as sources"; return false; }
    Out sizing;
    put_payload(sizing, image, sources);
    if (sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer ||
        sizing.n + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: the state is too large for this build";
        return false;
    }
    const uint64_t payload = sizing.n, total = kHeader + payload + kTrailer;
    st.error = SessionError::io;
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = "session file: cannot read the free disk space for " + path; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file: not enough disk space (" + std::to_string(total >> 20) + " MiB plus a reserve of " +
                    std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) +
                    " MiB free)";
            return false;
        }
    }
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session file: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    FileSink f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);   // the temporary file exists: the transfer starts
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    header_bytes(h, id, payload);
    bool ok = f.write(h, kHeader);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    if (ok) put_payload(out, image, sources);
    ok = ok && out.ok && out.n == payload;
    if (ok) {
        const uint64_t ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kEnd, 8);
    }
    ok = f.finish(opt.durable) && ok;
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            bytes = (size_t) total;
            return true;
        }
    }
    error = "session file: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    return false;   // Publisher removes this call's temporary file, and only that
}

bool write_guarded(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                   const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                   SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = write_impl(path, image, sources, id, bytes, error, opt, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}
} // namespace

std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain) {
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (!deepest) return {};
    return {*deepest};
}

const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain) {
    // A pinned shared prefix (pin=N) is the resume point the next queries want, so with one in the chain the file
    // keeps the deepest PINNED checkpoint, not a deeper periodic one a long private suffix made past it.  No pin:
    // the deepest, as before.
    const ConversationCheckpoint* deepest = nullptr;
    bool any_pinned = false;
    for (const auto& c : chain) any_pinned = any_pinned || c.pinned;
    for (const auto& c : chain)
        if ((!any_pinned || c.pinned) && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
    return deepest;
}

uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live) {
    uint64_t n = sat_add(kBlock, uint64_t(1) << 20);                          // write buffer, small vectors
    if (deepest) n = sat_add(n, sat_mul(2, deepest->bytes()));                // the list and the image's copy
    n = sat_add(n, live.state_bytes);                                         // the live running state
    n = sat_add(n, sat_mul(live.tokens, sizeof(int32_t)));                    // its token list
    n = sat_add(n, sat_mul(live.images, sizeof(ConversationImageKey)));       // its images
    n = sat_add(n, sat_mul(live.kv_layers, sizeof(SessionKvSource) + 256));   // the K/V source directory
    return n;
}

bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why) {
    out.clear();
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (admit && !admit(session_save_peak_bytes(deepest, live), why)) return false;
    if (deepest) out.push_back(*deepest);
    return true;
}

int64_t session_phase_limit_s(uint64_t bytes) {
    return std::min<int64_t>(3600, 60 + (int64_t) std::min<uint64_t>(bytes >> 22, 3600));
}

bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, meta, &kv, id, bytes, error, options, status);
}

bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, image, nullptr, id, bytes, error, options, status);
}

namespace {
bool read_impl(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
               size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus& st) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;   // every refusal below, unless the step says otherwise
    RawFile raw;
    uint64_t size = 0;
    if (!raw.open_session(path, size)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        error = "session file: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session file: size " + std::to_string(size) + " is below the minimum"; return false; }
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (size > max_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: size " + std::to_string(size) + " exceeds this engine's limit" +
                (max_size == UINT64_MAX ? std::string() : " of " + std::to_string(max_size));
        return false;
    }
    FileSource f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    // installed before the first block (the header's) is read: every block reports, the first one included
    if (limits.progress) f.progress.emplace(limits.progress);
    f.expected = size;
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "session file: header read error: " + f.error(); return false; }
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&r0, h + 40, 8); std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, kMagic, 8) != 0) { error = "session file: not a Strata session file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != kVersion) { error = "session file: unsupported version " + std::to_string(version); return false; }
    if (hsize != kHeader || r0 || r1) { error = "session file: invalid header fields"; return false; }
    if (model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (config != id.config) { error = "session file: saved with another engine configuration (config fingerprint differs)"; return false; }
    if (payload > size || size - kHeader - kTrailer != payload) {
        error = "session file: size " + std::to_string(size) + " does not match the header (" +
                std::to_string(kHeader + payload + kTrailer) + ")";
        return false;
    }
    if (limits.admit) {
        std::string why;
        if (!limits.admit(session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            error = "session file: " + why;
            return false;
        }
    }
    SavedConversation parsed;
    In in{&f, SessionHasher(0), payload, error, limits};
    if (!get_payload(in, parsed)) { st.error = in.kind; return false; }
    if (in.left) { error = "session file: payload has " + std::to_string(in.left) + " unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session file: trailer read error: " + f.error(); return false; }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(t + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    image = std::move(parsed);
    bytes = (size_t) size;
    st.error = SessionError::none;
    return true;
}
} // namespace

bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = read_impl(path, id, image, bytes, error, limits, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

// ---- Internal spill-only shared-prefix base (SPBAS1\x01) & compact delta (SPDLT1\x01) formats ----
// User-facing STRSESS\x01 session files above remain 100% unchanged.
namespace {
constexpr char kBaseMagic[8]  = {'S', 'P', 'B', 'A', 'S', '1', '\x01', '\x00'};
constexpr char kBaseEnd[8]    = {'S', 'P', 'B', 'E', 'N', 'D', '\x01', '\x00'};
constexpr char kDeltaMagic[8] = {'S', 'P', 'D', 'L', 'T', '1', '\x01', '\x00'};
constexpr char kDeltaEnd[8]   = {'S', 'P', 'D', 'E', 'N', 'D', '\x01', '\x00'};

std::array<const ConversationBuffer*, 5> kv_parts(const ConversationKv& k) {
    return {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
}
std::array<ConversationBuffer*, 5> kv_parts_mut(ConversationKv& k) {
    return {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
}

void spill_header_bytes(uint8_t* h, const char magic[8], const SessionFileIdentity& id,
                        uint64_t payload, uint64_t base_id, uint64_t base_tokens) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, magic, 8);
    const uint32_t version = kVersion, size = kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    std::memcpy(h + 40, &base_id, 8);
    std::memcpy(h + 48, &base_tokens, 8);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}

bool parse_spill_header(const uint8_t h[kHeader], const char expected_magic[8], const SessionFileIdentity& id,
                        uint64_t file_size, uint64_t& payload, uint64_t& base_id, uint64_t& base_tokens,
                        std::string& error, const char* label) {
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&base_id, h + 40, 8); std::memcpy(&base_tokens, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, expected_magic, 8) != 0) { error = std::string(label) + ": invalid magic"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = std::string(label) + ": header checksum mismatch"; return false; }
    if (version != kVersion || hsize != kHeader) { error = std::string(label) + ": unsupported header version/size"; return false; }
    if (model != id.model) { error = std::string(label) + ": model fingerprint differs"; return false; }
    if (config != id.config) { error = std::string(label) + ": config fingerprint differs"; return false; }
    if (payload > file_size || file_size - kHeader - kTrailer != payload) {
        error = std::string(label) + ": file size does not match header payload";
        return false;
    }
    if (base_id == 0 || base_tokens == 0) { error = std::string(label) + ": invalid base_id or base_tokens"; return false; }
    return true;
}

void put_buffer_slice(Out& o, const ConversationBuffer& b, size_t offset, size_t count) {
    if (!o.f) { o.count(count); return; }
    if (count == 0) return;
    if (!b.visit(offset, count, [&](const uint8_t* p, size_t c, size_t) { o.raw(p, c); return o.ok; }))
        o.ok = false;
}

bool imgs_match_prefix(const std::vector<ConversationImageKey>& a, const std::vector<ConversationImageKey>& b,
                       int64_t prefix_tokens) {
    size_t ia = 0, ib = 0;
    while (ia < a.size() && a[ia].start < prefix_tokens) {
        if (ib >= b.size() || b[ib].start >= prefix_tokens || !(a[ia] == b[ib])) return false;
        ++ia; ++ib;
    }
    return ib >= b.size() || b[ib].start >= prefix_tokens;
}

void put_base_payload(Out& o, const SavedConversation& image, const SpillPrefixSpec& spec) {
    for (int64_t g : spec.geometry) o.i64(g);
    o.i64(spec.layer_lo); o.i64(spec.layer_hi);
    o.u64(spec.cvec ? 1 : 0);
#ifdef STRATA_WITH_LOOP
    o.u64(spec.loop_key);
#else
    o.u64(0);
#endif
    o.vec(spec.prefix_ids);
    o.u64(spec.prefix_imgs.size());
    for (const auto& k : spec.prefix_imgs) { o.i64(k.start); o.u64(k.hash); }
    o.u64(spec.layers.size());
    // Emit all layer descriptors, prefix hashes, and keep sizes before raw KV bytes so inspect is O(metadata).
    for (size_t j = 0; j < spec.layers.size(); ++j) {
        const auto& d = spec.layers[j];
        o.i64((int64_t) d.format); o.i64(d.heads); o.i64(d.head_dim); o.i64(d.page_size); o.i64(d.idx_dim);
        o.u64(spec.prefix_hash64[j]);
        for (size_t p = 0; p < 5; ++p) o.u64(spec.keep_bytes[j][p]);
    }
    for (size_t j = 0; j < spec.layers.size(); ++j) {
        const auto parts = kv_parts(image.kv[j]);
        for (size_t p = 0; p < 5; ++p)
            put_buffer_slice(o, *parts[p], 0, (size_t) spec.keep_bytes[j][p]);
    }
}

void put_delta_payload(Out& o, const SavedConversation& image, const SpillPrefixSpec& spec) {
    for (int64_t g : image.geometry) o.i64(g);
    o.i64(image.layer_lo); o.i64(image.layer_hi);
    o.u64(image.cvec ? 1 : 0);
#ifdef STRATA_WITH_LOOP
    o.u64(image.loop_key);
#else
    o.u64(0);
#endif
    o.u64(image.kv.size());
    // Emit layer descriptors + prefix hashes + keep/total sizes upfront so reader validates RAM donor before payload alloc.
    for (size_t j = 0; j < image.kv.size(); ++j) {
        const auto& k = image.kv[j];
        const auto parts = kv_parts(k);
        put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        o.u64(spec.prefix_hash64[j]);
        for (size_t p = 0; p < 5; ++p) o.u64(spec.keep_bytes[j][p]);
        for (size_t p = 0; p < 5; ++p) o.u64(parts[p]->size());
    }
    put_checkpoint(o, image.live);
    o.u64(image.checkpoints.size());
    for (const auto& c : image.checkpoints) put_checkpoint(o, c);
    for (size_t j = 0; j < image.kv.size(); ++j) {
        const auto parts = kv_parts(image.kv[j]);
        for (size_t p = 0; p < 5; ++p) {
            const size_t keep = (size_t) spec.keep_bytes[j][p];
            const size_t total = parts[p]->size();
            put_buffer_slice(o, *parts[p], keep, total - keep);
        }
    }
    if (has_any_sgf(image)) put_sgf_extension(o, image);
}

bool write_spill_file_impl(const std::string& path, const char magic[8], const char end_marker[8],
                           const SessionFileIdentity& id, uint64_t base_id, uint64_t base_tokens,
                           const std::function<void(Out&)>& emit_payload, size_t& bytes, std::string& error,
                           const SessionWriteOptions& opt, SessionStatus& st, const char* label) {
    st = {};
    st.error = SessionError::invalid;
    Out sizing;
    emit_payload(sizing);
    if (!sizing.ok || sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer ||
        sizing.n + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = std::string(label) + ": state is too large";
        return false;
    }
    const uint64_t payload = sizing.n, total = kHeader + payload + kTrailer;
    st.error = SessionError::io;
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = std::string(label) + ": cannot read free disk space"; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = std::string(label) + ": not enough disk space";
            return false;
        }
    }
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = std::string(label) + ": cannot create temp file: " + error;
        return false;
    }
    FileSink f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = std::string(label) + ": " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    spill_header_bytes(h, magic, id, payload, base_id, base_tokens);
    bool ok = f.write(h, kHeader);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    if (ok) emit_payload(out);
    ok = ok && out.ok && out.n == payload;
    if (ok) {
        const uint64_t ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(end_marker, 8);
    }
    ok = f.finish(opt.durable) && ok;
    std::string why;
    if (!ok) {
        why = f.error();
        st.error = f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            bytes = (size_t) total;
            return true;
        }
    }
    error = std::string(label) + ": writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    return false;
}

struct DeltaLayerMeta {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    uint64_t prefix_hash64 = 0;
    std::array<uint64_t, 5> keep{};
    std::array<uint64_t, 5> total{};
};

bool verify_cow_donor(const SavedConversation& donor, const SavedConversation& header_meta, uint64_t base_tokens,
                      const std::vector<DeltaLayerMeta>& meta) {
    if (!donor.stage_images.empty() || donor.geometry != header_meta.geometry ||
        donor.layer_lo != header_meta.layer_lo || donor.layer_hi != header_meta.layer_hi ||
        donor.cvec != header_meta.cvec || donor.kv.size() != meta.size() ||
        donor.live.ids.size() < base_tokens)
        return false;
#ifdef STRATA_WITH_LOOP
    if (donor.loop_key != header_meta.loop_key) return false;
#endif
    for (size_t j = 0; j < meta.size(); ++j) {
        const auto& dk = donor.kv[j];
        const auto& m = meta[j];
        if (dk.format != m.format || dk.heads != m.heads || dk.head_dim != m.head_dim ||
            dk.page_size != m.page_size || dk.idx_dim != m.idx_dim || dk.cells < (int64_t) base_tokens)
            return false;
        const auto dparts = kv_parts(dk);
        for (size_t p = 0; p < 5; ++p)
            if (dparts[p]->size() < m.keep[p]) return false;
        if (spill_hash_kv_prefix(dk, m.keep) != m.prefix_hash64) return false;
    }
    return true;
}

bool read_delta_impl(const std::string& delta_path, const std::string& base_path, const SessionFileIdentity& id,
                     SavedConversation& image, size_t& bytes, std::string& error, const SessionReadLimits& limits,
                     SessionStatus& st, const SavedConversation* cow_donor, bool* used_cow_donor) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;
    if (used_cow_donor) *used_cow_donor = false;

    RawFile raw;
    uint64_t delta_size = 0;
    if (!raw.open_session(delta_path, delta_size)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        error = "delta spill: " + delta_path + ": " + raw.error();
        return false;
    }
    if (delta_size < kHeader + kTrailer) { error = "delta spill: size below minimum"; return false; }
    const uint64_t max_allowed = std::min(limits.max_file_bytes, sat_add(session_read_max_file_bytes(limits), 65536));
    if (delta_size > max_allowed || delta_size > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "delta spill: size exceeds engine limits";
        return false;
    }
    FileSource f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "delta spill: " + f.error(); return false; }
    if (limits.progress) f.progress.emplace(limits.progress);
    f.expected = delta_size;
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "delta spill: header read error: " + f.error(); return false; }
    uint64_t delta_payload = 0, base_id = 0, base_tokens = 0;
    if (!parse_spill_header(h, kDeltaMagic, id, delta_size, delta_payload, base_id, base_tokens, error, "delta spill"))
        return false;
    if (base_tokens > limits.max_tokens) { error = "delta spill: base_tokens exceeds limit"; return false; }

    SavedConversation parsed;
    In in{&f, SessionHasher(0), delta_payload, error, limits};
    for (auto& g : parsed.geometry) if (!in.i64(g)) { st.error = in.kind; return false; }
    if (limits.geometry && *limits.geometry != parsed.geometry) {
        error = "delta spill: saved with another model geometry";
        return false;
    }
    uint64_t cvec = 0, loop_key = 0;
    if (!in.i64(parsed.layer_lo) || !in.i64(parsed.layer_hi) || !in.u64(cvec) || !in.u64(loop_key)) {
        st.error = in.kind;
        return false;
    }
    if (limits.layer_range &&
        (limits.layer_range->first != parsed.layer_lo || limits.layer_range->second != parsed.layer_hi)) {
        error = "delta spill: saved with another layer range";
        return false;
    }
    if (cvec > 1) { error = "delta spill: invalid cvec flag"; return false; }
    parsed.cvec = cvec == 1;
#ifdef STRATA_WITH_LOOP
    parsed.loop_key = loop_key;
#else
    if (loop_key != 0) { error = "delta spill: unexpected loop_key"; return false; }
#endif
    uint64_t n_layers = 0;
    if (!in.count(n_layers, 144, limits.max_kv_layers) || n_layers == 0) {
        st.error = in.kind;
        if (error.empty()) error = "delta spill: invalid KV layer count";
        return false;
    }
    std::vector<DeltaLayerMeta> meta((size_t) n_layers);
    uint64_t total_delta_kv_bytes = 0;
    for (size_t j = 0; j < meta.size(); ++j) {
        auto& m = meta[j];
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(m.cells) || !in.i64(m.heads) || !in.i64(m.head_dim) ||
            !in.i64(m.page_size) || !in.i64(m.pooled_rows) || !in.i64(m.idx_dim) || !in.u64(m.prefix_hash64)) {
            st.error = in.kind;
            return false;
        }
        if (format < INT32_MIN || format > INT32_MAX || m.page_size <= 0 || m.cells < (int64_t) base_tokens) {
            error = "delta spill: invalid KV layer header";
            return false;
        }
        m.format = (int) format;
        for (size_t p = 0; p < 5; ++p) if (!in.u64(m.keep[p])) { st.error = in.kind; return false; }
        for (size_t p = 0; p < 5; ++p) if (!in.u64(m.total[p])) { st.error = in.kind; return false; }
        for (size_t p = 0; p < 5; ++p) {
            const uint64_t lim = j < limits.max_kv_bytes.size() ? limits.max_kv_bytes[j][p] : UINT64_MAX;
            if (m.keep[p] > m.total[p] || m.total[p] > lim ||
                m.total[p] > (uint64_t) std::numeric_limits<size_t>::max()) {
                error = "delta spill: KV part size exceeds limit";
                return false;
            }
            const uint64_t diff = m.total[p] - m.keep[p];
            if (diff > in.left || total_delta_kv_bytes > in.left - diff) {
                error = "delta spill: KV delta sizes exceed remaining payload";
                return false;
            }
            total_delta_kv_bytes += diff;
        }
    }

    // Decide RAM-donor zero-copy fast path vs SSD base fallback path BEFORE calling limits.admit.
    const bool donor_ok = cow_donor != nullptr && verify_cow_donor(*cow_donor, parsed, base_tokens, meta);
    if (donor_ok) {
        if (limits.admit) {
            std::string why;
            if (!limits.admit(session_read_peak_bytes(delta_size), why)) {
                st.error = SessionError::memory;
                error = "session file: " + why;
                return false;
            }
        }
        if (!get_checkpoint(in, parsed.live)) { st.error = in.kind; return false; }
        if (parsed.live.ids.size() < base_tokens ||
            !std::equal(parsed.live.ids.begin(), parsed.live.ids.begin() + (std::ptrdiff_t) base_tokens,
                        cow_donor->live.ids.begin()) ||
            !imgs_match_prefix(parsed.live.imgs, cow_donor->live.imgs, (int64_t) base_tokens)) {
            error = "delta spill: RAM donor tokens/images disagree with delta";
            return false;
        }
        uint64_t n_ckpts = 0;
        if (!in.count(n_ckpts, 72, limits.max_checkpoints)) { st.error = in.kind; return false; }
        parsed.checkpoints.resize((size_t) n_ckpts);
        for (auto& c : parsed.checkpoints) if (!get_checkpoint(in, c)) { st.error = in.kind; return false; }

        parsed.kv.resize(meta.size());
        for (size_t j = 0; j < meta.size(); ++j) {
            auto& dst_kv = parsed.kv[j];
            const auto& m = meta[j];
            dst_kv.format = m.format; dst_kv.cells = m.cells; dst_kv.heads = m.heads;
            dst_kv.head_dim = m.head_dim; dst_kv.page_size = m.page_size;
            dst_kv.pooled_rows = m.pooled_rows; dst_kv.idx_dim = m.idx_dim;
            const auto dparts = kv_parts(cow_donor->kv[j]);
            auto dst_parts = kv_parts_mut(dst_kv);
            for (size_t p = 0; p < 5; ++p) {
                const size_t keep = (size_t) m.keep[p];
                const size_t total = (size_t) m.total[p];
                const size_t diff = total - keep;
                if (keep > 0) {
                    *dst_parts[p] = dparts[p]->share_cow();
                    dst_parts[p]->truncate_shared_prefix(keep);
                } else {
                    *dst_parts[p] = {};
                }
                if (diff > 0) {
                    dst_parts[p]->resize_for_overwrite(total);
                    if (!dst_parts[p]->visit(keep, diff, [&](uint8_t* ptr, size_t c, size_t) { return in.raw(ptr, c); })) {
                        st.error = in.kind;
                        return false;
                    }
                }
            }
        }
        if (in.left > 0) {
            uint64_t magic = 0;
            if (!in.u64(magic)) { st.error = in.kind; return false; }
            if (magic != kSgfSnapMagic) { error = "delta spill: unparsed trailing payload bytes"; return false; }
            if (!get_sgf_extension(in, parsed)) { st.error = in.kind; return false; }
        }
        if (in.left != 0) { error = "delta spill: unparsed trailing payload bytes"; return false; }
        uint8_t t[kTrailer];
        if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "delta spill: trailer read error: " + f.error(); return false; }
        uint64_t ph = 0;
        std::memcpy(&ph, t, 8);
        if (ph != in.hash.digest()) { error = "delta spill: payload checksum mismatch"; return false; }
        if (std::memcmp(t + 8, kDeltaEnd, 8) != 0) { error = "delta spill: bad end marker"; return false; }
        image = std::move(parsed);
        bytes = (size_t) delta_size;
        if (used_cow_donor) *used_cow_donor = true;
        st.error = SessionError::none;
        return true;
    }

    // Fallback path: read prefix-<base_id>.base + conv-<serial>.delta sequentially.
    if (base_path.empty()) { error = "delta spill: missing base file for fallback restore"; return false; }
    RawFile base_raw;
    uint64_t base_size = 0;
    if (!base_raw.open_session(base_path, base_size)) {
        st.error = base_raw.refused() ? SessionError::invalid : base_raw.kind();
        error = "delta base: " + base_path + ": " + base_raw.error();
        return false;
    }
    if (base_size < kHeader + kTrailer) { error = "delta base: size below minimum"; return false; }
    FileSource bf(base_raw);
    if (!bf.ok()) { st.error = SessionError::memory; error = "delta base: " + bf.error(); return false; }
    uint8_t bh[kHeader];
    if (!bf.read(bh, kHeader)) { st.error = bf.kind(); error = "delta base: header read error: " + bf.error(); return false; }
    uint64_t base_payload = 0, b_base_id = 0, b_base_tokens = 0;
    if (!parse_spill_header(bh, kBaseMagic, id, base_size, base_payload, b_base_id, b_base_tokens, error, "delta base"))
        return false;
    if (b_base_id != base_id || b_base_tokens != base_tokens) {
        error = "delta base: base_id or base_tokens disagrees with delta";
        return false;
    }
    if (limits.admit) {
        std::string why;
        if (!limits.admit(session_read_peak_bytes(sat_add(base_size, delta_size)), why)) {
            st.error = SessionError::memory;
            error = "session file: " + why;
            return false;
        }
    }
    In bin{&bf, SessionHasher(0), base_payload, error, limits};
    std::array<int64_t, 18> b_geom{};
    int64_t b_lo = 0, b_hi = 0;
    uint64_t b_cvec = 0, b_loop = 0;
    for (auto& g : b_geom) if (!bin.i64(g)) { st.error = bin.kind; return false; }
    if (!bin.i64(b_lo) || !bin.i64(b_hi) || !bin.u64(b_cvec) || !bin.u64(b_loop)) { st.error = bin.kind; return false; }
    if (b_geom != parsed.geometry || b_lo != parsed.layer_lo || b_hi != parsed.layer_hi ||
        (b_cvec == 1) != parsed.cvec || b_cvec > 1
#ifdef STRATA_WITH_LOOP
        || b_loop != parsed.loop_key
#else
        || b_loop != 0
#endif
    ) {
        error = "delta base: geometry/cvec/loop metadata disagrees with delta";
        return false;
    }
    std::vector<int32_t> base_ids;
    if (!bin.vec(base_ids, limits.max_tokens) || base_ids.size() != base_tokens) {
        st.error = bin.kind;
        if (error.empty()) error = "delta base: invalid prefix_ids length";
        return false;
    }
    uint64_t n_bimgs = 0;
    if (!bin.count(n_bimgs, 16, limits.max_tokens)) { st.error = bin.kind; return false; }
    std::vector<ConversationImageKey> base_imgs((size_t) n_bimgs);
    for (auto& im : base_imgs) if (!bin.i64(im.start) || !bin.u64(im.hash)) { st.error = bin.kind; return false; }
    uint64_t b_layers = 0;
    if (!bin.u64(b_layers) || b_layers != meta.size()) {
        st.error = bin.kind;
        if (error.empty()) error = "delta base: layer count disagrees with delta";
        return false;
    }
    for (size_t j = 0; j < meta.size(); ++j) {
        int64_t fmt = 0, heads = 0, hdim = 0, ps = 0, idim = 0;
        uint64_t ph64 = 0;
        if (!bin.i64(fmt) || !bin.i64(heads) || !bin.i64(hdim) || !bin.i64(ps) || !bin.i64(idim) || !bin.u64(ph64)) {
            st.error = bin.kind;
            return false;
        }
        const auto& m = meta[j];
        if (fmt != (int64_t) m.format || heads != m.heads || hdim != m.head_dim ||
            ps != m.page_size || idim != m.idx_dim || ph64 != m.prefix_hash64) {
            error = "delta base: layer layout or prefix_hash64 disagrees with delta";
            return false;
        }
        for (size_t p = 0; p < 5; ++p) {
            uint64_t bk = 0;
            if (!bin.u64(bk) || bk != m.keep[p]) {
                st.error = bin.kind;
                if (error.empty()) error = "delta base: keep_bytes disagrees with delta";
                return false;
            }
        }
    }
    parsed.kv.resize(meta.size());
    for (size_t j = 0; j < meta.size(); ++j) {
        auto& dst_kv = parsed.kv[j];
        const auto& m = meta[j];
        dst_kv.format = m.format; dst_kv.cells = m.cells; dst_kv.heads = m.heads;
        dst_kv.head_dim = m.head_dim; dst_kv.page_size = m.page_size;
        dst_kv.pooled_rows = m.pooled_rows; dst_kv.idx_dim = m.idx_dim;
        auto dst_parts = kv_parts_mut(dst_kv);
        for (size_t p = 0; p < 5; ++p) {
            const size_t keep = (size_t) m.keep[p];
            const size_t total = (size_t) m.total[p];
            if (total > 0) dst_parts[p]->resize_for_overwrite(total);
            if (keep > 0 && !dst_parts[p]->visit(0, keep, [&](uint8_t* ptr, size_t c, size_t) { return bin.raw(ptr, c); })) {
                st.error = bin.kind;
                return false;
            }
        }
    }
    if (bin.left != 0) { error = "delta base: unparsed trailing payload bytes"; return false; }
    uint8_t bt[kTrailer];
    if (!bf.read(bt, kTrailer)) { st.error = bf.kind(); error = "delta base: trailer read error: " + bf.error(); return false; }
    uint64_t bph = 0;
    std::memcpy(&bph, bt, 8);
    if (bph != bin.hash.digest()) { error = "delta base: payload checksum mismatch"; return false; }
    if (std::memcmp(bt + 8, kBaseEnd, 8) != 0) { error = "delta base: bad end marker"; return false; }
    for (size_t j = 0; j < meta.size(); ++j) {
        if (spill_hash_kv_prefix(parsed.kv[j], meta[j].keep) != meta[j].prefix_hash64) {
            error = "delta base: reconstructed prefix_hash64 mismatch";
            return false;
        }
    }

    // Finish reading delta payload (live, checkpoints, and [keep, total) tail KV slices).
    if (!get_checkpoint(in, parsed.live)) { st.error = in.kind; return false; }
    if (parsed.live.ids.size() < base_tokens ||
        !std::equal(base_ids.begin(), base_ids.end(), parsed.live.ids.begin()) ||
        !imgs_match_prefix(base_imgs, parsed.live.imgs, (int64_t) base_tokens)) {
        error = "delta spill: live prefix tokens/images disagree with base";
        return false;
    }
    uint64_t n_ckpts = 0;
    if (!in.count(n_ckpts, 72, limits.max_checkpoints)) { st.error = in.kind; return false; }
    parsed.checkpoints.resize((size_t) n_ckpts);
    for (auto& c : parsed.checkpoints) if (!get_checkpoint(in, c)) { st.error = in.kind; return false; }
    for (size_t j = 0; j < meta.size(); ++j) {
        const auto& m = meta[j];
        auto dst_parts = kv_parts_mut(parsed.kv[j]);
        for (size_t p = 0; p < 5; ++p) {
            const size_t keep = (size_t) m.keep[p];
            const size_t total = (size_t) m.total[p];
            const size_t diff = total - keep;
            if (diff > 0 && !dst_parts[p]->visit(keep, diff, [&](uint8_t* ptr, size_t c, size_t) { return in.raw(ptr, c); })) {
                st.error = in.kind;
                return false;
            }
        }
    }
    if (in.left > 0) {
        uint64_t magic = 0;
        if (!in.u64(magic)) { st.error = in.kind; return false; }
        if (magic != kSgfSnapMagic) { error = "delta spill: unparsed trailing payload bytes"; return false; }
        if (!get_sgf_extension(in, parsed)) { st.error = in.kind; return false; }
    }
    if (in.left != 0) { error = "delta spill: unparsed trailing payload bytes"; return false; }
    uint8_t dt[kTrailer];
    if (!f.read(dt, kTrailer)) { st.error = f.kind(); error = "delta spill: trailer read error: " + f.error(); return false; }
    uint64_t dph = 0;
    std::memcpy(&dph, dt, 8);
    if (dph != in.hash.digest()) { error = "delta spill: payload checksum mismatch"; return false; }
    if (std::memcmp(dt + 8, kDeltaEnd, 8) != 0) { error = "delta spill: bad end marker"; return false; }

    image = std::move(parsed);
    bytes = (size_t) delta_size;
    st.error = SessionError::none;
    return true;
}
} // namespace

bool spill_compute_prefix_keep(const SavedConversation& image, int64_t base_tokens,
                               std::vector<std::array<uint64_t, 5>>& keep_bytes, uint64_t& total_keep_bytes) {
    keep_bytes.clear();
    total_keep_bytes = 0;
    if (!image.stage_images.empty() || image.kv.empty() || base_tokens <= 0 ||
        (int64_t) image.live.ids.size() < base_tokens)
        return false;
    keep_bytes.resize(image.kv.size());
    const int64_t live_tokens = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < image.kv.size(); ++j) {
        const auto& k = image.kv[j];
        if (k.page_size <= 0 || k.cells <= 0 || base_tokens > k.cells || (base_tokens % k.page_size) != 0)
            return false;
        const auto parts = kv_parts(k);
        for (size_t p = 0; p < 4; ++p) {
            const size_t sz = parts[p]->size();
            if (sz == 0) { keep_bytes[j][p] = 0; continue; }
            if (sz % (size_t) k.cells != 0) return false;
            const uint64_t row = (uint64_t) (sz / (size_t) k.cells);
            const uint64_t kb = sat_mul(row, (uint64_t) base_tokens);
            if (kb > sz) return false;
            keep_bytes[j][p] = kb;
            total_keep_bytes = sat_add(total_keep_bytes, kb);
        }
        // Part 4 (pooled): deduplicate completed immutable rows [0, base_tokens / page_size) strictly before the moving spare row.
        keep_bytes[j][4] = 0;
        const size_t psz = parts[4]->size();
        if (psz > 0 && k.pooled_rows > 0 && k.idx_dim > 0) {
            const uint64_t row_b = sat_mul((uint64_t) k.idx_dim, sizeof(float));
            const int64_t keep_rows = base_tokens / k.page_size;
            if (sat_mul((uint64_t) k.pooled_rows, row_b) == psz &&
                k.pooled_rows == live_tokens / k.page_size + 1 && keep_rows < k.pooled_rows) {
                const uint64_t kb = sat_mul((uint64_t) keep_rows, row_b);
                if (kb <= psz) {
                    keep_bytes[j][4] = kb;
                    total_keep_bytes = sat_add(total_keep_bytes, kb);
                }
            }
        }
    }
    return total_keep_bytes > 0;
}

uint64_t spill_hash_kv_prefix(const ConversationKv& layer, const std::array<uint64_t, 5>& keep) {
    SessionHasher h(0x5350444c54314b56ull);   // "SPDLT1KV"
    const int64_t meta[5] = {(int64_t) layer.format, layer.heads, layer.head_dim, layer.page_size, layer.idx_dim};
    h.update(meta, sizeof meta);
    h.update(keep.data(), sizeof(uint64_t) * 5);
    const auto parts = kv_parts(layer);
    for (size_t p = 0; p < 5; ++p) {
        if (keep[p] == 0) continue;
        (void) parts[p]->visit(0, (size_t) keep[p], [&](const uint8_t* ptr, size_t n, size_t) {
            h.update(ptr, n);
            return true;
        });
    }
    return h.digest();
}

bool spill_build_prefix_spec(const SavedConversation& image, uint64_t base_id, int64_t base_tokens,
                             SpillPrefixSpec& out) {
    out = {};
    uint64_t total_keep = 0;
    if (!spill_compute_prefix_keep(image, base_tokens, out.keep_bytes, total_keep)) return false;
    out.base_id = base_id;
    out.base_tokens = base_tokens;
    out.geometry = image.geometry;
    out.layer_lo = image.layer_lo;
    out.layer_hi = image.layer_hi;
    out.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
    out.loop_key = image.loop_key;
#endif
    out.prefix_ids.assign(image.live.ids.begin(), image.live.ids.begin() + (std::ptrdiff_t) base_tokens);
    for (const auto& im : image.live.imgs)
        if (im.start < base_tokens) out.prefix_imgs.push_back(im);
    out.layers.resize(image.kv.size());
    out.prefix_hash64.resize(image.kv.size());
    for (size_t j = 0; j < image.kv.size(); ++j) {
        const auto& k = image.kv[j];
        out.layers[j] = SpillKvLayerDesc{k.format, k.heads, k.head_dim, k.page_size, k.idx_dim};
        out.prefix_hash64[j] = spill_hash_kv_prefix(k, out.keep_bytes[j]);
    }
    return true;
}

bool spill_base_file_write(const std::string& path, const SavedConversation& image, const SpillPrefixSpec& spec,
                           const SessionFileIdentity& id, size_t& bytes, std::string& error,
                           const SessionWriteOptions& options, SessionStatus* status) {
    SessionStatus st{};
    bool ok = false;
    try {
        if (has_stage_parts(image) || !image.stage_images.empty() ||
            spec.base_id == 0 || spec.base_tokens <= 0 || image.kv.size() != spec.layers.size() ||
            spec.keep_bytes.size() != spec.layers.size() || spec.prefix_hash64.size() != spec.layers.size()) {
            st.error = SessionError::invalid;
            error = "delta base: invalid prefix specification";
        } else {
            ok = write_spill_file_impl(
                path, kBaseMagic, kBaseEnd, id, spec.base_id, (uint64_t) spec.base_tokens,
                [&](Out& o) { put_base_payload(o, image, spec); }, bytes, error, options, st, "delta base");
        }
    } catch (const std::bad_alloc&) {
        st.error = SessionError::memory;
        error = "delta base: out of memory while writing " + path;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

bool spill_base_file_inspect(const std::string& path, const SessionFileIdentity& id, SpillPrefixSpec& spec_out,
                             uint64_t& file_bytes, std::string& error) {
    spec_out = {};
    file_bytes = 0;
    error.clear();
    try {
        RawFile raw;
        uint64_t size = 0;
        if (!raw.open_session(path, size)) { error = "delta base: " + raw.error(); return false; }
        if (size < kHeader + kTrailer) { error = "delta base: size below minimum"; return false; }
        FileSource f(raw);
        if (!f.ok()) { error = "delta base: " + f.error(); return false; }
        uint8_t h[kHeader];
        if (!f.read(h, kHeader)) { error = "delta base: header read error"; return false; }
        uint64_t payload = 0, base_id = 0, base_tokens = 0;
        if (!parse_spill_header(h, kBaseMagic, id, size, payload, base_id, base_tokens, error, "delta base"))
            return false;
        SessionReadLimits open_limits;
        In in{&f, SessionHasher(0), payload, error, open_limits};
        SpillPrefixSpec s;
        s.base_id = base_id;
        s.base_tokens = (int64_t) base_tokens;
        for (auto& g : s.geometry) if (!in.i64(g)) return false;
        uint64_t cvec = 0, loop_key = 0;
        if (!in.i64(s.layer_lo) || !in.i64(s.layer_hi) || !in.u64(cvec) || !in.u64(loop_key) || cvec > 1) return false;
        s.cvec = cvec == 1;
#ifdef STRATA_WITH_LOOP
        s.loop_key = loop_key;
#else
        if (loop_key != 0) return false;
#endif
        if (!in.vec(s.prefix_ids) || s.prefix_ids.size() != base_tokens) return false;
        uint64_t n_imgs = 0;
        if (!in.count(n_imgs, 16)) return false;
        s.prefix_imgs.resize((size_t) n_imgs);
        for (auto& im : s.prefix_imgs) if (!in.i64(im.start) || !in.u64(im.hash)) return false;
        uint64_t n_layers = 0;
        if (!in.count(n_layers, 88) || n_layers == 0 || n_layers > 4096) return false;
        s.layers.resize((size_t) n_layers);
        s.prefix_hash64.resize((size_t) n_layers);
        s.keep_bytes.resize((size_t) n_layers);
        uint64_t expected_kv_bytes = 0;
        for (size_t j = 0; j < s.layers.size(); ++j) {
            int64_t fmt = 0;
            auto& d = s.layers[j];
            if (!in.i64(fmt) || !in.i64(d.heads) || !in.i64(d.head_dim) || !in.i64(d.page_size) ||
                !in.i64(d.idx_dim) || !in.u64(s.prefix_hash64[j]) || fmt < INT32_MIN || fmt > INT32_MAX ||
                d.page_size <= 0)
                return false;
            d.format = (int) fmt;
            for (size_t p = 0; p < 5; ++p) {
                if (!in.u64(s.keep_bytes[j][p])) return false;
                if (s.keep_bytes[j][p] > in.left || expected_kv_bytes > in.left - s.keep_bytes[j][p]) return false;
                expected_kv_bytes += s.keep_bytes[j][p];
            }
        }
        if (expected_kv_bytes != in.left) { error = "delta base: KV payload length mismatch"; return false; }
        spec_out = std::move(s);
        file_bytes = size;
        return true;
    } catch (const std::bad_alloc&) {
        error = "delta base: out of memory while inspecting " + path;
        return false;
    }
}

bool spill_delta_file_write(const std::string& path, const SavedConversation& image, const SpillPrefixSpec& spec,
                            const SessionFileIdentity& id, size_t& bytes, std::string& error,
                            const SessionWriteOptions& options, SessionStatus* status) {
    SessionStatus st{};
    bool ok = false;
    try {
        if (has_stage_parts(image) || !image.stage_images.empty() ||
            spec.base_id == 0 || spec.base_tokens <= 0 || image.kv.size() != spec.layers.size() ||
            spec.keep_bytes.size() != spec.layers.size() || spec.prefix_hash64.size() != spec.layers.size()) {
            st.error = SessionError::invalid;
            error = "delta spill: invalid delta specification";
        } else {
            ok = write_spill_file_impl(
                path, kDeltaMagic, kDeltaEnd, id, spec.base_id, (uint64_t) spec.base_tokens,
                [&](Out& o) { put_delta_payload(o, image, spec); }, bytes, error, options, st, "delta spill");
        }
    } catch (const std::bad_alloc&) {
        st.error = SessionError::memory;
        error = "delta spill: out of memory while writing " + path;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

bool spill_delta_file_read(const std::string& delta_path, const std::string& base_path, const SessionFileIdentity& id,
                           SavedConversation& image, size_t& bytes, std::string& error,
                           const SessionReadLimits& limits, SessionStatus* status,
                           const SavedConversation* cow_donor, bool* used_cow_donor) {
    SessionStatus st{};
    bool ok = false;
    try {
        ok = read_delta_impl(delta_path, base_path, id, image, bytes, error, limits, st, cow_donor, used_cow_donor);
    } catch (const std::bad_alloc&) {
        error = "delta spill: out of memory while reading " + delta_path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

} // namespace strata::core
