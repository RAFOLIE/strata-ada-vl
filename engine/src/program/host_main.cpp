// src/program/host_main.cpp - Layer 3 Persistent Single-CUDA0-Context Thin Host (strata-host.exe).
//
// Owns:
//  1) The single CUDA0 Primary Context (shared via dynamic cudart64_13.dll with strata-runtime.dll)
//  2) Persistent host stdin reader thread (zero detached DLL threads survive FreeLibrary)
//  3) Shadow-copy DLL loader into hot_cache/strata-runtime.gen_<N>.dll (zero NTFS LNK1104 lock)
//  4) Pure-C StrataSubstrateContext holding persistent VRAM pointers & ExpertCache slot tags across swaps
//  5) Atomic rollback on faulty/incompatible DLL & emergency SGFSNAP1 + TerminateProcess(78) on Sticky Fault
#include "strata/abi/runtime_abi.h"

#include <cuda_runtime.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

uint64_t steady_now_us() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct HostState {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    volatile int32_t stop_req = 0;
    std::vector<void*> host_allocs;
};

void* host_alloc_cb(void* opaque, size_t bytes) {
    auto* hs = static_cast<HostState*>(opaque);
    void* p = std::malloc(bytes > 0 ? bytes : 1);
    if (p && hs) {
        std::lock_guard<std::mutex> lk(hs->mu);
        hs->host_allocs.push_back(p);
    }
    return p;
}

void host_free_cb(void* opaque, void* ptr) {
    if (!ptr) return;
    auto* hs = static_cast<HostState*>(opaque);
    if (hs) {
        std::lock_guard<std::mutex> lk(hs->mu);
        for (auto it = hs->host_allocs.begin(); it != hs->host_allocs.end(); ++it) {
            if (*it == ptr) {
                hs->host_allocs.erase(it);
                break;
            }
        }
    }
    std::free(ptr);
}

int read_serve_line_cb(void* opaque, char** out_line, size_t* out_len) {
    auto* hs = static_cast<HostState*>(opaque);
    std::unique_lock<std::mutex> lk(hs->mu);
    hs->cv.wait(lk, [&] { return !hs->lines.empty() || hs->eof; });
    if (hs->lines.empty()) {
        if (out_line) *out_line = nullptr;
        if (out_len) *out_len = 0;
        return 0;
    }
    std::string s = std::move(hs->lines.front());
    hs->lines.pop_front();
    char* copy = static_cast<char*>(std::malloc(s.size() + 1));
    if (!copy) return 0;
    std::memcpy(copy, s.data(), s.size());
    copy[s.size()] = '\0';
    if (out_line) *out_line = copy;
    if (out_len) *out_len = s.size();
    return 1;
}

int read_serve_line_timeout_cb(void* opaque, uint32_t timeout_ms, char** out_line, size_t* out_len) {
    auto* hs = static_cast<HostState*>(opaque);
    std::unique_lock<std::mutex> lk(hs->mu);
    if (hs->lines.empty() && !hs->eof) {
        if (timeout_ms == 0) {
            if (out_line) *out_line = nullptr;
            if (out_len) *out_len = 0;
            return -1;
        }
        hs->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                        [&] { return !hs->lines.empty() || hs->eof; });
        if (hs->lines.empty() && !hs->eof) {
            if (out_line) *out_line = nullptr;
            if (out_len) *out_len = 0;
            return -1;
        }
    }
    if (hs->lines.empty()) {
        if (out_line) *out_line = nullptr;
        if (out_len) *out_len = 0;
        return 0;
    }
    std::string s = std::move(hs->lines.front());
    hs->lines.pop_front();
    char* copy = static_cast<char*>(std::malloc(s.size() + 1));
    if (!copy) return 0;
    std::memcpy(copy, s.data(), s.size());
    copy[s.size()] = '\0';
    if (out_line) *out_line = copy;
    if (out_len) *out_len = s.size();
    return 1;
}

void free_serve_line_cb(void* /*opaque*/, char* line) {
    std::free(line);
}

#if defined(_WIN32)
struct LoadedRuntime {
    HMODULE hmod = nullptr;
    const StrataRuntimeApi* api = nullptr;
    fs::path shadow_path;
    uint32_t gen_id = 0;
};

bool load_shadow_dll(const fs::path& src_dll, const fs::path& hot_cache_dir, uint32_t gen_id,
                     LoadedRuntime& out, std::string& err) {
    std::error_code ec;
    if (!fs::is_regular_file(src_dll, ec)) {
        err = "runtime DLL not found: " + src_dll.string();
        return false;
    }
    fs::create_directories(hot_cache_dir, ec);
    const fs::path dst_dll = hot_cache_dir / ("strata-runtime.gen_" + std::to_string(gen_id) + ".dll");
    if (!fs::copy_file(src_dll, dst_dll, fs::copy_options::overwrite_existing, ec)) {
        err = "shadow copy failed: " + ec.message();
        return false;
    }
    HMODULE h = LoadLibraryW(dst_dll.wstring().c_str());
    if (!h) {
        const DWORD gle = GetLastError();
        fs::remove(dst_dll, ec);
        err = "LoadLibraryW failed (err " + std::to_string(gle) + ") on " + dst_dll.string();
        return false;
    }
    auto fn = reinterpret_cast<StrataGetRuntimeApiFn>(GetProcAddress(h, "strata_get_runtime_api"));
    if (!fn) {
        FreeLibrary(h);
        fs::remove(dst_dll, ec);
        err = "GetProcAddress(strata_get_runtime_api) missing";
        return false;
    }
    const StrataRuntimeApi* api = fn();
    if (!api || api->abi_version != STRATA_RUNTIME_ABI_VERSION || !api->run_session || !api->prepare_hot_unload) {
        const uint32_t got = api ? api->abi_version : 0u;
        FreeLibrary(h);
        fs::remove(dst_dll, ec);
        err = "ABI version mismatch (got " + std::to_string(got) + ", expected " +
              std::to_string(STRATA_RUNTIME_ABI_VERSION) + ")";
        return false;
    }
    out.hmod = h;
    out.api = api;
    out.shadow_path = dst_dll;
    out.gen_id = gen_id;
    return true;
}

void unload_shadow_dll(LoadedRuntime& rt, bool keep_file = false) {
    if (rt.hmod) {
        FreeLibrary(rt.hmod);
        rt.hmod = nullptr;
        rt.api = nullptr;
    }
    if (!keep_file && !rt.shadow_path.empty()) {
        std::error_code ec;
        fs::remove(rt.shadow_path, ec);
    }
    rt.shadow_path.clear();
}

void write_emergency_sgfsnap1(const fs::path& snap_path, int64_t total_seen, const char* reason) {
    std::ofstream ofs(snap_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return;
    const char magic[8] = {'S', 'G', 'F', 'S', 'N', 'A', 'P', '1'};
    const uint32_t seen_u32 = static_cast<uint32_t>(total_seen > 0 ? total_seen : 0);
    const uint32_t canary_magic = 0x53474631u;
    const uint32_t rlen = reason ? static_cast<uint32_t>(std::strlen(reason)) : 0u;
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&seen_u32), sizeof seen_u32);
    ofs.write(reinterpret_cast<const char*>(&canary_magic), sizeof canary_magic);
    ofs.write(reinterpret_cast<const char*>(&rlen), sizeof rlen);
    if (rlen > 0) ofs.write(reason, rlen);
    ofs.flush();
}

void trigger_sticky_escape(const fs::path& hot_dir, const StrataSubstrateContext& ctx, const char* reason) {
    const fs::path snap_path = hot_dir / "emergency.sgfsnap1";
    write_emergency_sgfsnap1(snap_path, ctx.last_known_total_seen, reason ? reason : "CUDA sticky fault");
    std::fprintf(stderr,
                 "strata-host: CUDA sticky fault detected (%s); flushed emergency SGFSNAP1 (%lld tokens) -> "
                 "exiting %d for Layer 2 2s respawn\n",
                 reason ? reason : "unknown", static_cast<long long>(ctx.last_known_total_seen),
                 STRATA_EXIT_STICKY_FALLBACK_L2);
    std::fflush(nullptr);
    // L3-05b: Bypass tainted DLL/CUDA CRT teardown directly via TerminateProcess.
    TerminateProcess(GetCurrentProcess(), STRATA_EXIT_STICKY_FALLBACK_L2);
}

void cleanup_substrate_gpu(StrataSubstrateContext& ctx) {
    if (ctx.h_shm_registered_ptr) (void) cudaHostUnregister(ctx.h_shm_registered_ptr);
    if (ctx.h_shared_pack_view) UnmapViewOfFile(ctx.h_shared_pack_view);
    if (ctx.h_shm_mapping) CloseHandle(static_cast<HANDLE>(ctx.h_shm_mapping));
    if (ctx.d_residency_table) cudaFree(ctx.d_residency_table);
    if (ctx.d_expert_cache_slab) cudaFree(ctx.d_expert_cache_slab);
    if (ctx.main_session.d_sbuf) cudaFree(ctx.main_session.d_sbuf);
    for (uint32_t b = 0; b < ctx.n_batch_slots && b < 8; ++b) {
        if (ctx.batch_sessions[b].d_sbuf) cudaFree(ctx.batch_sessions[b].d_sbuf);
    }
    if (ctx.d_mtp_dhead) cudaFree(ctx.d_mtp_dhead);
    if (ctx.d_mtp_dvocab) cudaFree(ctx.d_mtp_dvocab);
    if (ctx.d_mtp_experts) cudaFree(ctx.d_mtp_experts);
    if (ctx.d_mtp_dense4) cudaFree(ctx.d_mtp_dense4);
    if (ctx.d_mtp_dense) cudaFree(ctx.d_mtp_dense);
    if (ctx.native_embed_from_baked_shm != 0) {
        if (ctx.h_native_embed_host) (void) cudaHostUnregister(ctx.h_native_embed_host);
        if (ctx.h_baked_embed_view) UnmapViewOfFile(ctx.h_baked_embed_view);
        if (ctx.h_baked_embed_mapping) CloseHandle(static_cast<HANDLE>(ctx.h_baked_embed_mapping));
    } else if (ctx.h_native_embed_host) {
        cudaFreeHost(ctx.h_native_embed_host);
    } else if (ctx.d_native_embed_dev) {
        cudaFree(const_cast<void*>(ctx.d_native_embed_dev));
    }
    if (ctx.d_lm_head_scratch) cudaFree(ctx.d_lm_head_scratch);
    if (ctx.h_lm_head_host) cudaFreeHost(ctx.h_lm_head_host);
    else if (ctx.d_lm_head) cudaFree(ctx.d_lm_head);
    if (ctx.d_native_dense_scratch) cudaFree(ctx.d_native_dense_scratch);
    for (uint32_t i = 0; i < ctx.n_native_dense_allocs; ++i) {
        if (ctx.d_native_dense_allocs[i]) cudaFree(ctx.d_native_dense_allocs[i]);
    }
    if (ctx.d_dense_trunk) cudaFree(ctx.d_dense_trunk);
    (void) cudaGetLastError();
}
#endif

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#if !defined(_WIN32)
    (void) argc; (void) argv;
    std::fprintf(stderr, "strata-host: Windows-only Layer 3 hot-reload host\n");
    return 1;
#else
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);

    // Locate strata-runtime.dll beside strata-host.exe (or --runtime-dll override).
    wchar_t raw_exe[MAX_PATH * 2] = {};
    GetModuleFileNameW(nullptr, raw_exe, static_cast<DWORD>(sizeof(raw_exe) / sizeof(raw_exe[0])));
    const fs::path exe_dir = fs::path(raw_exe).parent_path();
    fs::path default_dll = exe_dir / "strata-runtime.dll";

    // Filter host-only flag --runtime-dll <path> before forwarding args to strata-runtime.dll.
    bool is_serve = false;
    bool quick_meta = false;
    std::vector<char*> fwd_argv;
    fwd_argv.reserve(static_cast<size_t>(argc));
    fwd_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--runtime-dll") == 0 && i + 1 < argc) {
            default_dll = fs::path(argv[++i]);
            continue;
        }
        if (std::strcmp(argv[i], "--serve") == 0) is_serve = true;
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0 ||
            std::strcmp(argv[i], "--families") == 0 || std::strcmp(argv[i], "--help") == 0 ||
            std::strcmp(argv[i], "-h") == 0) {
            quick_meta = true;
        }
        fwd_argv.push_back(argv[i]);
    }

    // Establish single CUDA0 Primary Context before loading the first runtime DLL (unless --version/--help).
    if (!quick_meta) {
        const cudaError_t ce = cudaSetDevice(0);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "strata-host: cudaSetDevice(0) failed: %s\n", cudaGetErrorString(ce));
            return 1;
        }
        (void) cudaFree(0);
    }

    std::error_code ec;
    const fs::path temp_root = fs::temp_directory_path(ec);
    const fs::path hot_dir = (!ec && !temp_root.empty() ? temp_root : exe_dir) /
                             ("strata_hot_cache_" + std::to_string(GetCurrentProcessId()));
    fs::create_directories(hot_dir, ec);

    HostState host_state;
    // Start persistent host-owned stdin reader thread when running in --serve mode.
    if (is_serve) {
        std::thread([&host_state] {
            std::string l, buf;
            size_t scanned = 0;
            char chunk[65536];
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    const size_t nlpos = buf.find('\n', scanned);
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        scanned = 0;
                        return true;
                    }
                    scanned = buf.size();
                    const int n = _read(0, chunk, static_cast<unsigned>(sizeof chunk));
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        scanned = 0;
                        return true;
                    }
                    buf.append(chunk, static_cast<size_t>(n));
                }
            };
            while (getline_fd(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") {
                    InterlockedExchange(reinterpret_cast<volatile LONG*>(&host_state.stop_req), 1);
                    continue;
                }
                std::lock_guard<std::mutex> lk(host_state.mu);
                if (l.rfind("GEN ", 0) == 0 || l.rfind("GENI ", 0) == 0 || l.rfind("BGEN ", 0) == 0) {
                    InterlockedExchange(reinterpret_cast<volatile LONG*>(&host_state.stop_req), 0);
                }
                host_state.lines.push_back(std::move(l));
                host_state.cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(host_state.mu);
            host_state.eof = true;
            host_state.cv.notify_one();
        }).detach();
    }

    StrataSubstrateContext ctx{};
    ctx.abi_version = STRATA_RUNTIME_ABI_VERSION;
    ctx.generation_id = 1u;
    ctx.host_alloc = &host_alloc_cb;
    ctx.host_free = &host_free_cb;
    ctx.host_opaque = &host_state;
    ctx.read_serve_line = is_serve ? &read_serve_line_cb : nullptr;
    ctx.read_serve_line_timeout = is_serve ? &read_serve_line_timeout_cb : nullptr;
    ctx.free_serve_line = is_serve ? &free_serve_line_cb : nullptr;
    ctx.h_stop_req = &host_state.stop_req;

    LoadedRuntime active_rt{};
    std::string err;
    if (!load_shadow_dll(default_dll, hot_dir, ctx.generation_id, active_rt, err)) {
        std::fprintf(stderr, "strata-host: failed to load initial runtime DLL (%s)\n", err.c_str());
        return 1;
    }
    const fs::path rollback_dll = hot_dir / "rollback_backup.dll";

    int final_exit = 0;
    for (;;) {
        char ebuf[512] = {};
        const int rc = active_rt.api->run_session(&ctx, static_cast<int>(fwd_argv.size()), fwd_argv.data(),
                                                  ebuf, sizeof ebuf);
        if (rc == STRATA_RT_OK) {
            final_exit = 0;
            break;
        }
        if (rc == STRATA_RT_ERR_CUDA_STICKY || ctx.has_sticky_fault != 0) {
            trigger_sticky_escape(hot_dir, ctx, ebuf[0] ? ebuf : ctx.last_error);
        }
        if (rc == STRATA_RT_RELOAD_REQUESTED) {
            ctx.reload_start_us = steady_now_us();
            char uerr[256] = {};
            const int urc = active_rt.api->prepare_hot_unload(&ctx, uerr, sizeof uerr);
            if (urc == STRATA_RT_ERR_CUDA_STICKY || ctx.has_sticky_fault != 0) {
                trigger_sticky_escape(hot_dir, ctx, uerr[0] ? uerr : "prepare_hot_unload sticky fault");
            }
            // L3-GAP03: O(1) atomic rename of unloaded shadow DLL to rollback_backup.dll (0.02 ms vs 60 ms 42.6 MB copy).
            const fs::path prev_shadow = active_rt.shadow_path;
            unload_shadow_dll(active_rt, /*keep_file=*/true);
            fs::remove(rollback_dll, ec);
            fs::rename(prev_shadow, rollback_dll, ec);
            if (ec) {
                ec.clear();
                fs::copy_file(prev_shadow, rollback_dll, fs::copy_options::overwrite_existing, ec);
                fs::remove(prev_shadow, ec);
            }

            const fs::path next_src = (ctx.pending_reload_path[0] != '\0')
                ? fs::path(ctx.pending_reload_path) : default_dll;
            ctx.pending_reload_path[0] = '\0';
            ctx.rolled_back = 0;
            ctx.rollback_reason[0] = '\0';
            ctx.last_error[0] = '\0';

            const uint32_t next_gen = ctx.generation_id + 1u;
            LoadedRuntime cand_rt{};
            std::string lerr;
            if (!load_shadow_dll(next_src, hot_dir, next_gen, cand_rt, lerr)) {
                // Atomic rollback to previous working generation!
                std::fprintf(stderr, "strata-host: reload candidate failed (%s); rolling back to previous DLL\n",
                             lerr.c_str());
                std::string rerr;
                if (!load_shadow_dll(rollback_dll, hot_dir, next_gen + 1000u, active_rt, rerr)) {
                    std::fprintf(stderr, "strata-host: FATAL rollback load failed: %s\n", rerr.c_str());
                    final_exit = 1;
                    break;
                }
                ctx.rolled_back = 1u;
                std::snprintf(ctx.rollback_reason, sizeof ctx.rollback_reason, "%s", lerr.c_str());
                continue;
            }
            ctx.generation_id = next_gen;
            active_rt = std::move(cand_rt);
            continue;
        }

        // Non-sticky error during generation >= 2 init/warmup -> atomic rollback to rollback_backup.dll!
        if (ctx.generation_id >= 2u && ctx.substrate_initialized != 0 && ctx.rolled_back == 0 &&
            fs::is_regular_file(rollback_dll, ec)) {
            const std::string fail_msg = ebuf[0] ? ebuf : (ctx.last_error[0] ? ctx.last_error : "init failed");
            std::fprintf(stderr, "strata-host: gen %u failed (%s); rolling back to previous DLL\n",
                         ctx.generation_id, fail_msg.c_str());
            unload_shadow_dll(active_rt);
            std::string rerr;
            if (!load_shadow_dll(rollback_dll, hot_dir, ctx.generation_id + 1000u, active_rt, rerr)) {
                std::fprintf(stderr, "strata-host: FATAL rollback load failed: %s\n", rerr.c_str());
                final_exit = 1;
                break;
            }
            ctx.generation_id -= 1u;
            ctx.rolled_back = 1u;
            std::snprintf(ctx.rollback_reason, sizeof ctx.rollback_reason, "%s", fail_msg.c_str());
            continue;
        }

        std::fprintf(stderr, "strata-host: runtime exited with code %d (%s)\n", rc, ebuf);
        final_exit = 1;
        break;
    }

    unload_shadow_dll(active_rt);
    if (!quick_meta) cleanup_substrate_gpu(ctx);
    fs::remove_all(hot_dir, ec);
    return final_exit;
#endif
}
