// src/program/substrate_main.cpp - Layer 2 Pure-Win32 Cold Weight Substrate Daemon (strata-substrate.exe).
//
// ZERO CUDA dependency by design: GPU Sticky Faults in any engine process can never taint
// the 35.73 GiB named shared-memory weight substrate held by this process.
#include "strata/core/substrate_shm.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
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

namespace {

using Clock = std::chrono::steady_clock;

#if defined(_WIN32)
HANDLE g_quit_event = nullptr;

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            if (g_quit_event != nullptr) SetEvent(g_quit_event);
            return TRUE;
        default:
            return FALSE;
    }
}
#endif

// Exact GGML (block_elems, block_bytes) ratios so mixed gu_type/d_type layers compute exact
// gate/up/down byte spans directly from native_experts.txt without linking ggml or CUDA.
bool ggml_type_ratio(int t, uint64_t& block_elems, uint64_t& block_bytes) {
    switch (t) {
        case 0:  block_elems = 1;   block_bytes = 4;   return true;  // F32
        case 1:  block_elems = 1;   block_bytes = 2;   return true;  // F16
        case 2:  block_elems = 32;  block_bytes = 18;  return true;  // Q4_0
        case 3:  block_elems = 32;  block_bytes = 20;  return true;  // Q4_1
        case 6:  block_elems = 32;  block_bytes = 22;  return true;  // Q5_0
        case 7:  block_elems = 32;  block_bytes = 24;  return true;  // Q5_1
        case 8:  block_elems = 32;  block_bytes = 34;  return true;  // Q8_0
        case 9:  block_elems = 32;  block_bytes = 36;  return true;  // Q8_1
        case 10: block_elems = 256; block_bytes = 84;  return true;  // Q2_K
        case 11: block_elems = 256; block_bytes = 110; return true;  // Q3_K
        case 12: block_elems = 256; block_bytes = 144; return true;  // Q4_K
        case 13: block_elems = 256; block_bytes = 176; return true;  // Q5_K
        case 14: block_elems = 256; block_bytes = 210; return true;  // Q6_K
        case 15: block_elems = 256; block_bytes = 292; return true;  // Q8_K
        case 16: block_elems = 256; block_bytes = 66;  return true;  // IQ2_XXS
        case 17: block_elems = 256; block_bytes = 74;  return true;  // IQ2_XS
        case 18: block_elems = 256; block_bytes = 98;  return true;  // IQ3_XXS
        case 19: block_elems = 256; block_bytes = 50;  return true;  // IQ1_S
        case 20: block_elems = 32;  block_bytes = 18;  return true;  // IQ4_NL
        case 21: block_elems = 256; block_bytes = 110; return true;  // IQ3_S
        case 22: block_elems = 256; block_bytes = 82;  return true;  // IQ2_S
        case 23: block_elems = 256; block_bytes = 136; return true;  // IQ4_XS
        case 29: block_elems = 256; block_bytes = 56;  return true;  // IQ1_M
        case 30: block_elems = 1;   block_bytes = 2;   return true;  // BF16
        default: return false;
    }
}

struct LayerSpec {
    int64_t layer = 0;
    uint64_t blob_bytes = 0;
    uint64_t file_offset = 0;  // for experts.bin mode
    bool has_gguf = false;
    uint64_t role_off[3] = {0, 0, 0};
    uint64_t role_bytes[3] = {0, 0, 0};
    std::string role_file[3];
};

struct PackPlan {
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    bool use_experts_bin = false;
    std::string experts_bin_path;
    std::vector<LayerSpec> layers;
};

bool parse_pack_plan(const std::string& pack_dir, const std::string& native_gguf,
                     uint32_t hint_layers, uint32_t hint_experts,
                     PackPlan& out, std::string& err) {
    namespace fs = std::filesystem;
    const std::string ne_path = pack_dir + "/native_experts.txt";
    const std::string eb_path = pack_dir + "/experts.bin";
    const bool has_eb = fs::is_regular_file(eb_path);

    if (fs::is_regular_file(ne_path)) {
        std::ifstream in(ne_path);
        if (!in) {
            err = "cannot open " + ne_path;
            return false;
        }
        uint32_t parsed_experts = hint_experts;
        std::string line;
        std::map<int64_t, LayerSpec> by_layer;
        const size_t cut = native_gguf.find_last_of("/\\");
        const std::string gguf_dir = cut == std::string::npos ? std::string() : native_gguf.substr(0, cut + 1);

        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '#') {
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) {
                    const long long ne = std::atoll(line.c_str() + at + 10);
                    if (ne > 0) parsed_experts = static_cast<uint32_t>(ne);
                }
                continue;
            }
            std::istringstream ss(line);
            long long l = -1, gt = -1, dt = -1;
            unsigned long long off = 0, blob = 0, go = 0, uo = 0, dox = 0;
            if (!(ss >> l >> gt >> dt >> off >> blob) || l < 0 || blob == 0) {
                err = "malformed native_experts.txt line: " + line;
                return false;
            }
            LayerSpec ls{};
            ls.layer = l;
            ls.blob_bytes = blob;
            ls.file_offset = off;
            if (ss >> go >> uo >> dox) {
                ls.has_gguf = true;
                ls.role_off[0] = go;
                ls.role_off[1] = uo;
                ls.role_off[2] = dox;
                if (gt == dt) {
                    if (blob % 3 != 0) {
                        err = "native_experts.txt: equal gu/d type blob not divisible by 3";
                        return false;
                    }
                    ls.role_bytes[0] = blob / 3;
                    ls.role_bytes[1] = blob / 3;
                    ls.role_bytes[2] = blob / 3;
                } else {
                    uint64_t ge = 0, gb = 0, de = 0, db = 0;
                    if (!ggml_type_ratio(static_cast<int>(gt), ge, gb) ||
                        !ggml_type_ratio(static_cast<int>(dt), de, db)) {
                        err = "unsupported GGML quant type in native_experts.txt";
                        return false;
                    }
                    // gate_bytes / down_bytes = (gb / ge) / (db / de) = (gb * de) / (db * ge)
                    const uint64_t gu_w = gb * de;
                    const uint64_t dn_w = db * ge;
                    const uint64_t total_w = 2 * gu_w + dn_w;
                    if (total_w == 0 || (blob * gu_w) % total_w != 0) {
                        err = "cannot derive exact role sizes from blob_bytes in native_experts.txt";
                        return false;
                    }
                    ls.role_bytes[0] = (blob * gu_w) / total_w;
                    ls.role_bytes[1] = ls.role_bytes[0];
                    ls.role_bytes[2] = blob - 2 * ls.role_bytes[0];
                }
                std::string shard;
                if (ss >> shard) {
                    std::vector<std::string> parts;
                    for (size_t from = 0;;) {
                        const size_t comma = shard.find(',', from);
                        parts.push_back(shard.substr(from, comma == std::string::npos ? comma : comma - from));
                        if (comma == std::string::npos) break;
                        from = comma + 1;
                    }
                    for (int r = 0; r < 3; ++r) {
                        const std::string& p = (parts.size() == 3) ? parts[r] : parts[0];
                        ls.role_file[r] = p.empty() ? native_gguf : (gguf_dir + p);
                    }
                } else {
                    for (int r = 0; r < 3; ++r) ls.role_file[r] = native_gguf;
                }
            }
            by_layer[l] = std::move(ls);
        }
        if (by_layer.empty()) {
            err = "native_experts.txt has no layer rows";
            return false;
        }
        if (parsed_experts == 0) {
            err = "cannot determine n_experts from native_experts.txt (pass --n-experts)";
            return false;
        }
        out.n_layers = static_cast<uint32_t>(by_layer.size());
        out.n_experts = parsed_experts;
        out.layers.resize(out.n_layers);
        for (uint32_t l = 0; l < out.n_layers; ++l) {
            auto it = by_layer.find(l);
            if (it == by_layer.end()) {
                err = "native_experts.txt missing layer " + std::to_string(l);
                return false;
            }
            out.layers[l] = std::move(it->second);
        }
        out.use_experts_bin = has_eb || !out.layers[0].has_gguf;
        out.experts_bin_path = eb_path;
        if (!out.use_experts_bin && native_gguf.empty()) {
            err = "pack has no experts.bin; --native <gguf> is required";
            return false;
        }
        return true;
    }

    // Fallback: canonical/synthetic pack with experts.bin only.
    if (!has_eb) {
        err = "pack directory has neither native_experts.txt nor experts.bin: " + pack_dir;
        return false;
    }
    if (hint_layers == 0 || hint_experts == 0) {
        err = "canonical experts.bin pack requires --n-layers and --n-experts";
        return false;
    }
    const uint64_t eb_size = fs::file_size(eb_path);
    const uint64_t total_exp = static_cast<uint64_t>(hint_layers) * static_cast<uint64_t>(hint_experts);
    if (total_exp == 0 || eb_size == 0 || eb_size % total_exp != 0) {
        err = "experts.bin size is not evenly divisible by n_layers * n_experts";
        return false;
    }
    const uint64_t blob = eb_size / total_exp;
    out.n_layers = hint_layers;
    out.n_experts = hint_experts;
    out.use_experts_bin = true;
    out.experts_bin_path = eb_path;
    out.layers.resize(hint_layers);
    for (uint32_t l = 0; l < hint_layers; ++l) {
        out.layers[l].layer = l;
        out.layers[l].blob_bytes = blob;
        out.layers[l].file_offset = static_cast<uint64_t>(l) * static_cast<uint64_t>(hint_experts) * blob;
    }
    return true;
}

bool read_profile_ranking(const std::string& path, uint32_t n_layers, uint32_t n_experts,
                          std::vector<std::pair<int16_t, int16_t>>& out_ranked, std::string& err) {
    out_ranked.clear();
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    std::vector<uint8_t> seen(total, 0);
    if (!path.empty()) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            err = "cannot open expert profile: " + path;
            return false;
        }
        char magic[4] = {};
        uint32_t hdr[5] = {};
        if (std::fread(magic, 1, 4, f) != 4 || std::fread(hdr, 4, 5, f) != 5 ||
            std::memcmp(magic, "STRP", 4) != 0 || hdr[0] != 1u) {
            std::fclose(f);
            err = "invalid STRP v1 profile header: " + path;
            return false;
        }
        if (hdr[1] != n_layers || hdr[2] != n_experts) {
            std::fclose(f);
            err = "profile geometry mismatch in " + path;
            return false;
        }
        const uint32_t n_ranked = hdr[4];
        std::vector<uint16_t> pairs(static_cast<size_t>(n_ranked) * 2);
        if (n_ranked > 0 && std::fread(pairs.data(), 2, pairs.size(), f) != pairs.size()) {
            std::fclose(f);
            err = "truncated STRP pairs in " + path;
            return false;
        }
        std::fclose(f);
        out_ranked.reserve(total);
        for (uint32_t i = 0; i < n_ranked; ++i) {
            const uint16_t l = pairs[static_cast<size_t>(i) * 2];
            const uint16_t e = pairs[static_cast<size_t>(i) * 2 + 1];
            if (l < n_layers && e < n_experts) {
                const size_t idx = static_cast<size_t>(l) * n_experts + e;
                if (!seen[idx]) {
                    seen[idx] = 1;
                    out_ranked.emplace_back(static_cast<int16_t>(l), static_cast<int16_t>(e));
                }
            }
        }
    }
    // Append every remaining (layer, expert) so 100% of experts live in the shared segment.
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t e = 0; e < n_experts; ++e) {
            const size_t idx = static_cast<size_t>(l) * n_experts + e;
            if (!seen[idx]) {
                seen[idx] = 1;
                out_ranked.emplace_back(static_cast<int16_t>(l), static_cast<int16_t>(e));
            }
        }
    }
    return true;
}

#if defined(_WIN32)
struct MappedReadFile {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE map = nullptr;
    const uint8_t* base = nullptr;
    uint64_t bytes = 0;

    bool open(const std::string& path, std::string& err) {
        close();
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> wpath(static_cast<size_t>(wlen > 0 ? wlen : 1));
        if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
        file = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            err = "CreateFileW failed for " + path;
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(file, &sz) || sz.QuadPart <= 0) {
            close();
            err = "GetFileSizeEx failed for " + path;
            return false;
        }
        bytes = static_cast<uint64_t>(sz.QuadPart);
        map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map) {
            close();
            err = "CreateFileMappingW failed for " + path;
            return false;
        }
        void* v = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
        if (!v) {
            close();
            err = "MapViewOfFile failed for " + path;
            return false;
        }
        base = static_cast<const uint8_t*>(v);
        return true;
    }

    void close() {
        if (base) { UnmapViewOfFile(base); base = nullptr; }
        if (map) { CloseHandle(map); map = nullptr; }
        if (file != INVALID_HANDLE_VALUE) { CloseHandle(file); file = INVALID_HANDLE_VALUE; }
        bytes = 0;
    }

    ~MappedReadFile() { close(); }
};
#endif

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out += c;
    }
    return out;
}

void print_usage() {
    std::fprintf(stderr,
        "Usage: strata-substrate <--hold|--status|--stop> --pack <dir> [--native <gguf>] "
        "[--expert-profile <bin>] [--mtp <dir>] [--auto-unlock-low-ram-gib N] "
        "[--n-layers N --n-experts N] [--threads N]\n");
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(_WIN32)
    (void) argc; (void) argv;
    std::fprintf(stderr, "strata-substrate: Windows-only WDDM named shared-memory daemon\n");
    return 1;
#else
    std::string mode;
    std::string pack_dir;
    std::string native_gguf;
    std::string profile_path;
    std::string mtp_dir;
    uint64_t auto_unlock_low_ram_gib = 6;
    uint32_t hint_layers = 0;
    uint32_t hint_experts = 0;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-substrate: %s requires a value\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--hold") mode = "hold";
        else if (a == "--status") mode = "status";
        else if (a == "--stop") mode = "stop";
        else if (a == "--pack") pack_dir = next("--pack");
        else if (a == "--native") native_gguf = next("--native");
        else if (a == "--expert-profile") profile_path = next("--expert-profile");
        else if (a == "--mtp") mtp_dir = next("--mtp");
        else if (a == "--auto-unlock-low-ram-gib") auto_unlock_low_ram_gib = std::strtoull(next("--auto-unlock-low-ram-gib").c_str(), nullptr, 10);
        else if (a == "--n-layers") hint_layers = static_cast<uint32_t>(std::strtoul(next("--n-layers").c_str(), nullptr, 10));
        else if (a == "--n-experts") hint_experts = static_cast<uint32_t>(std::strtoul(next("--n-experts").c_str(), nullptr, 10));
        else if (a == "--threads") threads = std::atoi(next("--threads").c_str());
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else {
            std::fprintf(stderr, "strata-substrate: unknown option %s\n", a.c_str());
            return 2;
        }
    }

    if (mode.empty() || pack_dir.empty()) {
        print_usage();
        return 2;
    }

    const uint64_t fp = strata::core::compute_substrate_fingerprint(pack_dir, native_gguf, profile_path);
    const std::string shm_name = strata::core::compute_substrate_shm_name(pack_dir, native_gguf, profile_path);
    const std::string baked_shm_name = strata::core::compute_substrate_baked_shm_name(pack_dir, native_gguf, profile_path);
    const std::string quit_name = strata::core::compute_substrate_quit_event_name(pack_dir, native_gguf, profile_path);

    if (mode == "status") {
        strata::core::ShmSubstrateView view;
        std::string err;
        if (view.open_readonly(shm_name, err)) {
            const auto* h = view.header();
            std::printf("{\"status\":\"ready\",\"shm_name\":\"%s\",\"holder_pid\":%u,\"total_bytes\":%llu,"
                        "\"dense_bytes\":%llu,\"mtp_bytes\":%llu,\"experts_bytes\":%llu,\"total_experts\":%u,"
                        "\"n_layers\":%u,\"n_experts_per_layer\":%u}\n",
                        json_escape(shm_name).c_str(), h->holder_pid,
                        static_cast<unsigned long long>(h->total_shm_bytes),
                        static_cast<unsigned long long>(h->dense_bytes),
                        static_cast<unsigned long long>(h->mtp_bytes),
                        static_cast<unsigned long long>(h->experts_total_bytes),
                        h->total_experts, h->n_layers, h->n_experts_per_layer);
            std::fflush(stdout);
            return 0;
        }
        std::printf("{\"status\":\"absent\",\"shm_name\":\"%s\",\"reason\":\"%s\"}\n",
                    json_escape(shm_name).c_str(), json_escape(err).c_str());
        std::fflush(stdout);
        return 1;
    }

    if (mode == "stop") {
        HANDLE hQuit = OpenEventA(EVENT_MODIFY_STATE, FALSE, quit_name.c_str());
        if (hQuit != nullptr) {
            SetEvent(hQuit);
            CloseHandle(hQuit);
        }
        // Poll up to 10 s for the mapping to close cleanly.
        bool gone = false;
        for (int iter = 0; iter < 100; ++iter) {
            HANDLE hProbe = OpenFileMappingA(FILE_MAP_READ, FALSE, shm_name.c_str());
            if (hProbe == nullptr) { gone = true; break; }
            CloseHandle(hProbe);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::printf("{\"status\":\"%s\",\"shm_name\":\"%s\"}\n",
                    gone ? "stopped" : "timeout", json_escape(shm_name).c_str());
        std::fflush(stdout);
        return gone ? 0 : 1;
    }

    // ---- --hold mode ----
    // Idempotent check: if already resident and ready, return immediately.
    {
        strata::core::ShmSubstrateView existing;
        std::string ign;
        if (existing.open_readonly(shm_name, ign)) {
            const auto* h = existing.header();
            std::printf("{\"status\":\"ready\",\"already_running\":true,\"shm_name\":\"%s\",\"holder_pid\":%u,"
                        "\"total_bytes\":%llu,\"dense_bytes\":%llu,\"experts_bytes\":%llu,\"total_experts\":%u}\n",
                        json_escape(shm_name).c_str(), h->holder_pid,
                        static_cast<unsigned long long>(h->total_shm_bytes),
                        static_cast<unsigned long long>(h->dense_bytes),
                        static_cast<unsigned long long>(h->experts_total_bytes),
                        h->total_experts);
            std::fflush(stdout);
            return 0;
        }
    }

    const auto t0 = Clock::now();
    PackPlan plan;
    std::string err;
    if (!parse_pack_plan(pack_dir, native_gguf, hint_layers, hint_experts, plan, err)) {
        std::fprintf(stderr, "strata-substrate: %s\n", err.c_str());
        return 1;
    }

    std::vector<std::pair<int16_t, int16_t>> ranked;
    if (!read_profile_ranking(profile_path, plan.n_layers, plan.n_experts, ranked, err)) {
        std::fprintf(stderr, "strata-substrate: %s\n", err.c_str());
        return 1;
    }

    const uint32_t total_experts = static_cast<uint32_t>(ranked.size());
    namespace fs = std::filesystem;
    const std::string dense_path = pack_dir + "/dense.bin";
    const uint64_t dense_bytes = fs::is_regular_file(dense_path) ? fs::file_size(dense_path) : 0;
    const std::string mtp_dense_path = !mtp_dir.empty() ? (mtp_dir + "/dense.bin") : std::string();
    const uint64_t mtp_bytes = (!mtp_dense_path.empty() && fs::is_regular_file(mtp_dense_path))
        ? fs::file_size(mtp_dense_path) : 0;

    // Pre-compute exact 256-byte aligned relative offsets for all profile-ordered experts.
    std::vector<StrataShmExpertRankEntry> rank_entries(total_experts);
    std::vector<int32_t> rev_table(total_experts, -1);
    uint64_t exp_cursor = 0;
    uint64_t max_stride = 0;
    for (uint32_t r = 0; r < total_experts; ++r) {
        const int16_t l = ranked[r].first;
        const int16_t e = ranked[r].second;
        const uint64_t blen = plan.layers[static_cast<size_t>(l)].blob_bytes;
        const uint64_t stride = strata::core::shm_align_up(blen, STRATA_EXPERT_BLOB_ALIGN);
        if (stride > max_stride) max_stride = stride;
        rank_entries[r].layer = l;
        rank_entries[r].expert = e;
        rank_entries[r].rank = r;
        rank_entries[r].rel_offset = exp_cursor;
        rank_entries[r].byte_len = blen;
        rank_entries[r].fnv1a_hash = 0;
        rev_table[static_cast<size_t>(l) * plan.n_experts + static_cast<size_t>(e)] = static_cast<int32_t>(r);
        exp_cursor += stride;
    }
    const uint64_t experts_total_bytes = exp_cursor;

    const uint64_t off_header = 0;
    const uint64_t off_ranks = strata::core::shm_align_up(sizeof(StrataShmSubstrateHeader), 256);
    const uint64_t ranks_bytes = static_cast<uint64_t>(total_experts) * sizeof(StrataShmExpertRankEntry);
    const uint64_t off_rev = strata::core::shm_align_up(off_ranks + ranks_bytes, 256);
    const uint64_t rev_bytes = static_cast<uint64_t>(total_experts) * sizeof(int32_t);
    const uint64_t off_dense = strata::core::shm_align_up(off_rev + rev_bytes, STRATA_SUBSTRATE_PAGE_ALIGN);
    const uint64_t off_mtp = strata::core::shm_align_up(off_dense + dense_bytes, STRATA_SUBSTRATE_PAGE_ALIGN);
    const uint64_t off_experts = strata::core::shm_align_up(off_mtp + mtp_bytes, STRATA_SUBSTRATE_PAGE_ALIGN);
    const uint64_t total_shm_bytes = strata::core::shm_align_up(off_experts + experts_total_bytes,
                                                                STRATA_SUBSTRATE_PAGE_ALIGN);

    // Open source files before allocating huge shared section so bad paths fail fast.
    MappedReadFile dense_map;
    if (dense_bytes > 0 && !dense_map.open(dense_path, err)) {
        std::fprintf(stderr, "strata-substrate: %s\n", err.c_str());
        return 1;
    }
    MappedReadFile mtp_map;
    if (mtp_bytes > 0 && !mtp_map.open(mtp_dense_path, err)) {
        std::fprintf(stderr, "strata-substrate: %s\n", err.c_str());
        return 1;
    }
    MappedReadFile experts_bin_map;
    std::map<std::string, std::unique_ptr<MappedReadFile>> gguf_maps;
    if (plan.use_experts_bin) {
        if (!experts_bin_map.open(plan.experts_bin_path, err)) {
            std::fprintf(stderr, "strata-substrate: %s\n", err.c_str());
            return 1;
        }
    } else {
        for (const auto& ls : plan.layers) {
            for (int role = 0; role < 3; ++role) {
                const std::string& p = ls.role_file[role];
                if (gguf_maps.find(p) == gguf_maps.end()) {
                    auto mf = std::make_unique<MappedReadFile>();
                    if (!mf->open(p, err)) {
                        std::fprintf(stderr, "strata-substrate: %s\n", err.c_str());
                        return 1;
                    }
                    gguf_maps.emplace(p, std::move(mf));
                }
            }
        }
    }

    HANDLE hQuit = CreateEventA(nullptr, TRUE, FALSE, quit_name.c_str());
    if (!hQuit) {
        std::fprintf(stderr, "strata-substrate: CreateEventA failed (%lu)\n", GetLastError());
        return 1;
    }
    ResetEvent(hQuit);
    g_quit_event = hQuit;
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

    HANDLE hMap = CreateFileMappingA(
        INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
        static_cast<DWORD>(total_shm_bytes >> 32),
        static_cast<DWORD>(total_shm_bytes & 0xFFFFFFFFull),
        shm_name.c_str());
    if (!hMap) {
        std::fprintf(stderr, "strata-substrate: CreateFileMappingA(%.2f GiB) failed (%lu)\n",
                     static_cast<double>(total_shm_bytes) / 1073741824.0, GetLastError());
        CloseHandle(hQuit);
        return 1;
    }
    uint8_t* base = static_cast<uint8_t*>(
        MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, static_cast<SIZE_T>(total_shm_bytes)));
    if (!base) {
        std::fprintf(stderr, "strata-substrate: MapViewOfFile(%.2f GiB) failed (%lu)\n",
                     static_cast<double>(total_shm_bytes) / 1073741824.0, GetLastError());
        CloseHandle(hMap);
        CloseHandle(hQuit);
        return 1;
    }

    // Zero header & metadata region.
    std::memset(base, 0, static_cast<size_t>(off_dense));

    // Populate dense.bin & optional mtp dense.bin in parallel chunks.
    const int n_threads = threads > 0 ? threads
        : static_cast<int>(std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency())));

    auto parallel_copy = [&](uint8_t* dst, const uint8_t* src, uint64_t len) {
        if (len == 0) return;
        const int nt = len < (4ull << 20) ? 1 : n_threads;
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nt));
        const uint64_t chunk = (len + static_cast<uint64_t>(nt) - 1) / static_cast<uint64_t>(nt);
        for (int t = 0; t < nt; ++t) {
            const uint64_t lo = static_cast<uint64_t>(t) * chunk;
            if (lo >= len) break;
            const uint64_t hi = std::min(len, lo + chunk);
            workers.emplace_back([=] { std::memcpy(dst + lo, src + lo, static_cast<size_t>(hi - lo)); });
        }
        for (auto& w : workers) w.join();
    };

    if (dense_bytes > 0) parallel_copy(base + off_dense, dense_map.base, dense_bytes);
    if (mtp_bytes > 0) parallel_copy(base + off_mtp, mtp_map.base, mtp_bytes);

    // Populate all 100% of experts in profile heat order using worker threads.
    std::atomic<uint32_t> next_rank{0};
    std::atomic<bool> copy_failed{false};
    std::vector<std::thread> exp_workers;
    exp_workers.reserve(static_cast<size_t>(n_threads));
    uint8_t* const exp_base = base + off_experts;

    for (int t = 0; t < n_threads; ++t) {
        exp_workers.emplace_back([&] {
            for (;;) {
                const uint32_t r = next_rank.fetch_add(1, std::memory_order_relaxed);
                if (r >= total_experts) break;
                if (copy_failed.load(std::memory_order_relaxed)) break;
                auto& re = rank_entries[r];
                const LayerSpec& ls = plan.layers[static_cast<size_t>(re.layer)];
                uint8_t* dst = exp_base + re.rel_offset;
                if (plan.use_experts_bin) {
                    const uint64_t src_off = ls.file_offset + static_cast<uint64_t>(re.expert) * ls.blob_bytes;
                    if (src_off + ls.blob_bytes > experts_bin_map.bytes) {
                        copy_failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    std::memcpy(dst, experts_bin_map.base + src_off, static_cast<size_t>(ls.blob_bytes));
                } else {
                    uint64_t at = 0;
                    for (int role = 0; role < 3; ++role) {
                        const MappedReadFile& mf = *gguf_maps.at(ls.role_file[role]);
                        const uint64_t per = ls.role_bytes[role];
                        const uint64_t src_off = ls.role_off[role] + static_cast<uint64_t>(re.expert) * per;
                        if (src_off + per > mf.bytes) {
                            copy_failed.store(true, std::memory_order_relaxed);
                            break;
                        }
                        std::memcpy(dst + at, mf.base + src_off, static_cast<size_t>(per));
                        at += per;
                    }
                }
                // Zero any 256-byte alignment padding after the blob.
                const uint64_t stride = strata::core::shm_align_up(ls.blob_bytes, STRATA_EXPERT_BLOB_ALIGN);
                if (stride > ls.blob_bytes) {
                    std::memset(dst + ls.blob_bytes, 0, static_cast<size_t>(stride - ls.blob_bytes));
                }
            }
        });
    }
    for (auto& w : exp_workers) w.join();

    // Release source file mappings promptly so OS file-cache pages return to Standby list!
    dense_map.close();
    mtp_map.close();
    experts_bin_map.close();
    gguf_maps.clear();

    if (copy_failed.load()) {
        std::fprintf(stderr, "strata-substrate: source file truncated while populating experts\n");
        UnmapViewOfFile(base);
        CloseHandle(hMap);
        CloseHandle(hQuit);
        return 1;
    }

    // Write rank table & reverse lookup table.
    std::memcpy(base + off_ranks, rank_entries.data(), static_cast<size_t>(ranks_bytes));
    std::memcpy(base + off_rev, rev_table.data(), static_cast<size_t>(rev_bytes));

    // Best-effort working-set adjustment & VirtualLock on the shared mapping.
    bool locked_all = false;
    {
        SIZE_T min_ws = 0, max_ws = 0;
        if (GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws, &max_ws)) {
            const SIZE_T need_ws = static_cast<SIZE_T>(total_shm_bytes) + (128ull << 20);
            if (max_ws < need_ws) {
                (void) SetProcessWorkingSetSizeEx(GetCurrentProcess(), need_ws, need_ws + (256ull << 20), 0);
            }
        }
        locked_all = (VirtualLock(base, static_cast<SIZE_T>(total_shm_bytes)) != 0);
    }

    // Companion STRBAK01 GPU-baked shared section (4.25 GiB virtual ceiling, zero CUDA dependency, pages
    // committed lazily only when the first engine boot writes post-conversion GPU blobs; survives engine restarts!).
    HANDLE hBakedMap = nullptr;
    uint64_t baked_cap = 0;
    if (total_shm_bytes >= (256ull << 20)) {
        baked_cap = STRATA_BAKED_DEFAULT_BYTES;
        hBakedMap = CreateFileMappingA(
            INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
            static_cast<DWORD>(baked_cap >> 32),
            static_cast<DWORD>(baked_cap & 0xFFFFFFFFull),
            baked_shm_name.c_str());
        if (hBakedMap != nullptr) {
            void* bh = MapViewOfFile(hBakedMap, FILE_MAP_ALL_ACCESS, 0, 0, STRATA_SUBSTRATE_PAGE_ALIGN);
            if (bh != nullptr) {
                std::memset(bh, 0, STRATA_SUBSTRATE_PAGE_ALIGN);
                auto* bhdr = reinterpret_cast<strata::core::StrataGpuBakedHeader*>(bh);
                bhdr->magic = STRATA_BAKED_MAGIC_U64;
                bhdr->version = STRATA_BAKED_VERSION;
                bhdr->ready_flag = 0u;
                bhdr->total_cap_bytes = baked_cap;
                UnmapViewOfFile(bh);
            }
        }
    }

    // Publish header with memory barrier before flipping ready_flag = 1.
    auto* hdr = reinterpret_cast<StrataShmSubstrateHeader*>(base + off_header);
    hdr->magic = STRATA_SUBSTRATE_MAGIC_U64;
    hdr->version = STRATA_SUBSTRATE_VERSION;
    hdr->ready_flag = 0;
    hdr->holder_pid = GetCurrentProcessId();
    hdr->n_layers = plan.n_layers;
    hdr->n_experts_per_layer = plan.n_experts;
    hdr->total_experts = total_experts;
    hdr->total_shm_bytes = total_shm_bytes;
    hdr->dense_offset = off_dense;
    hdr->dense_bytes = dense_bytes;
    hdr->mtp_offset = off_mtp;
    hdr->mtp_bytes = mtp_bytes;
    hdr->rank_table_offset = off_ranks;
    hdr->reverse_table_offset = off_rev;
    hdr->experts_base_offset = off_experts;
    hdr->experts_total_bytes = experts_total_bytes;
    hdr->expert_stride_bytes = max_stride;
    hdr->pack_fingerprint = fp;
    // Fast structural checksum over rank_entries + first/last 4 KiB of dense/experts.
    uint64_t ghash = strata::core::shm_fnv1a_64(rank_entries.data(), static_cast<size_t>(ranks_bytes));
    if (dense_bytes > 0) {
        ghash = strata::core::shm_fnv1a_64(base + off_dense, static_cast<size_t>(std::min<uint64_t>(4096, dense_bytes)), ghash);
    }
    if (experts_total_bytes > 0) {
        ghash = strata::core::shm_fnv1a_64(base + off_experts, static_cast<size_t>(std::min<uint64_t>(4096, experts_total_bytes)), ghash);
    }
    hdr->global_fnv1a_checksum = ghash;
    MemoryBarrier();
    hdr->ready_flag = 1u;

    const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("{\"status\":\"ready\",\"shm_name\":\"%s\",\"holder_pid\":%u,\"total_bytes\":%llu,"
                "\"dense_bytes\":%llu,\"mtp_bytes\":%llu,\"experts_bytes\":%llu,\"total_experts\":%u,"
                "\"locked\":%s,\"load_ms\":%.1f}\n",
                json_escape(shm_name).c_str(), hdr->holder_pid,
                static_cast<unsigned long long>(total_shm_bytes),
                static_cast<unsigned long long>(dense_bytes),
                static_cast<unsigned long long>(mtp_bytes),
                static_cast<unsigned long long>(experts_total_bytes),
                total_experts, locked_all ? "true" : "false", load_ms);
    std::fflush(stdout);

    // Wait loop: poll quit event every 2 s; auto-unlock hot GPU-resident prefix if system RAM dips.
    bool prefix_unlocked = false;
    const uint32_t hot_prefix_n = std::min<uint32_t>(4096u, total_experts);
    const uint64_t hot_prefix_bytes = (hot_prefix_n > 0 && hot_prefix_n < total_experts)
        ? rank_entries[hot_prefix_n].rel_offset : 0;

    for (;;) {
        const DWORD wr = WaitForSingleObject(hQuit, 2000);
        if (wr == WAIT_OBJECT_0) break;
        if (locked_all && !prefix_unlocked && auto_unlock_low_ram_gib > 0 && hot_prefix_bytes > 0) {
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof ms;
            if (GlobalMemoryStatusEx(&ms)) {
                if (ms.ullAvailPhys < (auto_unlock_low_ram_gib << 30)) {
                    (void) VirtualUnlock(base + off_experts, static_cast<SIZE_T>(hot_prefix_bytes));
                    prefix_unlocked = true;
                    std::fprintf(stderr, "strata-substrate: low RAM (%.2f GiB < %llu GiB); unlocked hot prefix %.2f GiB\n",
                                 static_cast<double>(ms.ullAvailPhys) / 1073741824.0,
                                 static_cast<unsigned long long>(auto_unlock_low_ram_gib),
                                 static_cast<double>(hot_prefix_bytes) / 1073741824.0);
                    std::fflush(stderr);
                }
            }
        }
    }

    hdr->ready_flag = 0;
    MemoryBarrier();
    if (hBakedMap != nullptr) CloseHandle(hBakedMap);
    if (locked_all) (void) VirtualUnlock(base, static_cast<SIZE_T>(total_shm_bytes));
    UnmapViewOfFile(base);
    CloseHandle(hMap);
    CloseHandle(hQuit);
    return 0;
#endif
}
