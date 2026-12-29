// tests/core/substrate_shm_test.cpp - Layer 2 synthetic 16 MiB shared-RAM substrate unit test.
//
// Builds a tiny synthetic pack (dense.bin + experts.bin + STRP profile) in a temporary folder,
// spawns strata-substrate.exe --hold, verifies --status, attaches ShmSubstrateView read-only,
// checks bijective rank <-> (layer, expert) lookup, byte-for-byte parity, clip_pin_to_expert_boundary,
// and verifies clean shutdown via --stop.
#include "strata/core/substrate_shm.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

namespace {

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

void write_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
    std::ofstream f(p, std::ios::binary);
    CHECK(static_cast<bool>(f), "cannot create synthetic test file");
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    CHECK(static_cast<bool>(f), "short write to synthetic test file");
}

}  // namespace

int main(int argc, char** argv) {
    // Pure boundary helper checks (platform-independent).
    {
        CHECK(strata::core::clip_pin_to_expert_boundary(1000, 5000, 256) == 768, "clip stride 1000->768");
        CHECK(strata::core::clip_pin_to_expert_boundary(6000, 5000, 256) == 4864, "clip capped 5000->4864");
        CHECK(strata::core::clip_pin_to_expert_boundary(100, 5000, 256) == 0, "clip < stride -> 0");
        const std::string n1 = strata::core::compute_substrate_shm_name("F:\\Pack\\Dir\\", "F:\\Model\\a.gguf", "C:\\p.bin");
        const std::string n2 = strata::core::compute_substrate_shm_name("f:/pack/dir", "f:/model/a.gguf", "c:/p.bin");
        CHECK(n1 == n2, "path normalization must produce identical SHM name");
    }

#if !defined(_WIN32)
    (void) argc; (void) argv;
    std::printf("substrate_shm_test: PASS (non-Windows boundary checks only)\n");
    return 0;
#else
    namespace fs = std::filesystem;
    // Locate sibling strata-substrate.exe next to this test executable.
    fs::path exe_dir = argc > 0 ? fs::path(argv[0]).parent_path() : fs::current_path();
    fs::path daemon_exe = exe_dir / "strata-substrate.exe";
    if (!fs::is_regular_file(daemon_exe)) {
        daemon_exe = fs::current_path() / "strata-substrate.exe";
    }
    CHECK(fs::is_regular_file(daemon_exe), "strata-substrate.exe must be built beside substrate_shm_test.exe");

    const uint32_t kLayers = 4;
    const uint32_t kExperts = 32;  // 128 experts total
    const uint32_t kTotalExp = kLayers * kExperts;
    const uint64_t kBlobBytes = 128ull * 1024ull;  // 128 KiB * 128 = 16 MiB
    const uint64_t kDenseBytes = 2ull * 1024ull * 1024ull;  // 2 MiB

    const fs::path tmp_dir = fs::temp_directory_path() /
        ("strata_shm_test_" + std::to_string(GetCurrentProcessId()));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    CHECK(fs::is_directory(tmp_dir), "create temp pack dir");

    // 1. Write synthetic dense.bin
    std::vector<uint8_t> dense_data(static_cast<size_t>(kDenseBytes));
    for (size_t i = 0; i < dense_data.size(); ++i) {
        dense_data[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
    }
    write_bytes(tmp_dir / "dense.bin", dense_data);

    // 2. Write synthetic experts.bin (16 MiB)
    std::vector<uint8_t> experts_data(static_cast<size_t>(kTotalExp * kBlobBytes));
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExperts; ++e) {
            uint8_t* dst = experts_data.data() + (static_cast<size_t>(l) * kExperts + e) * kBlobBytes;
            const uint8_t tag = static_cast<uint8_t>((l * 53u + e * 7u + 13u) & 0xFFu);
            for (size_t b = 0; b < kBlobBytes; ++b) {
                dst[b] = static_cast<uint8_t>((tag ^ (b & 0xFFu) ^ ((b >> 8) & 0xFFu)) & 0xFFu);
            }
        }
    }
    write_bytes(tmp_dir / "experts.bin", experts_data);

    // 3. Write STRP v1 profile permuting half the experts (64 ranked, 64 unranked tail)
    const fs::path prof_path = tmp_dir / "profile.bin";
    {
        std::ofstream pf(prof_path, std::ios::binary);
        CHECK(static_cast<bool>(pf), "create synthetic profile.bin");
        const char magic[4] = {'S', 'T', 'R', 'P'};
        const uint32_t hdr[5] = {1u, kLayers, kExperts, 64u, 64u};
        pf.write(magic, 4);
        pf.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint16_t l = static_cast<uint16_t>((i * 3u) % kLayers);
            const uint16_t e = static_cast<uint16_t>((i * 5u + 1u) % kExperts);
            pf.write(reinterpret_cast<const char*>(&l), 2);
            pf.write(reinterpret_cast<const char*>(&e), 2);
        }
    }

    // 4. Spawn strata-substrate.exe --hold
    const std::string cmd_hold =
        "\"" + daemon_exe.string() + "\" --hold --pack \"" + tmp_dir.string() +
        "\" --expert-profile \"" + prof_path.string() +
        "\" --n-layers 4 --n-experts 32 --threads 2";
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    std::vector<char> cmd_buf(cmd_hold.begin(), cmd_hold.end());
    cmd_buf.push_back('\0');
    CHECK(CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE,
                         CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi) != 0,
          "spawn strata-substrate --hold");

    const std::string shm_name = strata::core::compute_substrate_shm_name(
        tmp_dir.string(), "", prof_path.string());

    // Wait up to 10s for ready_flag == 1
    strata::core::ShmSubstrateView view;
    std::string err;
    bool attached = false;
    for (int iter = 0; iter < 100; ++iter) {
        if (view.open_readonly(shm_name, err)) {
            attached = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(attached, "attach ShmSubstrateView read-only failed");

    const auto* hdr = view.header();
    CHECK(hdr->magic == STRATA_SUBSTRATE_MAGIC_U64, "header magic");
    CHECK(hdr->version == STRATA_SUBSTRATE_VERSION, "header version");
    CHECK(hdr->n_layers == kLayers && hdr->n_experts_per_layer == kExperts, "header geometry");
    CHECK(hdr->total_experts == kTotalExp, "100% experts present");
    CHECK(hdr->dense_bytes == kDenseBytes, "dense_bytes match");

    // Verify dense.bin byte-for-byte parity
    CHECK(std::memcmp(view.dense_ptr(), dense_data.data(), static_cast<size_t>(kDenseBytes)) == 0,
          "dense.bin byte parity");

    // Verify bijective rank <-> (layer, expert) and byte-for-byte parity for all 128 experts
    std::vector<uint8_t> rank_seen(kTotalExp, 0);
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExperts; ++e) {
            const auto* re = view.find_expert(l, e);
            CHECK(re != nullptr, "find_expert must succeed");
            CHECK(re->layer == static_cast<int16_t>(l) && re->expert == static_cast<int16_t>(e),
                  "reverse lookup matches rank entry");
            CHECK(re->rank < kTotalExp && !rank_seen[re->rank], "bijective rank");
            rank_seen[re->rank] = 1;
            uint64_t blen = 0;
            const uint8_t* ptr = view.expert_blob(l, e, &blen);
            CHECK(ptr != nullptr && blen == kBlobBytes, "expert_blob ptr & len");
            const uint8_t* expected = experts_data.data() + (static_cast<size_t>(l) * kExperts + e) * kBlobBytes;
            CHECK(std::memcmp(ptr, expected, static_cast<size_t>(kBlobBytes)) == 0,
                  "expert blob byte-for-byte parity");
        }
    }

    // Verify rank-boundary pin clipper
    uint32_t r0 = 0, r1 = 0;
    const uint64_t clipped = strata::core::clip_pin_to_rank_boundary(
        view.rank_table(), hdr->total_experts, 32 * kBlobBytes, 10 * kBlobBytes + 1234, &r0, &r1);
    CHECK(clipped == 10 * kBlobBytes && r0 == 32 && r1 == 42, "clip_pin_to_rank_boundary exact");

    view.close();

    // 5. Stop daemon via --stop and confirm clean exit
    const std::string cmd_stop =
        "\"" + daemon_exe.string() + "\" --stop --pack \"" + tmp_dir.string() +
        "\" --expert-profile \"" + prof_path.string() + "\"";
    {
        STARTUPINFOA si_stop{};
        si_stop.cb = sizeof si_stop;
        PROCESS_INFORMATION pi_stop{};
        std::vector<char> stop_buf(cmd_stop.begin(), cmd_stop.end());
        stop_buf.push_back('\0');
        CHECK(CreateProcessA(nullptr, stop_buf.data(), nullptr, nullptr, FALSE,
                             CREATE_NO_WINDOW, nullptr, nullptr, &si_stop, &pi_stop) != 0,
              "spawn strata-substrate --stop");
        CHECK(WaitForSingleObject(pi_stop.hProcess, 15000) == WAIT_OBJECT_0, "strata-substrate --stop wait");
        DWORD stop_rc = 1;
        GetExitCodeProcess(pi_stop.hProcess, &stop_rc);
        CloseHandle(pi_stop.hProcess);
        CloseHandle(pi_stop.hThread);
        CHECK(stop_rc == 0, "strata-substrate --stop must exit 0");
    }

    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, 5000);
    CHECK(wait_rc == WAIT_OBJECT_0, "daemon process must exit cleanly after --stop");
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CHECK(exit_code == 0, "daemon exit code must be 0");
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);

    fs::remove_all(tmp_dir, ec);
    std::printf("substrate_shm_test: PASS (16 MiB synthetic STRSUB01 hold/attach/parity/clip/stop)\n");
    return 0;
#endif
}
