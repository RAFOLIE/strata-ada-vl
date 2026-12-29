// src/spec/persistent_ngram_test.cpp - unit tests for STRNGR01 PersistentNgramStore/Session.
#include "strata/spec/persistent_ngram.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace strata::spec;

static int g_fails = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_fails;                                                             \
        }                                                                          \
    } while (0)

static void test_hash_and_pack_parity() {
    // Known bit-exact values matching Rust mix64 / key3_slice / key6_slice / pack_way.
    CHECK(ngram_mix64(0) == 0, "mix64(0) == 0");
    const uint64_t k3a = ngram_key3_slice(10, 20, 30);
    const uint64_t k3b = ngram_key3_slice(10, 20, 30);
    CHECK((k3a & 1ULL) == 1ULL && k3a == k3b, "key3 deterministic & odd");
    const int32_t s6[6] = {100, 200, 300, 400, 500, 600};
    const uint64_t k6 = ngram_key6_slice(s6);
    CHECK((k6 & 1ULL) == 1ULL && k6 != k3a, "key6 odd and distinct");

    const uint64_t w = ngram_pack_way(123456ULL, 248319, 8);
    uint64_t sp = 0;
    int32_t nt = 0;
    uint8_t sc = 0;
    ngram_unpack_way(w, sp, nt, sc);
    CHECK(sp == 123456ULL && nt == 248319 && sc == 8, "pack/unpack roundtrip");
    std::printf("[PASS] test_hash_and_pack_parity\n");
}

static void test_cold_turn_hit_and_fork_abstention() {
    auto store = PersistentNgramStore::create_heap();
    PersistentNgramSession sess(store.get());

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6};
    const std::vector<int32_t> cont_a = {10, 11, 12, 13, 14, 15, 16};
    for (int i = 0; i < 3; ++i) {
        sess.start_request(prompt);
        sess.commit_tokens(cont_a.data(), cont_a.size());
    }

    // Cold turn: same 6-token prompt immediately hits with 0 prior output tokens!
    sess.start_request(prompt);
    int32_t out[8] = {};
    int match = 0;
    int k = sess.propose(6, out, &match);
    CHECK(k >= 4 && match >= 6, "cold-turn proposal hit");
    CHECK(out[0] == 10 && out[1] == 11 && out[2] == 12 && out[3] == 13, "cold-turn exact tokens");

    // Polymorphic variable-slot fork guard: add rival continuation `cont_b` with comparable score (>=4).
    const std::vector<int32_t> cont_b = {20, 21, 22, 23, 24, 25, 26};
    for (int i = 0; i < 3; ++i) {
        sess.start_request(prompt);
        sess.commit_tokens(cont_b.data(), cont_b.size());
    }
    sess.start_request(prompt);
    match = 0;
    k = sess.propose(6, out, &match);
    CHECK(k == 0 && match == 0, "polymorphic variable-slot abstention");
    std::printf("[PASS] test_cold_turn_hit_and_fork_abstention\n");
}

static void test_rejection_decay_turnover() {
    auto store = PersistentNgramStore::create_heap();
    PersistentNgramSession sess(store.get());

    const std::vector<int32_t> prefix = {50, 51, 52, 53, 54, 55};
    const std::vector<int32_t> old_cont = {201, 202, 203, 204};
    const std::vector<int32_t> new_cont = {301, 302, 303, 304};

    // Saturate old continuation to SCORE_MAX = 8.
    for (int i = 0; i < 6; ++i) {
        sess.start_request(prefix);
        sess.commit_tokens(old_cont.data(), old_cont.size());
    }

    // Call 1: proposes 201..204, verifier rejects at index 0 and emits 301.
    sess.start_request(prefix);
    int32_t buf[8] = {};
    int match = 0;
    int k = sess.propose(4, buf, &match);
    CHECK(k >= 1 && buf[0] == 201, "old continuation proposed before decay");
    sess.observe_and_commit(buf, k, 0, new_cont.data(), new_cont.size());

    // Call 2: score dropped 8 -> 2 while new_cont starts at 4 -> switches on very next call!
    sess.start_request(prefix);
    k = sess.propose(4, buf, &match);
    CHECK(k == 4 && buf[0] == 301 && buf[1] == 302 && buf[2] == 303 && buf[3] == 304,
          "rejection decay switched to new continuation within 1 commit");

    // Second rejection would drop 2 -> 0 (evicted).
    const auto tel = store->telemetry();
    CHECK(tel.total_rejects >= 1 && tel.total_commits >= 6, "telemetry counters updated");
    std::printf("[PASS] test_rejection_decay_turnover (write_seq=%llu, commits=%llu, rejects=%llu)\n",
                static_cast<unsigned long long>(tel.write_seq), static_cast<unsigned long long>(tel.total_commits),
                static_cast<unsigned long long>(tel.total_rejects));
}

static void test_mmap_roundtrip_copy() {
    const char* env_path = std::getenv("STRATA_NGRAM_MMAP");
    const std::string src_path = (env_path && *env_path) ? std::string(env_path) : std::string("strngr01_test.mmap");
    if (!std::filesystem::exists(src_path)) {
        std::printf("[SKIP] test_mmap_roundtrip_copy (%s not present)\n", src_path.c_str());
        return;
    }
    const auto tmp = std::filesystem::temp_directory_path() / "strata_strngr01_test_copy.mmap";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    std::filesystem::copy_file(src_path, tmp, ec);
    CHECK(!ec, "copy real STRNGR01 mmap to temp");
    if (ec) return;

    std::string err;
    auto store = PersistentNgramStore::open_mmap(tmp.string(), true, false, &err);
    CHECK(store != nullptr, err.empty() ? "open_mmap temp copy" : err.c_str());
    if (store) {
        const auto tel = store->telemetry();
        CHECK(tel.write_seq > 1, "real mmap header write_seq > 1");
        CHECK(tel.total_commits > 0, "real mmap header total_commits > 0");
        std::printf("[PASS] test_mmap_roundtrip_copy (write_seq=%llu, commits=%llu, acc=%llu, rej=%llu)\n",
                    static_cast<unsigned long long>(tel.write_seq), static_cast<unsigned long long>(tel.total_commits),
                    static_cast<unsigned long long>(tel.total_accepts),
                    static_cast<unsigned long long>(tel.total_rejects));
    }
    store.reset();
    std::filesystem::remove(tmp, ec);
}

#if defined(_WIN32)
static void test_nonblocking_mutex_skip() {
    const auto tmp = std::filesystem::temp_directory_path() / "strata_strngr01_mutex_test.mmap";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    std::string err;
    auto store = PersistentNgramStore::open_mmap(tmp.string(), true, true, &err);
    CHECK(store != nullptr, err.empty() ? "open_mmap mutex test file" : err.c_str());
    if (!store) return;

    // Acquire the named mutex on a separate Win32 thread so WaitForSingleObject(0) genuinely contends!
    HANDLE ready_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE release_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    struct HolderCtx {
        HANDLE ready;
        HANDLE release;
        bool acquired;
    } ctx{ready_ev, release_ev, false};

    HANDLE th = CreateThread(
        nullptr, 0,
        [](LPVOID p) -> DWORD {
            auto* c = static_cast<HolderCtx*>(p);
            HANDLE hm = CreateMutexW(nullptr, FALSE, L"Local\\StrataNgramMmapMutex_v1");
            if (hm) {
                const DWORD rc = WaitForSingleObject(hm, 2000);
                c->acquired = (rc == WAIT_OBJECT_0 || rc == WAIT_ABANDONED);
                SetEvent(c->ready);
                WaitForSingleObject(c->release, 5000);
                if (c->acquired) ReleaseMutex(hm);
                CloseHandle(hm);
            } else {
                SetEvent(c->ready);
            }
            return 0;
        },
        &ctx, 0, nullptr);
    CHECK(th != nullptr, "CreateThread mutex holder");
    WaitForSingleObject(ready_ev, 3000);
    CHECK(ctx.acquired, "other thread acquired named mutex");

    const uint64_t skips_before = store->lock_skips();
    PersistentNgramSession sess(store.get());
    const std::vector<int32_t> p = {1, 2, 3, 4, 5, 6};
    sess.start_request(p);
    int32_t out[8] = {};
    int match = 0;
    const int k = sess.propose(4, out, &match);
    CHECK(k == 0 && match == 0, "propose skips non-blockingly when mutex held");
    CHECK(store->lock_skips() > skips_before, "lock_skips incremented");

    SetEvent(release_ev);
    WaitForSingleObject(th, 3000);
    CloseHandle(th);
    CloseHandle(ready_ev);
    CloseHandle(release_ev);
    store.reset();
    std::filesystem::remove(tmp, ec);
    std::printf("[PASS] test_nonblocking_mutex_skip\n");
}
#endif

int main() {
    test_hash_and_pack_parity();
    test_cold_turn_hit_and_fork_abstention();
    test_rejection_decay_turnover();
    test_mmap_roundtrip_copy();
#if defined(_WIN32)
    test_nonblocking_mutex_skip();
#endif
    if (g_fails != 0) {
        std::fprintf(stderr, "persistent_ngram_test FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL persistent_ngram_test CHECKS PASSED\n");
    return 0;
}
