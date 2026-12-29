// T06 unit test: verifies sparse pinned SGF snapshot/restore roundtrip (including Agent preset 4K < 60 MiB & < 15 ms,
// window ring wraparound, gist + recalled preservation, zero ghost slots after rollback) and SgfOrbitalMemory
// multi-session clone_state() isolation.
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/sgf_orbital.hpp"
#include "strata/core/sgf_state.hpp"
#include "strata/kernels/sgf_field.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {
int g_checks = 0;
void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void test_orbital_multisession_isolation() {
    OrbitalConfig cfg;
    cfg.budget_bytes = 16ULL << 20;
    cfg.min_record_tokens = 8;
    cfg.target_record_tokens = 16;
    cfg.max_record_tokens = 32;
    cfg.prefix_tokens = 4;

    SgfOrbitalMemory orb_a(cfg);
    // Token IDs -> simple deterministic decoded text
    orb_a.set_decoder([](const int32_t* ids, size_t n) -> std::string {
        std::string s;
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] == 1001) s += "ALPHAKEY = 778899;\n";
            else if (ids[i] == 2002) s += "BETATOKEN = 334455;\n";
            else if (ids[i] == 3003) s += "lookup ALPHAKEY value?\n";
            else if (ids[i] == 4004) s += "lookup BETATOKEN value?\n";
            else s += "filler_token_" + std::to_string(ids[i]) + " ";
        }
        return s;
    });

    std::vector<int32_t> sess_a(40, 10);
    sess_a[5] = 1001;
    orb_a.ingest_tokens(sess_a.data(), sess_a.size(), 0, 0);

    // Clone A (simulating park of Session A)
    auto parked_a = orb_a.clone_state();
    check(parked_a != nullptr && parked_a->ingested_tokens() == 40, "parked A cloned");

    // Reset active orbital and run Session B
    orb_a.reset();
    std::vector<int32_t> sess_b(40, 20);
    sess_b[5] = 2002;
    orb_a.ingest_tokens(sess_b.data(), sess_b.size(), 0, 0);
    auto parked_b = orb_a.clone_state();

    // Query B for ALPHA -> must NOT hit; query B for BETA -> MUST hit
    int32_t qa = 3003, qb = 4004;
    auto plan_b_for_a = parked_b->plan_rehydration(&qa, 1, 256, 0, 1000);
    auto plan_b_for_b = parked_b->plan_rehydration(&qb, 1, 256, 0, 1000);
    check(plan_b_for_a.spans.empty(), "session B has zero leakage of session A secret");
    check(!plan_b_for_b.spans.empty(), "session B hits its own secret");

    // Restore A from parked_a: query A for ALPHA -> MUST hit; query A for BETA -> must NOT hit
    auto restored_a = parked_a->clone_state();
    auto plan_a_for_a = restored_a->plan_rehydration(&qa, 1, 256, 0, 1000);
    auto plan_a_for_b = restored_a->plan_rehydration(&qb, 1, 256, 0, 1000);
    check(!plan_a_for_a.spans.empty(), "restored session A preserves its own secret");
    check(plan_a_for_b.spans.empty(), "restored session A has zero leakage of session B secret");
}

void test_sparse_snapshot_agent_4k_and_wrap() {
    const int n_layers = 10;
    const SgfLayout lay = SgfLayout::make(SgfPreset::Agent, SgfDtype::Int8);
    const uint64_t fbytes = sgf_field_bytes(lay);
    const uint64_t rbytes = sgf_rope_table_bytes();

    float* d_rope = nullptr;
    ck(cudaMalloc(&d_rope, rbytes), "rope");
    float* d_cos = d_rope;
    float* d_sin = d_rope + (rbytes / sizeof(float)) / 2;
    check(sgf_build_native_rope_table(d_cos, d_sin, 10000000.0), "build native rope");

    std::vector<QsaState> states(n_layers);
    std::vector<SgfLayerState> sgfs(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        void* base = nullptr;
        ck(cudaMalloc(&base, fbytes), "sgf field");
        sgfs[l].dev_base = base;
        sgfs[l].dev_bytes = fbytes;
        sgfs[l].vram_bytes = fbytes;
        sgf_field_carve(lay, base, d_cos, d_sin, kSgfMaxFramePos, sgfs[l].dev);
        sgf_field_zero(sgfs[l].dev, 1.0f, nullptr);
        states[l].sgf = &sgfs[l];
    }
    ck(cudaDeviceSynchronize(), "init sync");

    // Feed 4,096 tokens into all 10 layers (Agent preset: all 4,096 fit inside anchor_cap=40960)
    const int chunk = 256;
    const size_t kv_floats = (size_t) chunk * lay.n_head_kv * lay.head_dim;
    std::vector<float> h_k(kv_floats), h_v(kv_floats);
    for (size_t i = 0; i < kv_floats; ++i) {
        h_k[i] = std::sin(0.01f * (float) i);
        h_v[i] = std::cos(0.01f * (float) i);
    }
    float *d_k = nullptr, *d_v = nullptr;
    ck(cudaMalloc(&d_k, kv_floats * sizeof(float)), "dk");
    ck(cudaMalloc(&d_v, kv_floats * sizeof(float)), "dv");
    ck(cudaMemcpy(d_k, h_k.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice), "dk h2d");
    ck(cudaMemcpy(d_v, h_v.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice), "dv h2d");

    for (int pos = 0; pos < 4096; pos += chunk) {
        for (int l = 0; l < n_layers; ++l) {
            sgfs[l].prefill_append(d_k, d_v, chunk, pos, nullptr);
        }
    }
    ck(cudaDeviceSynchronize(), "prefill 4k sync");

    // Warm pinned stage once, then measure sparse snapshot size & time (T06 perf gate: < 60 MiB, < 15 ms)
    SgfSessionSnapshot snap_warm;
    check(sgf_snapshot_all_layers(states.data(), n_layers, snap_warm, nullptr), "warm sparse snapshot");

    SgfSessionSnapshot snap_4k;
    const auto t0 = std::chrono::steady_clock::now();
    check(sgf_snapshot_all_layers(states.data(), n_layers, snap_4k, nullptr), "sparse snapshot 4k");
    const double save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double snap_mib = (double) snap_4k.bytes() / (1024.0 * 1024.0);
    const double full_mib = (double) (fbytes * n_layers) / (1024.0 * 1024.0);
    std::printf("AGENT_4K_SPARSE full=%.1f MiB sparse=%.2f MiB ratio=%.1fx save_ms=%.2f ms\n",
                full_mib, snap_mib, full_mib / snap_mib, save_ms);
    check(snap_mib < 60.0, "Agent 4K sparse snapshot < 60 MiB");
    check(save_ms < 15.0, "Agent 4K sparse snapshot save_ms < 15 ms");

    // Mutate state past 4K (append 1024 more tokens) and verify restore rolls back cleanly with zero ghost slots
    for (int pos = 4096; pos < 5120; pos += chunk) {
        for (int l = 0; l < n_layers; ++l) {
            sgfs[l].prefill_append(d_k, d_v, chunk, pos, nullptr);
        }
    }
    ck(cudaDeviceSynchronize(), "append extra");
    check(sgfs[0].host_n_anchor == 5120, "advanced to 5120");

    check(sgf_restore_all_layers(states.data(), n_layers, snap_4k, nullptr), "restore 4k snapshot");
    check(sgfs[0].host_n_anchor == 4096 && sgfs[0].host_total_seen == 4096, "host shadow rolled back to 4096");

    // Verify valid[4096..5119] are cleared (0) and valid[0..4095] are intact (1)
    std::vector<int32_t> h_valid(lay.total_cap);
    ck(cudaMemcpy(h_valid.data(), sgfs[0].dev.valid, lay.total_cap * sizeof(int32_t), cudaMemcpyDeviceToHost), "valid d2h");
    check(h_valid[0] == 1 && h_valid[4095] == 1, "active anchor slots valid after restore");
    check(h_valid[4096] == 0 && h_valid[5119] == 0, "rolled-back ghost slots cleared to 0");

    // Re-snapshot and verify byte-exact equality with snap_4k
    SgfSessionSnapshot snap_check;
    check(sgf_snapshot_all_layers(states.data(), n_layers, snap_check, nullptr), "re-snapshot after restore");
    check(snap_check.layers.size() == snap_4k.layers.size(), "layer count equal");
    for (int l = 0; l < n_layers; ++l) {
        check(snap_check.layers[l].raw_bytes == snap_4k.layers[l].raw_bytes, "sparse snapshot roundtrip bit-exact");
    }

    // T25: Verify session_file_write -> session_file_read -> conversation_checkpoint_validate (is_sgf_session == true)
    {
        SgfConfig scfg = sgf_config();
        scfg.enabled = true;
        scfg.preset = SgfPreset::Agent;
        sgf_set_config(scfg);

        ModelGeometry mg{};
        mg.n_embd = 256; mg.n_layers = n_layers * 4; mg.qsa_interval = 4;
        mg.ssm_state_size = 16; mg.ssm_k_heads = 2; mg.ssm_v_heads = 2;
        mg.ssm_d_conv = 4; mg.ssm_conv_channels = 32; mg.ssm_value_dim = 32;
        mg.n_head = 16; mg.n_head_kv = 2; mg.head_dim = 256;
        mg.idx_q_heads = 2; mg.idx_key_dim = 16; mg.hc = 1; mg.hc_lr = 1;
        mg.n_expert = 4; mg.n_ff = 64;

        SessionState ss{};
        ss.layer_lo = 0; ss.layer_hi = mg.n_layers;
        ss.max_cells = 8192;
        ss.gdn_alloc = mg.n_gdn_layers();
        ss.qsa_ord0 = 0; ss.qsa_alloc = n_layers;
        ss.qsa_states = states.data();
        ConversationStateSizes z{};
        std::string verr;
        check(conversation_session_sizes(mg, ss, z, verr), "t25: conversation_session_sizes");
        std::vector<uint8_t> dummy_gdn(z.gdn, 0x3A);
        ss.gdn_state = reinterpret_cast<float*>(dummy_gdn.data());

        SavedConversation disk_in;
        disk_in.layer_lo = ss.layer_lo; disk_in.layer_hi = ss.layer_hi;
        disk_in.live.ids.assign(4096, 42);
        disk_in.live.gdn = dummy_gdn;
        disk_in.live.sgf = snap_4k;

        SessionReadLimits lim;
        check(conversation_session_read_limits(lim, ss, mg, nullptr, 8192, 2, verr),
              "t25: conversation_session_read_limits for SGF session");
        if (lim.geometry) disk_in.geometry = *lim.geometry;

        const auto tmp = std::filesystem::temp_directory_path() / "strata-t25-sgf-validate.session";
        const SessionFileIdentity fid{0x53474612ull, 0x2501ull};
        size_t write_bytes = 0, read_bytes = 0;
        check(session_file_write(tmp.string(), disk_in, fid, write_bytes, verr), "t25: session_file_write SGF");
        SavedConversation disk_out;
        check(session_file_read(tmp.string(), fid, disk_out, read_bytes, verr, lim),
              "t25: session_file_read SGF with runtime limits");
        std::error_code ec;
        std::filesystem::remove(tmp, ec);

        check(conversation_checkpoint_validate(disk_out.live, ss, mg, verr),
              "t25: restored SGF checkpoint passes conversation_checkpoint_validate");
        check(disk_out.live.sgf.layers.size() == (size_t) n_layers, "t25: 10 SGF layers restored");
        for (int l = 0; l < n_layers; ++l) {
            check(disk_out.live.sgf.layers[l].raw_bytes == snap_4k.layers[l].raw_bytes,
                  "t25: restored SGF layer raw_bytes matches byte-for-byte");
        }
        scfg.enabled = false;
        sgf_set_config(scfg);
    }

    // Also test Compact preset past anchor+window to exercise gist + window ring wraparound
    {
        const SgfLayout clay = SgfLayout::make(SgfPreset::Compact, SgfDtype::Int8);
        const uint64_t cb = sgf_field_bytes(clay);
        void* cbase = nullptr;
        ck(cudaMalloc(&cbase, cb), "compact field");
        QsaState cst{};
        SgfLayerState csgf{};
        csgf.dev_base = cbase;
        csgf.dev_bytes = cb;
        csgf.vram_bytes = cb;
        sgf_field_carve(clay, cbase, d_cos, d_sin, kSgfMaxFramePos, csgf.dev);
        sgf_field_zero(csgf.dev, 1.0f, nullptr);
        cst.sgf = &csgf;
        // Compact: anchor=512, window=2048 -> feed 3,584 tokens to force multiple absorbs & ring wraparound!
        for (int pos = 0; pos < 3584; pos += chunk) csgf.prefill_append(d_k, d_v, chunk, pos, nullptr);
        ck(cudaDeviceSynchronize(), "compact 3584");
        check(csgf.host_n_gist > 0 && csgf.host_n_window > 0 && csgf.host_absorbs > 0, "compact exercised gist + window ring");

        SgfSessionSnapshot csnap1, csnap2;
        check(sgf_snapshot_all_layers(&cst, 1, csnap1, nullptr), "compact sparse snap");
        // Overwrite by feeding 512 more tokens
        for (int pos = 3584; pos < 4096; pos += chunk) csgf.prefill_append(d_k, d_v, chunk, pos, nullptr);
        ck(cudaDeviceSynchronize(), "compact extra");
        check(sgf_restore_all_layers(&cst, 1, csnap1, nullptr), "compact restore");
        check(sgf_snapshot_all_layers(&cst, 1, csnap2, nullptr), "compact re-snap");
        check(csnap1.layers[0].raw_bytes == csnap2.layers[0].raw_bytes, "compact gist+ring roundtrip bit-exact");
        cudaFree(cbase);
    }

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_rope);
    for (int l = 0; l < n_layers; ++l) cudaFree(sgfs[l].dev_base);
}
}  // namespace

int main() {
    test_orbital_multisession_isolation();
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP GPU tests (no CUDA device); orbital isolation checks passed (%d)\n", g_checks);
        return 77;
    }
    test_sparse_snapshot_agent_4k_and_wrap();
    std::printf("sgf_sparse_snapshot_test: %d checks passed\n", g_checks);
    return 0;
}
