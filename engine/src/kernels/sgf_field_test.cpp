// src/kernels/sgf_field_test.cpp - Strata v11 Wave 2: whitebox GPU/CPU verification for SGF kernels.
#include "strata/core/sgf_state.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/sgf_field.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace strata::kernels;
using namespace strata::core;

constexpr int kNH = 16;
constexpr int kNKV = 2;
constexpr int kHD = 256;
constexpr int kRot = 64;
constexpr int kG = kNH / kNKV;
constexpr float kScale = 0.0625f;

#define CHECK_CU(call) do {                                                                     \
    cudaError_t _e = (call);                                                                    \
    if (_e != cudaSuccess) {                                                                    \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                   \
                     cudaGetErrorString(_e));                                                   \
        return 1;                                                                               \
    }                                                                                           \
} while (0)

#define CHECK_COND(cond, msg) do {                                                              \
    if (!(cond)) {                                                                              \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                  \
        return 1;                                                                               \
    }                                                                                           \
} while (0)

struct Lcg {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    float next_f32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const int32_t v = (int32_t) ((s >> 33) & 0x7fffffffu);
        return ((float) v / (float) 0x3fffffffu) - 1.0f;
    }
};

void cpu_neox_rotate(double* vec, int pos, const std::vector<float>& cos_tab, const std::vector<float>& sin_tab) {
    const int half = kRot / 2;
    for (int p = 0; p < half; ++p) {
        const double a = vec[p];
        const double b = vec[p + half];
        const double c = (double) cos_tab[(size_t) pos * half + p];
        const double s = (double) sin_tab[(size_t) pos * half + p];
        vec[p]        = a * c - b * s;
        vec[p + half] = a * s + b * c;
    }
}

void cpu_ref_causal_attn(const float* q_all, const float* k_all, const float* v_all,
                         int n_tok, const std::vector<float>& cos_tab, const std::vector<float>& sin_tab,
                         std::vector<float>& out) {
    out.assign((size_t) n_tok * kNH * kHD, 0.0f);
    std::vector<double> qr(kHD), kr(kHD);
    std::vector<double> scores((size_t) n_tok);
    for (int t = 0; t < n_tok; ++t) {
        for (int qh = 0; qh < kNH; ++qh) {
            const int h = qh / kG;
            const float* qp = q_all + ((size_t) t * kNH + qh) * kHD;
            for (int d = 0; d < kHD; ++d) qr[d] = (double) qp[d];
            cpu_neox_rotate(qr.data(), t, cos_tab, sin_tab);

            double mmax = -1e300;
            for (int j = 0; j <= t; ++j) {
                const float* kp = k_all + ((size_t) j * kNKV + h) * kHD;
                for (int d = 0; d < kHD; ++d) kr[d] = (double) kp[d];
                cpu_neox_rotate(kr.data(), j, cos_tab, sin_tab);
                double dot = 0.0;
                for (int d = 0; d < kHD; ++d) dot += qr[d] * kr[d];
                scores[(size_t) j] = dot * (double) kScale;
                if (scores[(size_t) j] > mmax) mmax = scores[(size_t) j];
            }
            double lsum = 0.0;
            std::vector<double> acc(kHD, 0.0);
            for (int j = 0; j <= t; ++j) {
                const double p = std::exp(scores[(size_t) j] - mmax);
                lsum += p;
                const float* vp = v_all + ((size_t) j * kNKV + h) * kHD;
                for (int d = 0; d < kHD; ++d) acc[d] += p * (double) vp[d];
            }
            float* op = out.data() + ((size_t) t * kNH + qh) * kHD;
            for (int d = 0; d < kHD; ++d) op[d] = (float) (acc[d] / lsum);
        }
    }
}

int run_dtype_suite(SgfDtype dtype) {
    const char* dname = sgf_dtype_name(dtype);
    const SgfLayout lay = SgfLayout::make(SgfPreset::Compact, dtype, kNH, kNKV, kHD, kRot);
    const uint64_t fbytes = sgf_field_bytes(lay);
    const uint64_t rbytes = sgf_rope_table_bytes(kSgfMaxFramePos, kRot);
    const double ten_layer_mib = (double) (fbytes * 10ull + rbytes) / 1048576.0;
    std::printf("[sgf_field_test] preset=compact dtype=%s slots=%d 10L+rope=%.2f MiB\n",
                dname, lay.total_cap, ten_layer_mib);

    // 1. Allocate shared native RoPE table + field buffer
    void* d_rope = nullptr;
    void* d_field = nullptr;
    CHECK_CU(cudaMalloc(&d_rope, (size_t) rbytes));
    CHECK_CU(cudaMalloc(&d_field, (size_t) fbytes));
    const uint64_t rope_half = rbytes / 2;
    float* d_cos = reinterpret_cast<float*>(d_rope);
    float* d_sin = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_rope) + rope_half);
    CHECK_COND(sgf_build_native_rope_table(d_cos, d_sin, 10000000.0, kSgfMaxFramePos, kRot),
               "sgf_build_native_rope_table failed");

    std::vector<float> h_cos((size_t) kSgfMaxFramePos * (kRot / 2));
    std::vector<float> h_sin((size_t) kSgfMaxFramePos * (kRot / 2));
    CHECK_CU(cudaMemcpy(h_cos.data(), d_cos, h_cos.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(h_sin.data(), d_sin, h_sin.size() * 4, cudaMemcpyDeviceToHost));

    SgfLayerState layer{};
    sgf_field_carve(lay, d_field, d_cos, d_sin, kSgfMaxFramePos, layer.dev);
    sgf_field_zero(layer.dev, 1.0f, nullptr);
    layer.reset_host_shadow();
    CHECK_CU(cudaDeviceSynchronize());

    // 2. Test exact dense equivalence during prefill (600 tokens: crosses anchor 512 -> window 88!)
    constexpr int kPrefillN = 600;
    Lcg rng;
    std::vector<float> h_q((size_t) kPrefillN * kNH * kHD);
    std::vector<float> h_k((size_t) kPrefillN * kNKV * kHD);
    std::vector<float> h_v((size_t) kPrefillN * kNKV * kHD);
    for (float& x : h_q) x = rng.next_f32() * 0.5f;
    for (float& x : h_k) x = rng.next_f32() * 0.5f;
    for (float& x : h_v) x = rng.next_f32() * 0.5f;

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    CHECK_CU(cudaMalloc(&d_q, h_q.size() * 4));
    CHECK_CU(cudaMalloc(&d_k, h_k.size() * 4));
    CHECK_CU(cudaMalloc(&d_v, h_v.size() * 4));
    CHECK_CU(cudaMalloc(&d_out, h_q.size() * 4));
    CHECK_CU(cudaMalloc(&d_scratch, (size_t) sgf_decode_scratch_floats(kNH, kHD, 8) * 4));
    CHECK_CU(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));

    for (int s0 = 0; s0 < kPrefillN; s0 += 256) {
        const int nb = std::min(256, kPrefillN - s0);
        sgf_prefill_attn(layer.dev, d_q + (size_t) s0 * kNH * kHD, d_k + (size_t) s0 * kNKV * kHD,
                         d_v + (size_t) s0 * kNKV * kHD, nb, d_out + (size_t) s0 * kNH * kHD, nullptr);
        layer.prefill_append(d_k + (size_t) s0 * kNKV * kHD, d_v + (size_t) s0 * kNKV * kHD, nb, s0, nullptr);
    }
    CHECK_CU(cudaDeviceSynchronize());

    std::vector<float> h_gpu_out(h_q.size()), h_cpu_out;
    CHECK_CU(cudaMemcpy(h_gpu_out.data(), d_out, h_q.size() * 4, cudaMemcpyDeviceToHost));
    cpu_ref_causal_attn(h_q.data(), h_k.data(), h_v.data(), kPrefillN, h_cos, h_sin, h_cpu_out);

    float max_err = 0.0f;
    for (size_t i = 0; i < h_gpu_out.size(); ++i) {
        const float diff = std::fabs(h_gpu_out[i] - h_cpu_out[i]);
        if (diff > max_err) max_err = diff;
    }
    const float tol = (dtype == SgfDtype::Fp16) ? 3.0e-3f : 2.5e-2f;
    std::printf("  [test 1] prefill 600 toks (anchor+window): max_abs_err=%.6f (tol=%.4f)\n", max_err, tol);
    CHECK_COND(max_err <= tol, "prefill dense equivalence exceeded tolerance");

    // 3. Test speculative verify T=8 + partial commit (n_keep=3) + CUDA graph capture/replay
    constexpr int kSpecT = 8;
    std::vector<float> h_sq((size_t) kSpecT * kNH * kHD);
    std::vector<float> h_sk((size_t) kSpecT * kNKV * kHD);
    std::vector<float> h_sv((size_t) kSpecT * kNKV * kHD);
    for (float& x : h_sq) x = rng.next_f32() * 0.5f;
    for (float& x : h_sk) x = rng.next_f32() * 0.5f;
    for (float& x : h_sv) x = rng.next_f32() * 0.5f;

    float *d_sq = nullptr, *d_sk = nullptr, *d_sv = nullptr, *d_sout = nullptr;
    int32_t* d_commit_ctl = nullptr;
    CHECK_CU(cudaMalloc(&d_sq, h_sq.size() * 4));
    CHECK_CU(cudaMalloc(&d_sk, h_sk.size() * 4));
    CHECK_CU(cudaMalloc(&d_sv, h_sv.size() * 4));
    CHECK_CU(cudaMalloc(&d_sout, h_sq.size() * 4));
    CHECK_CU(cudaMalloc(&d_commit_ctl, 16));
    CHECK_CU(cudaMemcpy(d_sq, h_sq.data(), h_sq.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_sv, h_sv.data(), h_sv.size() * 4, cudaMemcpyHostToDevice));
    int32_t keep3 = 3;
    CHECK_CU(cudaMemcpy(d_commit_ctl, &keep3, 4, cudaMemcpyHostToDevice));

    // Capture verify + commit into a CUDA graph to prove 100% CUDA-Graph capturability
    cudaStream_t cap_s = nullptr;
    CHECK_CU(cudaStreamCreate(&cap_s));
    CHECK_CU(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
    sgf_stage_drafts(layer.dev, d_sk, d_sv, kSpecT, cap_s);
    sgf_decode_attn(layer.dev, d_sq, kSpecT, d_scratch, d_sout, cap_s);
    SgfLayerBatch lb{};
    lb.n_layers = 1;
    lb.layers[0] = layer.dev;
    sgf_commit_drafts_layers(lb, d_commit_ctl, cap_s);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CU(cudaStreamEndCapture(cap_s, &graph));
    CHECK_CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CU(cudaGraphLaunch(exec, cap_s));
    CHECK_CU(cudaStreamSynchronize(cap_s));
    (void) layer.note_decode_commit(keep3, cap_s);

    SgfControl h_ctrl{};
    CHECK_CU(cudaMemcpy(&h_ctrl, layer.dev.ctrl, sizeof(SgfControl), cudaMemcpyDeviceToHost));
    std::printf("  [test 2] graph-captured verify T=8 commit=3: total_seen=%lld anchor=%d window=%d\n",
                (long long) h_ctrl.total_seen, h_ctrl.n_anchor, h_ctrl.n_window);
    CHECK_COND(h_ctrl.total_seen == kPrefillN + 3, "commit total_seen mismatch");
    CHECK_COND(h_ctrl.n_anchor == 512 && h_ctrl.n_window == (kPrefillN - 512 + 3), "commit anchor/window mismatch");

    // Check decode attention accuracy against CPU FP64 for all 8 draft tokens
    std::vector<float> full_q = h_q, full_k = h_k, full_v = h_v;
    full_q.insert(full_q.end(), h_sq.begin(), h_sq.end());
    full_k.insert(full_k.end(), h_sk.begin(), h_sk.end());
    full_v.insert(full_v.end(), h_sv.begin(), h_sv.end());
    std::vector<float> full_ref;
    cpu_ref_causal_attn(full_q.data(), full_k.data(), full_v.data(), kPrefillN + kSpecT, h_cos, h_sin, full_ref);
    std::vector<float> h_sgpu(h_sq.size());
    CHECK_CU(cudaMemcpy(h_sgpu.data(), d_sout, h_sq.size() * 4, cudaMemcpyDeviceToHost));
    float spec_err = 0.0f;
    for (size_t i = 0; i < h_sgpu.size(); ++i) {
        const float diff = std::fabs(h_sgpu[i] - full_ref[(size_t) kPrefillN * kNH * kHD + i]);
        if (diff > spec_err) spec_err = diff;
    }
    std::printf("  [test 2b] speculative verify T=8 max_abs_err=%.6f (tol=%.4f)\n", spec_err, tol);
    CHECK_COND(spec_err <= tol, "speculative verify attention exceeded tolerance");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(cap_s);

    // 4. Test Layer 2 GPU parallel absorption + centroid merge + mass conservation + monotonic frame_pos
    // Push 5,120 more tokens (20 x 256) so window overflows past gist_cap (2048) and merges heavily!
    std::vector<float> h_chunk_k(256 * kNKV * kHD), h_chunk_v(256 * kNKV * kHD);
    float *d_ck = nullptr, *d_cv = nullptr;
    CHECK_CU(cudaMalloc(&d_ck, h_chunk_k.size() * 4));
    CHECK_CU(cudaMalloc(&d_cv, h_chunk_v.size() * 4));
    int64_t pos_cursor = h_ctrl.total_seen;
    for (int step = 0; step < 20; ++step) {
        for (float& x : h_chunk_k) x = rng.next_f32() * 0.5f;
        for (float& x : h_chunk_v) x = rng.next_f32() * 0.5f;
        CHECK_CU(cudaMemcpy(d_ck, h_chunk_k.data(), h_chunk_k.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemcpy(d_cv, h_chunk_v.data(), h_chunk_v.size() * 4, cudaMemcpyHostToDevice));
        layer.prefill_append(d_ck, d_cv, 256, pos_cursor, nullptr);
        pos_cursor += 256;
    }
    CHECK_CU(cudaDeviceSynchronize());
    CHECK_CU(cudaMemcpy(&h_ctrl, layer.dev.ctrl, sizeof(SgfControl), cudaMemcpyDeviceToHost));
    std::printf("  [test 3] after absorption: total_seen=%lld anchor=%d gist=%d window=%d absorbs=%d merges=%lld\n",
                (long long) h_ctrl.total_seen, h_ctrl.n_anchor, h_ctrl.n_gist, h_ctrl.n_window,
                h_ctrl.absorb_count, (long long) h_ctrl.merge_count);
    CHECK_COND(h_ctrl.total_seen == pos_cursor, "post-absorb total_seen mismatch");
    CHECK_COND(h_ctrl.n_anchor == lay.anchor_cap, "anchor should be full");
    CHECK_COND(h_ctrl.n_gist == lay.gist_cap, "gist should be full");
    CHECK_COND(h_ctrl.merge_count > 0, "expected merges into full gist");

    // Verify exact mass conservation & strictly monotonic frame_pos for BOTH KV heads
    std::vector<float> h_mass((size_t) kNKV * lay.total_cap);
    std::vector<float> h_fpos((size_t) kNKV * lay.total_cap);
    std::vector<float> h_rpos((size_t) kNKV * lay.total_cap);
    CHECK_CU(cudaMemcpy(h_mass.data(), layer.dev.mass, h_mass.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(h_fpos.data(), layer.dev.frame_pos, h_fpos.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(h_rpos.data(), layer.dev.rep_pos, h_rpos.size() * 4, cudaMemcpyDeviceToHost));
    for (int h = 0; h < kNKV; ++h) {
        const size_t base = (size_t) h * lay.total_cap;
        double msum = 0.0;
        for (int i = 0; i < h_ctrl.n_anchor; ++i) msum += h_mass[base + lay.off_anchor + i];
        std::vector<std::pair<float, float>> g_pairs;
        for (int i = 0; i < h_ctrl.n_gist; ++i) {
            msum += h_mass[base + lay.off_gist + i];
            g_pairs.push_back({h_rpos[base + lay.off_gist + i], h_fpos[base + lay.off_gist + i]});
        }
        for (int i = 0; i < h_ctrl.n_window; ++i) {
            const int ring = (h_ctrl.win_head + i) % lay.window_cap;
            msum += h_mass[base + lay.off_window + ring];
        }
        CHECK_COND(std::fabs(msum - (double) h_ctrl.total_seen) < 1e-2, "total semantic mass not conserved!");
        std::sort(g_pairs.begin(), g_pairs.end());
        for (size_t i = 1; i < g_pairs.size(); ++i) {
            CHECK_COND(g_pairs[i].second >= g_pairs[i - 1].second + 0.99f,
                       "gist frame_pos not strictly monotonic with >= 1.0 spacing!");
        }
        CHECK_COND(g_pairs.front().second >= (float) h_ctrl.n_anchor - 1e-3f, "gist frame_pos below anchor");
        CHECK_COND(g_pairs.back().second < h_ctrl.frame_win_start, "gist frame_pos overlaps window");
    }
    std::printf("  [test 3b] mass conservation & monotonic frame_pos verified (both KV heads)\n");

    // 5. Test non-mutating Orbital Memory KV Rehydration + finalize + clear
    const SgfControl before_rehyd = h_ctrl;
    constexpr int kR = 64;
    std::vector<int32_t> h_sid(kR), h_spos(kR), h_dst(kR);
    std::vector<uint8_t> h_keep(kR);
    std::vector<int64_t> h_opos(kR);
    int dst_c = 0;
    for (int i = 0; i < kR; ++i) {
        h_sid[i] = i / 32;
        h_spos[i] = i % 32;
        h_keep[i] = (h_spos[i] >= 16) ? 1 : 0;  // 16 prefix + 16 record per span -> 32 recalled tokens
        h_dst[i] = h_keep[i] ? dst_c++ : -1;
        h_opos[i] = 1000 + i;
    }
    int32_t *d_sid = nullptr, *d_spos = nullptr, *d_dst = nullptr;
    uint8_t* d_keep = nullptr;
    int64_t* d_opos = nullptr;
    CHECK_CU(cudaMalloc(&d_sid, kR * 4));
    CHECK_CU(cudaMalloc(&d_spos, kR * 4));
    CHECK_CU(cudaMalloc(&d_dst, kR * 4));
    CHECK_CU(cudaMalloc(&d_keep, kR));
    CHECK_CU(cudaMalloc(&d_opos, kR * 8));
    CHECK_CU(cudaMemcpy(d_sid, h_sid.data(), kR * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_spos, h_spos.data(), kR * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_dst, h_dst.data(), kR * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_keep, h_keep.data(), kR, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_opos, h_opos.data(), kR * 8, cudaMemcpyHostToDevice));

    sgf_rehydrate_attn_and_append(layer.dev, d_q, d_ck, d_cv, d_sid, d_spos, d_keep, d_dst, d_opos, kR, d_out, nullptr);
    sgf_recalled_finalize(layer.dev, dst_c, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    CHECK_CU(cudaMemcpy(&h_ctrl, layer.dev.ctrl, sizeof(SgfControl), cudaMemcpyDeviceToHost));
    CHECK_COND(h_ctrl.n_anchor == before_rehyd.n_anchor && h_ctrl.n_gist == before_rehyd.n_gist &&
               h_ctrl.n_window == before_rehyd.n_window && h_ctrl.total_seen == before_rehyd.total_seen,
               "rehydration mutated anchor/gist/window/total_seen!");
    CHECK_COND(h_ctrl.n_recalled == dst_c, "rehydration n_recalled mismatch");
    CHECK_COND(std::fabs(h_ctrl.frame_win_start - (h_ctrl.frame_recalled_start + (float) dst_c)) < 1e-3f,
               "rehydration frame_win_start did not advance cleanly");

    // Verify [recalled] log_bias matches true 4-region density balance + cap while anchor/window stay 0.0
    {
        std::vector<float> h_lb((size_t) kNKV * lay.total_cap);
        CHECK_CU(cudaMemcpy(h_lb.data(), layer.dev.log_bias, h_lb.size() * 4, cudaMemcpyDeviceToHost));
        // Verify <= 256K regime produces exact 0.0 recalled log_bias (zero over-boost / zero refusals)
        for (int h = 0; h < kNKV; ++h) {
            const size_t base = (size_t) h * lay.total_cap;
            CHECK_COND(std::fabs(h_lb[base + lay.off_anchor]) < 1e-6f, "anchor log_bias must stay 0.0");
            CHECK_COND(std::fabs(h_lb[base + lay.off_window + h_ctrl.win_head]) < 1e-6f, "window log_bias must stay 0.0");
            for (int r = 0; r < dst_c; ++r) {
                CHECK_COND(std::fabs(h_lb[base + lay.off_recalled + r]) < 1e-6f,
                           "recalled log_bias must be 0.0 within native <=256K regime");
            }
            CHECK_COND(std::fabs(h_lb[base + lay.off_recalled + dst_c]) < 1e-6f, "inactive recalled log_bias must be 0.0");
        }
        // Verify T20 smooth sublinear bias curve across 128K, 256K, 512K, 1M for both agent and wide layouts
        auto eval_bias = [&](int32_t n_anchor_v, int32_t n_window_v, int32_t n_gist_v, int64_t total_seen_v) -> float {
            SgfControl tc = h_ctrl;
            tc.n_anchor = n_anchor_v;
            tc.n_window = n_window_v;
            tc.n_gist = n_gist_v;
            tc.total_seen = total_seen_v;
            tc.recall_bias_scale = 1.0f;
            tc.gamma = 1.0f;
            CHECK_CU(cudaMemcpy(layer.dev.ctrl, &tc, sizeof(SgfControl), cudaMemcpyHostToDevice));
            sgf_recalled_finalize(layer.dev, dst_c, nullptr);
            CHECK_CU(cudaDeviceSynchronize());
            float rb = -1.0f;
            CHECK_CU(cudaMemcpy(&rb, layer.dev.log_bias + lay.off_recalled, 4, cudaMemcpyDeviceToHost));
            const double comp = std::max(0.0, (double) (total_seen_v - n_anchor_v - n_window_v));
            const double mean_m = std::max(1.0, comp / (double) n_gist_v);
            float exp_rb = (mean_m > (double) kSgfRecallMassKnee)
                ? (float) ((double) kSgfRecallSublinearAlpha * std::log(mean_m / (double) kSgfRecallMassKnee))
                : 0.0f;
            const float share_cap = (float) std::log(std::max(1.0, (double) n_window_v / (double) dst_c)) + 1.0f;
            if (exp_rb > share_cap) exp_rb = share_cap;
            if (exp_rb > kSgfRecallBiasMax) exp_rb = kSgfRecallBiasMax;
            CHECK_COND(std::fabs(rb - exp_rb) < 1e-4f, "sublinear recalled log_bias mismatch vs formula");
            CHECK_COND(rb >= 0.0f && rb <= kSgfRecallBiasMax + 1e-5f, "recalled log_bias out of [0, kSgfRecallBiasMax]");
            return rb;
        };
        const float a128 = eval_bias(40960, 8192, 2048, 131072);
        const float a256 = eval_bias(40960, 8192, 2048, 262144);
        const float a512 = eval_bias(40960, 8192, 2048, 524288);
        const float a1m  = eval_bias(40960, 8192, 2048, 983040);
        const float w128 = eval_bias(1024,  4096, 2048, 131072);
        const float w256 = eval_bias(1024,  4096, 2048, 262144);
        const float w512 = eval_bias(1024,  4096, 2048, 524288);
        const float w1m  = eval_bias(1024,  4096, 2048, 983040);
        CHECK_COND(a128 == 0.0f && w128 == 0.0f, "128K agent/wide single-span recalled log_bias must stay 0.0");
        CHECK_COND(a128 <= a256 && a256 < a512 && a512 < a1m, "agent sublinear curve must be strictly monotonic");
        CHECK_COND(w128 <= w256 && w256 < w512 && w512 < w1m, "wide sublinear curve must be strictly monotonic");
        CHECK_COND(std::fabs(w256 - a256) < 0.25f, "256K wide vs agent must be smooth (no 225K cliff!)");

        // Verify STRATA_SGF_RECALL_BIAS_MAX override still caps cleanly at 512K
        SgfControl c512 = h_ctrl;
        c512.n_anchor = 1024;
        c512.n_window = 4096;
        c512.n_gist = 2048;
        c512.total_seen = 524288;
        c512.recall_bias_scale = 1.0f;
        CHECK_CU(cudaMemcpy(layer.dev.ctrl, &c512, sizeof(SgfControl), cudaMemcpyHostToDevice));
        _putenv_s("STRATA_SGF_RECALL_BIAS_MAX", "0.25");
        sgf_recalled_finalize(layer.dev, dst_c, nullptr);
        CHECK_CU(cudaDeviceSynchronize());
        float capped_lb = -1.0f;
        CHECK_CU(cudaMemcpy(&capped_lb, layer.dev.log_bias + lay.off_recalled, 4, cudaMemcpyDeviceToHost));
        _putenv_s("STRATA_SGF_RECALL_BIAS_MAX", "");
        CHECK_COND(std::fabs(capped_lb - 0.25f) < 1e-4f, "STRATA_SGF_RECALL_BIAS_MAX failed to cap recalled log_bias");
        CHECK_CU(cudaMemcpy(layer.dev.ctrl, &h_ctrl, sizeof(SgfControl), cudaMemcpyHostToDevice));
        sgf_recalled_finalize(layer.dev, dst_c, nullptr);
        CHECK_CU(cudaDeviceSynchronize());
    }

    // Verify rehydration anchor-sink isolation: mutating anchor slots >= sink_cap causes 0.0 diff in rehydrate attn_out
    {
        _putenv_s("STRATA_SGF_REHYDRATE_SINK_CAP", "128");
        sgf_rehydrate_attn_and_append(layer.dev, d_q, d_ck, d_cv, d_sid, d_spos, d_keep, d_dst, d_opos, kR, d_out, nullptr);
        CHECK_CU(cudaDeviceSynchronize());
        std::vector<float> out_ref((size_t) kR * kNH * kHD);
        CHECK_CU(cudaMemcpy(out_ref.data(), d_out, out_ref.size() * 4, cudaMemcpyDeviceToHost));

        // Save and poison anchor slots [128 .. n_anchor - 1] in head 0..kNKV-1
        const int tail_n = h_ctrl.n_anchor - 128;
        CHECK_COND(tail_n > 0, "expected n_anchor > 128 for sink isolation test");
        if (dtype == SgfDtype::Fp16) {
            std::vector<uint16_t> save_k((size_t) kNKV * tail_n * kHD);
            std::vector<uint16_t> save_v((size_t) kNKV * tail_n * kHD);
            std::vector<uint16_t> poison((size_t) tail_n * kHD, 0x5640u);  // +100.0 in FP16
            for (int h = 0; h < kNKV; ++h) {
                const size_t off = ((size_t) h * lay.total_cap + (size_t) (lay.off_anchor + 128)) * kHD;
                CHECK_CU(cudaMemcpy(save_k.data() + (size_t) h * tail_n * kHD, layer.dev.k_f16 + off, (size_t) tail_n * kHD * 2, cudaMemcpyDeviceToHost));
                CHECK_CU(cudaMemcpy(save_v.data() + (size_t) h * tail_n * kHD, layer.dev.v_f16 + off, (size_t) tail_n * kHD * 2, cudaMemcpyDeviceToHost));
                CHECK_CU(cudaMemcpy(layer.dev.k_f16 + off, poison.data(), (size_t) tail_n * kHD * 2, cudaMemcpyHostToDevice));
                CHECK_CU(cudaMemcpy(layer.dev.v_f16 + off, poison.data(), (size_t) tail_n * kHD * 2, cudaMemcpyHostToDevice));
            }
            sgf_rehydrate_attn_and_append(layer.dev, d_q, d_ck, d_cv, d_sid, d_spos, d_keep, d_dst, d_opos, kR, d_out, nullptr);
            CHECK_CU(cudaDeviceSynchronize());
            std::vector<float> out_mut((size_t) kR * kNH * kHD);
            CHECK_CU(cudaMemcpy(out_mut.data(), d_out, out_mut.size() * 4, cudaMemcpyDeviceToHost));
            for (int h = 0; h < kNKV; ++h) {
                const size_t off = ((size_t) h * lay.total_cap + (size_t) (lay.off_anchor + 128)) * kHD;
                CHECK_CU(cudaMemcpy(layer.dev.k_f16 + off, save_k.data() + (size_t) h * tail_n * kHD, (size_t) tail_n * kHD * 2, cudaMemcpyHostToDevice));
                CHECK_CU(cudaMemcpy(layer.dev.v_f16 + off, save_v.data() + (size_t) h * tail_n * kHD, (size_t) tail_n * kHD * 2, cudaMemcpyHostToDevice));
            }
            float max_diff = 0.0f;
            for (size_t i = 0; i < out_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_mut[i]));
            CHECK_COND(max_diff == 0.0f, "anchor slots >= sink_cap leaked into rehydration output (Fp16)!");
        } else {
            std::vector<int8_t> save_k((size_t) kNKV * tail_n * kHD);
            std::vector<int8_t> save_v((size_t) kNKV * tail_n * kHD);
            std::vector<int8_t> poison((size_t) tail_n * kHD, 127);
            for (int h = 0; h < kNKV; ++h) {
                const size_t off = ((size_t) h * lay.total_cap + (size_t) (lay.off_anchor + 128)) * kHD;
                CHECK_CU(cudaMemcpy(save_k.data() + (size_t) h * tail_n * kHD, layer.dev.k_q + off, (size_t) tail_n * kHD, cudaMemcpyDeviceToHost));
                CHECK_CU(cudaMemcpy(save_v.data() + (size_t) h * tail_n * kHD, layer.dev.v_q + off, (size_t) tail_n * kHD, cudaMemcpyDeviceToHost));
                CHECK_CU(cudaMemcpy(layer.dev.k_q + off, poison.data(), (size_t) tail_n * kHD, cudaMemcpyHostToDevice));
                CHECK_CU(cudaMemcpy(layer.dev.v_q + off, poison.data(), (size_t) tail_n * kHD, cudaMemcpyHostToDevice));
            }
            sgf_rehydrate_attn_and_append(layer.dev, d_q, d_ck, d_cv, d_sid, d_spos, d_keep, d_dst, d_opos, kR, d_out, nullptr);
            CHECK_CU(cudaDeviceSynchronize());
            std::vector<float> out_mut((size_t) kR * kNH * kHD);
            CHECK_CU(cudaMemcpy(out_mut.data(), d_out, out_mut.size() * 4, cudaMemcpyDeviceToHost));
            for (int h = 0; h < kNKV; ++h) {
                const size_t off = ((size_t) h * lay.total_cap + (size_t) (lay.off_anchor + 128)) * kHD;
                CHECK_CU(cudaMemcpy(layer.dev.k_q + off, save_k.data() + (size_t) h * tail_n * kHD, (size_t) tail_n * kHD, cudaMemcpyHostToDevice));
                CHECK_CU(cudaMemcpy(layer.dev.v_q + off, save_v.data() + (size_t) h * tail_n * kHD, (size_t) tail_n * kHD, cudaMemcpyHostToDevice));
            }
            float max_diff = 0.0f;
            for (size_t i = 0; i < out_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_mut[i]));
            CHECK_COND(max_diff == 0.0f, "anchor slots >= sink_cap leaked into rehydration output (Int8)!");
        }
        _putenv_s("STRATA_SGF_REHYDRATE_SINK_CAP", "");
    }

    sgf_recalled_clear(layer.dev, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    CHECK_CU(cudaMemcpy(&h_ctrl, layer.dev.ctrl, sizeof(SgfControl), cudaMemcpyDeviceToHost));
    CHECK_COND(h_ctrl.n_recalled == 0 && std::fabs(h_ctrl.frame_win_start - h_ctrl.frame_recalled_start) < 1e-3f,
               "sgf_recalled_clear failed to reset recalled/window frame_pos");
    {
        float cleared_lb = -1.0f;
        CHECK_CU(cudaMemcpy(&cleared_lb, layer.dev.log_bias + lay.off_recalled, 4, cudaMemcpyDeviceToHost));
        CHECK_COND(std::fabs(cleared_lb) < 1e-6f, "sgf_recalled_clear must zero recalled log_bias");
    }
    std::printf("  [test 4] non-mutating rehydration + log_bias balance + finalize + clear verified!\n");

    // 6. Test T=1, T=3, T=4 decode paths (non-NaN & micro-latency) + 512-tok prefill + 256-tok absorb micro-timing
    {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CHECK_CU(cudaEventCreate(&e0));
        CHECK_CU(cudaEventCreate(&e1));

        // Warmup + time decode T=1 & T=4 on full field (~4,608 committed slots)
        sgf_stage_drafts(layer.dev, d_sk, d_sv, 4, nullptr);
        sgf_decode_attn(layer.dev, d_sq, 1, d_scratch, d_sout, nullptr);
        sgf_decode_attn(layer.dev, d_sq, 3, d_scratch, d_sout, nullptr);
        sgf_decode_attn(layer.dev, d_sq, 4, d_scratch, d_sout, nullptr);
        CHECK_CU(cudaDeviceSynchronize());

        float ms_dec1 = 0.0f, ms_dec4 = 0.0f, ms_pf512 = 0.0f, ms_abs = 0.0f;
        CHECK_CU(cudaEventRecord(e0));
        for (int it = 0; it < 20; ++it) sgf_decode_attn(layer.dev, d_sq, 1, d_scratch, d_sout, nullptr);
        CHECK_CU(cudaEventRecord(e1));
        CHECK_CU(cudaEventSynchronize(e1));
        CHECK_CU(cudaEventElapsedTime(&ms_dec1, e0, e1));
        ms_dec1 /= 20.0f;

        CHECK_CU(cudaEventRecord(e0));
        for (int it = 0; it < 20; ++it) sgf_decode_attn(layer.dev, d_sq, 4, d_scratch, d_sout, nullptr);
        CHECK_CU(cudaEventRecord(e1));
        CHECK_CU(cudaEventSynchronize(e1));
        CHECK_CU(cudaEventElapsedTime(&ms_dec4, e0, e1));
        ms_dec4 /= 20.0f;

        // Verify no NaNs in T=4 output
        std::vector<float> h_chk((size_t) 4 * kNH * kHD);
        CHECK_CU(cudaMemcpy(h_chk.data(), d_sout, h_chk.size() * 4, cudaMemcpyDeviceToHost));
        for (float v : h_chk) CHECK_COND(std::isfinite(v), "non-finite decode T=4 output");

        // Time 512-token TC prefill attention on full field
        sgf_prefill_attn(layer.dev, d_q, d_k, d_v, 512, d_out, nullptr);
        CHECK_CU(cudaDeviceSynchronize());
        CHECK_CU(cudaEventRecord(e0));
        for (int it = 0; it < 10; ++it) sgf_prefill_attn(layer.dev, d_q, d_k, d_v, 512, d_out, nullptr);
        CHECK_CU(cudaEventRecord(e1));
        CHECK_CU(cudaEventSynchronize(e1));
        CHECK_CU(cudaEventElapsedTime(&ms_pf512, e0, e1));
        ms_pf512 /= 10.0f;

        // Time 256-token absorb batch against full 2048-slot gist (both without and with frame recompute)
        float ms_abs_norec = 0.0f;
        CHECK_CU(cudaEventRecord(e0));
        sgf_absorb_batch(layer.dev, 256, nullptr, false);
        CHECK_CU(cudaEventRecord(e1));
        CHECK_CU(cudaEventSynchronize(e1));
        CHECK_CU(cudaEventElapsedTime(&ms_abs_norec, e0, e1));

        CHECK_CU(cudaEventRecord(e0));
        sgf_absorb_batch(layer.dev, 256, nullptr, true);
        CHECK_CU(cudaEventRecord(e1));
        CHECK_CU(cudaEventSynchronize(e1));
        CHECK_CU(cudaEventElapsedTime(&ms_abs, e0, e1));

        std::printf("  [test 5] micro-bench (1L, full field): dec_T1=%.3f ms dec_T4=%.3f ms pf_512=%.3f ms abs_norec=%.3f ms abs_full=%.3f ms\n",
                    ms_dec1, ms_dec4, ms_pf512, ms_abs_norec, ms_abs);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }

    cudaFree(d_sid); cudaFree(d_spos); cudaFree(d_dst); cudaFree(d_keep); cudaFree(d_opos);
    cudaFree(d_ck); cudaFree(d_cv);
    cudaFree(d_sq); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_sout); cudaFree(d_commit_ctl);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_scratch);
    cudaFree(d_field); cudaFree(d_rope);
    return 0;
}

int run_anchor_dedup_test(SgfDtype dtype) {
    const SgfLayout lay = SgfLayout::make(SgfPreset::Wide, dtype, kNH, kNKV, kHD, kRot);
    const uint64_t fbytes = sgf_field_bytes(lay);
    const uint64_t rbytes = sgf_rope_table_bytes(kSgfMaxFramePos, kRot);

    void* d_rope = nullptr;
    void* d_field = nullptr;
    CHECK_CU(cudaMalloc(&d_rope, (size_t) rbytes));
    CHECK_CU(cudaMalloc(&d_field, (size_t) fbytes));
    float* d_cos = reinterpret_cast<float*>(d_rope);
    float* d_sin = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_rope) + rbytes / 2);
    CHECK_COND(sgf_build_native_rope_table(d_cos, d_sin, 10000000.0, kSgfMaxFramePos, kRot),
               "anchor_dedup rope table build failed");

    SgfLayerState layer{};
    sgf_field_carve(lay, d_field, d_cos, d_sin, kSgfMaxFramePos, layer.dev);
    sgf_field_zero(layer.dev, 1.0f, nullptr);
    layer.reset_host_shadow();

    // Fill full Wide anchor (1024 > kSgfRehydrateSinkCap=512) + 128 window tokens.
    constexpr int kN = 1152;
    Lcg rng;
    rng.s = 0x123456789abcdef1ull;
    std::vector<float> h_q((size_t) 64 * kNH * kHD);
    std::vector<float> h_k((size_t) 256 * kNKV * kHD);
    std::vector<float> h_v((size_t) 256 * kNKV * kHD);
    for (float& x : h_q) x = rng.next_f32() * 0.5f;

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    CHECK_CU(cudaMalloc(&d_q, h_q.size() * 4));
    CHECK_CU(cudaMalloc(&d_k, h_k.size() * 4));
    CHECK_CU(cudaMalloc(&d_v, h_v.size() * 4));
    CHECK_CU(cudaMalloc(&d_out, h_q.size() * 4));
    CHECK_CU(cudaMalloc(&d_scratch, (size_t) sgf_decode_scratch_floats(kNH, kHD, 4) * 4));
    CHECK_CU(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));

    for (int pos = 0; pos < kN; pos += 256) {
        const int nb = std::min(256, kN - pos);
        for (float& x : h_k) x = rng.next_f32() * 0.5f;
        for (float& x : h_v) x = rng.next_f32() * 0.5f;
        CHECK_CU(cudaMemcpy(d_k, h_k.data(), (size_t) nb * kNKV * kHD * 4, cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemcpy(d_v, h_v.data(), (size_t) nb * kNKV * kHD * 4, cudaMemcpyHostToDevice));
        layer.prefill_append(d_k, d_v, nb, pos, nullptr);
    }
    CHECK_CU(cudaDeviceSynchronize());

    // Rehydrate 48 tokens: 16 inside sink [100,116) (must stay unmasked) + 32 inside [600,632) (must mask anchor).
    constexpr int kR = 48;
    std::vector<int32_t> h_sid(kR, 0), h_spos(kR), h_dst(kR);
    std::vector<uint8_t> h_keep(kR, 1);
    std::vector<int64_t> h_opos(kR);
    for (int i = 0; i < kR; ++i) {
        h_spos[i] = i;
        h_dst[i] = i;
        h_opos[i] = (i < 16) ? (100 + i) : (600 + (i - 16));
    }
    int32_t *d_sid = nullptr, *d_spos = nullptr, *d_dst = nullptr;
    uint8_t* d_keep = nullptr;
    int64_t* d_opos = nullptr;
    CHECK_CU(cudaMalloc(&d_sid, kR * 4));
    CHECK_CU(cudaMalloc(&d_spos, kR * 4));
    CHECK_CU(cudaMalloc(&d_dst, kR * 4));
    CHECK_CU(cudaMalloc(&d_keep, kR));
    CHECK_CU(cudaMalloc(&d_opos, kR * 8));
    CHECK_CU(cudaMemcpy(d_sid, h_sid.data(), kR * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_spos, h_spos.data(), kR * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_dst, h_dst.data(), kR * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_keep, h_keep.data(), kR, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_opos, h_opos.data(), kR * 8, cudaMemcpyHostToDevice));

    sgf_rehydrate_attn_and_append(layer.dev, d_q, d_k, d_v, d_sid, d_spos, d_keep, d_dst, d_opos, kR, d_out, nullptr);
    sgf_recalled_finalize(layer.dev, kR, nullptr);
    CHECK_CU(cudaDeviceSynchronize());

    std::vector<float> h_lb((size_t) kNKV * lay.total_cap);
    CHECK_CU(cudaMemcpy(h_lb.data(), layer.dev.log_bias, h_lb.size() * 4, cudaMemcpyDeviceToHost));
    for (int h = 0; h < kNKV; ++h) {
        const size_t base = (size_t) h * lay.total_cap + (size_t) lay.off_anchor;
        for (int a = 0; a < lay.anchor_cap; ++a) {
            const float expected = (a >= 600 && a < 632) ? -80.0f : 0.0f;
            CHECK_COND(std::fabs(h_lb[base + a] - expected) < 1e-4f,
                       "anchor dedup log_bias mismatch after sgf_recalled_finalize");
        }
    }

    // Run decode Split-K (T=4) and prefill TC attention (T=16) before & after poisoning masked anchor V [600, 632).
    sgf_stage_drafts(layer.dev, d_k, d_v, 4, nullptr);
    sgf_decode_attn(layer.dev, d_q, 4, d_scratch, d_out, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    std::vector<float> dec_ref((size_t) 4 * kNH * kHD);
    CHECK_CU(cudaMemcpy(dec_ref.data(), d_out, dec_ref.size() * 4, cudaMemcpyDeviceToHost));
    for (float v : dec_ref) CHECK_COND(std::isfinite(v), "non-finite decode output with anchor dedup mask");

    sgf_prefill_attn(layer.dev, d_q, d_k, d_v, 16, d_out, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    std::vector<float> pf_ref((size_t) 16 * kNH * kHD);
    CHECK_CU(cudaMemcpy(pf_ref.data(), d_out, pf_ref.size() * 4, cudaMemcpyDeviceToHost));
    for (float v : pf_ref) CHECK_COND(std::isfinite(v), "non-finite prefill output with anchor dedup mask");

    // Poison V of masked anchor slots [600, 632): masked slots must contribute ~0 weight (zero double-weight distortion).
    for (int h = 0; h < kNKV; ++h) {
        const size_t off = ((size_t) h * lay.total_cap + (size_t) (lay.off_anchor + 600)) * kHD;
        if (dtype == SgfDtype::Fp16) {
            std::vector<uint16_t> poison((size_t) 32 * kHD, 0x63d0u);  // +1000.0 in FP16
            CHECK_CU(cudaMemcpy(layer.dev.v_f16 + off, poison.data(), poison.size() * 2, cudaMemcpyHostToDevice));
        } else {
            std::vector<int8_t> poison((size_t) 32 * kHD, 127);
            std::vector<uint16_t> sc((size_t) 32 * (kHD / kSgfKvGroup), 0x4800u);  // scale=8.0 -> V ~ +1016
            const size_t soff = ((size_t) h * lay.total_cap + (size_t) (lay.off_anchor + 600)) * (kHD / kSgfKvGroup);
            CHECK_CU(cudaMemcpy(layer.dev.v_q + off, poison.data(), poison.size(), cudaMemcpyHostToDevice));
            CHECK_CU(cudaMemcpy(layer.dev.v_scale + soff, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
        }
    }
    sgf_decode_attn(layer.dev, d_q, 4, d_scratch, d_out, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    std::vector<float> dec_mut((size_t) 4 * kNH * kHD);
    CHECK_CU(cudaMemcpy(dec_mut.data(), d_out, dec_mut.size() * 4, cudaMemcpyDeviceToHost));
    float max_dec_diff = 0.0f;
    for (size_t i = 0; i < dec_ref.size(); ++i) {
        CHECK_COND(std::isfinite(dec_mut[i]), "non-finite decode output after anchor poison");
        max_dec_diff = std::max(max_dec_diff, std::fabs(dec_ref[i] - dec_mut[i]));
    }
    CHECK_COND(max_dec_diff < 1e-5f, "masked anchor slots leaked into decode Split-K attention!");

    sgf_prefill_attn(layer.dev, d_q, d_k, d_v, 16, d_out, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    std::vector<float> pf_mut((size_t) 16 * kNH * kHD);
    CHECK_CU(cudaMemcpy(pf_mut.data(), d_out, pf_mut.size() * 4, cudaMemcpyDeviceToHost));
    float max_pf_diff = 0.0f;
    for (size_t i = 0; i < pf_ref.size(); ++i) {
        CHECK_COND(std::isfinite(pf_mut[i]), "non-finite prefill output after anchor poison");
        max_pf_diff = std::max(max_pf_diff, std::fabs(pf_ref[i] - pf_mut[i]));
    }
    CHECK_COND(max_pf_diff < 1e-5f, "masked anchor slots leaked into prefill attention!");

    // Also verify sgf_mask_anchor_ranges masks superseded [700, 720) without touching < 512, and clears cleanly.
    SgfAnchorMaskRanges mr{};
    mr.count = 2;
    mr.start[0] = 200; mr.end[0] = 220;  // strictly inside sink (<512): must stay 0.0f
    mr.start[1] = 700; mr.end[1] = 720;  // inside [512, 1024): must become -80.0f
    sgf_mask_anchor_ranges(layer.dev, mr, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    CHECK_CU(cudaMemcpy(h_lb.data(), layer.dev.log_bias, h_lb.size() * 4, cudaMemcpyDeviceToHost));
    for (int h = 0; h < kNKV; ++h) {
        const size_t base = (size_t) h * lay.total_cap + (size_t) lay.off_anchor;
        for (int a = 0; a < lay.anchor_cap; ++a) {
            const bool masked = (a >= 600 && a < 632) || (a >= 700 && a < 720);
            const float expected = masked ? -80.0f : 0.0f;
            CHECK_COND(std::fabs(h_lb[base + a] - expected) < 1e-4f,
                       "sgf_mask_anchor_ranges log_bias mismatch");
        }
    }

    // Clear recalled and verify ALL [0, 1024) anchor log_bias values return cleanly to 0.0f.
    sgf_recalled_clear(layer.dev, nullptr);
    CHECK_CU(cudaDeviceSynchronize());
    CHECK_CU(cudaMemcpy(h_lb.data(), layer.dev.log_bias, h_lb.size() * 4, cudaMemcpyDeviceToHost));
    for (int h = 0; h < kNKV; ++h) {
        const size_t base = (size_t) h * lay.total_cap + (size_t) lay.off_anchor;
        for (int a = 0; a < lay.anchor_cap; ++a) {
            CHECK_COND(std::fabs(h_lb[base + a]) < 1e-6f, "sgf_recalled_clear failed to restore anchor log_bias to 0.0f");
        }
    }
    std::printf("  [test anchor_dedup] dtype=%s masked=[600,632) dec_diff=%.2e pf_diff=%.2e restore=0.0 OK!\n",
                sgf_dtype_name(dtype), max_dec_diff, max_pf_diff);

    cudaFree(d_sid); cudaFree(d_spos); cudaFree(d_dst); cudaFree(d_keep); cudaFree(d_opos);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_scratch);
    cudaFree(d_field); cudaFree(d_rope);
    return 0;
}

}  // namespace

int main() {
    // Print VRAM table for all presets & both dtypes
    for (SgfPreset p : {SgfPreset::Compact, SgfPreset::Wide, SgfPreset::Agent}) {
        for (SgfDtype d : {SgfDtype::Int8, SgfDtype::Fp16}) {
            const SgfLayout l = SgfLayout::make(p, d, kNH, kNKV, kHD, kRot);
            const uint64_t bytes10 = sgf_field_bytes(l) * 10ull + sgf_rope_table_bytes(kSgfMaxFramePos, kRot);
            std::printf("[vram] preset=%-7s dtype=%-4s slots=%d 10L+rope=%.2f MiB (field_only=%.2f MiB)\n",
                        sgf_preset_name(p), sgf_dtype_name(d), l.total_cap,
                        (double) bytes10 / 1048576.0, (double) (sgf_field_bytes(l) * 10ull) / 1048576.0);
        }
    }
    if (run_dtype_suite(SgfDtype::Fp16) != 0) return 1;
    if (run_dtype_suite(SgfDtype::Int8) != 0) return 1;
    if (run_anchor_dedup_test(SgfDtype::Fp16) != 0) return 1;
    if (run_anchor_dedup_test(SgfDtype::Int8) != 0) return 1;
    std::printf("ALL SGF FIELD TESTS PASSED!\n");
    return 0;
}
