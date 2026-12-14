// tests/cuda/vhead_bitplane_test.cpp - Parity, VRAM & latency test for exact 2-stage bit-plane LM head.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Verifies:
//   1. In-place Q8_0 zero-extra-weight-VRAM repack (extra VRAM <= 32 MiB; ~5.23 MiB at 248,320 x 2,048) +
//      lossless bit-exact Q8_0 unpack (`vhead_bitplane_unpack_to_host`, memcmp == 0).
//   2. Exact 0-ULP (`bit_diffs == 0`) full-logits reconstruction (`vhead_bitplane_full_logits`) vs `native_mmvq`
//      across T = 1, 2, 3, 4, 8, 16 on both n_in = 2,048 and n_in = 2,560.
//   3. Exact greedy argmax (`vhead_bitplane_argmax`) on in-place Q8_0, legacy Q8_0, and Q6_K (including exact ties).
//   4. Exact 0-ULP sampled Top-K / Top-P / Min-P / Penalties / Gumbel / Spec / Proposal (`vhead_bitplane_topk_sample`
//      and `vhead_bitplane_topk_sample_from_stage1`) vs `sample_tokens*` across official Qwen4 configs, top_k=0 (k=64),
//      heavy history penalties, exact ties, and greedy-with-penalties.
//   5. Safe-fallback guard (`logit_bias`, negative penalties, missing history) and NaN fallback detection.
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "vhead_bitplane_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fill_q8_0_weights(std::vector<uint8_t>& h_w, int n_in, int n_out, std::mt19937& rng) {
    const int nb = n_in / 32;
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = h_w.data() + ((size_t) r * nb + b) * 34u;
            const __half dh = __float2half_rn(0.005f + 0.015f * ((float) (rng() & 255) / 255.0f));
            const uint16_t db = __half_as_ushort(dh);
            blk[0] = (uint8_t) (db & 0xffu);
            blk[1] = (uint8_t) (db >> 8);
            for (int j = 0; j < 32; ++j) {
                blk[2 + j] = (uint8_t) (int8_t) ((int) (rng() % 256) - 128);
            }
        }
    }
}

void plant_q8_0_row(std::vector<uint8_t>& h_w, int n_in, int row, const float* x_row, float scale) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_w.data() + ((size_t) row * nb + b) * 34u;
        const __half dh = __float2half_rn(scale);
        const uint16_t db = __half_as_ushort(dh);
        blk[0] = (uint8_t) (db & 0xffu);
        blk[1] = (uint8_t) (db >> 8);
        for (int j = 0; j < 32; ++j) {
            const float xv = x_row[b * 32 + j];
            blk[2 + j] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lrintf(xv * 40.0f)));
        }
    }
}

void quantize_rows(const float* d_x, void* d_xq, int n_in, int T, cudaStream_t s) {
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nt = std::min(8, T - t0);
        strata::kernels::native_quantize_q8_1(
            d_x + (size_t) t0 * (size_t) n_in,
            reinterpret_cast<uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
            n_in, nt, s);
    }
}

void ref_mmvq_rows(int ggml_type, const void* d_w, const void* d_xq, float* d_logits, int n_in, int n_out, int T,
                   cudaStream_t s) {
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int nt = std::min(4, T - t0);
        strata::kernels::native_mmvq(
            ggml_type, d_w,
            reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
            d_logits + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s);
    }
}

void test_legacy_type(int ggml_type, const char* name, int n_in, int n_out, bool bench) {
    const size_t w_bytes = strata::kernels::native_mmvq_weight_bytes(ggml_type, n_in, n_out);
    std::mt19937 rng(ggml_type == 8 ? 202601u : 202602u);
    std::vector<uint8_t> h_w(w_bytes);

    if (ggml_type == 8) {
        fill_q8_0_weights(h_w, n_in, n_out, rng);
    } else {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = h_w.data() + ((size_t) r * nsb + sb) * 210u;
                for (int j = 0; j < 192; ++j) blk[j] = (uint8_t) (rng() & 0xffu);
                for (int s = 0; s < 16; ++s) blk[192 + s] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
                const __half dh = __float2half_rn(0.004f + 0.008f * ((float) (rng() & 255) / 255.0f));
                const uint16_t db = __half_as_ushort(dh);
                blk[208] = (uint8_t) (db & 0xffu);
                blk[209] = (uint8_t) (db >> 8);
            }
        }
    }

    std::vector<float> h_x((size_t) 16 * (size_t) n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : h_x) v = nd(rng);

    for (int t = 0; t < 16; ++t) {
        if (!bench && (t % 4 == 3)) continue;
        const int target = (t * 7919 + 137) % n_out;
        if (ggml_type == 8) {
            plant_q8_0_row(h_w, n_in, target, h_x.data() + (size_t) t * n_in, 0.02f);
        } else {
            const int nsb = n_in / 256;
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = h_w.data() + ((size_t) target * nsb + sb) * 210u;
                for (int s = 0; s < 16; ++s) blk[192 + s] = (uint8_t) (int8_t) 16;
                const __half dh = __float2half_rn(0.01f);
                const uint16_t db = __half_as_ushort(dh);
                blk[208] = (uint8_t) (db & 0xffu);
                blk[209] = (uint8_t) (db >> 8);
                std::memset(blk, 0, 192);
                for (int n = 0; n < 2; ++n) {
                    for (int l = 0; l < 32; ++l) {
                        for (int qid = 0; qid < 4; ++qid) {
                            const int elem = sb * 256 + n * 128 + qid * 32 + l;
                            const float xv = h_x[(size_t) t * n_in + elem];
                            const int q = std::max(0, std::min(63, 32 + (int) std::lrintf(xv * 10.0f)));
                            const uint8_t lo4 = (uint8_t) (q & 0xF);
                            const uint8_t hi2 = (uint8_t) ((q >> 4) & 3);
                            uint8_t& ql_b = blk[64 * n + ((qid & 1) ? 32 : 0) + l];
                            if (qid < 2) ql_b |= lo4; else ql_b |= (uint8_t) (lo4 << 4);
                            blk[128 + 32 * n + l] |= (uint8_t) (hi2 << (2 * qid));
                        }
                    }
                }
            }
        }
    }

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_logits = nullptr;
    int32_t* d_out = nullptr;
    ck(cudaMalloc(&d_w, w_bytes), "malloc w");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, 2u * strata::kernels::native_q8_1_bytes(n_in, 8)), "malloc xq");
    ck(cudaMalloc(&d_logits, (size_t) 16 * (size_t) n_out * sizeof(float)), "malloc logits");
    ck(cudaMalloc(&d_out, 16 * sizeof(int32_t)), "malloc out");

    ck(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");

    auto* bh = strata::kernels::vhead_bitplane_create(ggml_type, d_w, n_in, n_out);
    if (bh == nullptr) {
        std::fprintf(stderr, "vhead_bitplane_test: create failed for %s\n", name);
        std::exit(1);
    }

    for (int T : {1, 4, 8, 16}) {
        quantize_rows(d_x, d_xq, n_in, T, s);
        ref_mmvq_rows(ggml_type, d_w, d_xq, d_logits, n_in, n_out, T, s);
        ck(cudaStreamSynchronize(s), "ref sync");
        std::vector<float> h_logits((size_t) T * (size_t) n_out);
        ck(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H logits");

        std::vector<int32_t> ref_tok(T, 0);
        for (int t = 0; t < T; ++t) {
            const float* row = h_logits.data() + (size_t) t * n_out;
            float bv = row[0];
            int32_t br = 0;
            for (int r = 1; r < n_out; ++r) {
                if (row[r] > bv) { bv = row[r]; br = r; }
            }
            ref_tok[t] = br;
        }

        if (!strata::kernels::vhead_bitplane_argmax(bh, d_xq, T, d_out, s)) {
            std::fprintf(stderr, "vhead_bitplane_test: launch failed for %s T=%d\n", name, T);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "bitplane sync");
        std::vector<int32_t> got_tok(T, -1);
        ck(cudaMemcpy(got_tok.data(), d_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H out");

        for (int t = 0; t < T; ++t) {
            if (got_tok[t] != ref_tok[t]) {
                std::fprintf(stderr, "FAIL legacy %s T=%d tok=%d: got=%d vs ref=%d\n",
                             name, T, t, got_tok[t], ref_tok[t]);
                std::exit(1);
            }
        }
        std::printf("  legacy %s %dx%d T=%2d: exact greedy parity OK\n", name, n_out, n_in, T);
    }

    strata::kernels::vhead_bitplane_destroy(bh);
    ck(cudaStreamDestroy(s), "destroy stream");
    ck(cudaFree(d_w), "free"); ck(cudaFree(d_x), "free"); ck(cudaFree(d_xq), "free");
    ck(cudaFree(d_logits), "free"); ck(cudaFree(d_out), "free");
}

void test_inplace_q8_0(int n_in, int n_out, bool bench) {
    using namespace strata::kernels;
    const size_t w_bytes = native_mmvq_weight_bytes(8, n_in, n_out);
    std::mt19937 rng(202609u + (uint32_t) n_in);
    std::vector<uint8_t> h_w(w_bytes);
    fill_q8_0_weights(h_w, n_in, n_out, rng);

    std::vector<float> h_x((size_t) 16 * (size_t) n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : h_x) v = nd(rng);

    // Plant realistic top-30 softmax peak cluster per token + exact-tie duplicate rows!
    const size_t row_bytes = (size_t) (n_in / 32) * 34u;
    std::vector<int32_t> planted_top(16 * 32, -1);
    for (int t = 0; t < 16; ++t) {
        for (int m = 0; m < 24; ++m) {
            const int r = (t * 997 + m * 257 + 19) % (n_out - 32);
            const float sc = 0.022f - 0.00045f * (float) m;
            plant_q8_0_row(h_w, n_in, r, h_x.data() + (size_t) t * n_in, sc);
            planted_top[t * 32 + m] = r;
        }
        // Plant exact bit-identical tie pairs across different tiles for tie-break verification!
        const int tie_a = (t * 997 + 19) % (n_out - 32);
        const int tie_b = (tie_a + 19) % n_out;  // different tile & higher/lower id
        std::memcpy(h_w.data() + (size_t) tie_b * row_bytes, h_w.data() + (size_t) tie_a * row_bytes, row_bytes);
    }

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_logits_ref = nullptr, *d_logits_bp = nullptr;
    int32_t *d_out_ref = nullptr, *d_out_bp = nullptr, *d_hist = nullptr, *d_dtok = nullptr, *d_qbuf = nullptr;
    ck(cudaMalloc(&d_w, w_bytes), "malloc w");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, 2u * native_q8_1_bytes(n_in, 8)), "malloc xq");
    ck(cudaMalloc(&d_logits_ref, (size_t) 16 * (size_t) n_out * sizeof(float)), "malloc logits_ref");
    ck(cudaMalloc(&d_logits_bp, (size_t) 16 * (size_t) n_out * sizeof(float)), "malloc logits_bp");
    ck(cudaMalloc(&d_out_ref, 16 * sizeof(int32_t)), "malloc out_ref");
    ck(cudaMalloc(&d_out_bp, 16 * sizeof(int32_t)), "malloc out_bp");

    const int hist_len = 64;
    std::vector<int32_t> h_hist((size_t) 16 * (size_t) hist_len, -1);
    for (int t = 0; t < 16; ++t) {
        // Heavily penalize planted top rows 0..11 (including multiple occurrences for repeat/freq/present!)
        for (int j = 0; j < hist_len; ++j) {
            const int pick = planted_top[t * 32 + (j % 12)];
            h_hist[(size_t) t * hist_len + j] = (j < 48) ? pick : ((t * 131 + j * 17) % n_out);
        }
    }
    ck(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)), "malloc hist");
    ck(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D hist");
    ck(cudaMalloc(&d_dtok, 16 * sizeof(int32_t)), "malloc dtok");
    ck(cudaMalloc(&d_qbuf, (size_t) 16 * (size_t) strata::core::kSpecQStride * sizeof(int32_t)), "malloc qbuf");

    ck(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");

    // 1. Capture ground-truth native_mmvq logits BEFORE in-place repack!
    quantize_rows(d_x, d_xq, n_in, 16, s);
    ref_mmvq_rows(8, d_w, d_xq, d_logits_ref, n_in, n_out, 16, s);
    ck(cudaStreamSynchronize(s), "ref sync");
    std::vector<float> h_ref((size_t) 16 * (size_t) n_out);
    ck(cudaMemcpy(h_ref.data(), d_logits_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ref");

    // 2. Measure VRAM delta and perform in-place repack!
    size_t free_before = 0, total_vram = 0, free_after = 0;
    ck(cudaMemGetInfo(&free_before, &total_vram), "meminfo before");
    auto* bh = vhead_bitplane_create_inplace(8, d_w, n_in, n_out);
    if (bh == nullptr || !vhead_bitplane_is_inplace(bh)) {
        std::fprintf(stderr, "vhead_bitplane_test: create_inplace failed for %dx%d\n", n_out, n_in);
        std::exit(1);
    }
    ck(cudaMemGetInfo(&free_after, &total_vram), "meminfo after");
    const size_t reported_bytes = vhead_bitplane_bytes(bh);
    const size_t delta_bytes = free_before > free_after ? (free_before - free_after) : 0;
    std::printf("  in-place Q8_0 %dx%d: reported_extra=%.2f MiB, vram_delta=%.2f MiB (limit <= 32.00 MiB)\n",
                n_out, n_in, (double) reported_bytes / 1048576.0, (double) delta_bytes / 1048576.0);
    if (reported_bytes > (32ull << 20)) {
        std::fprintf(stderr, "FAIL: reported extra VRAM %.2f MiB exceeds 32 MiB budget\n",
                     (double) reported_bytes / 1048576.0);
        std::exit(1);
    }

    // 3. Verify lossless unpack_to_host bit-for-bit (memcmp == 0)!
    {
        std::vector<uint8_t> h_unpacked(w_bytes, 0);
        if (!vhead_bitplane_unpack_to_host(bh, h_unpacked.data(), w_bytes)) {
            std::fprintf(stderr, "FAIL: vhead_bitplane_unpack_to_host failed\n");
            std::exit(1);
        }
        if (std::memcmp(h_w.data(), h_unpacked.data(), w_bytes) != 0) {
            std::fprintf(stderr, "FAIL: unpack_to_host byte mismatch!\n");
            std::exit(1);
        }
        std::printf("  in-place Q8_0 %dx%d: unpack_to_host 100%% bit-exact OK\n", n_out, n_in);
    }

    // 4. Verify 0-ULP (`bit_diffs == 0`) full-logits reconstruction across T = 1, 2, 3, 4, 8, 16!
    for (int T : {1, 2, 3, 4, 8, 16}) {
        if (!vhead_bitplane_full_logits(bh, d_xq, T, d_logits_bp, s)) {
            std::fprintf(stderr, "FAIL: vhead_bitplane_full_logits launch failed T=%d\n", T);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "full_logits sync");
        std::vector<float> h_bp((size_t) T * (size_t) n_out);
        ck(cudaMemcpy(h_bp.data(), d_logits_bp, h_bp.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H bp");
        size_t bit_diffs = 0;
        uint32_t max_ulp = 0;
        for (size_t i = 0; i < h_bp.size(); ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &h_ref[i], 4);
            std::memcpy(&b, &h_bp[i], 4);
            if (a != b) {
                ++bit_diffs;
                const uint32_t d = a > b ? (a - b) : (b - a);
                if (d > max_ulp) max_ulp = d;
            }
        }
        if (bit_diffs != 0) {
            std::fprintf(stderr, "FAIL full_logits Q8_0 %dx%d T=%d: bit_diffs=%zu max_ulp=%u\n",
                         n_out, n_in, T, bit_diffs, max_ulp);
            std::exit(1);
        }
    }
    std::printf("  in-place Q8_0 %dx%d: full_logits 0 bit_diffs / 0 ULP across T={1,2,3,4,8,16} OK\n", n_out, n_in);

    // 5. Verify safe-fallback guards (`vhead_bitplane_can_sample`).
    {
        SamplerParams sp{};
        sp.temperature = 0.6f; sp.top_p = 0.95f; sp.top_k = 20; sp.penalty_last_n = 64;
        if (!vhead_bitplane_can_sample(bh, 4, d_hist, hist_len, sp, VheadSampleMode::Standard)) {
            std::fprintf(stderr, "FAIL: valid sampling rejected by can_sample\n");
            std::exit(1);
        }
        SamplerParams sp_bias = sp; sp_bias.logit_bias = d_logits_ref;
        SamplerParams sp_rep = sp;  sp_rep.penalty_repeat = 0.9f;
        SamplerParams sp_freq = sp; sp_freq.penalty_freq = -0.1f;
        SamplerParams sp_pres = sp; sp_pres.penalty_present = -0.5f;
        if (vhead_bitplane_can_sample(bh, 4, d_hist, hist_len, sp_bias, VheadSampleMode::Standard) ||
            vhead_bitplane_can_sample(bh, 4, d_hist, hist_len, sp_rep, VheadSampleMode::Standard) ||
            vhead_bitplane_can_sample(bh, 4, d_hist, hist_len, sp_freq, VheadSampleMode::Standard) ||
            vhead_bitplane_can_sample(bh, 4, d_hist, hist_len, sp_pres, VheadSampleMode::Standard) ||
            vhead_bitplane_can_sample(bh, 4, nullptr, 0, sp, VheadSampleMode::Standard)) {
            std::fprintf(stderr, "FAIL: invalid sampling preconditions not rejected by can_sample\n");
            std::exit(1);
        }
        std::printf("  in-place Q8_0 %dx%d: safe-fallback guard checks OK\n", n_out, n_in);
    }

    // 6. Verify exact greedy + sampled + penalized + gumbel + spec + proposal parity across T={1, 4, 8, 16}!
    struct Case {
        const char* label;
        SamplerParams sp;
        VheadSampleMode mode;
        bool use_hist;
    };
    auto make_sp = [](bool greedy, float temp, int top_k, float top_p, float min_p,
                      int pen_n, float rep, float freq, float pres, bool gumbel, uint64_t seed) {
        SamplerParams sp{};
        sp.greedy = greedy;
        sp.temperature = temp;
        sp.top_k = top_k;
        sp.top_p = top_p;
        sp.min_p = min_p;
        sp.penalty_last_n = pen_n;
        sp.penalty_repeat = rep;
        sp.penalty_freq = freq;
        sp.penalty_present = pres;
        sp.gumbel = gumbel;
        sp.seed = seed;
        sp.counter = 1000;
        return sp;
    };
    const std::vector<Case> cases = {
        {"qwen4_think",    make_sp(false, 0.6f, 20, 0.95f, 0.0f, 64, 1.0f, 0.0f, 1.5f, false, 42),  VheadSampleMode::Standard, true},
        {"qwen4_nt",       make_sp(false, 0.7f, 20, 0.80f, 0.0f, 64, 1.0f, 0.0f, 1.5f, false, 42),  VheadSampleMode::Standard, true},
        {"topk0_k64_pen",  make_sp(false, 0.8f, 0,  0.90f, 0.05f, 64, 1.25f, 0.35f, 1.5f, false, 7), VheadSampleMode::Standard, true},
        {"gumbel_k32",     make_sp(false, 0.7f, 32, 0.95f, 0.02f, 64, 1.15f, 0.1f, 1.0f, true, 99),  VheadSampleMode::Standard, true},
        {"greedy_pen",     make_sp(true,  0.0f, 20, 1.0f,  0.0f, 64, 1.3f,  0.2f, 1.5f, false, 42),  VheadSampleMode::Greedy,   true},
        {"spec_reject",    make_sp(false, 0.6f, 20, 0.95f, 0.0f, 64, 1.0f, 0.0f, 1.5f, false, 42),  VheadSampleMode::Spec,     true},
        {"proposal_aug",   make_sp(false, 0.7f, 20, 0.80f, 0.0f, 64, 1.0f, 0.0f, 1.5f, false, 42),  VheadSampleMode::Proposal, true},
    };

    for (int T : {1, 4, 8, 16}) {
        // First run in-graph greedy argmax (also populates Stage-1 tables for from_stage1!)
        if (!vhead_bitplane_argmax(bh, d_xq, T, d_out_bp, s)) {
            std::fprintf(stderr, "FAIL: in-place argmax failed T=%d\n", T);
            std::exit(1);
        }
        SamplerParams gsp = make_sp(true, 0.0f, 20, 1.0f, 0.0f, 0, 1.0f, 0.0f, 0.0f, false, 42);
        sample_tokens(d_logits_ref, T, n_out, nullptr, 0, gsp, d_out_ref, s);
        ck(cudaStreamSynchronize(s), "greedy sync");
        std::vector<int32_t> r_tok(T), g_tok(T);
        ck(cudaMemcpy(r_tok.data(), d_out_ref, (size_t) T * 4, cudaMemcpyDeviceToHost), "D2H gref");
        ck(cudaMemcpy(g_tok.data(), d_out_bp, (size_t) T * 4, cudaMemcpyDeviceToHost), "D2H gbp");
        for (int t = 0; t < T; ++t) {
            if (r_tok[t] != g_tok[t]) {
                std::fprintf(stderr, "FAIL in-place greedy T=%d t=%d: got=%d ref=%d\n", T, t, g_tok[t], r_tok[t]);
                std::exit(1);
            }
        }

        // Build synthetic draft tokens & qbuf for Spec / Proposal tests.
        std::vector<int32_t> h_dtok(T, 0);
        std::vector<int32_t> h_qbuf((size_t) T * (size_t) strata::core::kSpecQStride, -1);
        for (int t = 0; t < T; ++t) {
            h_dtok[t] = planted_top[t * 32 + 12];
            int32_t* qr = h_qbuf.data() + (size_t) t * strata::core::kSpecQStride;
            auto* qp = reinterpret_cast<float*>(qr + strata::core::kSpecQEntries);
            for (int j = 0; j < 4; ++j) {
                qr[j] = planted_top[t * 32 + 12 + j];
                qp[j] = 0.25f;
            }
            qr[4] = -1;
        }
        ck(cudaMemcpy(d_dtok, h_dtok.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "H2D dtok");
        ck(cudaMemcpy(d_qbuf, h_qbuf.data(), h_qbuf.size() * 4, cudaMemcpyHostToDevice), "H2D qbuf");

        for (const auto& tc : cases) {
            const int32_t* h_ptr = tc.use_hist ? d_hist : nullptr;
            const int h_len = tc.use_hist ? hist_len : 0;
            const int nq = (tc.mode == VheadSampleMode::Spec) ? (T > 1 ? T - 1 : 0)
                         : (tc.mode == VheadSampleMode::Proposal) ? (T > 1 ? T - 1 : 0) : 0;
            if (tc.mode == VheadSampleMode::Spec && T == 1) continue;

            if (tc.mode == VheadSampleMode::Spec) {
                if (!sample_tokens_spec(d_logits_ref, T, n_out, h_ptr, h_len, tc.sp, d_dtok, d_qbuf, nq, d_out_ref, s)) {
                    std::fprintf(stderr, "FAIL: ref sample_tokens_spec failed T=%d\n", T);
                    std::exit(1);
                }
            } else if (tc.mode == VheadSampleMode::Proposal) {
                if (!sample_tokens_proposal(d_logits_ref, T, n_out, h_ptr, h_len, tc.sp, d_dtok, d_qbuf, nq, d_out_ref, s)) {
                    std::fprintf(stderr, "FAIL: ref sample_tokens_proposal failed T=%d\n", T);
                    std::exit(1);
                }
            } else {
                sample_tokens(d_logits_ref, T, n_out, h_ptr, h_len, tc.sp, d_out_ref, s);
            }

            // Test BOTH `from_stage1` (reusing Stage 1 from argmax above!) AND standalone `topk_sample`!
            for (int pass = 0; pass < 2; ++pass) {
                const bool launched = (pass == 0)
                    ? vhead_bitplane_topk_sample_from_stage1(bh, d_xq, T, h_ptr, h_len, tc.sp, tc.mode,
                                                             (tc.mode >= VheadSampleMode::Spec) ? d_dtok : nullptr,
                                                             (tc.mode >= VheadSampleMode::Spec) ? d_qbuf : nullptr,
                                                             nq, d_out_bp, s)
                    : vhead_bitplane_topk_sample(bh, d_xq, T, h_ptr, h_len, tc.sp, tc.mode,
                                                 (tc.mode >= VheadSampleMode::Spec) ? d_dtok : nullptr,
                                                 (tc.mode >= VheadSampleMode::Spec) ? d_qbuf : nullptr,
                                                 nq, d_out_bp, s);
                if (!launched) {
                    std::fprintf(stderr, "FAIL: %s pass=%d launch failed T=%d\n", tc.label, pass, T);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(s), "samp sync");
                if (vhead_bitplane_had_fallback(bh, T)) {
                    std::fprintf(stderr, "FAIL: %s pass=%d triggered unexpected fallback T=%d\n", tc.label, pass, T);
                    std::exit(1);
                }
                ck(cudaMemcpy(r_tok.data(), d_out_ref, (size_t) T * 4, cudaMemcpyDeviceToHost), "D2H sref");
                ck(cudaMemcpy(g_tok.data(), d_out_bp, (size_t) T * 4, cudaMemcpyDeviceToHost), "D2H sbp");
                for (int t = 0; t < T; ++t) {
                    if (r_tok[t] != g_tok[t]) {
                        std::fprintf(stderr, "FAIL %s pass=%d T=%d t=%d: got=%d ref=%d\n",
                                     tc.label, pass, T, t, g_tok[t], r_tok[t]);
                        std::exit(1);
                    }
                }
            }
        }
        std::printf("  in-place Q8_0 %dx%d T=%2d: ALL 7 sampling/penalty/spec/proposal modes 100%% bit-exact OK\n",
                    n_out, n_in, T);
    }

    // 7. Verify NaN input triggers clean fallback flag (`vhead_bitplane_had_fallback == true`).
    {
        std::vector<uint8_t> h_xq_bad(native_q8_1_bytes(n_in, 1));
        ck(cudaMemcpy(h_xq_bad.data(), d_xq, h_xq_bad.size(), cudaMemcpyDeviceToHost), "D2H xq");
        // Corrupt first block's fp16 scale ds.x to NaN (0x7E00)
        h_xq_bad[0] = 0x00u;
        h_xq_bad[1] = 0x7Eu;
        void* d_xq_bad = nullptr;
        ck(cudaMalloc(&d_xq_bad, h_xq_bad.size()), "malloc xq_bad");
        ck(cudaMemcpy(d_xq_bad, h_xq_bad.data(), h_xq_bad.size(), cudaMemcpyHostToDevice), "H2D xq_bad");
        SamplerParams sp = make_sp(false, 0.6f, 20, 0.95f, 0.0f, 64, 1.0f, 0.0f, 1.5f, false, 42);
        if (!vhead_bitplane_topk_sample(bh, d_xq_bad, 1, d_hist, hist_len, sp, VheadSampleMode::Standard,
                                        nullptr, nullptr, 0, d_out_bp, s)) {
            std::fprintf(stderr, "FAIL: NaN launch failed\n");
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "nan sync");
        if (!vhead_bitplane_had_fallback(bh, 1)) {
            std::fprintf(stderr, "FAIL: NaN input did not trigger fallback flag!\n");
            std::exit(1);
        }
        ck(cudaFree(d_xq_bad), "free xq_bad");
        std::printf("  in-place Q8_0 %dx%d: NaN fallback trigger OK\n", n_out, n_in);
    }

    // 8. Optional full-vocab RTX 4090 benchmark (`--bench`).
    if (bench) {
        void* d_w_raw = nullptr;
        ck(cudaMalloc(&d_w_raw, w_bytes), "malloc w_raw");
        ck(cudaMemcpy(d_w_raw, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "H2D w_raw");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0");
        ck(cudaEventCreate(&e1), "e1");
        constexpr int NITER = 30;
        const SamplerParams sp_think = make_sp(false, 0.6f, 20, 0.95f, 0.0f, 64, 1.0f, 0.0f, 1.5f, false, 42);
        for (int T : {1, 2, 3, 4, 8}) {
            auto time_fn = [&](auto&& fn) -> float {
                for (int i = 0; i < 5; ++i) fn();
                ck(cudaEventRecord(e0, s), "e0");
                for (int i = 0; i < NITER; ++i) fn();
                ck(cudaEventRecord(e1, s), "e1");
                ck(cudaEventSynchronize(e1), "sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                return ms / (float) NITER;
            };
            const float ms_ref = time_fn([&] {
                ref_mmvq_rows(8, d_w_raw, d_xq, d_logits_ref, n_in, n_out, T, s);
                sample_tokens(d_logits_ref, T, n_out, d_hist, hist_len, sp_think, d_out_ref, s);
            });
            const float ms_greedy = time_fn([&] {
                vhead_bitplane_argmax(bh, d_xq, T, d_out_bp, s);
            });
            const float ms_samp = time_fn([&] {
                vhead_bitplane_argmax(bh, d_xq, T, d_out_bp, s);
                vhead_bitplane_topk_sample_from_stage1(bh, d_xq, T, d_hist, hist_len, sp_think,
                                                       VheadSampleMode::Standard, nullptr, nullptr, 0, d_out_bp, s);
            });
            const float ms_full = time_fn([&] {
                vhead_bitplane_full_logits(bh, d_xq, T, d_logits_bp, s);
            });
            std::printf("  BENCH Q8_0 %dx%d T=%d: ref(mmvq+samp)=%.3f ms | bp_greedy=%.3f ms (%.2fx) | "
                        "bp_samp=%.3f ms (%.2fx) | bp_full=%.3f ms\n",
                        n_out, n_in, T, ms_ref, ms_greedy, ms_ref / ms_greedy, ms_samp, ms_ref / ms_samp, ms_full);
        }
        ck(cudaEventDestroy(e0), "d0");
        ck(cudaEventDestroy(e1), "d1");
        ck(cudaFree(d_w_raw), "free w_raw");
    }

    vhead_bitplane_destroy(bh);
    ck(cudaStreamDestroy(s), "destroy stream");
    ck(cudaFree(d_w), "free"); ck(cudaFree(d_x), "free"); ck(cudaFree(d_xq), "free");
    ck(cudaFree(d_logits_ref), "free"); ck(cudaFree(d_logits_bp), "free");
    ck(cudaFree(d_out_ref), "free"); ck(cudaFree(d_out_bp), "free");
    ck(cudaFree(d_hist), "free"); ck(cudaFree(d_dtok), "free"); ck(cudaFree(d_qbuf), "free");
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0 || !strata::kernels::vhead_bitplane_supported()) {
        std::printf("vhead_bitplane_test: sm_80+ CUDA GPU required (skipped)\n");
        return 77;
    }
    const bool full = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int n_out = full ? 248320 : 16384;
    test_inplace_q8_0(2048, n_out, full);
    if (!full) {
        test_inplace_q8_0(2560, 4096, false);
        test_legacy_type(8, "Q8_0", 2048, 8192, false);
        test_legacy_type(14, "Q6_K", 2560, 8192, false);
    }
    std::printf("vhead_bitplane_test: ok\n");
    return 0;
}
