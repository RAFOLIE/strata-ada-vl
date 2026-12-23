// T05 unit test: verifies route_and_plan_256x16_ex produces bit-for-bit identical ids, weights,
// and resident_hits_plan output to the unfused two-kernel path (native_router_topk_logits_ex +
// resident_hits_plan) across n_tok=1..16, all MoeNormMode modes, adaptive_tau values, NaNs, ties,
// all-hit, all-miss, and partial residency patterns.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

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
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");

    constexpr int MAX_T = 16;
    constexpr int NE = 256;
    constexpr int K = 16;
    constexpr long long CAPX = MAX_T * K;
    const long long ptr_off = ((4 + (CAPX + 1) + 2 * CAPX) + 1) & ~1ll;
    const size_t plan_i32 = (size_t) (ptr_off + 4 * CAPX + 16);

    float* d_logits = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_fus = nullptr;
    float *d_w_ref = nullptr, *d_w_fus = nullptr;
    int32_t *d_res = nullptr, *d_pl_ref = nullptr, *d_pl_fus = nullptr;
    unsigned long long* d_slot_off = nullptr;

    ck(cudaMalloc(&d_logits, MAX_T * NE * sizeof(float)), "logits");
    ck(cudaMalloc(&d_ids_ref, MAX_T * K * sizeof(int32_t)), "ids_ref");
    ck(cudaMalloc(&d_ids_fus, MAX_T * K * sizeof(int32_t)), "ids_fus");
    ck(cudaMalloc(&d_w_ref, MAX_T * K * sizeof(float)), "w_ref");
    ck(cudaMalloc(&d_w_fus, MAX_T * K * sizeof(float)), "w_fus");
    ck(cudaMalloc(&d_res, NE * sizeof(int32_t)), "res");
    ck(cudaMalloc(&d_pl_ref, plan_i32 * sizeof(int32_t)), "pl_ref");
    ck(cudaMalloc(&d_pl_fus, plan_i32 * sizeof(int32_t)), "pl_fus");
    ck(cudaMalloc(&d_slot_off, 512 * sizeof(unsigned long long)), "slot_off");

    std::vector<unsigned long long> h_slot_off(512);
    for (int i = 0; i < 512; ++i) h_slot_off[i] = (unsigned long long) i * 33554432ull;
    ck(cudaMemcpy(d_slot_off, h_slot_off.data(), 512 * sizeof(unsigned long long), cudaMemcpyHostToDevice), "slot_off h2d");

    std::mt19937 rng(20261222);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::uniform_int_distribution<int> res_dist(0, 1);

    const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x100000000ull);
    const MoeNormMode modes[3] = {MoeNormMode::Stock, MoeNormMode::TokenAlpha, MoeNormMode::GlobalAlpha};
    const float taus[3] = {0.0f, 0.08f, 0.25f};

    std::vector<float> h_logits(MAX_T * NE);
    std::vector<int32_t> h_res(NE);
    std::vector<int32_t> h_ids_ref(MAX_T * K), h_ids_fus(MAX_T * K);
    std::vector<float> h_w_ref(MAX_T * K), h_w_fus(MAX_T * K);
    std::vector<int32_t> h_pl_ref(plan_i32), h_pl_fus(plan_i32);

    for (int n_tok = 1; n_tok <= MAX_T; ++n_tok) {
        for (int res_mode = 0; res_mode < 3; ++res_mode) {
            // res_mode 0 = 50% partial, 1 = all miss, 2 = all resident
            int slot_id = 0;
            for (int e = 0; e < NE; ++e) {
                if (res_mode == 1) h_res[e] = -1;
                else if (res_mode == 2) h_res[e] = slot_id++;
                else h_res[e] = res_dist(rng) ? (slot_id++) : -1;
            }
            ck(cudaMemcpy(d_res, h_res.data(), NE * sizeof(int32_t), cudaMemcpyHostToDevice), "res h2d");

            for (int t = 0; t < n_tok; ++t) {
                for (int e = 0; e < NE; ++e) h_logits[t * NE + e] = nd(rng);
                // Inject exact ties and a NaN to test deterministic tie-breaking & NaN guard
                if (t == 0) {
                    h_logits[10] = h_logits[20] = 5.5f;
                    h_logits[30] = std::numeric_limits<float>::quiet_NaN();
                }
            }
            ck(cudaMemcpy(d_logits, h_logits.data(), n_tok * NE * sizeof(float), cudaMemcpyHostToDevice), "logits h2d");

            for (MoeNormMode mode : modes) {
                for (float tau : taus) {
                    const float galpha = 1.15f;
                    const unsigned long long* so = (res_mode == 0) ? d_slot_off : nullptr;
                    const long long blob = 3276800ll;

                    ck(cudaMemsetAsync(d_pl_ref, 0xCC, plan_i32 * sizeof(int32_t), cs), "memset ref");
                    ck(cudaMemsetAsync(d_pl_fus, 0xCC, plan_i32 * sizeof(int32_t), cs), "memset fus");

                    native_router_topk_logits_ex(d_logits, d_ids_ref, d_w_ref, NE, K, n_tok, mode, tau, galpha, cs);
                    if (n_tok * K <= 128) {
                        resident_hits_plan(d_ids_ref, n_tok * K, K, d_res, NE, fake_base, so, blob, d_pl_ref, CAPX, cs);
                    }

                    route_and_plan_256x16_ex(d_logits, d_ids_fus, d_w_fus, n_tok, mode, tau, galpha,
                                             d_res, fake_base, so, blob, d_pl_fus, CAPX, cs);
                    ck(cudaStreamSynchronize(cs), "sync");

                    ck(cudaMemcpy(h_ids_ref.data(), d_ids_ref, n_tok * K * sizeof(int32_t), cudaMemcpyDeviceToHost), "ids ref");
                    ck(cudaMemcpy(h_ids_fus.data(), d_ids_fus, n_tok * K * sizeof(int32_t), cudaMemcpyDeviceToHost), "ids fus");
                    ck(cudaMemcpy(h_w_ref.data(), d_w_ref, n_tok * K * sizeof(float), cudaMemcpyDeviceToHost), "w ref");
                    ck(cudaMemcpy(h_w_fus.data(), d_w_fus, n_tok * K * sizeof(float), cudaMemcpyDeviceToHost), "w fus");
                    ck(cudaMemcpy(h_pl_fus.data(), d_pl_fus, plan_i32 * sizeof(int32_t), cudaMemcpyDeviceToHost), "pl fus");
                    if (n_tok * K <= 128) {
                        ck(cudaMemcpy(h_pl_ref.data(), d_pl_ref, plan_i32 * sizeof(int32_t), cudaMemcpyDeviceToHost), "pl ref");
                    } else {
                        // Exact CPU reference for n_tok=9..16 (>128 entries, beyond legacy resident_hits_plan cap)
                        std::fill(h_pl_ref.begin(), h_pl_ref.end(), 0);
                        int32_t* st_r = h_pl_ref.data() + 4;
                        int32_t* dst_r = st_r + CAPX + 1;
                        int32_t* tok_r = dst_r + CAPX;
                        auto* ptr_r = reinterpret_cast<unsigned long long*>(h_pl_ref.data() + ptr_off);
                        int grp = 0, ent = 0;
                        std::vector<int> seen(NE, 0);
                        for (int j = 0; j < n_tok * K; ++j) {
                            const int32_t eid = h_ids_ref[j];
                            if (eid < 0 || eid >= NE || h_res[eid] < 0 || seen[eid]) continue;
                            seen[eid] = 1;
                            const int32_t slot = h_res[eid];
                            ptr_r[grp] = reinterpret_cast<unsigned long long>(fake_base + (so ? (size_t) h_slot_off[slot] : (size_t) slot * (size_t) blob));
                            st_r[grp] = ent;
                            for (int m = j; m < n_tok * K; ++m) {
                                if (h_ids_ref[m] == eid) {
                                    dst_r[ent] = m;
                                    tok_r[ent] = m / K;
                                    ++ent;
                                }
                            }
                            ++grp;
                        }
                        st_r[grp] = ent;
                        h_pl_ref[ptr_off + 4 * CAPX] = ent;
                        h_pl_ref[0] = grp; h_pl_ref[1] = ent; h_pl_ref[2] = 0;
                    }

                    check(std::memcmp(h_ids_ref.data(), h_ids_fus.data(), n_tok * K * sizeof(int32_t)) == 0, "ids bit-exact");
                    check(std::memcmp(h_w_ref.data(), h_w_fus.data(), n_tok * K * sizeof(float)) == 0, "weights bit-exact");

                    const int grp_r = h_pl_ref[0], ent_r = h_pl_ref[1], flg_r = h_pl_ref[2];
                    const int grp_f = h_pl_fus[0], ent_f = h_pl_fus[1], flg_f = h_pl_fus[2];
                    check(grp_r == grp_f && ent_r == ent_f && flg_r == flg_f, "plan counts exact");

                    const int32_t* st_r = h_pl_ref.data() + 4;
                    const int32_t* st_f = h_pl_fus.data() + 4;
                    check(std::memcmp(st_r, st_f, (size_t) (grp_r + 1) * sizeof(int32_t)) == 0, "plan start exact");

                    const int32_t* dst_r = st_r + CAPX + 1;
                    const int32_t* dst_f = st_f + CAPX + 1;
                    const int32_t* tok_r = dst_r + CAPX;
                    const int32_t* tok_f = dst_f + CAPX;
                    if (ent_r > 0) {
                        check(std::memcmp(dst_r, dst_f, (size_t) ent_r * sizeof(int32_t)) == 0, "plan dst exact");
                        check(std::memcmp(tok_r, tok_f, (size_t) ent_r * sizeof(int32_t)) == 0, "plan tok exact");
                    }
                    const auto* ptr_r = reinterpret_cast<const unsigned long long*>(h_pl_ref.data() + ptr_off);
                    const auto* ptr_f = reinterpret_cast<const unsigned long long*>(h_pl_fus.data() + ptr_off);
                    if (grp_r > 0) {
                        check(std::memcmp(ptr_r, ptr_f, (size_t) grp_r * sizeof(unsigned long long)) == 0, "plan ptr exact");
                    }
                    check(h_pl_ref[ptr_off + 4 * CAPX] == h_pl_fus[ptr_off + 4 * CAPX], "plan start2 exact");
                }
            }
        }
    }

    cudaFree(d_logits); cudaFree(d_ids_ref); cudaFree(d_ids_fus);
    cudaFree(d_w_ref); cudaFree(d_w_fus); cudaFree(d_res);
    cudaFree(d_pl_ref); cudaFree(d_pl_fus); cudaFree(d_slot_off);
    cudaStreamDestroy(cs);

    std::printf("route_and_plan_16_test: %d checks passed (n_tok=1..16, 3 modes x 3 taus x 3 residency, 0-ULP bit-exact)\n", g_checks);
    return 0;
}
