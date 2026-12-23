#include "strata/kernels/elementwise.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    constexpr int n_expert = 256;
    constexpr int n = 2048;
    constexpr int k = 64;   // 4 tokens x top-16

    float* d_x = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    int32_t* d_res = nullptr;
    ck(cudaMalloc(&d_x, n * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_ids, k * sizeof(int32_t)), "malloc d_ids");
    ck(cudaMalloc(&d_w, k * sizeof(float)), "malloc d_w");
    ck(cudaMalloc(&d_res, n_expert * sizeof(int32_t)), "malloc d_res");

    float* m_x = nullptr;
    int32_t* m_ids = nullptr;
    float* m_w = nullptr;
    uint32_t* m_seq = nullptr;
    ck(cudaHostAlloc(&m_x, n * sizeof(float), cudaHostAllocMapped), "hostAlloc m_x");
    ck(cudaHostAlloc(&m_ids, k * sizeof(int32_t), cudaHostAllocMapped), "hostAlloc m_ids");
    ck(cudaHostAlloc(&m_w, k * sizeof(float), cudaHostAllocMapped), "hostAlloc m_w");
    ck(cudaHostAlloc(&m_seq, sizeof(uint32_t), cudaHostAllocMapped), "hostAlloc m_seq");

    float *dm_x = nullptr, *dm_w = nullptr;
    int32_t* dm_ids = nullptr;
    uint32_t* dm_seq = nullptr;
    ck(cudaHostGetDevicePointer(&dm_x, m_x, 0), "devPtr m_x");
    ck(cudaHostGetDevicePointer(&dm_ids, m_ids, 0), "devPtr m_ids");
    ck(cudaHostGetDevicePointer(&dm_w, m_w, 0), "devPtr m_w");
    ck(cudaHostGetDevicePointer(&dm_seq, m_seq, 0), "devPtr m_seq");

    std::vector<float> hx(n);
    for (int i = 0; i < n; ++i) hx[i] = float(i + 1) * 0.25f;
    ck(cudaMemcpy(d_x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    std::vector<int32_t> hres(n_expert, -1);
    for (int e = 0; e < 128; ++e) hres[e] = e;   // 0..127 resident, 128..255 non-resident
    ck(cudaMemcpy(d_res, hres.data(), n_expert * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D res");

    // Case 1: All valid ids resident + adaptive-pruned (-1) tail -> NO miss, x_out untouched!
    {
        std::vector<int32_t> hids(k, -1);
        for (int t = 0; t < 4; ++t) {
            for (int j = 0; j < 11; ++j) hids[t * 16 + j] = (t * 16 + j) % 128;
            // slots 11..15 remain -1 (pruned)
        }
        ck(cudaMemcpy(d_ids, hids.data(), k * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids1");
        std::fill(m_x, m_x + n, -999.0f);
        std::fill(m_ids, m_ids + k, 777);
        *m_seq = 10u;
        strata::kernels::doorbell_publish_res_value(d_x, d_ids, d_res, n_expert, n, k, dm_x, dm_ids, dm_seq, 42u, nullptr);
        ck(cudaDeviceSynchronize(), "sync case1");
        expect(*m_seq == 42u, "case1 seq value");
        bool ids_ok = true, x_untouched = true;
        for (int i = 0; i < k; ++i) if (m_ids[i] != hids[i]) ids_ok = false;
        for (int i = 0; i < n; ++i) if (m_x[i] != -999.0f) x_untouched = false;
        expect(ids_ok, "case1 ids exact including -1");
        expect(x_untouched, "case1 x_out skipped when all non-pruned are resident");
    }

    // Case 2: All slots pruned (-1) -> NO miss, x_out untouched, seq increments!
    {
        std::vector<int32_t> hids(k, -1);
        ck(cudaMemcpy(d_ids, hids.data(), k * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids2");
        std::fill(m_x, m_x + n, -123.0f);
        *m_seq = 5u;
        strata::kernels::doorbell_publish_res(d_x, d_ids, d_res, n_expert, n, k, dm_x, dm_ids, dm_seq, nullptr);
        ck(cudaDeviceSynchronize(), "sync case2");
        expect(*m_seq == 6u, "case2 seq increment");
        bool ok = (m_x[0] == -123.0f && m_x[n - 1] == -123.0f);
        for (int i = 0; i < k; ++i) if (m_ids[i] != -1) ok = false;
        expect(ok, "case2 all -1 produces zero miss and all -1 ids_out");
    }

    // Case 3: One non-resident miss (id=200) alongside pruned (-1) tail -> x_out copied verbatim!
    {
        std::vector<int32_t> hids(k, -1);
        hids[0] = 3;
        hids[1] = 200;   // miss
        hids[16] = 10;
        ck(cudaMemcpy(d_ids, hids.data(), k * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids3");
        std::fill(m_x, m_x + n, 0.0f);
        *m_seq = 0u;
        strata::kernels::doorbell_publish_res_value(d_x, d_ids, d_res, n_expert, n, k, dm_x, dm_ids, dm_seq, 99u, nullptr);
        ck(cudaDeviceSynchronize(), "sync case3");
        expect(*m_seq == 99u, "case3 seq value");
        bool x_ok = true;
        for (int i = 0; i < n; ++i) if (m_x[i] != hx[i]) x_ok = false;
        expect(x_ok, "case3 x_out published on miss");
        expect(m_ids[0] == 3 && m_ids[1] == 200 && m_ids[2] == -1 && m_ids[16] == 10, "case3 ids_out exact");
    }

    // Case 4: doorbell_publish_value skips w read and writes 0.0f for id < 0
    {
        std::vector<int32_t> hids(k, -1);
        std::vector<float> hw(k, 123.456f);
        hids[0] = 7; hw[0] = 0.75f;
        hids[5] = 19; hw[5] = 0.25f;
        ck(cudaMemcpy(d_ids, hids.data(), k * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids4");
        ck(cudaMemcpy(d_w, hw.data(), k * sizeof(float), cudaMemcpyHostToDevice), "H2D w4");
        std::fill(m_w, m_w + k, -7.0f);
        *m_seq = 0u;
        strata::kernels::doorbell_publish_value(d_x, d_ids, d_w, n, k, dm_x, dm_ids, dm_w, dm_seq, 77u, nullptr);
        ck(cudaDeviceSynchronize(), "sync case4");
        expect(*m_seq == 77u, "case4 seq value");
        expect(m_ids[0] == 7 && m_w[0] == 0.75f && m_ids[5] == 19 && m_w[5] == 0.25f, "case4 valid ids/weights exact");
        bool pruned_zero = true;
        for (int i = 0; i < k; ++i) {
            if (hids[i] < 0 && (m_ids[i] != -1 || m_w[i] != 0.0f)) pruned_zero = false;
        }
        expect(pruned_zero, "case4 pruned slots write -1 and 0.0f");
    }

    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_res);
    cudaFreeHost(m_x); cudaFreeHost(m_ids); cudaFreeHost(m_w); cudaFreeHost(m_seq);

    if (g_fail > 0) {
        std::fprintf(stderr, "doorbell_compact_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("doorbell_compact_test: ALL PASSED (4 cases: hit+pruned, all-pruned, miss+pruned, publish_value)\n");
    return 0;
}
