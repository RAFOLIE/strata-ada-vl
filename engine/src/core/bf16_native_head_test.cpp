#include "strata/abi/runtime_abi.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/substrate_baked.hpp"
#include "strata/core/substrate_shm.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static_assert(strata::core::NativeHead::kGgmlTypeBf16 == 30, "GGML_TYPE_BF16 must equal 30");
static_assert(STRATA_BAKED_DEFAULT_BYTES >= (6ull << 30), "STRBAK01 ceiling must be >= 6.00 GiB");

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-88s %s\n", what.c_str(), ok ? "OK" : "FAIL");
    if (!ok) ++g_fail;
}

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-bf16-head-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void write_synthetic_bf16_head_gguf(const fs::path& file_path, int n_in, int n_out,
                                    const std::vector<uint16_t>& weights) {
    const auto& c = strata::core::kCompiledGeometry;
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) {
        const auto* s = static_cast<const uint8_t*>(p);
        b.insert(b.end(), s, s + n);
    };
    auto put32 = [&](uint32_t v) { put(&v, sizeof(v)); };
    auto put64 = [&](uint64_t v) { put(&v, sizeof(v)); };
    auto puts = [&](const std::string& s) {
        put64(static_cast<uint64_t>(s.size()));
        put(s.data(), s.size());
    };
    auto kv_str = [&](const std::string& k, const std::string& v) {
        puts(k);
        put32(8u);  // STRING
        puts(v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        puts(k);
        put32(4u);  // U32
        put32(v);
    };

    const bool has_mtp_tail = c.n_mtp_layers > 0;
    const uint64_t n_kv = has_mtp_tail ? 8u : 7u;

    put32(0x46554747u);  // "GGUF"
    put32(3u);           // GGUF v3
    put64(1u);           // 1 tensor: output.weight
    put64(n_kv);

    kv_str("general.architecture", "qwen4exp");
    kv_u32("qwen4exp.block_count", static_cast<uint32_t>(c.n_layers + (has_mtp_tail ? c.n_mtp_layers : 0)));
    if (has_mtp_tail) {
        kv_u32("qwen4exp.nextn_predict_layers", static_cast<uint32_t>(c.n_mtp_layers));
    }
    kv_u32("qwen4exp.embedding_length", static_cast<uint32_t>(c.n_embd));
    kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(c.n_expert));
    kv_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(c.n_expert_used));
    kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(c.n_head));
    kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(c.n_head_kv));

    puts("output.weight");
    put32(2u);
    put64(static_cast<uint64_t>(n_in));
    put64(static_cast<uint64_t>(n_out));
    put32(static_cast<uint32_t>(strata::core::NativeHead::kGgmlTypeBf16));
    put64(0u);

    const size_t data_start = (b.size() + 31u) / 32u * 32u;
    b.resize(data_start, 0u);
    const size_t payload_bytes = weights.size() * sizeof(uint16_t);
    put(weights.data(), payload_bytes);

    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    if (!out) {
        throw std::runtime_error("failed to write synthetic GGUF to " + file_path.string());
    }
}

void test_type_support_and_dequant() {
    using strata::core::NativeHead;
    using strata::quant::Type;

    check(NativeHead::type_supported(30), "NativeHead::type_supported(30) == true");
    check(!strata::kernels::native_mmvq_supported(30), "native_mmvq_supported(30) == false (NativeDense/SharedExpert untouched)");
    check(NativeHead::type_supported(8), "NativeHead::type_supported(Q8_0=8) == true");
    check(!NativeHead::type_supported(0), "NativeHead::type_supported(F32=0) == false");
    check(NativeHead::type_weight_bytes(30, 2048, 320) == 2048ull * 2ull * 320ull,
          "NativeHead::type_weight_bytes(30, 2048, 320) == 1310720");

    bool threw_odd = false;
    try {
        (void) NativeHead::type_weight_bytes(30, 2047, 320);
    } catch (const std::invalid_argument&) {
        threw_odd = true;
    }
    check(threw_odd, "NativeHead::type_weight_bytes rejects odd n_in for BF16");

    check(STRATA_BAKED_DEFAULT_BYTES >= (6ull << 30),
          "STRATA_BAKED_DEFAULT_BYTES >= 6.00 GiB");

    check(strata::quant::can_dequant(Type::BF16), "strata::quant::can_dequant(Type::BF16) == true");

    const std::vector<uint16_t> bf16_cases = {
        0x0000u,
        0x8000u,
        0x3F80u,
        0xBF80u,
        0x4049u,
        0xC228u,
        0x0001u,
        0x007Fu,
        0x8001u,
        0x8055u,
        0x38D1u,
        0x7F7Fu,
    };
    std::vector<float> f32_out(bf16_cases.size(), 123.0f);
    const bool dq_zero = strata::quant::dequant_row(Type::BF16, nullptr, nullptr, 0);
    const bool dq_neg = strata::quant::dequant_row(Type::BF16, bf16_cases.data(), f32_out.data(), -1);
    const bool dq_ok = strata::quant::dequant_row(Type::BF16, bf16_cases.data(), f32_out.data(),
                                                  static_cast<int64_t>(bf16_cases.size()));
    bool bit_exact = dq_ok && dq_zero && !dq_neg;
    for (size_t i = 0; i < bf16_cases.size() && bit_exact; ++i) {
        const uint32_t expected = static_cast<uint32_t>(bf16_cases[i]) << 16;
        if (f32_bits(f32_out[i]) != expected) {
            bit_exact = false;
        }
    }
    check(bit_exact, "dequant_row(Type::BF16) 0-ULP bit-identity across normal/neg/zero/subnormal");
}

}  // namespace

int main() {
    std::printf("bf16_native_head_test:\n");
    test_type_support_and_dequant();

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        (void) cudaGetLastError();
        std::printf("bf16_native_head_test: no CUDA GPU visible, skipping device tests\n");
        return g_fail == 0 ? 77 : 1;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::printf("bf16_native_head_test: cudaSetDevice(0) failed\n");
        return 1;
    }

    using strata::core::NativeHead;
    const int n_in = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
    constexpr int n_out = 320;
    constexpr int kMaxT = 8;

    std::vector<uint16_t> h_w(static_cast<size_t>(n_in) * n_out);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    };
    for (size_t i = 0; i < h_w.size(); ++i) {
        const float vf = (static_cast<int32_t>(next_u32() % 2001u) - 1000) * 0.00125f;
        h_w[i] = strata::kernels::bf16_from_f32(vf);
    }

    std::vector<float> h_x(static_cast<size_t>(kMaxT) * n_in);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = (static_cast<int32_t>(next_u32() % 4001u) - 2000) * 0.0005f;
    }

    TempDir tmp;
    const fs::path gguf_path = tmp.path / "synthetic_bf16_head.gguf";
    write_synthetic_bf16_head_gguf(gguf_path, n_in, n_out, h_w);
    const std::vector<std::string> shards = {gguf_path.string()};
    const uint64_t expected_bytes = static_cast<uint64_t>(n_in) * sizeof(uint16_t) * static_cast<uint64_t>(n_out);

    check(NativeHead::peek_weight_bytes(shards, n_in, n_out) == expected_bytes,
          "peek_weight_bytes(shards, n_in, 320) matches exact BF16 byte size");
    check(NativeHead::peek_weight_bytes(shards, n_in, 0) == expected_bytes,
          "peek_weight_bytes(shards, n_in, 0) reads n_out from GGUF header");
    check(NativeHead::peek_weight_bytes(shards, n_in, n_out + 1) == 0,
          "peek_weight_bytes returns 0 on n_out mismatch without throwing");
    check(NativeHead::peek_weight_bytes({(tmp.path / "missing.gguf").string()}, n_in, 0) == 0,
          "peek_weight_bytes returns 0 on missing file without throwing");

    std::string err;
    NativeHead head;
    const bool loaded = head.load(shards, n_in, n_out, err);
    if (!loaded) {
        std::fprintf(stderr, "NativeHead::load failed: %s\n", err.c_str());
    }
    check(loaded && head.loaded() && head.is_bf16() && head.type() == 30 &&
              head.weight_bytes() == expected_bytes && head.row_bytes() == static_cast<size_t>(n_in) * 2 &&
              head.scratch() != nullptr && head.bitplane() == nullptr,
          "NativeHead::load loads BF16 output.weight with scratch and no bitplane");

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamCreateWithFlags failed\n");
        return 1;
    }

    float *d_x = nullptr, *d_y1 = nullptr, *d_y4 = nullptr, *d_y8 = nullptr, *d_ytmp = nullptr;
    if (cudaMalloc(&d_x, h_x.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y1, static_cast<size_t>(kMaxT) * n_out * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y4, 4u * n_out * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y8, 8u * n_out * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ytmp, 4u * n_out * sizeof(float)) != cudaSuccess ||
        cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        std::fprintf(stderr, "device buffer allocation/upload failed\n");
        return 1;
    }

    bool run1_ok = loaded;
    for (int t = 0; t < kMaxT && run1_ok; ++t) {
        run1_ok = head.run(d_x + static_cast<size_t>(t) * n_in,
                           d_y1 + static_cast<size_t>(t) * n_out, stream, err);
    }
    check(run1_ok, "NativeHead::run (T=1 across 8 columns) succeeds");

    strata::kernels::bf16_gemv_fp32_mmvf_cols(
        d_x, static_cast<const uint16_t*>(head.weights()), d_y4, n_in, n_out, 4, stream);
    strata::kernels::bf16_gemv_fp32_mmvf_cols(
        d_x, static_cast<const uint16_t*>(head.weights()), d_y8, n_in, n_out, 8, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamSynchronize failed\n");
        return 1;
    }

    std::vector<float> h_y1(static_cast<size_t>(kMaxT) * n_out);
    std::vector<float> h_y4(4u * n_out);
    std::vector<float> h_y8(8u * n_out);
    cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y4.data(), d_y4, h_y4.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y8.data(), d_y8, h_y8.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ulp0_t4 = true;
    for (size_t i = 0; i < h_y4.size(); ++i) {
        if (f32_bits(h_y1[i]) != f32_bits(h_y4[i])) {
            ulp0_t4 = false;
            break;
        }
    }
    check(ulp0_t4, "0-ULP bit-identity between NativeHead::run (T=1) and bf16_gemv_fp32_mmvf_cols (T=4)");

    bool ulp0_t8 = true;
    for (size_t i = 0; i < h_y8.size(); ++i) {
        if (f32_bits(h_y1[i]) != f32_bits(h_y8[i])) {
            ulp0_t8 = false;
            break;
        }
    }
    check(ulp0_t8, "0-ULP bit-identity between NativeHead::run (T=1) and bf16_gemv_fp32_mmvf_cols (T=8)");

    double max_abs_err = 0.0;
    for (int t = 0; t < kMaxT; ++t) {
        const float* xt = h_x.data() + static_cast<size_t>(t) * n_in;
        for (int o = 0; o < n_out; ++o) {
            const uint16_t* wo = h_w.data() + static_cast<size_t>(o) * n_in;
            double ref = 0.0;
            for (int i = 0; i < n_in; ++i) {
                ref += static_cast<double>(xt[i]) * static_cast<double>(strata::kernels::f32_from_bf16(wo[i]));
            }
            const double diff = std::abs(static_cast<double>(h_y1[static_cast<size_t>(t) * n_out + o]) - ref);
            if (diff > max_abs_err) max_abs_err = diff;
        }
    }
    std::printf("    (max |err| vs FP64 CPU reference = %.3e)\n", max_abs_err);
    check(max_abs_err < 1e-4, "max |err| < 1e-4 vs FP64 CPU reference across all 8 x 320 outputs");

    StrataSubstrateContext sub_ctx{};
    head.export_to_substrate(&sub_ctx);
    NativeHead adopted;
    const bool adopted_ok = adopted.adopt_from_substrate(&sub_ctx, err);
    bool adopt_ulp0 = adopted_ok && adopted.loaded() && adopted.is_bf16() && adopted.type() == 30 &&
                      adopted.weight_bytes() == expected_bytes && adopted.scratch() == sub_ctx.d_lm_head_scratch;
    if (adopt_ulp0) {
        cudaMemsetAsync(d_ytmp, 0, n_out * sizeof(float), stream);
        adopt_ulp0 = adopted.run(d_x, d_ytmp, stream, err) && cudaStreamSynchronize(stream) == cudaSuccess;
        if (adopt_ulp0) {
            std::vector<float> h_yadopt(n_out);
            cudaMemcpy(h_yadopt.data(), d_ytmp, n_out * sizeof(float), cudaMemcpyDeviceToHost);
            for (int o = 0; o < n_out; ++o) {
                if (f32_bits(h_yadopt[o]) != f32_bits(h_y1[o])) {
                    adopt_ulp0 = false;
                    break;
                }
            }
        }
    }
    check(adopt_ulp0, "export_to_substrate + adopt_from_substrate round-trip 0-ULP bit-identical");

#if defined(_WIN32)
    {
        constexpr uint64_t kTestBakedCap = 64ull << 20;
        const std::string baked_shm_name =
            "Local\\StrataBf16HeadTestBak_" + std::to_string(GetCurrentProcessId()) + "_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        HANDLE hBakedMap = CreateFileMappingA(
            INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
            static_cast<DWORD>(kTestBakedCap >> 32),
            static_cast<DWORD>(kTestBakedCap & 0xFFFFFFFFull),
            baked_shm_name.c_str());
        bool map_init_ok = (hBakedMap != nullptr);
        if (map_init_ok) {
            void* bh = MapViewOfFile(hBakedMap, FILE_MAP_ALL_ACCESS, 0, 0, STRATA_SUBSTRATE_PAGE_ALIGN);
            map_init_ok = (bh != nullptr);
            if (bh != nullptr) {
                std::memset(bh, 0, STRATA_SUBSTRATE_PAGE_ALIGN);
                auto* bhdr = reinterpret_cast<strata::core::StrataGpuBakedHeader*>(bh);
                bhdr->magic = STRATA_BAKED_MAGIC_U64;
                bhdr->version = STRATA_BAKED_VERSION;
                bhdr->ready_flag = 0u;
                bhdr->total_cap_bytes = kTestBakedCap;
                UnmapViewOfFile(bh);
            }
        }

        void* d_stub_trunk = nullptr;
        void* d_stub_nd = nullptr;
        if (cudaMalloc(&d_stub_trunk, 4096) != cudaSuccess ||
            cudaMalloc(&d_stub_nd, 4096) != cudaSuccess ||
            cudaMemset(d_stub_trunk, 0x2A, 4096) != cudaSuccess ||
            cudaMemset(d_stub_nd, 0x5B, 4096) != cudaSuccess) {
            map_init_ok = false;
        }
        std::vector<uint8_t> h_stub_embed(4096, 0x3Cu);
        StrataWeightRefPod wref{};
        wref.data = d_stub_trunk;
        wref.native_data = d_stub_nd;
        void* nd_allocs[1] = {d_stub_nd};
        uint64_t nd_bytes[1] = {4096ull};

        StrataSubstrateContext save_ctx = sub_ctx;
        save_ctx.d_dense_trunk = d_stub_trunk;
        save_ctx.d_dense_bytes = 4096ull;
        save_ctx.h_weight_refs = &wref;
        save_ctx.n_weight_refs = 1u;
        save_ctx.d_native_dense_allocs = nd_allocs;
        save_ctx.h_native_dense_alloc_bytes = nd_bytes;
        save_ctx.n_native_dense_allocs = 1u;
        save_ctx.h_native_embed_host = h_stub_embed.data();
        save_ctx.native_embed_bytes = static_cast<uint64_t>(h_stub_embed.size());
        save_ctx.native_embed_row_bytes = 64u;
        save_ctx.native_embed_n_embd = n_in;
        save_ctx.native_embed_n_vocab = 64;
        save_ctx.native_embed_type = NativeHead::kGgmlTypeBf16;

        constexpr uint64_t kHashHeadA = 0xBF16000000000001ull;
        constexpr uint64_t kHashHeadB = 0xBF16000000000002ull;
        std::string bak_err;
        const bool saved_ok = map_init_ok &&
            strata::core::baked_shm_save(baked_shm_name, kHashHeadA, save_ctx, bak_err);
        if (!saved_ok && !bak_err.empty()) {
            std::fprintf(stderr, "baked_shm_save failed: %s\n", bak_err.c_str());
        }
        check(saved_ok, "STRBAK01 baked_shm_save writes BF16 NativeHead (type=30) into Win32 section");

        std::vector<std::vector<uint8_t>> host_arena;
        auto arena_alloc = [](void* opaque, uint64_t bytes) -> void* {
            auto* vec = static_cast<std::vector<std::vector<uint8_t>>*>(opaque);
            vec->emplace_back(static_cast<size_t>(bytes ? bytes : 1u), 0u);
            return vec->back().data();
        };

        StrataSubstrateContext miss_ctx{};
        miss_ctx.host_opaque = &host_arena;
        miss_ctx.host_alloc = arena_alloc;
        const bool miss_rejected = saved_ok &&
            !strata::core::baked_shm_restore(baked_shm_name, kHashHeadB, miss_ctx, bak_err);
        check(miss_rejected, "STRBAK01 baked_shm_restore rejects mismatched config_hash (native_head_gguf change)");

        StrataSubstrateContext restore_ctx{};
        restore_ctx.host_opaque = &host_arena;
        restore_ctx.host_alloc = arena_alloc;
        const bool restored_ok = saved_ok &&
            strata::core::baked_shm_restore(baked_shm_name, kHashHeadA, restore_ctx, bak_err);
        if (!restored_ok && !bak_err.empty()) {
            std::fprintf(stderr, "baked_shm_restore failed: %s\n", bak_err.c_str());
        }

        NativeHead baked_head;
        bool baked_ulp0 = restored_ok && baked_head.adopt_from_substrate(&restore_ctx, bak_err) &&
            baked_head.loaded() && baked_head.is_bf16() && baked_head.type() == 30 &&
            baked_head.weight_bytes() == expected_bytes && baked_head.scratch() != nullptr &&
            baked_head.bitplane() == nullptr;
        if (baked_ulp0) {
            cudaMemsetAsync(d_ytmp, 0, 4u * n_out * sizeof(float), stream);
            baked_ulp0 = baked_head.run(d_x, d_ytmp, stream, bak_err) &&
                         cudaStreamSynchronize(stream) == cudaSuccess;
            if (baked_ulp0) {
                std::vector<float> h_ybak1(n_out);
                cudaMemcpy(h_ybak1.data(), d_ytmp, n_out * sizeof(float), cudaMemcpyDeviceToHost);
                for (int o = 0; o < n_out; ++o) {
                    if (f32_bits(h_ybak1[o]) != f32_bits(h_y1[o])) {
                        baked_ulp0 = false;
                        break;
                    }
                }
            }
            if (baked_ulp0) {
                strata::kernels::bf16_gemv_fp32_mmvf_cols(
                    d_x, static_cast<const uint16_t*>(baked_head.weights()), d_ytmp, n_in, n_out, 4, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> h_ybak4(4u * n_out);
                cudaMemcpy(h_ybak4.data(), d_ytmp, h_ybak4.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < h_ybak4.size(); ++i) {
                    if (f32_bits(h_ybak4[i]) != f32_bits(h_y4[i])) {
                        baked_ulp0 = false;
                        break;
                    }
                }
            }
        }
        check(baked_ulp0, "STRBAK01 baked_shm_restore + adopt_from_substrate 0-ULP bit-identical (T=1 and T=4)");

        baked_head.unload();
        if (restore_ctx.d_lm_head) cudaFree(restore_ctx.d_lm_head);
        if (restore_ctx.d_lm_head_scratch) cudaFree(restore_ctx.d_lm_head_scratch);
        if (restore_ctx.d_dense_trunk) cudaFree(restore_ctx.d_dense_trunk);
        if (restore_ctx.d_native_dense_scratch) cudaFree(restore_ctx.d_native_dense_scratch);
        if (restore_ctx.d_native_dense_allocs) {
            for (uint32_t i = 0; i < restore_ctx.n_native_dense_allocs; ++i) {
                if (restore_ctx.d_native_dense_allocs[i]) cudaFree(restore_ctx.d_native_dense_allocs[i]);
            }
        }
        if (restore_ctx.h_native_embed_host) {
            if (restore_ctx.native_embed_from_baked_shm) {
                (void) cudaHostUnregister(restore_ctx.h_native_embed_host);
                if (restore_ctx.h_baked_embed_view) UnmapViewOfFile(restore_ctx.h_baked_embed_view);
                if (restore_ctx.h_baked_embed_mapping) CloseHandle(static_cast<HANDLE>(restore_ctx.h_baked_embed_mapping));
            } else {
                cudaFreeHost(restore_ctx.h_native_embed_host);
            }
        }
        if (d_stub_nd) cudaFree(d_stub_nd);
        if (d_stub_trunk) cudaFree(d_stub_trunk);
        if (hBakedMap) CloseHandle(hBakedMap);
    }
#endif

    adopted.unload();
    head.unload();
    if (sub_ctx.d_lm_head) cudaFree(sub_ctx.d_lm_head);
    if (sub_ctx.d_lm_head_scratch) cudaFree(sub_ctx.d_lm_head_scratch);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (strata::spill_allowed(strata::kSpillMetalBuild, prop.integrated != 0)) {
        NativeHead host_head;
        bool host_ok = host_head.load(shards, n_in, n_out, err) && host_head.to_host(err) && host_head.on_host();
        if (host_ok) {
            cudaMemsetAsync(d_ytmp, 0, 4u * n_out * sizeof(float), stream);
            host_ok = host_head.run(d_x, d_ytmp, stream, err);
            if (host_ok) {
                std::vector<float> h_yh1(n_out);
                cudaStreamSynchronize(stream);
                cudaMemcpy(h_yh1.data(), d_ytmp, n_out * sizeof(float), cudaMemcpyDeviceToHost);
                for (int o = 0; o < n_out; ++o) {
                    if (f32_bits(h_yh1[o]) != f32_bits(h_y1[o])) {
                        host_ok = false;
                        break;
                    }
                }
            }
            if (host_ok) {
                strata::kernels::bf16_gemv_fp32_mmvf_cols(
                    d_x, static_cast<const uint16_t*>(host_head.weights()), d_ytmp, n_in, n_out, 4, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> h_yh4(4u * n_out);
                cudaMemcpy(h_yh4.data(), d_ytmp, h_yh4.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < h_yh4.size(); ++i) {
                    if (f32_bits(h_yh4[i]) != f32_bits(h_y4[i])) {
                        host_ok = false;
                        break;
                    }
                }
            }
        }
        check(host_ok, "NativeHead::to_host mapped-host fallback 0-ULP bit-identical (T=1 and T=4)");
        host_head.unload();
    }

    cudaFree(d_ytmp);
    cudaFree(d_y8);
    cudaFree(d_y4);
    cudaFree(d_y1);
    cudaFree(d_x);
    cudaStreamDestroy(stream);

    if (g_fail != 0) {
        std::fprintf(stderr, "bf16_native_head_test FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("bf16_native_head_test ALL PASSED\n");
    return 0;
}
