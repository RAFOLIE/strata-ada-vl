// include/strata/core/substrate_baked.hpp - Layer 2 Companion Pre-Baked GPU Weight Cache ("STRBAK01").
//
// Saves post-conversion GPU weight slabs (dense trunk, NativeDense Q8_0/HC_SOA128, NativeEmbed, NativeHead
// post-bitplane, and MTP Q4_0 + gathered draft head) into the writable named shared section held by
// strata-substrate.exe on first boot (~0.15 s pinned D2H), and restores them on every subsequent restart
// or post-crash respawn in ~0.20 s via FILE_MAP_READ + cudaHostRegisterReadOnly 25+ GB/s H2D DMA.
#pragma once

#include "strata/abi/runtime_abi.h"
#include "strata/core/substrate_shm.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

/// L2-GAP04: L3-cache-resident (2 x 4 MiB = 8 MiB) pinned double-buffered ring + persistent 8-worker
/// ShmMemcpyPool + async H2D stream (~13-15 GB/s on Ryzen 9 5950X, avoiding both the 3.7 GB/s WDDM
/// transient GART register/unregister cliff and 64 MiB L3 cache thrashing).
inline bool shm_h2d_windowed_dma(uint8_t* d_dst, const uint8_t* h_src, uint64_t total_bytes,
                                 cudaStream_t stream, uint64_t /*window_bytes*/ = 4ull << 20,
                                 bool* out_used_direct = nullptr) {
    if (out_used_direct) *out_used_direct = false;
    if (total_bytes == 0) return true;

    constexpr uint64_t kRingChunk = 4ull << 20;   // 2 x 4 MiB = 8 MiB fits inside 64 MiB L3 cache!
    void* ring_buf[2] = {nullptr, nullptr};
    cudaEvent_t ring_ev[2] = {nullptr, nullptr};
    bool ok = (cudaHostAlloc(&ring_buf[0], kRingChunk, cudaHostAllocDefault) == cudaSuccess &&
               cudaHostAlloc(&ring_buf[1], kRingChunk, cudaHostAllocDefault) == cudaSuccess &&
               cudaEventCreateWithFlags(&ring_ev[0], cudaEventDisableTiming) == cudaSuccess &&
               cudaEventCreateWithFlags(&ring_ev[1], cudaEventDisableTiming) == cudaSuccess);
    if (!ok) {
        (void) cudaGetLastError();
        if (ring_ev[0]) cudaEventDestroy(ring_ev[0]);
        if (ring_ev[1]) cudaEventDestroy(ring_ev[1]);
        if (ring_buf[0]) cudaFreeHost(ring_buf[0]);
        if (ring_buf[1]) cudaFreeHost(ring_buf[1]);
        return cudaMemcpy(d_dst, h_src, static_cast<size_t>(total_bytes), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    ShmMemcpyPool copy_pool(8);
    int step_i = 0;
    for (uint64_t off = 0; off < total_bytes && ok; off += kRingChunk) {
        const uint64_t len = (total_bytes - off) < kRingChunk ? (total_bytes - off) : kRingChunk;
        const int bi = step_i & 1;
        if (step_i >= 2 && cudaEventSynchronize(ring_ev[bi]) != cudaSuccess) { ok = false; break; }
        copy_pool.copy(ring_buf[bi], h_src + off, len);
        if (cudaMemcpyAsync(d_dst + off, ring_buf[bi], static_cast<size_t>(len),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaEventRecord(ring_ev[bi], stream) != cudaSuccess) {
            ok = false;
            break;
        }
        ++step_i;
    }
    if (ok) ok = (cudaStreamSynchronize(stream) == cudaSuccess);
    if (!ok) (void) cudaGetLastError();
    cudaEventDestroy(ring_ev[0]);
    cudaEventDestroy(ring_ev[1]);
    cudaFreeHost(ring_buf[0]);
    cudaFreeHost(ring_buf[1]);
    return ok;
}

inline bool baked_find_ptr_in_allocs(const void* ptr, void* const* allocs, const uint64_t* sizes,
                                     uint32_t n_allocs, int32_t& out_idx, uint64_t& out_off) {
    out_idx = -1;
    out_off = 0;
    if (!ptr || !allocs || !sizes) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    for (uint32_t i = 0; i < n_allocs; ++i) {
        if (!allocs[i] || sizes[i] == 0) continue;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(allocs[i]);
        const uintptr_t hi = lo + static_cast<uintptr_t>(sizes[i]);
        if (p >= lo && p < hi) {
            out_idx = static_cast<int32_t>(i);
            out_off = static_cast<uint64_t>(p - lo);
            return true;
        }
    }
    return false;
}

inline bool baked_shm_save(const std::string& baked_shm_name, uint64_t config_hash,
                           const StrataSubstrateContext& ctx, std::string& err) {
#if !defined(_WIN32)
    (void) baked_shm_name; (void) config_hash; (void) ctx;
    err = "STRBAK01 is Windows-only";
    return false;
#else
    if (ctx.d_dense_trunk == nullptr || ctx.h_weight_refs == nullptr || ctx.n_weight_refs == 0 ||
        ctx.d_native_dense_allocs == nullptr || ctx.h_native_dense_alloc_bytes == nullptr ||
        ctx.n_native_dense_allocs == 0 || ctx.d_lm_head == nullptr || ctx.h_native_embed_host == nullptr) {
        err = "STRBAK01 save: incomplete substrate context";
        return false;
    }
    HANDLE hMap = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, baked_shm_name.c_str());
    if (!hMap) {
        err = "STRBAK01 save: companion mapping not held (" + baked_shm_name + ")";
        return false;
    }
    void* hdr_v = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, STRATA_SUBSTRATE_PAGE_ALIGN);
    if (!hdr_v) {
        CloseHandle(hMap);
        err = "STRBAK01 save: MapViewOfFile(header) failed";
        return false;
    }
    StrataGpuBakedHeader probe{};
    std::memcpy(&probe, hdr_v, sizeof probe);
    UnmapViewOfFile(hdr_v);
    if (probe.magic != STRATA_BAKED_MAGIC_U64 || probe.version != STRATA_BAKED_VERSION ||
        probe.total_cap_bytes < (64ull << 20)) {
        CloseHandle(hMap);
        err = "STRBAK01 save: invalid header";
        return false;
    }
    const uint64_t cap = probe.total_cap_bytes;
    uint8_t* base = static_cast<uint8_t*>(MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, static_cast<SIZE_T>(cap)));
    if (!base) {
        CloseHandle(hMap);
        err = "STRBAK01 save: MapViewOfFile(full) failed";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto* hdr = reinterpret_cast<StrataGpuBakedHeader*>(base);
    hdr->ready_flag = 0u;
    MemoryBarrier();

    uint64_t cur = STRATA_SUBSTRATE_PAGE_ALIGN;
    auto take = [&](uint64_t bytes, uint64_t align = 4096ull) -> uint64_t {
        const uint64_t off = shm_align_up(cur, align);
        if (off + bytes > cap) return ~0ull;
        cur = off + bytes;
        return off;
    };

    // Build relocation tables first.
    std::vector<StrataBakedWeightReloc> wrel(ctx.n_weight_refs);
    const uintptr_t trunk_lo = reinterpret_cast<uintptr_t>(ctx.d_dense_trunk);
    const uintptr_t trunk_hi = trunk_lo + static_cast<uintptr_t>(ctx.d_dense_bytes);
    for (uint32_t i = 0; i < ctx.n_weight_refs; ++i) {
        const auto& r = ctx.h_weight_refs[i];
        auto& w = wrel[i];
        w = {};
        w.native_alloc_idx = -1;
        w.hc_alloc_idx = -1;
        if (r.data != nullptr) {
            const uintptr_t dp = reinterpret_cast<uintptr_t>(r.data);
            if (dp >= trunk_lo && dp < trunk_hi) {
                w.data_is_trunk = 1;
                w.data_off = static_cast<uint64_t>(dp - trunk_lo);
            }
        }
        if (r.native_data != nullptr) {
            baked_find_ptr_in_allocs(r.native_data, ctx.d_native_dense_allocs, ctx.h_native_dense_alloc_bytes,
                                     ctx.n_native_dense_allocs, w.native_alloc_idx, w.native_off);
        }
        if (r.hc_q8 != nullptr) {
            baked_find_ptr_in_allocs(r.hc_q8, ctx.d_native_dense_allocs, ctx.h_native_dense_alloc_bytes,
                                     ctx.n_native_dense_allocs, w.hc_alloc_idx, w.hc_off);
        }
        if (r.native_q8_1 != nullptr && r.native_q8_1 == ctx.d_native_dense_scratch) {
            w.has_native_q8_1 = 1;
        }
    }

    std::vector<StrataBakedPackedReloc> prel(ctx.n_native_packed_regs);
    for (uint32_t i = 0; i < ctx.n_native_packed_regs; ++i) {
        const auto& p = ctx.h_native_packed_regs[i];
        prel[i].n_in = p.n_in;
        prel[i].n_out = p.n_out;
        baked_find_ptr_in_allocs(p.gguf_weights, ctx.d_native_dense_allocs, ctx.h_native_dense_alloc_bytes,
                                 ctx.n_native_dense_allocs, prel[i].gguf_alloc_idx, prel[i].gguf_off);
        baked_find_ptr_in_allocs(p.packed, ctx.d_native_dense_allocs, ctx.h_native_dense_alloc_bytes,
                                 ctx.n_native_dense_allocs, prel[i].packed_alloc_idx, prel[i].packed_off);
    }

    std::vector<StrataBakedHcSoaReloc> srel(ctx.n_hc_soa_regs);
    for (uint32_t i = 0; i < ctx.n_hc_soa_regs; ++i) {
        srel[i].is_up = ctx.h_hc_soa_regs[i].is_up;
        baked_find_ptr_in_allocs(ctx.h_hc_soa_regs[i].q8_dev, ctx.d_native_dense_allocs, ctx.h_native_dense_alloc_bytes,
                                 ctx.n_native_dense_allocs, srel[i].alloc_idx, srel[i].off);
    }

    std::vector<StrataBakedAllocDesc> nd_descs(ctx.n_native_dense_allocs);
    for (uint32_t i = 0; i < ctx.n_native_dense_allocs; ++i) {
        const uint64_t blen = ctx.h_native_dense_alloc_bytes[i];
        const uint64_t off = take(blen, 4096ull);
        if (off == ~0ull) { UnmapViewOfFile(base); CloseHandle(hMap); err = "STRBAK01 capacity exceeded (nd)"; return false; }
        nd_descs[i].shm_offset = off;
        nd_descs[i].byte_len = blen;
    }

    const uint64_t off_trunk = take(ctx.d_dense_bytes, 4096ull);
    const uint64_t off_wrefs = take(static_cast<uint64_t>(ctx.n_weight_refs) * sizeof(StrataWeightRefPod), 256ull);
    const uint64_t off_wrel  = take(static_cast<uint64_t>(ctx.n_weight_refs) * sizeof(StrataBakedWeightReloc), 256ull);
    const uint64_t off_ndescs = take(static_cast<uint64_t>(ctx.n_native_dense_allocs) * sizeof(StrataBakedAllocDesc), 256ull);
    const uint64_t off_prel  = take(static_cast<uint64_t>(ctx.n_native_packed_regs) * sizeof(StrataBakedPackedReloc), 256ull);
    const uint64_t off_srel  = take(static_cast<uint64_t>(ctx.n_hc_soa_regs) * sizeof(StrataBakedHcSoaReloc), 256ull);
    const uint64_t off_embed = take(ctx.native_embed_bytes, STRATA_SUBSTRATE_PAGE_ALIGN);
    const uint64_t off_head  = take(ctx.lm_head_bytes, 4096ull);

    const bool has_mtp = (ctx.mtp_initialized != 0 && ctx.d_mtp_dense != nullptr && ctx.d_mtp_experts != nullptr &&
                          ctx.mtp_dense_bytes > 0 && ctx.mtp_experts_total_bytes > 0);
    const uint64_t off_mtens = has_mtp ? take(static_cast<uint64_t>(ctx.n_mtp_tensors) * sizeof(StrataMtpTensorPod), 256ull) : 0;
    const uint64_t off_mdense = has_mtp ? take(ctx.mtp_dense_bytes, 4096ull) : 0;
    const uint64_t off_mdense4 = (has_mtp && ctx.d_mtp_dense4 != nullptr && ctx.mtp_dense4_bytes > 0)
        ? take(ctx.mtp_dense4_bytes, 4096ull) : 0;
    const uint64_t off_mexp = has_mtp ? take(ctx.mtp_experts_total_bytes, 4096ull) : 0;
    const uint64_t off_mdhead = (has_mtp && ctx.d_mtp_dhead != nullptr && ctx.mtp_dhead_bytes > 0)
        ? take(ctx.mtp_dhead_bytes, 4096ull) : 0;
    const uint64_t off_mdvocab = (has_mtp && ctx.d_mtp_dvocab != nullptr && ctx.mtp_n_dvocab > 0)
        ? take(static_cast<uint64_t>(ctx.mtp_n_dvocab) * sizeof(int32_t), 4096ull) : 0;

    if (off_trunk == ~0ull || off_wrefs == ~0ull || off_wrel == ~0ull || off_ndescs == ~0ull ||
        off_prel == ~0ull || off_srel == ~0ull || off_embed == ~0ull || off_head == ~0ull ||
        off_mtens == ~0ull || off_mdense == ~0ull || off_mdense4 == ~0ull || off_mexp == ~0ull ||
        off_mdhead == ~0ull || off_mdvocab == ~0ull) {
        UnmapViewOfFile(base);
        CloseHandle(hMap);
        err = "STRBAK01 capacity exceeded (need > " + std::to_string(cap >> 20) + " MiB)";
        return false;
    }

    const uint64_t total_used = shm_align_up(cur, 4096ull);
    // Double-buffered 64 MiB cudaHostAlloc staging avoids multi-second WDDM GART registration of 3.8 GiB!
    constexpr uint64_t kStageChunk = 64ull << 20;
    void* stage_ptr = nullptr;
    const bool have_stage = (cudaHostAlloc(&stage_ptr, kStageChunk, cudaHostAllocDefault) == cudaSuccess);
    if (!have_stage) (void) cudaGetLastError();

    auto d2h = [&](uint64_t off, const void* dev, uint64_t bytes) -> bool {
        if (bytes == 0) return true;
        if (!have_stage) {
            return cudaMemcpy(base + off, dev, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        const auto* dsrc = static_cast<const uint8_t*>(dev);
        for (uint64_t at = 0; at < bytes; at += kStageChunk) {
            const uint64_t n = (bytes - at) < kStageChunk ? (bytes - at) : kStageChunk;
            if (cudaMemcpy(stage_ptr, dsrc + at, static_cast<size_t>(n), cudaMemcpyDeviceToHost) != cudaSuccess)
                return false;
            std::memcpy(base + off + at, stage_ptr, static_cast<size_t>(n));
        }
        return true;
    };

    bool ok = true;
    for (uint32_t i = 0; i < ctx.n_native_dense_allocs && ok; ++i) {
        ok = d2h(nd_descs[i].shm_offset, ctx.d_native_dense_allocs[i], nd_descs[i].byte_len);
    }
    if (ok) ok = d2h(off_trunk, ctx.d_dense_trunk, ctx.d_dense_bytes);
    if (ok) ok = d2h(off_head, ctx.d_lm_head, ctx.lm_head_bytes);
    if (ok && has_mtp) {
        ok = d2h(off_mdense, ctx.d_mtp_dense, ctx.mtp_dense_bytes) &&
             d2h(off_mexp, ctx.d_mtp_experts, ctx.mtp_experts_total_bytes);
        if (ok && off_mdense4 > 0) ok = d2h(off_mdense4, ctx.d_mtp_dense4, ctx.mtp_dense4_bytes);
        if (ok && off_mdhead > 0) ok = d2h(off_mdhead, ctx.d_mtp_dhead, ctx.mtp_dhead_bytes);
        if (ok && off_mdvocab > 0) ok = d2h(off_mdvocab, ctx.d_mtp_dvocab, static_cast<uint64_t>(ctx.mtp_n_dvocab) * sizeof(int32_t));
    }
    if (ok) {
        std::memcpy(base + off_embed, ctx.h_native_embed_host, static_cast<size_t>(ctx.native_embed_bytes));
        std::memcpy(base + off_wrefs, ctx.h_weight_refs, static_cast<size_t>(ctx.n_weight_refs) * sizeof(StrataWeightRefPod));
        std::memcpy(base + off_wrel, wrel.data(), wrel.size() * sizeof(StrataBakedWeightReloc));
        std::memcpy(base + off_ndescs, nd_descs.data(), nd_descs.size() * sizeof(StrataBakedAllocDesc));
        if (!prel.empty()) std::memcpy(base + off_prel, prel.data(), prel.size() * sizeof(StrataBakedPackedReloc));
        if (!srel.empty()) std::memcpy(base + off_srel, srel.data(), srel.size() * sizeof(StrataBakedHcSoaReloc));
        if (has_mtp && ctx.n_mtp_tensors > 0 && ctx.h_mtp_tensors != nullptr) {
            std::memcpy(base + off_mtens, ctx.h_mtp_tensors,
                        static_cast<size_t>(ctx.n_mtp_tensors) * sizeof(StrataMtpTensorPod));
        }
    }
    if (have_stage) (void) cudaFreeHost(stage_ptr);

    if (!ok) {
        (void) cudaGetLastError();
        UnmapViewOfFile(base);
        CloseHandle(hMap);
        err = "STRBAK01 save: D2H copy failed";
        return false;
    }

    // Fill header metadata and flip ready_flag = 1 with memory barrier.
    hdr->config_hash = config_hash;
    hdr->used_bytes = total_used;
    hdr->pcie_probe_gbps = ctx.pcie_probe_gbps;
    hdr->pcie_frac = ctx.pcie_frac;
    hdr->dense_trunk_shm_off = off_trunk;
    hdr->dense_trunk_bytes = ctx.d_dense_bytes;
    hdr->weight_refs_shm_off = off_wrefs;
    hdr->weight_relocs_shm_off = off_wrel;
    hdr->n_weight_refs = ctx.n_weight_refs;
    hdr->nd_alloc_descs_shm_off = off_ndescs;
    hdr->n_nd_allocs = ctx.n_native_dense_allocs;
    hdr->n_packed_relocs = ctx.n_native_packed_regs;
    hdr->n_hc_soa_relocs = ctx.n_hc_soa_regs;
    hdr->nd_scratch_bytes = ctx.native_dense_scratch_bytes;
    hdr->nd_weight_bytes = ctx.native_dense_weight_bytes;
    hdr->nd_alloc_bytes = ctx.native_dense_alloc_bytes;
    hdr->nd_tensor_count = ctx.native_dense_tensor_count;
    for (int k = 0; k < 4; ++k) {
        baked_find_ptr_in_allocs(ctx.d_hc_scratch[k], ctx.d_native_dense_allocs, ctx.h_native_dense_alloc_bytes,
                                 ctx.n_native_dense_allocs, hdr->hc_scratch_alloc_idx[k], hdr->hc_scratch_off[k]);
    }
    hdr->packed_relocs_shm_off = off_prel;
    hdr->hc_soa_relocs_shm_off = off_srel;
    hdr->embed_shm_off = off_embed;
    hdr->embed_bytes = ctx.native_embed_bytes;
    hdr->embed_row_bytes = ctx.native_embed_row_bytes;
    hdr->embed_n_embd = ctx.native_embed_n_embd;
    hdr->embed_n_vocab = ctx.native_embed_n_vocab;
    hdr->embed_type = ctx.native_embed_type;
    hdr->head_shm_off = off_head;
    hdr->head_bytes = ctx.lm_head_bytes;
    hdr->head_n_in = ctx.lm_head_n_in;
    hdr->head_n_out = ctx.lm_head_n_out;
    hdr->head_type = ctx.lm_head_type;
    hdr->head_bitplane_inplace = ctx.lm_head_bitplane_inplace;
    hdr->mtp_present = has_mtp ? 1u : 0u;
    hdr->n_mtp_tensors = has_mtp ? ctx.n_mtp_tensors : 0u;
    hdr->mtp_tensors_shm_off = off_mtens;
    hdr->mtp_dense_shm_off = off_mdense;
    hdr->mtp_dense_bytes = has_mtp ? ctx.mtp_dense_bytes : 0;
    hdr->mtp_dense4_shm_off = off_mdense4;
    hdr->mtp_dense4_bytes = has_mtp ? ctx.mtp_dense4_bytes : 0;
    hdr->mtp_experts_shm_off = off_mexp;
    hdr->mtp_experts_total_bytes = has_mtp ? ctx.mtp_experts_total_bytes : 0;
    hdr->mtp_dhead_shm_off = off_mdhead;
    hdr->mtp_dhead_bytes = has_mtp ? ctx.mtp_dhead_bytes : 0;
    hdr->mtp_dvocab_shm_off = off_mdvocab;
    hdr->mtp_n_dvocab = has_mtp ? ctx.mtp_n_dvocab : 0;
    hdr->mtp_dhead_type = has_mtp ? ctx.mtp_dhead_type : -1;
    hdr->mtp_native_experts = has_mtp ? ctx.mtp_native_experts : 0;
    hdr->mtp_gu_type = has_mtp ? ctx.mtp_gu_type : 0;
    hdr->mtp_d_type = has_mtp ? ctx.mtp_d_type : 0;
    hdr->mtp_q4_head = has_mtp ? ctx.mtp_q4_head : 0;
    hdr->mtp_vram_bytes = has_mtp ? ctx.mtp_vram_bytes : 0;
    hdr->mtp_experts_blob_bytes = has_mtp ? ctx.mtp_experts_bytes : 0;
    MemoryBarrier();
    hdr->ready_flag = 1u;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "INFO strata generate: STRBAK01 baked GPU weights cached (%.2f GiB in %.1f ms; future starts skip GGUF/MTP conversion)\n",
                 static_cast<double>(total_used) / 1073741824.0, ms);
    UnmapViewOfFile(base);
    CloseHandle(hMap);
    return true;
#endif
}

inline bool baked_shm_restore(const std::string& baked_shm_name, uint64_t config_hash,
                              StrataSubstrateContext& ctx, std::string& err) {
#if !defined(_WIN32)
    (void) baked_shm_name; (void) config_hash; (void) ctx;
    err = "STRBAK01 is Windows-only";
    return false;
#else
    HANDLE hMap = OpenFileMappingA(FILE_MAP_READ, FALSE, baked_shm_name.c_str());
    if (!hMap) return false;
    void* hdr_v = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, STRATA_SUBSTRATE_PAGE_ALIGN);
    if (!hdr_v) { CloseHandle(hMap); return false; }
    StrataGpuBakedHeader h{};
    std::memcpy(&h, hdr_v, sizeof h);
    UnmapViewOfFile(hdr_v);
    if (h.magic != STRATA_BAKED_MAGIC_U64 || h.version != STRATA_BAKED_VERSION ||
        h.ready_flag != 1u || h.config_hash != config_hash ||
        h.used_bytes <= STRATA_SUBSTRATE_PAGE_ALIGN || h.used_bytes > h.total_cap_bytes) {
        CloseHandle(hMap);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t* base = static_cast<const uint8_t*>(
        MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(h.used_bytes)));
    if (!base) { CloseHandle(hMap); err = "STRBAK01 restore: MapViewOfFile failed"; return false; }

    // L2-GAP04: L3-cache-resident 2x4 MiB pinned double-buffered ring + persistent 8-worker ShmMemcpyPool
    // (avoids 3.7 GB/s WDDM transient register/unregister cliff; keeps permanent ReadOnly pin ONLY for embed!).
    cudaStream_t dma_stream = nullptr;
    const bool have_stream = (cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking) == cudaSuccess);
    if (!have_stream) (void) cudaGetLastError();

    constexpr uint64_t kRingChunk = 4ull << 20;
    void* ring_buf[2] = {nullptr, nullptr};
    cudaEvent_t ring_ev[2] = {nullptr, nullptr};
    bool ring_ok = false;
    int ring_idx = 0;
    std::unique_ptr<ShmMemcpyPool> copy_pool;
    if (have_stream) {
        ring_ok = (cudaHostAlloc(&ring_buf[0], kRingChunk, cudaHostAllocDefault) == cudaSuccess &&
                   cudaHostAlloc(&ring_buf[1], kRingChunk, cudaHostAllocDefault) == cudaSuccess &&
                   cudaEventCreateWithFlags(&ring_ev[0], cudaEventDisableTiming) == cudaSuccess &&
                   cudaEventCreateWithFlags(&ring_ev[1], cudaEventDisableTiming) == cudaSuccess);
        if (!ring_ok) (void) cudaGetLastError();
        else copy_pool = std::make_unique<ShmMemcpyPool>(8);
    }

    auto h2d = [&](void* dst, uint64_t shm_off, uint64_t bytes) -> bool {
        if (bytes == 0) return true;
        if (!ring_ok) {
            return cudaMemcpy(dst, base + shm_off, static_cast<size_t>(bytes), cudaMemcpyHostToDevice) == cudaSuccess;
        }
        auto* ddst = static_cast<uint8_t*>(dst);
        for (uint64_t at = 0; at < bytes; at += kRingChunk) {
            const uint64_t n = (bytes - at) < kRingChunk ? (bytes - at) : kRingChunk;
            const int bi = ring_idx & 1;
            if (ring_idx >= 2) (void) cudaEventSynchronize(ring_ev[bi]);
            copy_pool->copy(ring_buf[bi], base + shm_off + at, n);
            if (cudaMemcpyAsync(ddst + at, ring_buf[bi], static_cast<size_t>(n),
                                cudaMemcpyHostToDevice, dma_stream) != cudaSuccess ||
                cudaEventRecord(ring_ev[bi], dma_stream) != cudaSuccess) {
                return false;
            }
            ++ring_idx;
        }
        return true;
    };

    bool ok = true;
    // 1. Dense trunk
    void* d_trunk = nullptr;
    if (ok && cudaMalloc(&d_trunk, static_cast<size_t>(h.dense_trunk_bytes)) != cudaSuccess) ok = false;
    if (ok) ok = h2d(d_trunk, h.dense_trunk_shm_off, h.dense_trunk_bytes);

    // 2. NativeDense allocations + scratch
    const auto* nd_descs = reinterpret_cast<const StrataBakedAllocDesc*>(base + h.nd_alloc_descs_shm_off);
    auto* nd_ptrs = static_cast<void**>(ctx.host_alloc(ctx.host_opaque, h.n_nd_allocs * sizeof(void*)));
    auto* nd_szs  = static_cast<uint64_t*>(ctx.host_alloc(ctx.host_opaque, h.n_nd_allocs * sizeof(uint64_t)));
    if (!nd_ptrs || !nd_szs) ok = false;
    for (uint32_t i = 0; i < h.n_nd_allocs && ok; ++i) {
        nd_ptrs[i] = nullptr;
        nd_szs[i] = nd_descs[i].byte_len;
        if (cudaMalloc(&nd_ptrs[i], static_cast<size_t>(nd_descs[i].byte_len)) != cudaSuccess ||
            !h2d(nd_ptrs[i], nd_descs[i].shm_offset, nd_descs[i].byte_len)) {
            ok = false;
        }
    }
    void* d_nd_scratch = nullptr;
    if (ok && h.nd_scratch_bytes > 0 && cudaMalloc(&d_nd_scratch, static_cast<size_t>(h.nd_scratch_bytes)) != cudaSuccess) {
        ok = false;
    }

    // 3. NativeHead + scratch (issue GPU H2D before unregistering DMA windows)
    void* d_head = nullptr;
    void* d_head_scratch = nullptr;
    if (ok && h.head_bytes > 0) {
        if (cudaMalloc(&d_head, static_cast<size_t>(h.head_bytes)) != cudaSuccess ||
            !h2d(d_head, h.head_shm_off, h.head_bytes) ||
            cudaMalloc(&d_head_scratch, strata::kernels::native_q8_1_bytes(h.head_n_in, 1)) != cudaSuccess) {
            ok = false;
        }
    }

    // 4. MTP Drafter GPU weights + draft head
    void *d_mdense = nullptr, *d_mdense4 = nullptr, *d_mexp = nullptr, *d_mdhead = nullptr;
    int32_t* d_mdvocab = nullptr;
    if (ok && h.mtp_present != 0) {
        if (cudaMalloc(&d_mdense, static_cast<size_t>(h.mtp_dense_bytes)) != cudaSuccess ||
            !h2d(d_mdense, h.mtp_dense_shm_off, h.mtp_dense_bytes)) ok = false;
        if (ok && h.mtp_dense4_bytes > 0) {
            if (cudaMalloc(&d_mdense4, static_cast<size_t>(h.mtp_dense4_bytes)) != cudaSuccess ||
                !h2d(d_mdense4, h.mtp_dense4_shm_off, h.mtp_dense4_bytes)) ok = false;
        }
        if (ok && h.mtp_experts_total_bytes > 0) {
            if (cudaMalloc(&d_mexp, static_cast<size_t>(h.mtp_experts_total_bytes)) != cudaSuccess ||
                !h2d(d_mexp, h.mtp_experts_shm_off, h.mtp_experts_total_bytes)) ok = false;
        }
        if (ok && h.mtp_dhead_bytes > 0) {
            if (cudaMalloc(&d_mdhead, static_cast<size_t>(h.mtp_dhead_bytes)) != cudaSuccess ||
                !h2d(d_mdhead, h.mtp_dhead_shm_off, h.mtp_dhead_bytes)) ok = false;
        }
        if (ok && h.mtp_n_dvocab > 0) {
            const uint64_t vb = static_cast<uint64_t>(h.mtp_n_dvocab) * sizeof(int32_t);
            if (cudaMalloc(reinterpret_cast<void**>(&d_mdvocab), static_cast<size_t>(vb)) != cudaSuccess ||
                !h2d(d_mdvocab, h.mtp_dvocab_shm_off, vb)) ok = false;
        }
    }

    if (have_stream) {
        if (ok && cudaStreamSynchronize(dma_stream) != cudaSuccess) ok = false;
        if (ring_ev[0]) cudaEventDestroy(ring_ev[0]);
        if (ring_ev[1]) cudaEventDestroy(ring_ev[1]);
        cudaStreamDestroy(dma_stream);
        if (ring_buf[0]) cudaFreeHost(ring_buf[0]);
        if (ring_buf[1]) cudaFreeHost(ring_buf[1]);
    }

    // 5. NativeEmbed: L2-GAP03 zero-copy cudaHostRegister(ReadOnly|Mapped|Portable) directly on the
    //    64 KiB-aligned STRBAK01 embed slice (~1 ms, 0 B copy, saves 515 MiB RAM & ~300 ms)!
    void* h_embed = nullptr;
    void* d_embed = nullptr;
    bool embed_from_shm = false;
    if (ok && h.embed_bytes > 0) {
        const uint64_t embed_aligned = shm_align_up(h.embed_bytes, 4096ull);
        if ((h.embed_shm_off & 4095ull) == 0 && h.embed_shm_off + embed_aligned <= h.used_bytes) {
            void* eptr = const_cast<uint8_t*>(base + h.embed_shm_off);
            if (cudaHostRegister(eptr, static_cast<size_t>(embed_aligned),
                    cudaHostRegisterReadOnly | cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
                if (cudaHostGetDevicePointer(&d_embed, eptr, 0) == cudaSuccess) {
                    h_embed = eptr;
                    embed_from_shm = true;
                } else {
                    (void) cudaGetLastError();
                    (void) cudaHostUnregister(eptr);
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        if (!embed_from_shm) {
            if (cudaHostAlloc(&h_embed, static_cast<size_t>(h.embed_bytes), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&d_embed, h_embed, 0) != cudaSuccess) {
                ok = false;
            } else {
                ShmMemcpyPool epool(8);
                epool.copy(h_embed, base + h.embed_shm_off, h.embed_bytes);
            }
        }
    }

    if (!ok) {
        (void) cudaGetLastError();
        if (d_mdvocab) cudaFree(d_mdvocab);
        if (d_mdhead) cudaFree(d_mdhead);
        if (d_mexp) cudaFree(d_mexp);
        if (d_mdense4) cudaFree(d_mdense4);
        if (d_mdense) cudaFree(d_mdense);
        if (d_head_scratch) cudaFree(d_head_scratch);
        if (d_head) cudaFree(d_head);
        if (h_embed) {
            if (embed_from_shm) (void) cudaHostUnregister(h_embed);
            else cudaFreeHost(h_embed);
        }
        if (d_nd_scratch) cudaFree(d_nd_scratch);
        if (nd_ptrs) { for (uint32_t i = 0; i < h.n_nd_allocs; ++i) if (nd_ptrs[i]) cudaFree(nd_ptrs[i]); }
        if (d_trunk) cudaFree(d_trunk);
        UnmapViewOfFile(base);
        CloseHandle(hMap);
        err = "STRBAK01 restore: CUDA alloc/H2D failed";
        return false;
    }

    // Relocate WeightRefPod, NativePackedRegPod, HcSoaRegPod, and d_hc_scratch pointers.
    auto* wrefs = static_cast<StrataWeightRefPod*>(
        ctx.host_alloc(ctx.host_opaque, h.n_weight_refs * sizeof(StrataWeightRefPod)));
    std::memcpy(wrefs, base + h.weight_refs_shm_off, h.n_weight_refs * sizeof(StrataWeightRefPod));
    const auto* wrel = reinterpret_cast<const StrataBakedWeightReloc*>(base + h.weight_relocs_shm_off);
    for (uint32_t i = 0; i < h.n_weight_refs; ++i) {
        wrefs[i].data = wrel[i].data_is_trunk
            ? static_cast<const uint8_t*>(d_trunk) + wrel[i].data_off : nullptr;
        wrefs[i].native_data = (wrel[i].native_alloc_idx >= 0 && (uint32_t) wrel[i].native_alloc_idx < h.n_nd_allocs)
            ? static_cast<const uint8_t*>(nd_ptrs[wrel[i].native_alloc_idx]) + wrel[i].native_off : nullptr;
        wrefs[i].hc_q8 = (wrel[i].hc_alloc_idx >= 0 && (uint32_t) wrel[i].hc_alloc_idx < h.n_nd_allocs)
            ? static_cast<const uint8_t*>(nd_ptrs[wrel[i].hc_alloc_idx]) + wrel[i].hc_off : nullptr;
        wrefs[i].native_q8_1 = wrel[i].has_native_q8_1 ? d_nd_scratch : nullptr;
    }

    StrataNativePackedRegPod* pregs = nullptr;
    if (h.n_packed_relocs > 0) {
        pregs = static_cast<StrataNativePackedRegPod*>(
            ctx.host_alloc(ctx.host_opaque, h.n_packed_relocs * sizeof(StrataNativePackedRegPod)));
        const auto* pr = reinterpret_cast<const StrataBakedPackedReloc*>(base + h.packed_relocs_shm_off);
        for (uint32_t i = 0; i < h.n_packed_relocs; ++i) {
            pregs[i].gguf_weights = static_cast<const uint8_t*>(nd_ptrs[pr[i].gguf_alloc_idx]) + pr[i].gguf_off;
            pregs[i].packed = static_cast<const uint8_t*>(nd_ptrs[pr[i].packed_alloc_idx]) + pr[i].packed_off;
            pregs[i].n_in = pr[i].n_in;
            pregs[i].n_out = pr[i].n_out;
        }
    }

    StrataHcSoaRegPod* sregs = nullptr;
    if (h.n_hc_soa_relocs > 0) {
        sregs = static_cast<StrataHcSoaRegPod*>(
            ctx.host_alloc(ctx.host_opaque, h.n_hc_soa_relocs * sizeof(StrataHcSoaRegPod)));
        const auto* sr = reinterpret_cast<const StrataBakedHcSoaReloc*>(base + h.hc_soa_relocs_shm_off);
        for (uint32_t i = 0; i < h.n_hc_soa_relocs; ++i) {
            sregs[i].q8_dev = static_cast<const uint8_t*>(nd_ptrs[sr[i].alloc_idx]) + sr[i].off;
            sregs[i].is_up = sr[i].is_up;
            sregs[i].pad0 = 0;
        }
    }

    StrataMtpTensorPod* mtens = nullptr;
    if (h.mtp_present != 0 && h.n_mtp_tensors > 0) {
        mtens = static_cast<StrataMtpTensorPod*>(
            ctx.host_alloc(ctx.host_opaque, h.n_mtp_tensors * sizeof(StrataMtpTensorPod)));
        std::memcpy(mtens, base + h.mtp_tensors_shm_off, h.n_mtp_tensors * sizeof(StrataMtpTensorPod));
    }

    // Populate ctx!
    ctx.pcie_probe_gbps = h.pcie_probe_gbps;
    ctx.pcie_frac = h.pcie_frac;
    ctx.d_dense_trunk = d_trunk;
    ctx.d_dense_bytes = h.dense_trunk_bytes;
    ctx.h_weight_refs = wrefs;
    ctx.n_weight_refs = h.n_weight_refs;
    ctx.d_native_dense_allocs = nd_ptrs;
    ctx.h_native_dense_alloc_bytes = nd_szs;
    ctx.n_native_dense_allocs = h.n_nd_allocs;
    ctx.d_native_dense_scratch = d_nd_scratch;
    ctx.native_dense_scratch_bytes = h.nd_scratch_bytes;
    ctx.native_dense_weight_bytes = h.nd_weight_bytes;
    ctx.native_dense_alloc_bytes = h.nd_alloc_bytes;
    ctx.native_dense_tensor_count = h.nd_tensor_count;
    for (int k = 0; k < 4; ++k) {
        ctx.d_hc_scratch[k] = (h.hc_scratch_alloc_idx[k] >= 0 && (uint32_t) h.hc_scratch_alloc_idx[k] < h.n_nd_allocs)
            ? static_cast<uint8_t*>(nd_ptrs[h.hc_scratch_alloc_idx[k]]) + h.hc_scratch_off[k] : nullptr;
    }
    ctx.h_native_packed_regs = pregs;
    ctx.n_native_packed_regs = h.n_packed_relocs;
    ctx.h_hc_soa_regs = sregs;
    ctx.n_hc_soa_regs = h.n_hc_soa_relocs;
    ctx.h_native_embed_host = h_embed;
    ctx.d_native_embed_dev = d_embed;
    ctx.native_embed_bytes = h.embed_bytes;
    ctx.native_embed_row_bytes = static_cast<size_t>(h.embed_row_bytes);
    ctx.native_embed_n_embd = h.embed_n_embd;
    ctx.native_embed_n_vocab = h.embed_n_vocab;
    ctx.native_embed_type = h.embed_type;
    ctx.native_embed_from_baked_shm = embed_from_shm ? 1u : 0u;
    ctx.h_baked_embed_mapping = embed_from_shm ? static_cast<void*>(hMap) : nullptr;
    ctx.h_baked_embed_view = embed_from_shm ? static_cast<const void*>(base) : nullptr;
    ctx.d_lm_head = d_head;
    ctx.h_lm_head_host = nullptr;
    ctx.d_lm_head_scratch = d_head_scratch;
    ctx.lm_head_bytes = h.head_bytes;
    ctx.lm_head_n_in = h.head_n_in;
    ctx.lm_head_n_out = h.head_n_out;
    ctx.lm_head_type = h.head_type;
    ctx.lm_head_device = 0;
    ctx.lm_head_bitplane_inplace = h.head_bitplane_inplace;
    if (h.mtp_present != 0) {
        ctx.d_mtp_dense = d_mdense;
        ctx.d_mtp_dense4 = d_mdense4;
        ctx.d_mtp_experts = d_mexp;
        ctx.d_mtp_dhead = d_mdhead;
        ctx.d_mtp_dvocab = d_mdvocab;
        ctx.mtp_n_dvocab = h.mtp_n_dvocab;
        ctx.mtp_dhead_type = h.mtp_dhead_type;
        ctx.mtp_initialized = 1;
        ctx.mtp_vram_bytes = h.mtp_vram_bytes;
        ctx.mtp_dense_bytes = h.mtp_dense_bytes;
        ctx.mtp_dense4_bytes = h.mtp_dense4_bytes;
        ctx.mtp_experts_total_bytes = h.mtp_experts_total_bytes;
        ctx.mtp_dhead_bytes = h.mtp_dhead_bytes;
        ctx.mtp_experts_bytes = h.mtp_experts_blob_bytes;
        ctx.mtp_native_experts = h.mtp_native_experts;
        ctx.mtp_gu_type = h.mtp_gu_type;
        ctx.mtp_d_type = h.mtp_d_type;
        ctx.mtp_q4_head = h.mtp_q4_head;
        ctx.h_mtp_tensors = mtens;
        ctx.n_mtp_tensors = h.n_mtp_tensors;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "INFO strata generate: STRBAK01 fast-boot restored %.2f GiB GPU weights in %.1f ms (%.1f GB/s L3-ring DMA, embed=%s, 0 GGUF conversion)\n",
                 static_cast<double>(h.used_bytes) / 1073741824.0, ms,
                 ms > 0.0 ? (static_cast<double>(h.used_bytes) / 1e9) / (ms / 1000.0) : 0.0,
                 embed_from_shm ? "zero-copy-SHM" : "pinned-copy");
    if (!embed_from_shm) {
        UnmapViewOfFile(base);
        CloseHandle(hMap);
    }
    return true;
#endif
}

}  // namespace strata::core
