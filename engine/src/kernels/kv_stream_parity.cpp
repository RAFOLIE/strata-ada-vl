// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvInt8) {
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.v_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
        } else {
            p.k_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
            p.v_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(int fmt, bool redirected = false) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    // Model graph arguments captured before a relocation. Both append and resolve must follow
    // the indirect table. The final uncaptured ring restore reads the new host copy directly.
    Pools captured = host;
    if (redirected) {
        captured.alloc(n_blocks, s, fmt, true);
        uint8_t* ptr[] = {(uint8_t*) host.p.k_q, (uint8_t*) host.p.v_q,
                          (uint8_t*) host.p.k_scale, (uint8_t*) host.p.v_scale};
        captured.p.live = dalloc<uint8_t*>(4);
        ck(cudaMemcpy(captured.p.live, ptr, sizeof(ptr), cudaMemcpyHostToDevice), "relocated host KV");
        name = "int8 relocated";
    }
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &captured.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), captured.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        int64_t resident = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
            resident += pt[bk] >= 0;
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups, %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) batches || c.misses == 0 || c.misses >= c.lookups) ++bad;

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
    return bad == 0;
}

// Exercise dynamic active_slots across 16K -> 32K -> 64K -> 128K -> 64K -> 32K -> 16K (4096..32768 slots)
// using a single captured CUDA graph (zero recapture across every grow and shrink), poisoning shrunk VRAM slots
// above active_slots so any stale/out-of-window access fails loudly, verifying retained < new_slots stay resident
// (0 misses) while evicted >= new_slots re-fetch cleanly from host with 0-ULP bitwise parity.
bool run_elastic_ladder() {
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 140000, n_blocks = (N + 3) / 4;
    constexpr int kS16 = 4096, kS32 = 8192, kS64 = 16384, kS128 = 32768;
    const int64_t max_slots = kS128;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    constexpr int GRAPH_NQ = 4, MAX_NQ = 8;   // 7 == kv_resolve_batch(4096, 2048, 4) fits in MAX_NQ
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t page_rows = H * s.page_size;
    const size_t code_per_slot = (size_t) (page_rows * D);
    const size_t scale_per_slot = (size_t) (page_rows * (D / k::KV_Q8_GROUP) * 2);

    std::mt19937 rng(8088);
    std::normal_distribution<float> nd(0.f, 1.f);

    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "elastic stream");

    Pools ref, slots;
    ref.alloc(n_blocks, s, k::kKvInt8, false);
    slots.alloc(max_slots, s, k::kKvInt8, false);

    // Track raw host pointers for clean cudaFreeHost teardown.
    k::KvHostPools host_p{};
    std::vector<void*> host_allocs;
    auto halloc_tracked = [&](size_t bytes) -> void* {
        void* h = nullptr;
        void* d = nullptr;
        ck(cudaHostAlloc(&h, bytes + 64, cudaHostAllocMapped), "elastic hostalloc");
        std::memset(h, 0, bytes + 64);
        ck(cudaHostGetDevicePointer(&d, h, 0), "elastic devptr");
        host_allocs.push_back(h);
        return d;
    };
    const size_t hrows = (size_t) n_blocks * page_rows;
    host_p.k_q = (int8_t*) halloc_tracked(hrows * (size_t) D);
    host_p.v_q = (int8_t*) halloc_tracked(hrows * (size_t) D);
    host_p.k_scale = (uint16_t*) halloc_tracked(hrows * (size_t) (D / k::KV_Q8_GROUP) * 2);
    host_p.v_scale = (uint16_t*) halloc_tracked(hrows * (size_t) (D / k::KV_Q8_GROUP) * 2);

    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "elastic ident");
    }

    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(max_slots);
    m.slot_stamp = dalloc<int32_t>(max_slots);
    m.slot_ref = dalloc<int32_t>(max_slots);
    m.miss_block = dalloc<int32_t>(max_slots);
    m.miss_slot = dalloc<int32_t>(max_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = max_slots;

    int cur_slots = kS16;
    k::kv_stream_set_active_slots(m, cur_slots, cs);
    k::kv_stream_reset(m, cs);
    ck(cudaStreamSynchronize(cs), "elastic init sync");

    int bad = 0, batches = 0;
    {
        const k::KvStreamCounters c0 = k::kv_stream_counters(m);
        if (c0.active_slots != cur_slots) {
            std::fprintf(stderr, "  elastic: kv_stream_reset clobbered active_slots (%d != %d)\n",
                         c0.active_slots, cur_slots);
            ++bad;
        }
    }

    constexpr int CHUNK = 1024;
    float* d_kc = dalloc<float>((size_t) CHUNK * H * D);
    float* d_vc = dalloc<float>((size_t) CHUNK * H * D);
    int32_t* d_app_steps = dalloc<int32_t>((size_t) CHUNK * k::kStepCount);
    int32_t* ids = dalloc<int32_t>((size_t) MAX_NQ * cap);
    int32_t* steps = dalloc<int32_t>((size_t) MAX_NQ * k::kStepCount);
    float* q = dalloc<float>((size_t) MAX_NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) MAX_NQ * scr);
    float* out_ref = dalloc<float>((size_t) MAX_NQ * NH * D);
    float* out_str = dalloc<float>((size_t) MAX_NQ * NH * D);

    std::vector<float> hkc((size_t) CHUNK * H * D), hvc((size_t) CHUNK * H * D);
    std::vector<int32_t> happ((size_t) CHUNK * k::kStepCount);
    std::vector<float> hq((size_t) MAX_NQ * NH * D), a((size_t) MAX_NQ * NH * D), b2((size_t) MAX_NQ * NH * D);
    std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) max_slots), ctl(k::kKvCtlInts);

    // Capture ONE CUDA graph for GRAPH_NQ queries; never recapture across 16K <-> 32K <-> 64K <-> 128K!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "elastic capture begin");
    k::kv_stream_resolve(m, slots.attn(m.page_table), host_p, k::kKvInt8, ids, steps, GRAPH_NQ, cap, s, cs);
    k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, GRAPH_NQ, cs);
    ck(cudaStreamEndCapture(cs, &graph), "elastic capture end");
    ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "elastic graph instantiate");

    auto poison_above = [&](int active) {
        if (active >= (int) max_slots) return;
        const size_t n_hi = (size_t) (max_slots - active);
        ck(cudaMemsetAsync(slots.p.k_q + (size_t) active * code_per_slot, 0xA5, n_hi * code_per_slot, cs), "poison k_q");
        ck(cudaMemsetAsync(slots.p.v_q + (size_t) active * code_per_slot, 0xA5, n_hi * code_per_slot, cs), "poison v_q");
        ck(cudaMemsetAsync(slots.p.k_scale + (size_t) active * (scale_per_slot / 2), 0xA5, n_hi * scale_per_slot, cs), "poison k_scale");
        ck(cudaMemsetAsync(slots.p.v_scale + (size_t) active * (scale_per_slot / 2), 0xA5, n_hi * scale_per_slot, cs), "poison v_scale");
        ck(cudaStreamSynchronize(cs), "poison sync");
    };
    poison_above(cur_slots);

    int64_t n_written = 0;
    auto append_to = [&](int64_t target) {
        const int cur_stride = (int) (H * D);
        while (n_written < target) {
            const int n_tok = (int) std::min<int64_t>(CHUNK, target - n_written);
            for (int t = 0; t < n_tok; ++t) {
                const int64_t pos = n_written + t;
                const float scale = (pos % 17 == 0) ? 30.f : 1.f;
                for (int64_t j = 0; j < H * D; ++j) {
                    hkc[(size_t) t * H * D + (size_t) j] = nd(rng) * scale;
                    hvc[(size_t) t * H * D + (size_t) j] = nd(rng);
                }
                happ[(size_t) t * 4 + 0] = (int32_t) pos;
                happ[(size_t) t * 4 + 1] = (int32_t) (pos + 1);
                happ[(size_t) t * 4 + 2] = (int32_t) ((pos + 1) / 4);
                happ[(size_t) t * 4 + 3] = 0;
            }
            ck(cudaMemcpyAsync(d_kc, hkc.data(), (size_t) n_tok * H * D * 4, cudaMemcpyHostToDevice, cs), "app k");
            ck(cudaMemcpyAsync(d_vc, hvc.data(), (size_t) n_tok * H * D * 4, cudaMemcpyHostToDevice, cs), "app v");
            ck(cudaMemcpyAsync(d_app_steps, happ.data(), (size_t) n_tok * 16, cudaMemcpyHostToDevice, cs), "app steps");
            k::kv_append_q8_steps(ref.p.k_q, ref.p.v_q, ref.p.k_scale, ref.p.v_scale, ident,
                                  d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, n_tok, s, cs, nullptr);
            k::kv_append_q8_steps(slots.p.k_q, slots.p.v_q, slots.p.k_scale, slots.p.v_scale, m.page_table,
                                  d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, n_tok, s, cs, &host_p);
            n_written += n_tok;
        }
        ck(cudaStreamSynchronize(cs), "append sync");
    };

    auto verify_map = [&](int active, const char* tag, int64_t* out_resident = nullptr,
                          int64_t* out_high = nullptr, int high_lo = 0) {
        ck(cudaMemcpy(pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "verify pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) max_slots * 4, cudaMemcpyDeviceToHost), "verify sb");
        ck(cudaMemcpy(ctl.data(), m.ctl, (size_t) k::kKvCtlInts * 4, cudaMemcpyDeviceToHost), "verify ctl");
        if (ctl[k::kKvCtlActiveSlots] != active) {
            if (bad++ < 10) std::fprintf(stderr, "  elastic %s: ctl[active]=%d != %d\n", tag, ctl[k::kKvCtlActiveSlots], active);
        }
        if (ctl[1] < 0 || ctl[1] >= active) {
            if (bad++ < 10) std::fprintf(stderr, "  elastic %s: hand=%d out of [0,%d)\n", tag, ctl[1], active);
        }
        if (ctl[3] != 0) {
            if (bad++ < 10) std::fprintf(stderr, "  elastic %s: overflow=%d\n", tag, ctl[3]);
        }
        int64_t res = 0, hi = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            const int32_t sl = pt[(size_t) bk];
            if (sl < -1 || sl >= active || (sl >= 0 && sb[(size_t) sl] != bk)) {
                if (bad++ < 10) std::fprintf(stderr, "  elastic %s: pt[%lld]=%d invalid for active=%d\n",
                                             tag, (long long) bk, sl, active);
                break;
            }
            if (sl >= 0) {
                ++res;
                if (sl >= high_lo) ++hi;
            }
        }
        for (int64_t sl = 0; sl < active; ++sl) {
            const int32_t bk = sb[(size_t) sl];
            if (bk < -1 || bk >= n_blocks || (bk >= 0 && pt[(size_t) bk] != sl)) {
                if (bad++ < 10) std::fprintf(stderr, "  elastic %s: sb[%lld]=%d mismatch\n", tag, (long long) sl, bk);
                break;
            }
        }
        for (int64_t sl = active; sl < max_slots; ++sl) {
            if (sb[(size_t) sl] != -1) {
                if (bad++ < 10) std::fprintf(stderr, "  elastic %s: stale sb[%lld]=%d above active=%d\n",
                                             tag, (long long) sl, sb[(size_t) sl], active);
                break;
            }
        }
        if (out_resident) *out_resident = res;
        if (out_high) *out_high = hi;
    };

    auto cells_for_blocks = [&](const std::vector<int32_t>& blocks, int64_t n_kv) -> std::vector<int32_t> {
        std::vector<int32_t> b = blocks;
        std::sort(b.begin(), b.end());
        b.erase(std::unique(b.begin(), b.end()), b.end());
        std::vector<int32_t> out;
        out.reserve(b.size() * 4);
        for (int32_t bk : b) {
            for (int i = 0; i < 4; ++i) {
                const int64_t c = (int64_t) bk * 4 + i;
                if (c < n_kv && (int64_t) out.size() < cap) out.push_back((int32_t) c);
            }
        }
        return out;
    };

    auto run_queries = [&](const std::vector<std::vector<int32_t>>& q_ids, bool use_graph, bool use_groups,
                           const char* tag) {
        const int n_q = (int) q_ids.size();
        std::vector<int32_t> hids((size_t) n_q * cap, 0), hst((size_t) n_q * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const auto& sel = q_ids[(size_t) t];
            const int64_t p = n_written - 1, n_kv = n_written;
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[(size_t) t * 4 + 0] = (int32_t) p;
            hst[(size_t) t * 4 + 1] = (int32_t) n_kv;
            hst[(size_t) t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[(size_t) t * 4 + 3] = (int32_t) sel.size();
        }
        for (int64_t i = 0; i < (int64_t) n_q * NH * D; ++i) hq[(size_t) i] = nd(rng);
        ck(cudaMemcpyAsync(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice, cs), "el ids");
        ck(cudaMemcpyAsync(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice, cs), "el steps");
        ck(cudaMemcpyAsync(q, hq.data(), (size_t) n_q * NH * D * 4, cudaMemcpyHostToDevice, cs), "el q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, cs);
        if (use_graph) {
            ck(cudaGraphLaunch(graph_exec, cs), "el graph launch");
        } else if (use_groups) {
            k::KvResolveGroups rg{};
            rg.map[0] = m;
            rg.slots[0] = slots.attn(m.page_table);
            rg.host[0] = host_p;
            rg.fmt[0] = k::kKvInt8;
            rg.first[0] = 0;
            rg.ntok[0] = n_q;
            rg.ng = 1;
            k::kv_stream_resolve_groups(rg, ids, steps, cap, s, cs);
            k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, cs);
        } else {
            k::kv_stream_resolve(m, slots.attn(m.page_table), host_p, k::kKvInt8, ids, steps, n_q, cap, s, cs);
            k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, cs);
        }
        ck(cudaStreamSynchronize(cs), "el batch sync");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "el a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "el b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 10) std::fprintf(stderr, "  elastic %s: bitwise attention mismatch (active=%d, n_q=%d)\n",
                                         tag, cur_slots, n_q);
        }
        ++batches;
    };

    auto run_sweep_and_random = [&](int n_rand, const char* tag) {
        const int64_t live_blocks = n_written / 4;
        const int64_t b_per_q = cap / 4;   // 512 blocks per query
        // Deterministic sweep across live blocks to populate every active slot.
        for (int64_t b0 = 0; b0 < live_blocks; b0 += (int64_t) GRAPH_NQ * b_per_q) {
            std::vector<std::vector<int32_t>> q_ids(GRAPH_NQ);
            for (int t = 0; t < GRAPH_NQ; ++t) {
                const int64_t qb = (b0 + (int64_t) t * b_per_q) % live_blocks;
                std::vector<int32_t> blks;
                blks.reserve((size_t) b_per_q);
                for (int64_t k0 = 0; k0 < b_per_q && qb + k0 < live_blocks; ++k0) blks.push_back((int32_t) (qb + k0));
                if (blks.empty()) blks.push_back(0);
                q_ids[(size_t) t] = cells_for_blocks(blks, n_written);
            }
            run_queries(q_ids, true, false, tag);
        }
        for (int r = 0; r < n_rand; ++r) {
            std::vector<std::vector<int32_t>> q_ids(GRAPH_NQ);
            for (int t = 0; t < GRAPH_NQ; ++t)
                q_ids[(size_t) t] = selection(n_written, std::min<int64_t>(n_written, cap), rng);
            run_queries(q_ids, true, false, tag);
        }
        verify_map(cur_slots, tag);
    };

    auto do_grow = [&](int next_slots, int64_t target_cells, const char* tag) {
        int64_t res_before = 0;
        verify_map(cur_slots, tag, &res_before);
        const int prev_slots = cur_slots;
        // Clear poison on the newly mapped [prev_slots, next_slots) range BEFORE exposing slots (matching VMM order).
        const size_t n_new = (size_t) (next_slots - prev_slots);
        ck(cudaMemsetAsync(slots.p.k_q + (size_t) prev_slots * code_per_slot, 0, n_new * code_per_slot, cs), "grow zero k");
        ck(cudaMemsetAsync(slots.p.v_q + (size_t) prev_slots * code_per_slot, 0, n_new * code_per_slot, cs), "grow zero v");
        ck(cudaMemsetAsync(slots.p.k_scale + (size_t) prev_slots * (scale_per_slot / 2), 0, n_new * scale_per_slot, cs), "grow zero ks");
        ck(cudaMemsetAsync(slots.p.v_scale + (size_t) prev_slots * (scale_per_slot / 2), 0, n_new * scale_per_slot, cs), "grow zero vs");
        k::kv_stream_grow_slots(m, prev_slots, next_slots, cs);
        ck(cudaStreamSynchronize(cs), "grow sync");
        cur_slots = next_slots;
        int64_t res_after = 0;
        verify_map(cur_slots, tag, &res_after);
        if (res_after != res_before) {
            if (bad++ < 10) std::fprintf(stderr, "  elastic %s: grow changed resident count %lld -> %lld\n",
                                         tag, (long long) res_before, (long long) res_after);
        }
        append_to(target_cells);
        run_sweep_and_random(6, tag);
        int64_t res_end = 0, hi_used = 0;
        verify_map(cur_slots, tag, &res_end, &hi_used, prev_slots);
        if (hi_used == 0) {
            if (bad++ < 10) std::fprintf(stderr, "  elastic %s: newly grown slots [%d,%d) never populated\n",
                                         tag, prev_slots, cur_slots);
        }
    };

    auto do_shrink = [&](int next_slots, int64_t append_target, const char* tag) {
        // Snapshot residency before mid-session shrink.
        ck(cudaMemcpy(pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "shrink pt_before");
        std::vector<int32_t> pt_before = pt;
        std::vector<int32_t> retained, evicted;
        for (int64_t bk = 0; bk < n_written / 4; ++bk) {
            const int32_t sl = pt_before[(size_t) bk];
            if (sl >= 0 && sl < next_slots && retained.size() < 256) retained.push_back((int32_t) bk);
            else if (sl >= next_slots && sl < cur_slots && evicted.size() < 256) evicted.push_back((int32_t) bk);
        }
        if (retained.empty() || evicted.empty()) {
            if (bad++ < 10) std::fprintf(stderr, "  elastic %s: expected non-empty retained (%zu) & evicted (%zu)\n",
                                         tag, retained.size(), evicted.size());
        }
        k::kv_stream_shrink_slots(m, cur_slots, next_slots, cs);
        ck(cudaStreamSynchronize(cs), "shrink sync");
        cur_slots = next_slots;
        poison_above(cur_slots);
        verify_map(cur_slots, tag);
        for (int32_t bk : retained) {
            if (pt[(size_t) bk] != pt_before[(size_t) bk]) {
                if (bad++ < 10) std::fprintf(stderr, "  elastic %s: retained block %d moved %d -> %d\n",
                                             tag, bk, pt_before[(size_t) bk], pt[(size_t) bk]);
                break;
            }
        }
        for (int32_t bk : evicted) {
            if (pt[(size_t) bk] != -1) {
                if (bad++ < 10) std::fprintf(stderr, "  elastic %s: evicted block %d still mapped to %d\n",
                                             tag, bk, pt[(size_t) bk]);
                break;
            }
        }
        // 1) Query retained blocks only: MUST be 0 new misses and bitwise identical!
        if (!retained.empty()) {
            const uint64_t misses_before = k::kv_stream_counters(m).misses;
            std::vector<std::vector<int32_t>> q_ret = {cells_for_blocks(retained, n_written)};
            run_queries(q_ret, false, false, tag);
            const uint64_t misses_after = k::kv_stream_counters(m).misses;
            if (misses_after != misses_before) {
                if (bad++ < 10) std::fprintf(stderr, "  elastic %s: retained blocks missed (%llu -> %llu)\n",
                                             tag, (unsigned long long) misses_before, (unsigned long long) misses_after);
            }
        }
        // 2) Append new cells mid-session after shrink (writes host + only resident < new_slots).
        append_to(append_target);
        // 3) Query evicted blocks via the SAME captured CUDA graph: MUST re-fetch from host with 0-ULP parity!
        if (!evicted.empty()) {
            const uint64_t misses_before = k::kv_stream_counters(m).misses;
            std::vector<std::vector<int32_t>> q_ev(GRAPH_NQ);
            q_ev[0] = cells_for_blocks(evicted, n_written);
            for (int t = 1; t < GRAPH_NQ; ++t)
                q_ev[(size_t) t] = selection(n_written, std::min<int64_t>(n_written, cap), rng);
            run_queries(q_ev, true, false, tag);
            const uint64_t misses_after = k::kv_stream_counters(m).misses;
            if (misses_after < misses_before + (uint64_t) evicted.size()) {
                if (bad++ < 10) std::fprintf(stderr, "  elastic %s: evicted blocks did not re-fetch (%llu -> %llu, expected +%zu)\n",
                                             tag, (unsigned long long) misses_before, (unsigned long long) misses_after,
                                             evicted.size());
            }
        }
        for (int r = 0; r < 6; ++r) {
            std::vector<std::vector<int32_t>> q_ids(GRAPH_NQ);
            for (int t = 0; t < GRAPH_NQ; ++t)
                q_ids[(size_t) t] = selection(n_written, std::min<int64_t>(n_written, cap), rng);
            run_queries(q_ids, true, false, tag);
        }
        verify_map(cur_slots, tag);
    };

    // Stage 0: 16K (4096 slots)
    append_to(20000);
    run_sweep_and_random(6, "16K");
    // Boundary test: n_q = 7 == kv_resolve_batch(4096, 2048, 4)
    {
        std::vector<std::vector<int32_t>> q7(7);
        for (int t = 0; t < 7; ++t) q7[(size_t) t] = selection(n_written, std::min<int64_t>(n_written, cap), rng);
        run_queries(q7, false, false, "16K_nq7");
        verify_map(cur_slots, "16K_nq7");
    }

    // Stages 1-3: GROW 16K -> 32K -> 64K -> 128K
    do_grow(kS32, 40000, "grow_32K");
    do_grow(kS64, 76000, "grow_64K");
    do_grow(kS128, 136000, "grow_128K");

    // Stages 4-6: MID-SESSION SHRINK 128K -> 64K -> 32K -> 16K (includes unaligned tail-block completion across shrinks)
    do_shrink(kS64, 137003, "shrink_64K");
    do_shrink(kS32, 138003, "shrink_32K");
    do_shrink(kS16, 140000, "shrink_16K");

    // Verify kv_stream_resolve_groups respects active_slots=4096 while [4096, 32768) is poisoned!
    {
        std::vector<std::vector<int32_t>> qg(GRAPH_NQ);
        for (int t = 0; t < GRAPH_NQ; ++t) qg[(size_t) t] = selection(n_written, std::min<int64_t>(n_written, cap), rng);
        run_queries(qg, false, true, "groups_16K");
        verify_map(cur_slots, "groups_16K");
    }

    // Stage 7: kv_stream_reset preserves ctl[kKvCtlActiveSlots] == 4096; graph replay still stays within [0, 4096)!
    k::kv_stream_reset(m, cs);
    ck(cudaStreamSynchronize(cs), "post-shrink reset sync");
    verify_map(cur_slots, "post_reset_16K");
    for (int r = 0; r < 4; ++r) {
        std::vector<std::vector<int32_t>> q_ids(GRAPH_NQ);
        for (int t = 0; t < GRAPH_NQ; ++t) q_ids[(size_t) t] = selection(n_written, std::min<int64_t>(n_written, cap), rng);
        run_queries(q_ids, true, false, "post_reset_graph_16K");
    }
    verify_map(cur_slots, "post_reset_graph_16K");

    // Legacy fallback: active_slots = 0 -> falls back to m.n_slots (32768)
    k::kv_stream_set_active_slots(m, 0, cs);
    ck(cudaStreamSynchronize(cs), "fallback 0 sync");
    const k::KvStreamCounters c_end = k::kv_stream_counters(m);
    if (c_end.active_slots != (int32_t) max_slots || c_end.overflow || c_end.overflow_count != 0) {
        std::fprintf(stderr, "  elastic: fallback active_slots=%d (want %lld) overflow=%d\n",
                     c_end.active_slots, (long long) max_slots, (int) c_end.overflow);
        ++bad;
    }

    std::printf("  elastic 16K->32K->64K->128K->64K->32K->16K (1 CUDA graph, 0 recaptures): %d batches, %d failures\n",
                batches, bad);

    ck(cudaGraphExecDestroy(graph_exec), "destroy graph_exec");
    ck(cudaGraphDestroy(graph), "destroy graph");
    ck(cudaStreamDestroy(cs), "destroy stream");
    auto dfree = [](void* p) { if (p) cudaFree(p); };
    dfree(ref.p.k_q); dfree(ref.p.v_q); dfree(ref.p.k_scale); dfree(ref.p.v_scale);
    dfree(slots.p.k_q); dfree(slots.p.v_q); dfree(slots.p.k_scale); dfree(slots.p.v_scale);
    for (void* h : host_allocs) cudaFreeHost(h);
    dfree(ident); dfree(m.page_table); dfree(m.slot_block); dfree(m.slot_stamp); dfree(m.slot_ref);
    dfree(m.miss_block); dfree(m.miss_slot); dfree(m.ctl);
    dfree(d_kc); dfree(d_vc); dfree(d_app_steps); dfree(ids); dfree(steps); dfree(q);
    dfree(scratch); dfree(out_ref); dfree(out_str);
    return bad == 0;
}

// P1-2C: Deterministic parity test for kv_stream_invalidate_from (selective prefix-preserving invalidation).
// Validates that invalidating [from_block, n_blocks) preserves all hot prefix slots [0, from_block), epoch,
// hand, and elastic active_slots, zeroes only invalidated slots, hits prefix with 0 misses, re-fetches new
// suffix with 0-ULP bitwise parity, and handles boundary cases (from_block >= n_blocks and from_block == 0).
bool run_invalidate_from_test() {
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 4096, max_slots = 2048;
    const int active_slots = 1536;   // 6,144 tokens fit in active_slots while [1536, 2048) stays unmapped/empty
    const int64_t N = (int64_t) active_slots * 4;   // 6,144 cells = 1,536 blocks
    const int32_t from_block = 1024;                // shared prefix [0, 4096), divergent suffix [4096, 6144)
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    constexpr int MAX_NQ = 4;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t page_rows = H * s.page_size;

    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "inv stream");

    Pools ref_a, ref_b, slots;
    ref_a.alloc(n_blocks, s, k::kKvInt8, false);
    ref_b.alloc(n_blocks, s, k::kKvInt8, false);
    slots.alloc(max_slots, s, k::kKvInt8, false);

    k::KvHostPools host_p{};
    std::vector<void*> host_allocs;
    auto halloc_tracked = [&](size_t bytes) -> void* {
        void* h = nullptr;
        void* d = nullptr;
        ck(cudaHostAlloc(&h, bytes + 64, cudaHostAllocMapped), "inv hostalloc");
        std::memset(h, 0, bytes + 64);
        ck(cudaHostGetDevicePointer(&d, h, 0), "inv devptr");
        host_allocs.push_back(h);
        return d;
    };
    const size_t hrows = (size_t) n_blocks * page_rows;
    host_p.k_q = (int8_t*) halloc_tracked(hrows * (size_t) D);
    host_p.v_q = (int8_t*) halloc_tracked(hrows * (size_t) D);
    host_p.k_scale = (uint16_t*) halloc_tracked(hrows * (size_t) (D / k::KV_Q8_GROUP) * 2);
    host_p.v_scale = (uint16_t*) halloc_tracked(hrows * (size_t) (D / k::KV_Q8_GROUP) * 2);

    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "inv ident");
    }

    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(max_slots);
    m.slot_stamp = dalloc<int32_t>(max_slots);
    m.slot_ref = dalloc<int32_t>(max_slots);
    m.miss_block = dalloc<int32_t>(max_slots);
    m.miss_slot = dalloc<int32_t>(max_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = max_slots;

    k::kv_stream_set_active_slots(m, active_slots, cs);
    k::kv_stream_reset(m, cs);
    ck(cudaStreamSynchronize(cs), "inv init sync");

    constexpr int CHUNK = 1024;
    float* d_kc = dalloc<float>((size_t) CHUNK * H * D);
    float* d_vc = dalloc<float>((size_t) CHUNK * H * D);
    int32_t* d_app_steps = dalloc<int32_t>((size_t) CHUNK * k::kStepCount);
    int32_t* ids = dalloc<int32_t>((size_t) MAX_NQ * cap);
    int32_t* steps = dalloc<int32_t>((size_t) MAX_NQ * k::kStepCount);
    float* q = dalloc<float>((size_t) MAX_NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) MAX_NQ * scr);
    float* out_ref = dalloc<float>((size_t) MAX_NQ * NH * D);
    float* out_str = dalloc<float>((size_t) MAX_NQ * NH * D);

    std::vector<float> hkc((size_t) CHUNK * H * D), hvc((size_t) CHUNK * H * D);
    std::vector<int32_t> happ((size_t) CHUNK * k::kStepCount);
    std::vector<float> hq((size_t) MAX_NQ * NH * D), a((size_t) MAX_NQ * NH * D), b2((size_t) MAX_NQ * NH * D);
    std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) max_slots), ss_arr((size_t) max_slots),
        sr_arr((size_t) max_slots), ctl(k::kKvCtlInts);

    uint32_t xs = 0x12345678u;
    auto next_f = [&]() -> float {
        xs ^= xs << 13;
        xs ^= xs >> 17;
        xs ^= xs << 5;
        return (float) ((int32_t) (xs & 0xFFFFu) - 32768) * (1.0f / 8192.0f);
    };

    auto append_range = [&](int64_t pos_begin, int64_t pos_end, Pools* dst_ref, Pools* dst_ref2, bool write_host) {
        const int cur_stride = (int) (H * D);
        for (int64_t p = pos_begin; p < pos_end; p += CHUNK) {
            const int n_tok = (int) std::min<int64_t>(CHUNK, pos_end - p);
            for (int t = 0; t < n_tok; ++t) {
                const int64_t pos = p + t;
                const float sc = (pos % 19 == 0) ? 16.0f : 1.0f;
                for (int64_t j = 0; j < H * D; ++j) {
                    hkc[(size_t) t * H * D + (size_t) j] = next_f() * sc;
                    hvc[(size_t) t * H * D + (size_t) j] = next_f();
                }
                happ[(size_t) t * 4 + 0] = (int32_t) pos;
                happ[(size_t) t * 4 + 1] = (int32_t) (pos + 1);
                happ[(size_t) t * 4 + 2] = (int32_t) ((pos + 1) / 4);
                happ[(size_t) t * 4 + 3] = 0;
            }
            ck(cudaMemcpyAsync(d_kc, hkc.data(), (size_t) n_tok * H * D * 4, cudaMemcpyHostToDevice, cs), "inv k");
            ck(cudaMemcpyAsync(d_vc, hvc.data(), (size_t) n_tok * H * D * 4, cudaMemcpyHostToDevice, cs), "inv v");
            ck(cudaMemcpyAsync(d_app_steps, happ.data(), (size_t) n_tok * 16, cudaMemcpyHostToDevice, cs), "inv st");
            if (dst_ref)
                k::kv_append_q8_steps(dst_ref->p.k_q, dst_ref->p.v_q, dst_ref->p.k_scale, dst_ref->p.v_scale, ident,
                                      d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, n_tok, s, cs, nullptr);
            if (dst_ref2)
                k::kv_append_q8_steps(dst_ref2->p.k_q, dst_ref2->p.v_q, dst_ref2->p.k_scale, dst_ref2->p.v_scale, ident,
                                      d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, n_tok, s, cs, nullptr);
            if (write_host)
                k::kv_append_q8_steps(slots.p.k_q, slots.p.v_q, slots.p.k_scale, slots.p.v_scale, m.page_table,
                                      d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, n_tok, s, cs, &host_p);
        }
        ck(cudaStreamSynchronize(cs), "inv append sync");
    };

    // Shared prefix [0, 4096) goes into ref_a, ref_b, and host.
    append_range(0, (int64_t) from_block * 4, &ref_a, &ref_b, true);
    // Session A suffix [4096, 6144) goes into ref_a and host.
    append_range((int64_t) from_block * 4, N, &ref_a, nullptr, true);

    int bad = 0;
    auto check_query = [&](const std::vector<std::vector<int32_t>>& block_lists, const Pools& ref_pool,
                           const char* tag) {
        const int n_q = (int) block_lists.size();
        std::vector<int32_t> hids((size_t) n_q * cap, 0), hst((size_t) n_q * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            std::vector<int32_t> blks = block_lists[(size_t) t];
            std::sort(blks.begin(), blks.end());
            blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
            std::vector<int32_t> sel;
            sel.reserve(blks.size() * 4);
            for (int32_t bk : blks) {
                for (int i = 0; i < 4; ++i) {
                    const int64_t c = (int64_t) bk * 4 + i;
                    if (c < N && (int64_t) sel.size() < cap) sel.push_back((int32_t) c);
                }
            }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[(size_t) t * 4 + 0] = (int32_t) (N - 1);
            hst[(size_t) t * 4 + 1] = (int32_t) N;
            hst[(size_t) t * 4 + 2] = (int32_t) (N / 4);
            hst[(size_t) t * 4 + 3] = (int32_t) sel.size();
        }
        for (int64_t i = 0; i < (int64_t) n_q * NH * D; ++i) hq[(size_t) i] = next_f();
        ck(cudaMemcpyAsync(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice, cs), "inv ids");
        ck(cudaMemcpyAsync(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice, cs), "inv steps");
        ck(cudaMemcpyAsync(q, hq.data(), (size_t) n_q * NH * D * 4, cudaMemcpyHostToDevice, cs), "inv q");
        k::qsa_decode_attn_batch(q, ref_pool.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, cs);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host_p, k::kKvInt8, ids, steps, n_q, cap, s, cs);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, cs);
        ck(cudaStreamSynchronize(cs), "inv query sync");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "inv a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "inv b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 10) std::fprintf(stderr, "  invalidate_from %s: bitwise attention mismatch\n", tag);
        }
    };

    auto verify_bijection = [&](const char* tag, int64_t* resident_out = nullptr) {
        ck(cudaMemcpy(pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "inv pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) max_slots * 4, cudaMemcpyDeviceToHost), "inv sb");
        ck(cudaMemcpy(ss_arr.data(), m.slot_stamp, (size_t) max_slots * 4, cudaMemcpyDeviceToHost), "inv ss");
        ck(cudaMemcpy(sr_arr.data(), m.slot_ref, (size_t) max_slots * 4, cudaMemcpyDeviceToHost), "inv sr");
        ck(cudaMemcpy(ctl.data(), m.ctl, (size_t) k::kKvCtlInts * 4, cudaMemcpyDeviceToHost), "inv ctl");
        if (ctl[k::kKvCtlActiveSlots] != active_slots) {
            if (bad++ < 10) std::fprintf(stderr, "  invalidate_from %s: active_slots=%d != %d\n",
                                         tag, ctl[k::kKvCtlActiveSlots], active_slots);
        }
        if (ctl[3] != 0) {
            if (bad++ < 10) std::fprintf(stderr, "  invalidate_from %s: overflow=%d\n", tag, ctl[3]);
        }
        int64_t res = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            const int32_t sl = pt[(size_t) bk];
            if (sl < -1 || sl >= active_slots || (sl >= 0 && sb[(size_t) sl] != bk)) {
                if (bad++ < 10) std::fprintf(stderr, "  invalidate_from %s: pt[%lld]=%d invalid\n", tag, (long long) bk, sl);
                break;
            }
            if (sl >= 0) ++res;
        }
        for (int64_t sl = 0; sl < max_slots; ++sl) {
            const int32_t bk = sb[(size_t) sl];
            if (sl >= active_slots && bk != -1) {
                if (bad++ < 10) std::fprintf(stderr, "  invalidate_from %s: slot %lld above active=%d has bk=%d\n",
                                             tag, (long long) sl, active_slots, bk);
                break;
            }
            if (bk < -1 || bk >= n_blocks || (bk >= 0 && pt[(size_t) bk] != sl)) {
                if (bad++ < 10) std::fprintf(stderr, "  invalidate_from %s: sb[%lld]=%d mismatch\n", tag, (long long) sl, bk);
                break;
            }
        }
        if (resident_out) *resident_out = res;
    };

    auto range_blocks = [](int32_t b0, int32_t cnt) {
        std::vector<int32_t> v((size_t) cnt);
        for (int32_t i = 0; i < cnt; ++i) v[(size_t) i] = b0 + i;
        return v;
    };

    // Load all 1,536 blocks of Session A into VRAM slots.
    check_query({range_blocks(0, 512), range_blocks(512, 512), range_blocks(1024, 512)}, ref_a, "load_session_a");
    int64_t res0 = 0;
    verify_bijection("session_a_loaded", &res0);
    if (res0 != active_slots) {
        std::fprintf(stderr, "  invalidate_from: expected %d resident, got %lld\n", active_slots, (long long) res0);
        ++bad;
    }

    const std::vector<int32_t> pt_before = pt, sb_before = sb, ss_before = ss_arr, sr_before = sr_arr, ctl_before = ctl;

    // Simulate agent switch: overwrite ONLY suffix [from_block*4, N) in host + ref_b (do NOT touch VRAM slots).
    // Temporarily pass a host-only page table (all -1) so kv_append_q8_steps writes host_p without touching VRAM slots.
    int32_t* all_neg1 = dalloc<int32_t>(n_blocks);
    ck(cudaMemsetAsync(all_neg1, 0xFF, (size_t) n_blocks * 4, cs), "inv all_neg1");
    {
        const int cur_stride = (int) (H * D);
        for (int64_t p = (int64_t) from_block * 4; p < N; p += CHUNK) {
            const int n_tok = (int) std::min<int64_t>(CHUNK, N - p);
            for (int t = 0; t < n_tok; ++t) {
                const int64_t pos = p + t;
                for (int64_t j = 0; j < H * D; ++j) {
                    hkc[(size_t) t * H * D + (size_t) j] = next_f() * 3.5f + 0.25f;
                    hvc[(size_t) t * H * D + (size_t) j] = next_f() * -2.0f - 0.1f;
                }
                happ[(size_t) t * 4 + 0] = (int32_t) pos;
                happ[(size_t) t * 4 + 1] = (int32_t) (pos + 1);
                happ[(size_t) t * 4 + 2] = (int32_t) ((pos + 1) / 4);
                happ[(size_t) t * 4 + 3] = 0;
            }
            ck(cudaMemcpyAsync(d_kc, hkc.data(), (size_t) n_tok * H * D * 4, cudaMemcpyHostToDevice, cs), "inv kb");
            ck(cudaMemcpyAsync(d_vc, hvc.data(), (size_t) n_tok * H * D * 4, cudaMemcpyHostToDevice, cs), "inv vb");
            ck(cudaMemcpyAsync(d_app_steps, happ.data(), (size_t) n_tok * 16, cudaMemcpyHostToDevice, cs), "inv stb");
            k::kv_append_q8_steps(ref_b.p.k_q, ref_b.p.v_q, ref_b.p.k_scale, ref_b.p.v_scale, ident,
                                  d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, n_tok, s, cs, nullptr);
            k::kv_append_q8_steps(slots.p.k_q, slots.p.v_q, slots.p.k_scale, slots.p.v_scale, all_neg1,
                                  d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, n_tok, s, cs, &host_p);
        }
        ck(cudaStreamSynchronize(cs), "inv suffix b sync");
    }

    // Selective prefix-preserving invalidation from block 1024 onward.
    k::kv_stream_invalidate_from(m, from_block, cs);
    ck(cudaStreamSynchronize(cs), "inv sync");

    int64_t res_after = 0;
    verify_bijection("after_invalidate_1024", &res_after);
    if (res_after != from_block) {
        std::fprintf(stderr, "  invalidate_from: expected %d resident after invalidate_from(%d), got %lld\n",
                     from_block, from_block, (long long) res_after);
        ++bad;
    }
    if (ctl[0] != ctl_before[0] || ctl[1] != ctl_before[1] || ctl[k::kKvCtlActiveSlots] != active_slots) {
        std::fprintf(stderr, "  invalidate_from: metadata changed epoch %d->%d hand %d->%d active %d->%d\n",
                     ctl_before[0], ctl[0], ctl_before[1], ctl[1], active_slots, ctl[k::kKvCtlActiveSlots]);
        ++bad;
    }
    for (int32_t bk = 0; bk < from_block; ++bk) {
        const int32_t sl = pt[(size_t) bk];
        if (sl != pt_before[(size_t) bk] || sl < 0 || sb[(size_t) sl] != bk ||
            ss_arr[(size_t) sl] != ss_before[(size_t) sl] || sr_arr[(size_t) sl] != sr_before[(size_t) sl]) {
            if (bad++ < 10) std::fprintf(stderr, "  invalidate_from: hot prefix block %d disturbed (sl %d -> %d)\n",
                                         bk, pt_before[(size_t) bk], sl);
            break;
        }
    }
    for (int64_t bk = from_block; bk < n_blocks; ++bk) {
        if (pt[(size_t) bk] != -1) {
            if (bad++ < 10) std::fprintf(stderr, "  invalidate_from: suffix block %lld still mapped to %d\n",
                                         (long long) bk, pt[(size_t) bk]);
            break;
        }
    }
    for (int64_t sl = 0; sl < max_slots; ++sl) {
        if (sb_before[(size_t) sl] >= from_block) {
            if (sb[(size_t) sl] != -1 || ss_arr[(size_t) sl] != -1 || sr_arr[(size_t) sl] != 0) {
                if (bad++ < 10) std::fprintf(stderr, "  invalidate_from: freed slot %lld metadata dirty (sb=%d ss=%d sr=%d)\n",
                                             (long long) sl, sb[(size_t) sl], ss_arr[(size_t) sl], sr_arr[(size_t) sl]);
                break;
            }
        }
    }

    // 1) Prefix-only query MUST incur 0 misses and match ref_b bitwise.
    {
        const uint64_t m0 = k::kv_stream_counters(m).misses;
        check_query({range_blocks(0, 512), range_blocks(512, 512)}, ref_b, "prefix_hot_hit");
        const uint64_t m1 = k::kv_stream_counters(m).misses;
        if (m1 != m0) {
            std::fprintf(stderr, "  invalidate_from: hot prefix missed (%llu -> %llu)\n",
                         (unsigned long long) m0, (unsigned long long) m1);
            ++bad;
        }
    }

    // 2) Mixed prefix + Session B suffix queries MUST fetch suffix cleanly and match ref_b bitwise.
    {
        const uint64_t m0 = k::kv_stream_counters(m).misses;
        std::vector<int32_t> mix1 = range_blocks(0, 256);
        std::vector<int32_t> s1 = range_blocks(1024, 256);
        mix1.insert(mix1.end(), s1.begin(), s1.end());
        std::vector<int32_t> mix2 = range_blocks(768, 256);
        std::vector<int32_t> s2 = range_blocks(1280, 256);
        mix2.insert(mix2.end(), s2.begin(), s2.end());
        check_query({mix1, mix2}, ref_b, "mixed_prefix_suffix_b");
        const uint64_t m1 = k::kv_stream_counters(m).misses;
        if (m1 != m0 + 512) {
            std::fprintf(stderr, "  invalidate_from: expected +512 suffix misses, got +%llu\n",
                         (unsigned long long) (m1 - m0));
            ++bad;
        }
        verify_bijection("post_suffix_b_resolve");
    }

    // 3) Boundary no-op: from_block >= n_blocks preserves all 1,536 resident blocks.
    {
        k::kv_stream_invalidate_from(m, (int32_t) n_blocks, cs);
        ck(cudaStreamSynchronize(cs), "inv noop sync");
        int64_t res_noop = 0;
        verify_bijection("noop_from_nblocks", &res_noop);
        if (res_noop != active_slots) {
            std::fprintf(stderr, "  invalidate_from(n_blocks): resident changed to %lld\n", (long long) res_noop);
            ++bad;
        }
    }

    // 4) Full clear: from_block == 0 invalidates every occupied slot while preserving epoch and active_slots.
    {
        const int32_t epoch_before = ctl[0];
        k::kv_stream_invalidate_from(m, 0, cs);
        ck(cudaStreamSynchronize(cs), "inv zero sync");
        int64_t res_zero = 0;
        verify_bijection("clear_from_0", &res_zero);
        if (res_zero != 0 || ctl[0] != epoch_before || ctl[k::kKvCtlActiveSlots] != active_slots) {
            std::fprintf(stderr, "  invalidate_from(0): res=%lld epoch=%d(want %d) active=%d\n",
                         (long long) res_zero, ctl[0], epoch_before, ctl[k::kKvCtlActiveSlots]);
            ++bad;
        }
        check_query({range_blocks(0, 256), range_blocks(1024, 256)}, ref_b, "post_clear_0");
        verify_bijection("post_clear_0_resolve");
    }

    std::printf("  invalidate_from (prefix 1024/1536 active_slots=%d): %d failures\n", active_slots, bad);

    ck(cudaStreamDestroy(cs), "inv destroy stream");
    auto dfree = [](void* p) { if (p) cudaFree(p); };
    dfree(ref_a.p.k_q); dfree(ref_a.p.v_q); dfree(ref_a.p.k_scale); dfree(ref_a.p.v_scale);
    dfree(ref_b.p.k_q); dfree(ref_b.p.v_q); dfree(ref_b.p.k_scale); dfree(ref_b.p.v_scale);
    dfree(slots.p.k_q); dfree(slots.p.v_q); dfree(slots.p.k_scale); dfree(slots.p.v_scale);
    for (void* h : host_allocs) cudaFreeHost(h);
    dfree(ident); dfree(all_neg1);
    dfree(m.page_table); dfree(m.slot_block); dfree(m.slot_stamp); dfree(m.slot_ref);
    dfree(m.miss_block); dfree(m.miss_slot); dfree(m.ctl);
    dfree(d_kc); dfree(d_vc); dfree(d_app_steps); dfree(ids); dfree(steps); dfree(q);
    dfree(scratch); dfree(out_ref); dfree(out_str);
    return bad == 0;
}

// P1-3A: 256K (32K slots / 64K blocks) Sink + Recency 2-Phase CLOCK Eviction Protection parity test.
// Proves: (a) sink [0, 1024) and recency [63487, 65535] blocks survive a 51,200-block (>1.5x VRAM) eviction storm
// with 0 misses on re-query while control (protection off) evicts them, (b) Phase 2 fallback guarantees termination
// and 0 overflow even under adversarial requests where 0 unprotected slots remain (both power-of-2 8192 and
// non-power-of-2 5000 active_slots), (c) bit-exact 0-ULP host/VRAM KV attention parity throughout.
bool run_sink_recency_test() {
    struct ProtectReset {
        ~ProtectReset() { k::kv_stream_set_protect(-1, -1); }
    } protect_reset;

    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 262144;            // 256K tokens
    const int64_t n_blocks = N / 4;      // 65,536 blocks (64K)
    const int64_t n_slots = 32768;       // 32K VRAM slots
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    constexpr int MAX_NQ = 16;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t page_rows = H * s.page_size;

    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "sr stream");

    Pools ref, slots;
    ref.alloc(n_blocks, s, k::kKvInt8, false);
    slots.alloc(n_slots, s, k::kKvInt8, false);

    k::KvHostPools host_p{};
    std::vector<void*> host_allocs;
    auto halloc_tracked = [&](size_t bytes) -> void* {
        void* h = nullptr;
        void* d = nullptr;
        ck(cudaHostAlloc(&h, bytes + 64, cudaHostAllocMapped), "sr hostalloc");
        std::memset(h, 0, bytes + 64);
        ck(cudaHostGetDevicePointer(&d, h, 0), "sr devptr");
        host_allocs.push_back(h);
        return d;
    };
    const size_t hrows = (size_t) n_blocks * page_rows;
    host_p.k_q = (int8_t*) halloc_tracked(hrows * (size_t) D);
    host_p.v_q = (int8_t*) halloc_tracked(hrows * (size_t) D);
    host_p.k_scale = (uint16_t*) halloc_tracked(hrows * (size_t) (D / k::KV_Q8_GROUP) * 2);
    host_p.v_scale = (uint16_t*) halloc_tracked(hrows * (size_t) (D / k::KV_Q8_GROUP) * 2);

    int32_t* ident = dalloc<int32_t>(n_blocks);
    int32_t* all_neg1 = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "sr ident");
        ck(cudaMemset(all_neg1, 0xFF, (size_t) n_blocks * 4), "sr neg1");
    }

    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots);
    m.slot_stamp = dalloc<int32_t>(n_slots);
    m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots);
    m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;

    constexpr int CHUNK = 4096;
    float* d_kc = dalloc<float>((size_t) CHUNK * H * D);
    float* d_vc = dalloc<float>((size_t) CHUNK * H * D);
    int32_t* d_app_steps = dalloc<int32_t>((size_t) CHUNK * k::kStepCount);
    int32_t* ids = dalloc<int32_t>((size_t) MAX_NQ * cap);
    int32_t* steps = dalloc<int32_t>((size_t) MAX_NQ * k::kStepCount);
    float* q = dalloc<float>((size_t) MAX_NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) MAX_NQ * scr);
    float* out_ref = dalloc<float>((size_t) MAX_NQ * NH * D);
    float* out_str = dalloc<float>((size_t) MAX_NQ * NH * D);

    std::vector<float> hkc((size_t) CHUNK * H * D), hvc((size_t) CHUNK * H * D);
    std::vector<int32_t> happ((size_t) CHUNK * k::kStepCount);
    std::vector<float> hq((size_t) MAX_NQ * NH * D), a((size_t) MAX_NQ * NH * D), b2((size_t) MAX_NQ * NH * D);
    std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) n_slots), ctl(k::kKvCtlInts);

    // Populate all 262,144 tokens (65,536 blocks) deterministically into both ref (VRAM) and host (pinned RAM).
    uint32_t xs = 0x9E3779B9u;
    auto next_f = [&]() -> float {
        xs ^= xs << 13;
        xs ^= xs >> 17;
        xs ^= xs << 5;
        return (float) ((int32_t) (xs & 0xFFFFu) - 32768) * (1.0f / 8192.0f);
    };
    for (size_t i = 0; i < hkc.size(); ++i) {
        hkc[i] = next_f();
        hvc[i] = next_f();
    }
    {
        const int cur_stride = (int) (H * D);
        for (int64_t p = 0; p < N; p += CHUNK) {
            // Perturb first 64 floats per block slightly by chunk index so every block has unique K/V bytes.
            const float salt = 0.015625f * (float) ((p / CHUNK) + 1);
            for (int t = 0; t < CHUNK; ++t) {
                const int64_t pos = p + t;
                hkc[(size_t) t * H * D + (size_t) (t & 63)] += salt;
                hvc[(size_t) t * H * D + (size_t) (t & 63)] -= salt;
                happ[(size_t) t * 4 + 0] = (int32_t) pos;
                happ[(size_t) t * 4 + 1] = (int32_t) (pos + 1);
                happ[(size_t) t * 4 + 2] = (int32_t) ((pos + 1) / 4);
                happ[(size_t) t * 4 + 3] = 0;
            }
            ck(cudaMemcpyAsync(d_kc, hkc.data(), hkc.size() * 4, cudaMemcpyHostToDevice, cs), "sr k");
            ck(cudaMemcpyAsync(d_vc, hvc.data(), hvc.size() * 4, cudaMemcpyHostToDevice, cs), "sr v");
            ck(cudaMemcpyAsync(d_app_steps, happ.data(), happ.size() * 4, cudaMemcpyHostToDevice, cs), "sr st");
            k::kv_append_q8_steps(ref.p.k_q, ref.p.v_q, ref.p.k_scale, ref.p.v_scale, ident,
                                  d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, CHUNK, s, cs, nullptr);
            k::kv_append_q8_steps(slots.p.k_q, slots.p.v_q, slots.p.k_scale, slots.p.v_scale, all_neg1,
                                  d_app_steps, k::kStepCount, d_kc, d_vc, cur_stride, CHUNK, s, cs, &host_p);
        }
        ck(cudaStreamSynchronize(cs), "sr populate sync");
    }

    int bad = 0;
    auto range_blocks = [](int32_t b0, int32_t cnt) {
        std::vector<int32_t> v((size_t) cnt);
        for (int32_t i = 0; i < cnt; ++i) v[(size_t) i] = b0 + i;
        return v;
    };

    auto run_batch = [&](const std::vector<std::vector<int32_t>>& block_lists, bool check_attn, const char* tag) {
        const int n_q = (int) block_lists.size();
        std::vector<int32_t> hids((size_t) n_q * cap, 0), hst((size_t) n_q * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const auto& blks = block_lists[(size_t) t];
            int64_t w = 0;
            for (int32_t bk : blks) {
                for (int i = 0; i < 4 && w < cap; ++i) hids[(size_t) t * cap + (size_t) (w++)] = bk * 4 + i;
            }
            hst[(size_t) t * 4 + 0] = (int32_t) (N - 1);
            hst[(size_t) t * 4 + 1] = (int32_t) N;
            hst[(size_t) t * 4 + 2] = (int32_t) (N / 4);
            hst[(size_t) t * 4 + 3] = (int32_t) w;
        }
        ck(cudaMemcpyAsync(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice, cs), "sr ids");
        ck(cudaMemcpyAsync(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice, cs), "sr steps");
        if (check_attn) {
            for (int64_t i = 0; i < (int64_t) n_q * NH * D; ++i) hq[(size_t) i] = next_f();
            ck(cudaMemcpyAsync(q, hq.data(), (size_t) n_q * NH * D * 4, cudaMemcpyHostToDevice, cs), "sr q");
            k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, cs);
        }
        k::kv_stream_resolve(m, slots.attn(m.page_table), host_p, k::kKvInt8, ids, steps, n_q, cap, s, cs);
        if (check_attn) {
            k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, cs);
        }
        ck(cudaStreamSynchronize(cs), "sr batch sync");
        if (check_attn) {
            ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "sr a");
            ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "sr b");
            if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
                if (bad++ < 10) std::fprintf(stderr, "  sink_recency %s: bitwise attention mismatch\n", tag);
            }
        }
    };

    auto verify_map = [&](int active, const char* tag) {
        ck(cudaMemcpy(pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "sr pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "sr sb");
        ck(cudaMemcpy(ctl.data(), m.ctl, (size_t) k::kKvCtlInts * 4, cudaMemcpyDeviceToHost), "sr ctl");
        if (ctl[3] != 0) {
            if (bad++ < 10) std::fprintf(stderr, "  sink_recency %s: overflow=%d\n", tag, ctl[3]);
        }
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            const int32_t sl = pt[(size_t) bk];
            if (sl < -1 || sl >= active || (sl >= 0 && sb[(size_t) sl] != bk)) {
                if (bad++ < 10) std::fprintf(stderr, "  sink_recency %s: pt[%lld]=%d invalid (active=%d)\n",
                                             tag, (long long) bk, sl, active);
                break;
            }
        }
        for (int64_t sl = 0; sl < active; ++sl) {
            const int32_t bk = sb[(size_t) sl];
            if (bk < -1 || bk >= n_blocks || (bk >= 0 && pt[(size_t) bk] != sl)) {
                if (bad++ < 10) std::fprintf(stderr, "  sink_recency %s: sb[%lld]=%d mismatch\n", tag, (long long) sl, bk);
                break;
            }
        }
    };

    auto run_256k_storm = [&](int sink_b, int rec_b, int64_t& sink_kept_out, int64_t& rec_kept_out, bool check_parity) {
        k::kv_stream_set_protect(sink_b, rec_b);
        k::kv_stream_set_active_slots(m, (int) n_slots, cs);
        k::kv_stream_reset(m, cs);
        ck(cudaStreamSynchronize(cs), "sr reset sync");

        // Warm sink [0, 1024) and recency [63487, 65536).
        run_batch({range_blocks(0, 512), range_blocks(512, 512)}, false, "warm_sink");
        run_batch({range_blocks(63487, 512), range_blocks(63999, 512),
                   range_blocks(64511, 512), range_blocks(65023, 512)}, false, "warm_rec1");
        run_batch({range_blocks(65535, 1)}, false, "warm_rec2");

        // Stream 51,200 distinct middle blocks [2048, 53248) (> 1.56x the 32,768-slot VRAM pool).
        for (int32_t b0 = 2048; b0 < 53248; b0 += 2048) {
            run_batch({range_blocks(b0, 512), range_blocks(b0 + 512, 512),
                       range_blocks(b0 + 1024, 512), range_blocks(b0 + 1536, 512)}, false, "storm");
        }
        verify_map((int) n_slots, sink_b > 0 ? "storm_protected" : "storm_control");
        sink_kept_out = 0;
        for (int32_t b = 0; b < 1024; ++b) sink_kept_out += (pt[(size_t) b] >= 0);
        rec_kept_out = 0;
        for (int32_t b = 63487; b <= 65535; ++b) rec_kept_out += (pt[(size_t) b] >= 0);

        if (check_parity) {
            const uint64_t m0 = k::kv_stream_counters(m).misses;
            run_batch({range_blocks(0, 512), range_blocks(512, 512),
                       range_blocks(64512, 512), range_blocks(65024, 512)}, true, "post_storm_parity");
            const uint64_t m1 = k::kv_stream_counters(m).misses;
            if (m1 != m0) {
                std::fprintf(stderr, "  sink_recency: protected blocks missed after storm (%llu -> %llu)\n",
                             (unsigned long long) m0, (unsigned long long) m1);
                ++bad;
            }
        }
    };

    // (a) 256K sweep: protected vs unprotected control.
    int64_t prot_sink = 0, prot_rec = 0, ctrl_sink = 0, ctrl_rec = 0;
    run_256k_storm(1024, 2048, prot_sink, prot_rec, true);
    if (prot_sink != 1024 || prot_rec != 2049) {
        std::fprintf(stderr, "  sink_recency: protected storm lost blocks (sink=%lld/1024, rec=%lld/2049)\n",
                     (long long) prot_sink, (long long) prot_rec);
        ++bad;
    }
    run_256k_storm(0, 0, ctrl_sink, ctrl_rec, false);
    if (ctrl_sink >= 1024 || ctrl_rec >= 2049) {
        std::fprintf(stderr, "  sink_recency: control storm did not evict (sink=%lld/1024, rec=%lld/2049)\n",
                     (long long) ctrl_sink, (long long) ctrl_rec);
        ++bad;
    }

    // (b) Adversarial Phase 2 fallback proof (power-of-2 active_slots = 8192):
    //     1024 sink + 1025 recency = 2049 protected slots; 6143 middle slots are all pinned as `mine` in the same call
    //     while requesting 1536 brand-new blocks (6143 + 1536 = 7679 <= 8192). Phase 1 finds 0 victims; Phase 2 MUST
    //     drop protection and evict 1536 protected slots with 0 overflow and bitwise-exact attention parity.
    {
        constexpr int ACT = 8192;
        k::kv_stream_set_protect(1024, 1024);
        k::kv_stream_set_active_slots(m, ACT, cs);
        k::kv_stream_reset(m, cs);
        ck(cudaStreamSynchronize(cs), "sr adv8k reset");

        // Fill all 8,192 slots: 1024 sink + 1025 recency + 6143 middle.
        run_batch({range_blocks(0, 512), range_blocks(512, 512)}, false, "adv8k_sink");
        run_batch({range_blocks(64511, 512), range_blocks(65023, 512), range_blocks(65535, 1)}, false, "adv8k_rec");
        for (int32_t off = 0; off < 6143; off += 512) {
            const int32_t cnt = std::min<int32_t>(512, 6143 - off);
            run_batch({range_blocks(2048 + off, cnt)}, false, "adv8k_mid");
        }

        // Single adversarial resolve: 12 queries hit all 6143 middle blocks + 3 queries demand 1536 brand-new blocks.
        std::vector<std::vector<int32_t>> adv;
        adv.reserve(15);
        for (int32_t off = 0; off < 6143; off += 512) {
            const int32_t cnt = std::min<int32_t>(512, 6143 - off);
            adv.push_back(range_blocks(2048 + off, cnt));
        }
        adv.push_back(range_blocks(10000, 512));
        adv.push_back(range_blocks(10512, 512));
        adv.push_back(range_blocks(11024, 512));
        run_batch(adv, true, "adv8k_phase2");
        verify_map(ACT, "adv8k_phase2");
        for (int32_t b = 10000; b < 11536; ++b) {
            if (pt[(size_t) b] < 0) {
                if (bad++ < 10) std::fprintf(stderr, "  sink_recency adv8k: block %d not placed\n", b);
                break;
            }
        }
    }

    // (c) Adversarial Phase 2 fallback on non-multiple-of-1024 active_slots = 5000 (tests proportional n/4 clamping
    //     1024/2048 -> 416/834 AND Phase 2 wrap-around termination when n % RT != 0).
    {
        constexpr int ACT = 5000;
        k::kv_stream_set_protect(1024, 2048);
        k::kv_stream_set_active_slots(m, ACT, cs);
        k::kv_stream_reset(m, cs);
        ck(cudaStreamSynchronize(cs), "sr adv5k reset");

        // Clamped windows: sink [0, 416) (416 blocks), recency [64701, 65535] (835 blocks) => 1251 protected slots;
        // remaining 3749 slots hold middle [2048, 5797).
        run_batch({range_blocks(0, 416), range_blocks(64701, 512), range_blocks(65213, 323)}, false, "adv5k_prot");
        for (int32_t off = 0; off < 3749; off += 512) {
            const int32_t cnt = std::min<int32_t>(512, 3749 - off);
            run_batch({range_blocks(2048 + off, cnt)}, false, "adv5k_mid");
        }

        // Single adversarial resolve: 8 queries hit all 3749 middle blocks + 2 queries demand 1024 brand-new blocks
        // (3749 + 1024 = 4773 <= 5000), forcing Phase 2 eviction of 1024 protected slots.
        std::vector<std::vector<int32_t>> adv;
        adv.reserve(10);
        for (int32_t off = 0; off < 3749; off += 512) {
            const int32_t cnt = std::min<int32_t>(512, 3749 - off);
            adv.push_back(range_blocks(2048 + off, cnt));
        }
        adv.push_back(range_blocks(12000, 512));
        adv.push_back(range_blocks(12512, 512));
        run_batch(adv, true, "adv5k_phase2");
        verify_map(ACT, "adv5k_phase2");
        for (int32_t b = 12000; b < 13024; ++b) {
            if (pt[(size_t) b] < 0) {
                if (bad++ < 10) std::fprintf(stderr, "  sink_recency adv5k: block %d not placed\n", b);
                break;
            }
        }
    }

    std::printf("  sink+recency 256K (32K slots / 64K blocks): protected kept %lld/1024 sink & %lld/2049 rec "
                "(control %lld/%lld), phase-2 adversarial 8192 & 5000: %d failures\n",
                (long long) prot_sink, (long long) prot_rec, (long long) ctrl_sink, (long long) ctrl_rec, bad);

    ck(cudaStreamDestroy(cs), "sr destroy stream");
    auto dfree = [](void* p) { if (p) cudaFree(p); };
    dfree(ref.p.k_q); dfree(ref.p.v_q); dfree(ref.p.k_scale); dfree(ref.p.v_scale);
    dfree(slots.p.k_q); dfree(slots.p.v_q); dfree(slots.p.k_scale); dfree(slots.p.v_scale);
    for (void* h : host_allocs) cudaFreeHost(h);
    dfree(ident); dfree(all_neg1);
    dfree(m.page_table); dfree(m.slot_block); dfree(m.slot_stamp); dfree(m.slot_ref);
    dfree(m.miss_block); dfree(m.miss_slot); dfree(m.ctl);
    dfree(d_kc); dfree(d_vc); dfree(d_app_steps); dfree(ids); dfree(steps); dfree(q);
    dfree(scratch); dfree(out_ref); dfree(out_str);
    return bad == 0;
}
}  // namespace

int main() {
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), b = run(k::kKvF16), c = run(k::kKvQ4), d = run(k::kKvHybrid);
    if (!a || !b || !c || !d) ++g_fail;
#if defined(_WIN32) && defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP)
    if (!run(k::kKvInt8, true)) ++g_fail;
#endif
    if (!run_elastic_ladder()) ++g_fail;
    if (!run_invalidate_from_test()) ++g_fail;
    if (!run_sink_recency_test()) ++g_fail;
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
