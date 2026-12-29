// include/strata/abi/runtime_abi.h - Layer 3 Pure-C ABI Seam Between strata-host.exe and strata-runtime.dll.
//
// Strictly pure-C POD types (zero C++ vtables, zero STL containers, zero DLL-heap ownership across FreeLibrary).
// Macros STRATA_RUNTIME_ABI_VERSION and STRATA_EXIT_STICKY_FALLBACK_L2 are parity-checked by check_substrate_hot.py.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STRATA_RUNTIME_ABI_VERSION    0x000D0001u
#define STRATA_EXIT_STICKY_FALLBACK_L2 78

#define STRATA_RT_OK                    0
#define STRATA_RT_ERR_ABI_MISMATCH     -1
#define STRATA_RT_ERR_LAYOUT_MISMATCH  -2
#define STRATA_RT_ERR_WORKSPACE_OOM    -3
#define STRATA_RT_ERR_GRAPH_CAPTURE    -4
#define STRATA_RT_ERR_CUDA_STICKY      -5
#define STRATA_RT_ERR_INIT_FAILED      -6
#define STRATA_RT_RELOAD_REQUESTED    100

typedef struct StrataExpertSlotTag {
    int16_t  layer;       /* -1 = empty slot */
    int16_t  expert;
    uint32_t load_epoch;
} StrataExpertSlotTag;

typedef struct StrataWeightRefPod {
    char        name[128];
    const void* data;
    uint64_t    bytes;
    int64_t     ne0;
    int64_t     ne1;
    int64_t     ne2;
    int64_t     elements;
    int32_t     kind;
    int32_t     code_bits;
    int32_t     code_bias;
    int32_t     group_elems;
    uint8_t     codebook_iq4nl;
    uint8_t     has_offset;
    uint8_t     scales_fp16;
    uint8_t     resident;
    uint64_t    codes_bytes;
    uint64_t    scales_bytes;
    uint64_t    offset_bytes;
    uint64_t    src_off;
    uint64_t    src_bytes;
    int32_t     file_id;
    int32_t     act_kind;
    const void* native_data;
    void*       native_q8_1;
    int32_t     native_type;
    int32_t     pad0;
    uint64_t    native_bytes;
    const void* hc_q8;
    const float* q8_scale;
} StrataWeightRefPod;

typedef struct StrataNativePackedRegPod {
    const void* gguf_weights;
    const void* packed;
    int32_t     n_in;
    int32_t     n_out;
} StrataNativePackedRegPod;

typedef struct StrataHcSoaRegPod {
    const void* q8_dev;
    int32_t     is_up;
    int32_t     pad0;
} StrataHcSoaRegPod;

typedef struct StrataMtpTensorPod {
    char     name[96];
    uint64_t offset;
    uint64_t bytes;
    int32_t  type;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  pad0;
} StrataMtpTensorPod;

/* Opaque POD snapshot of a SessionState + its per-layer QsaState/SgfLayerState descriptors.
 * All buffers are allocated via ctx->host_alloc (owned by strata-host.exe, never freed across FreeLibrary). */
typedef struct StrataSessionPod {
    void*    d_sbuf;
    uint64_t d_sbuf_bytes;
    int64_t  max_cells;
    int64_t  k;
    int64_t  layer_lo;
    int64_t  layer_hi;
    int64_t  qsa_ord0;
    int64_t  qsa_alloc;
    int64_t  gdn_ord0;
    int64_t  gdn_alloc;
    int32_t  ple_prev[2];
    int32_t  ple_token;
    int32_t  pad0;
    void*    h_session_core_blob;   /* raw copy of SessionState POD fields */
    size_t   h_session_core_bytes;
    void*    h_qsa_states_blob;     /* raw array of qsa_alloc * sizeof(QsaState) */
    size_t   h_qsa_states_bytes;
    void*    h_sgf_layers_blob;     /* raw array of qsa_alloc * sizeof(SgfLayerState) (0 if elastic) */
    size_t   h_sgf_layers_bytes;
} StrataSessionPod;

typedef struct StrataSubstrateContext {
    uint32_t abi_version;
    uint32_t generation_id;
    uint32_t substrate_initialized; /* 0 on cold boot (gen 1), 1 on hot-swap (gen >= 2) */
    uint32_t has_sticky_fault;
    uint64_t weight_layout_hash;
    uint64_t session_layout_hash;

    /* Host-owned allocator so metadata buffers survive FreeLibrary safely */
    void* (*host_alloc)(void* host_opaque, size_t bytes);
    void  (*host_free)(void* host_opaque, void* ptr);

    /* Host-owned stdin reader & STOP signal (no detached DLL thread sits in _read(0)) */
    void* host_opaque;
    int   (*read_serve_line)(void* host_opaque, char** out_line, size_t* out_len);
    void  (*free_serve_line)(void* host_opaque, char* line);
    volatile int32_t* h_stop_req;

    /* 1. Immutable Weight Substrate (VRAM + Host Metadata) */
    void*                     d_dense_trunk;
    uint64_t                  d_dense_bytes;
    StrataWeightRefPod*       h_weight_refs;
    uint32_t                  n_weight_refs;
    uint32_t                  pad_w0;

    /* NativeDense persistent GPU allocations & kernel registry tables */
    void**                    d_native_dense_allocs;
    uint64_t*                 h_native_dense_alloc_bytes;
    uint32_t                  n_native_dense_allocs;
    uint32_t                  pad_nd0;
    void*                     d_native_dense_scratch;
    uint64_t                  native_dense_scratch_bytes;
    void*                     d_hc_scratch[4]; /* [cls=0..1][slot=0..1] */
    uint64_t                  native_dense_weight_bytes;
    uint64_t                  native_dense_alloc_bytes;
    uint64_t                  native_dense_tensor_count;
    StrataNativePackedRegPod* h_native_packed_regs;
    uint32_t                  n_native_packed_regs;
    uint32_t                  n_hc_soa_regs;
    StrataHcSoaRegPod*        h_hc_soa_regs;

    /* NativeHead persistent VRAM/pinned buffer & bitplane state */
    void*    d_lm_head;
    void*    h_lm_head_host;
    void*    d_lm_head_scratch;
    uint64_t lm_head_bytes;
    int32_t  lm_head_n_in;
    int32_t  lm_head_n_out;
    int32_t  lm_head_type;
    int32_t  lm_head_device;
    int32_t  lm_head_bitplane_inplace;
    int32_t  pad_nh0;

    /* NativeEmbed persistent pinned/VRAM buffer */
    void*       h_native_embed_host;
    const void* d_native_embed_dev;
    uint64_t    native_embed_bytes;
    size_t      native_embed_row_bytes;
    int64_t     native_embed_n_embd;
    int64_t     native_embed_n_vocab;
    int32_t     native_embed_type;
    uint32_t    native_embed_from_baked_shm;
    void*       h_baked_embed_mapping;
    const void* h_baked_embed_view;

    /* MTP Drafter persistent GPU weights + gathered draft head */
    void*               d_mtp_dense;
    void*               d_mtp_dense4;
    void*               d_mtp_experts;
    void*               d_mtp_dhead;
    int32_t*            d_mtp_dvocab;
    int64_t             mtp_n_dvocab;
    int32_t             mtp_dhead_type;
    int32_t             mtp_initialized;
    uint64_t            mtp_vram_bytes;
    uint64_t            mtp_dense_bytes;
    uint64_t            mtp_dense4_bytes;
    uint64_t            mtp_experts_total_bytes;
    uint64_t            mtp_dhead_bytes;
    uint64_t            mtp_experts_bytes;
    int32_t             mtp_native_experts;
    int32_t             mtp_gu_type;
    int32_t             mtp_d_type;
    int32_t             mtp_q4_head;
    StrataMtpTensorPod* h_mtp_tensors;
    uint32_t            n_mtp_tensors;
    uint32_t            pad_mtp0;

    /* Cached PCIe probe result (skips 4x burst probe on L2 STRBAK01 / L3 RELOAD) */
    double              pcie_probe_gbps;
    double              pcie_frac;

    /* L2 Shared-RAM Pack View & Persistent WDDM Tail Pin (survives DLL hot-swaps, 0 ms re-pin!) */
    void*       h_shm_mapping;
    const void* h_shared_pack_view;
    size_t      h_shared_pack_bytes;
    void*       h_shm_registered_ptr;
    void*       d_shm_registered_dev;
    uint64_t    shm_pin_start_off;
    uint64_t    shm_pin_len;
    uint32_t    shm_pin_r_first;
    uint32_t    shm_pin_r_end;

    /* 2. Persistent Session Substrate (Survives DLL Hot-Swaps in VRAM) */
    StrataSessionPod main_session;
    StrataSessionPod batch_sessions[8];
    uint32_t         n_batch_slots;
    uint32_t         pad_s0;
    uint64_t         kv_host_total_bytes;

    /* Main conversation token continuity (reused >= 52K tokens across reload!) */
    int32_t* h_live_tokens;
    uint32_t n_live_tokens;
    uint32_t live_ok;
    int64_t  last_known_total_seen; /* for emergency SGFSNAP1 on CUDA sticky fault */

    /* 3. Persistent ExpertCache VRAM Pool & Externalized Slot Tags */
    uint8_t*             d_expert_cache_slab;
    uint64_t             d_expert_cache_cap_bytes;
    uint64_t*            h_expert_slot_offsets;  /* [max_expert_slots + 1] or NULL for uniform */
    int64_t              expert_cache_blob;
    int64_t              expert_cache_guard;
    int32_t*             d_residency_table;      /* [n_layers * n_expert] */
    StrataExpertSlotTag* h_expert_slot_tags;     /* [max_expert_slots] */
    uint32_t             max_expert_slots;
    uint32_t             live_expert_slots;
    uint32_t             n_resident_expert_slots;
    uint32_t             inherited_expert_count;

    /* Reload control handoff */
    uint64_t reload_start_us;
    uint32_t rolled_back;
    uint32_t pad_r0;
    char pending_reload_path[512];
    char rollback_reason[256];
    char last_error[512];

    /* v13.1 Elastic Batch VMM, Shared Batch RoPE & Non-blocking/Timed Host Line Poll */
    void*     d_batch_shared_rope;
    uint64_t  batch_shared_rope_bytes;
    uint64_t* h_xcache_vmm_chunks;
    uint32_t  n_xcache_vmm_chunks;
    uint32_t  elastic_batch_vmm_on;
    uint64_t* h_bslot_vmm_chunks[8];
    uint32_t  n_bslot_vmm_chunks[8];
    /* timeout_ms == 0: non-blocking poll (returns -1 if queue empty, 0 on EOF, 1 on line);
     * timeout_ms > 0: waits up to timeout_ms (returns -1 on timeout, 0 on EOF, 1 on line). */
    int (*read_serve_line_timeout)(void* host_opaque, uint32_t timeout_ms, char** out_line, size_t* out_len);
} StrataSubstrateContext;

typedef struct StrataRuntimeApi {
    uint32_t abi_version;
    const char* (*build_id)(void);
    /* Runs initialization + warmup + serve loop until EOF, QUIT, RELOAD, or error.
     * Returns STRATA_RT_OK (0) on clean QUIT/EOF, STRATA_RT_RELOAD_REQUESTED (100) on RELOAD,
     * STRATA_RT_ERR_CUDA_STICKY (-5) on sticky GPU fault, or negative error code on init failure. */
    int (*run_session)(StrataSubstrateContext* ctx, int argc, char** argv,
                       char* err_buf, size_t err_cap);
    int (*prepare_hot_unload)(StrataSubstrateContext* ctx, char* err_buf, size_t err_cap);
} StrataRuntimeApi;

#ifdef _WIN32
  #ifdef STRATA_BUILD_RUNTIME_DLL
    #define STRATA_RUNTIME_EXPORT __declspec(dllexport)
  #else
    #define STRATA_RUNTIME_EXPORT
  #endif
#else
  #define STRATA_RUNTIME_EXPORT
#endif

typedef const StrataRuntimeApi* (*StrataGetRuntimeApiFn)(void);
STRATA_RUNTIME_EXPORT const StrataRuntimeApi* strata_get_runtime_api(void);

#ifdef __cplusplus
}
#endif
