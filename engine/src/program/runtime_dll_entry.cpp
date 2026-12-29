// src/program/runtime_dll_entry.cpp - Layer 3 Pure-C Export Entry for strata-runtime.dll.
#include "strata/abi/runtime_abi.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

// Defined in generate.cpp when compiled with -DSTRATA_BUILD_RUNTIME_DLL=1
int strata_runtime_entry(int argc, char** argv, StrataSubstrateContext* hot_ctx);

namespace {

const char* rt_build_id(void) {
    return "strata-runtime-" __DATE__ "-" __TIME__;
}

int rt_run_session(StrataSubstrateContext* ctx, int argc, char** argv, char* err_buf, size_t err_cap) {
    if (ctx == nullptr || ctx->abi_version != STRATA_RUNTIME_ABI_VERSION) {
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "runtime ABI version mismatch");
        return STRATA_RT_ERR_ABI_MISMATCH;
    }
    const int rc = strata_runtime_entry(argc, argv, ctx);
    if (rc == STRATA_RT_RELOAD_REQUESTED) return STRATA_RT_RELOAD_REQUESTED;
    if (rc == STRATA_RT_ERR_CUDA_STICKY || ctx->has_sticky_fault != 0) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "%s",
                          ctx->last_error[0] != '\0' ? ctx->last_error : "CUDA sticky error detected");
        }
        return STRATA_RT_ERR_CUDA_STICKY;
    }
    if (rc != 0) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "%s",
                          ctx->last_error[0] != '\0' ? ctx->last_error : "strata-runtime exited with error");
        }
        return rc < 0 ? rc : STRATA_RT_ERR_INIT_FAILED;
    }
    return STRATA_RT_OK;
}

int rt_prepare_hot_unload(StrataSubstrateContext* ctx, char* err_buf, size_t err_cap) {
    const cudaError_t sync_err = cudaDeviceSynchronize();
    const cudaError_t last_err = cudaGetLastError();
    const cudaError_t ce = sync_err != cudaSuccess ? sync_err : last_err;
    if (ce != cudaSuccess) {
        const bool sticky = (ce == cudaErrorIllegalAddress || ce == cudaErrorAssert ||
                             ce == cudaErrorLaunchFailure || ce == cudaErrorHardwareStackError ||
                             ce == cudaErrorIllegalInstruction || ce == cudaErrorMisalignedAddress ||
                             ce == cudaErrorDeviceUninitialized);
        if (ctx != nullptr && sticky) ctx->has_sticky_fault = 1u;
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "prepare_hot_unload CUDA error: %s", cudaGetErrorString(ce));
        }
        return sticky ? STRATA_RT_ERR_CUDA_STICKY : STRATA_RT_ERR_INIT_FAILED;
    }
    return STRATA_RT_OK;
}

const StrataRuntimeApi kRuntimeApi = {
    STRATA_RUNTIME_ABI_VERSION,
    &rt_build_id,
    &rt_run_session,
    &rt_prepare_hot_unload,
};

}  // namespace

extern "C" STRATA_RUNTIME_EXPORT const StrataRuntimeApi* strata_get_runtime_api(void) {
    return &kRuntimeApi;
}
