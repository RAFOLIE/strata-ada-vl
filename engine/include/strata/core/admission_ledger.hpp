// include/strata/core/admission_ledger.hpp - Layer 1 two-inequality VRAM AdmissionLedger.
//
// Enforces both global device headroom and per-process/scoped ownership limits:
//   1) observed_free + completed_returns >= floor + new_charges + other_pending + x
//   2) max(owned_now, scoped_process_used) + other_pending + x <= ownership_cap
// Separates scoped process bytes from global device free memory so external VRAM releases
// never mask an internal opaque driver/CUDA Graph allocation that breaches ownership_cap.
#pragma once

#include "strata/core/bump_packer.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::core {

class AdmissionLedger {
public:
    AdmissionLedger(uint64_t floor_bytes, uint64_t ownership_cap_bytes)
        : floor_(floor_bytes), ownership_cap_(ownership_cap_bytes) {}

    void observe_snapshot(uint64_t observed_device_free, uint64_t scoped_process_used) {
        observed_free_ = observed_device_free;
        scoped_process_used_ = scoped_process_used;
        new_charges_ = 0;
        completed_returns_ = 0;
    }

    bool can_admit(uint64_t x, uint64_t other_pending = 0) const {
        uint64_t lhs_free = 0;
        if (!CheckedMath::add_u64(observed_free_, completed_returns_, lhs_free)) return false;

        uint64_t tmp = 0;
        uint64_t rhs_need = 0;
        if (!CheckedMath::add_u64(floor_, new_charges_, tmp)) return false;
        if (!CheckedMath::add_u64(tmp, other_pending, rhs_need)) return false;
        if (!CheckedMath::add_u64(rhs_need, x, rhs_need)) return false;
        if (lhs_free < rhs_need) return false;

        const uint64_t owned_base = std::max(owned_now_, scoped_process_used_);
        uint64_t lhs_own = 0;
        if (!CheckedMath::add_u64(owned_base, other_pending, tmp)) return false;
        if (!CheckedMath::add_u64(tmp, x, lhs_own)) return false;
        if (lhs_own > ownership_cap_) return false;

        return true;
    }

    bool acquire(uint64_t x) {
        if (!can_admit(x)) return false;
        new_charges_ += x;
        owned_now_ += x;
        return true;
    }

    void release_fenced(uint64_t x) {
        const uint64_t rel = std::min(x, owned_now_);
        owned_now_ -= rel;
        completed_returns_ += rel;
    }

    bool verify_after_opaque_fenced(uint64_t resampled_free, uint64_t resampled_scoped_process_used) {
        observe_snapshot(resampled_free, resampled_scoped_process_used);
        if (resampled_free < floor_) return false;
        if (std::max(owned_now_, resampled_scoped_process_used) > ownership_cap_) return false;
        return true;
    }

    uint64_t max_reversible_fill_slots(uint64_t slot_stride_bytes) const {
        if (slot_stride_bytes == 0) return 0;
        uint64_t lhs_free = 0;
        uint64_t used_side = 0;
        if (!CheckedMath::add_u64(observed_free_, completed_returns_, lhs_free)) return 0;
        if (!CheckedMath::add_u64(floor_, new_charges_, used_side)) return 0;
        if (lhs_free <= used_side) return 0;
        const uint64_t by_free = (lhs_free - used_side) / slot_stride_bytes;

        const uint64_t owned_base = std::max(owned_now_, scoped_process_used_);
        if (ownership_cap_ <= owned_base) return 0;
        const uint64_t by_cap = (ownership_cap_ - owned_base) / slot_stride_bytes;
        return std::min(by_free, by_cap);
    }

    uint64_t owned_now() const { return owned_now_; }
    uint64_t observed_free() const { return observed_free_; }
    uint64_t scoped_process_used() const { return scoped_process_used_; }
    uint64_t floor_bytes() const { return floor_; }
    uint64_t ownership_cap() const { return ownership_cap_; }

private:
    uint64_t floor_ = 0;
    uint64_t ownership_cap_ = 0;
    uint64_t observed_free_ = 0;
    uint64_t scoped_process_used_ = 0;
    uint64_t owned_now_ = 0;
    uint64_t new_charges_ = 0;
    uint64_t completed_returns_ = 0;
};

}  // namespace strata::core
