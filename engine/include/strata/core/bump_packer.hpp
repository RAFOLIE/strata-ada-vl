// include/strata/core/bump_packer.hpp - Layer 1 single-source lockstep BumpPacker.
//
// Guarantees zero divergence between workspace size estimation (BumpMode::Count) and
// actual device arena binding (BumpMode::Bind), including sequential phase reuse
// (max(phase_A, phase_B)) and L1-01b lockstep offset/extent verification so uncounted
// allocations inside a smaller sequential phase cannot hide in a larger phase's slack.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace strata::core {

enum class BumpMode {
    Count,
    Bind,
};

struct CheckedMath {
    static bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
        if (a > std::numeric_limits<uint64_t>::max() - b) return false;
        out = a + b;
        return true;
    }

    static bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
        out = a * b;
        return true;
    }

    static bool align_up(uint64_t val, uint64_t align, uint64_t& out) {
        if (align == 0 || (align & (align - 1)) != 0) return false;
        const uint64_t mask = align - 1;
        if (val > std::numeric_limits<uint64_t>::max() - mask) return false;
        out = (val + mask) & ~mask;
        return true;
    }
};

struct BumpAllocationRecord {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t align = 0;
};

class BumpPacker {
public:
    explicit BumpPacker(BumpMode mode, uint8_t* base = nullptr, uint64_t cap_bytes = 0,
                        const BumpPacker* expected_plan = nullptr)
        : mode_(mode), base_(base), cap_(cap_bytes), expected_(expected_plan) {}

    void* alloc(const char* name, uint64_t count, uint64_t elem_bytes, uint64_t align = 256) {
        const char* label = name != nullptr ? name : "<unnamed>";
        uint64_t bytes = 0;
        if (!CheckedMath::mul_u64(count, elem_bytes, bytes)) {
            failed_ = true;
            err_ = std::string("overflow multiplying count*elem_bytes for ") + label;
            return nullptr;
        }
        uint64_t aligned_off = 0;
        if (!CheckedMath::align_up(cursor_, align, aligned_off)) {
            failed_ = true;
            err_ = std::string("invalid alignment or overflow for ") + label;
            return nullptr;
        }
        uint64_t next_cur = 0;
        if (!CheckedMath::add_u64(aligned_off, bytes, next_cur)) {
            failed_ = true;
            err_ = std::string("cursor overflow adding extent for ") + label;
            return nullptr;
        }
        if (mode_ == BumpMode::Bind && next_cur > cap_) {
            failed_ = true;
            err_ = std::string("bounded arena overflow at ") + label + " (need " +
                   std::to_string(next_cur) + ", cap " + std::to_string(cap_) + ")";
            return nullptr;
        }
        if (mode_ == BumpMode::Bind && expected_ != nullptr) {
            const size_t idx = records_.size();
            if (idx >= expected_->records_.size()) {
                failed_ = true;
                err_ = std::string("uncounted extra allocation in Bind mode: ") + label;
                return nullptr;
            }
            const BumpAllocationRecord& exp = expected_->records_[idx];
            if (exp.offset != aligned_off || exp.bytes != bytes || exp.align != align) {
                failed_ = true;
                err_ = std::string("Count/Bind lockstep cursor drift at ") + label;
                return nullptr;
            }
        }
        cursor_ = next_cur;
        if (cursor_ > peak_) peak_ = cursor_;
        records_.push_back(BumpAllocationRecord{label, aligned_off, bytes, align});
        if (mode_ == BumpMode::Bind) {
            return base_ + aligned_off;
        }
        return nullptr;
    }

    template <typename T>
    T* alloc_typed(const char* name, uint64_t count, uint64_t align = 256) {
        return static_cast<T*>(alloc(name, count, sizeof(T), align));
    }

    bool finalize() {
        if (failed_) return false;
        if (mode_ == BumpMode::Bind && expected_ != nullptr &&
            records_.size() != expected_->records_.size()) {
            failed_ = true;
            err_ = "Bind mode omitted allocations declared in Count plan";
            return false;
        }
        return true;
    }

    class SequentialPhaseScope {
    public:
        explicit SequentialPhaseScope(BumpPacker& p) : p_(p), saved_(p.cursor_) {}
        ~SequentialPhaseScope() { p_.cursor_ = saved_; }
        SequentialPhaseScope(const SequentialPhaseScope&) = delete;
        SequentialPhaseScope& operator=(const SequentialPhaseScope&) = delete;

    private:
        BumpPacker& p_;
        uint64_t saved_;
    };

    bool failed() const { return failed_; }
    const std::string& error() const { return err_; }
    uint64_t peak_bytes() const { return peak_; }
    uint64_t current_cursor() const { return cursor_; }
    const std::vector<BumpAllocationRecord>& records() const { return records_; }

private:
    BumpMode mode_;
    uint8_t* base_ = nullptr;
    uint64_t cap_ = 0;
    const BumpPacker* expected_ = nullptr;
    uint64_t cursor_ = 0;
    uint64_t peak_ = 0;
    bool failed_ = false;
    std::string err_;
    std::vector<BumpAllocationRecord> records_;
};

}  // namespace strata::core
