// include/strata/core/verify_bitplane_state.hpp - per-captured-graph bit-plane LM head state tracking (#10774).
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <cstring>
#include <map>
#include <vector>

namespace strata::core {

struct SoloBitplaneBank {
    static constexpr int kVarCount = 4;
    static constexpr int kMaxT =
        strata::kernels::kWindowMaxT > strata::kernels::kVerifyNarrowT
            ? strata::kernels::kWindowMaxT
            : 2 * strata::kernels::kWindowMaxT;

    bool exec[kVarCount][kMaxT + 1] = {};
    bool exec_nr[kVarCount][kMaxT + 1] = {};
    bool exec_tree[kVarCount][kMaxT + 1] = {};
    bool exec_tree_nr[kVarCount][kMaxT + 1] = {};

    void clear_non_tree() {
        std::memset(exec, 0, sizeof exec);
        std::memset(exec_nr, 0, sizeof exec_nr);
    }

    void clear_all() {
        clear_non_tree();
        std::memset(exec_tree, 0, sizeof exec_tree);
        std::memset(exec_tree_nr, 0, sizeof exec_tree_nr);
    }
};

class VerifyBitplaneState {
public:
    static constexpr int kVarCount = SoloBitplaneBank::kVarCount;
    static constexpr int kMaxT = SoloBitplaneBank::kMaxT;

    static bool valid_solo(int sel_long, int T) {
        return sel_long >= 0 && sel_long < kVarCount && T >= 0 && T <= kMaxT;
    }

    void set_solo(bool is_tree, bool ar_off, int sel_long, int T, bool used) {
        if (!valid_solo(sel_long, T)) return;
        slot_ref(current_, is_tree, ar_off, sel_long, T) = used;
    }

    bool get_solo(bool is_tree, bool ar_off, int sel_long, int T) const {
        if (!valid_solo(sel_long, T)) return false;
        return slot_val(current_, is_tree, ar_off, sel_long, T);
    }

    void clear_solo(bool is_tree, bool ar_off, int sel_long, int T) {
        set_solo(is_tree, ar_off, sel_long, T, false);
    }

    void set_batch(const std::vector<int>& key, bool used) {
        batch_[key] = used;
    }

    bool get_batch(const std::vector<int>& key) const {
        const auto it = batch_.find(key);
        return it != batch_.end() && it->second;
    }

    void erase_batch(const std::vector<int>& key) {
        batch_.erase(key);
    }

    void select_solo(bool is_tree, bool ar_off, int sel_long, int T) {
        active_bitplane_ = get_solo(is_tree, ar_off, sel_long, T);
        materialized_ = false;
    }

    void select_batch(const std::vector<int>& key) {
        active_bitplane_ = get_batch(key);
        materialized_ = false;
    }

    void select_explicit(bool used) {
        active_bitplane_ = used;
        materialized_ = false;
    }

    bool active_bitplane() const { return active_bitplane_; }
    bool needs_materialize() const { return active_bitplane_ && !materialized_; }
    void mark_materialized() { materialized_ = true; }

    void cyc_select(int from_visit, int to_visit) {
        if (from_visit == to_visit || to_visit < 0) return;
        const size_t need = static_cast<size_t>((from_visit > to_visit ? from_visit : to_visit) + 1);
        if (cyc_banks_.size() < need) cyc_banks_.resize(need);
        if (from_visit >= 0) {
            copy_non_tree(cyc_banks_[static_cast<size_t>(from_visit)], current_);
        }
        copy_non_tree(current_, cyc_banks_[static_cast<size_t>(to_visit)]);
    }

    void select_loop_bypass(bool bypass, bool cyclic, int cyc_loaded) {
        if (!cyclic) {
            SoloBitplaneBank tmp;
            copy_non_tree(tmp, current_);
            copy_non_tree(current_, bypass_bank_);
            copy_non_tree(bypass_bank_, tmp);
        } else if (bypass) {
            if (cyc_loaded >= 0) {
                if (cyc_banks_.size() <= static_cast<size_t>(cyc_loaded)) {
                    cyc_banks_.resize(static_cast<size_t>(cyc_loaded) + 1);
                }
                copy_non_tree(cyc_banks_[static_cast<size_t>(cyc_loaded)], current_);
            }
            copy_non_tree(current_, bypass_bank_);
        } else {
            copy_non_tree(bypass_bank_, current_);
            if (cyc_loaded >= 0 && static_cast<size_t>(cyc_loaded) < cyc_banks_.size()) {
                copy_non_tree(current_, cyc_banks_[static_cast<size_t>(cyc_loaded)]);
            } else {
                current_.clear_non_tree();
            }
        }
    }

    void drop_window_graphs() {
        current_.clear_non_tree();
        for (auto& b : cyc_banks_) b.clear_non_tree();
        bypass_bank_.clear_non_tree();
    }

    void reset() {
        current_.clear_all();
        cyc_banks_.clear();
        bypass_bank_.clear_all();
        batch_.clear();
        active_bitplane_ = false;
        materialized_ = false;
    }

private:
    static bool& slot_ref(SoloBitplaneBank& b, bool is_tree, bool ar_off, int sel_long, int T) {
        if (is_tree) return ar_off ? b.exec_tree_nr[sel_long][T] : b.exec_tree[sel_long][T];
        return ar_off ? b.exec_nr[sel_long][T] : b.exec[sel_long][T];
    }

    static bool slot_val(const SoloBitplaneBank& b, bool is_tree, bool ar_off, int sel_long, int T) {
        if (is_tree) return ar_off ? b.exec_tree_nr[sel_long][T] : b.exec_tree[sel_long][T];
        return ar_off ? b.exec_nr[sel_long][T] : b.exec[sel_long][T];
    }

    static void copy_non_tree(SoloBitplaneBank& dst, const SoloBitplaneBank& src) {
        std::memcpy(dst.exec, src.exec, sizeof dst.exec);
        std::memcpy(dst.exec_nr, src.exec_nr, sizeof dst.exec_nr);
    }

    SoloBitplaneBank current_;
    std::vector<SoloBitplaneBank> cyc_banks_;
    SoloBitplaneBank bypass_bank_;
    std::map<std::vector<int>, bool> batch_;
    bool active_bitplane_ = false;
    bool materialized_ = false;
};

}  // namespace strata::core
