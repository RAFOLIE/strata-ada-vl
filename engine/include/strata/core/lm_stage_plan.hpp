// include/strata/core/lm_stage_plan.hpp - Layer-Major prefill staging ring group cap & lookahead (#10724/#10780).
#pragma once

namespace strata::core {

/// Maximum number of distinct non-resident (staged) experts allowed inside a single grouped-MMQ / fused group,
/// bounded by half the staging ring depth so double-buffered prefetch never overwrites in-flight slots.
inline constexpr int lm_max_grp_staged(int max_grp_exps, int stage_n) {
    const int half = stage_n / 2;
    const int cap = half > 1 ? half : 1;
    return max_grp_exps < cap ? max_grp_exps : cap;
}

/// Safe staging lookahead (in experts ahead of current u) for Layer-Major prefill.
inline constexpr int lm_lookahead(bool need_grp, int stage_n, int max_grp_staged) {
    if (!need_grp) return stage_n > 1 ? stage_n - 1 : 0;
    const int rem = stage_n - max_grp_staged - 1;
    return rem > 0 ? rem : 0;
}

}  // namespace strata::core
