#include "strata/core/verify_bitplane_state.hpp"

#include <cstdio>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

}  // namespace

int main() {
    using strata::core::VerifyBitplaneState;

    // 1. Solo ar_off (doorbell / shrink) vs ar_on isolation and sel_long/tree isolation
    {
        VerifyBitplaneState st;
        st.set_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, /*T=*/4, true);
        st.set_solo(/*is_tree=*/false, /*ar_off=*/true, /*sel_long=*/0, /*T=*/4, false);
        st.set_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/2, /*T=*/4, false);
        st.set_solo(/*is_tree=*/true, /*ar_off=*/false, /*sel_long=*/0, /*T=*/4, true);

        st.select_solo(false, false, 0, 4);
        check(st.needs_materialize(), "solo greedy bitplane graph should require materialization");
        st.mark_materialized();
        check(!st.needs_materialize(), "mark_materialized clears needs_materialize until next launch");

        st.select_solo(false, true, 0, 4);
        check(!st.needs_materialize(), "non-resident graph without bitplane must stay isolated from ar_on");

        st.select_solo(false, false, 2, 4);
        check(!st.needs_materialize(), "full-head sel_long=2 graph must stay isolated from sel_long=0");

        st.select_solo(true, false, 0, 4);
        check(st.needs_materialize(), "tree graph bitplane flag tracked independently");

        st.select_solo(false, false, 0, 4);
        check(st.needs_materialize(), "re-launching solo bitplane graph resets materialized flag");
    }

    // 2. Interleaved solo SGF graph + batch 8-slot graphs
    {
        VerifyBitplaneState st;
        const std::vector<int> k_batch_2 = {0, 0, 1, 0};
        const std::vector<int> k_batch_8 = {0, 0, 1, 2, 3, 4, 5, 6, 7, 1};

        st.set_solo(false, false, 0, 5, true);
        st.set_batch(k_batch_2, false);
        st.set_batch(k_batch_8, false);

        st.select_solo(false, false, 0, 5);
        check(st.needs_materialize(), "solo T=5 bitplane active");

        st.select_batch(k_batch_8);
        check(!st.needs_materialize(), "batch 8-slot graph must not inherit solo bitplane flag");

        st.select_solo(false, false, 0, 5);
        check(st.needs_materialize(), "returning to solo T=5 restores bitplane flag");

        st.erase_batch(k_batch_8);
        st.select_batch(k_batch_8);
        check(!st.needs_materialize(), "evicted batch key defaults to false");
    }

    // 3. Cyclic visit switching, bypass bank, and drop_window_graphs
    {
        VerifyBitplaneState st;
        st.set_solo(false, false, 0, 1, true);
        st.cyc_select(0, 1);
        check(!st.get_solo(false, false, 0, 1), "visit 1 starts clean");
        st.set_solo(false, false, 0, 1, false);
        st.cyc_select(1, 0);
        check(st.get_solo(false, false, 0, 1), "visit 0 retains its bitplane flag");

        st.select_loop_bypass(true, /*cyclic=*/true, /*cyc_loaded=*/0);
        check(!st.get_solo(false, false, 0, 1), "bypass bank starts clean");
        st.set_solo(false, false, 0, 1, true);
        st.select_loop_bypass(false, /*cyclic=*/true, /*cyc_loaded=*/0);
        check(st.get_solo(false, false, 0, 1), "restoring visit 0 preserves flag");

        st.set_solo(true, false, 0, 4, true);
        st.drop_window_graphs();
        check(!st.get_solo(false, false, 0, 1), "drop_window_graphs clears non-tree graphs");
        check(st.get_solo(true, false, 0, 4), "drop_window_graphs preserves tree graphs");
    }

    std::printf("verify_bitplane_state_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
