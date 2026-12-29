#include "strata/core/lm_stage_plan.hpp"

#include <algorithm>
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

void simulate_ring(int stage_n, int max_grp_exps, int n_exps, int resident_period) {
    const int max_staged = strata::core::lm_max_grp_staged(max_grp_exps, stage_n);
    const int lookahead = strata::core::lm_lookahead(true, stage_n, max_staged);
    check(max_staged >= 1 && max_staged <= std::max(1, stage_n / 2), "max_grp_staged bounded by stage_n / 2");
    check(lookahead >= 0 && lookahead + max_staged < stage_n, "lookahead + max_staged strictly less than stage_n");

    auto is_resident = [&](int e) { return resident_period > 0 && (e % resident_period) == 0; };

    struct Grp {
        int u0 = 0;
        int u1 = 0;
    };
    std::vector<Grp> grps;
    for (int u = 0; u < n_exps;) {
        Grp gp{u, u};
        int n_staged = 0;
        while (u < n_exps && (u - gp.u0) < max_grp_exps) {
            const bool non_res = !is_resident(u);
            if (non_res && n_staged >= max_staged && u > gp.u0) break;
            if (non_res) ++n_staged;
            ++u;
        }
        gp.u1 = u;
        check(n_staged <= max_staged, "group non-resident count must not exceed max_grp_staged");
        grps.push_back(gp);
    }

    std::vector<int> stage_of((size_t) n_exps, -1);
    std::vector<int> slot_owner((size_t) stage_n, -1);
    int stage_next = 0;
    int staged = 0;

    for (const Grp& gp : grps) {
        for (int u = gp.u0; u < gp.u1; ++u) {
            while (staged < n_exps && staged <= u + lookahead &&
                   (staged < gp.u1 || is_resident(staged))) {
                if (!is_resident(staged)) {
                    const int sl = stage_next;
                    stage_next = (stage_next + 1) % stage_n;
                    check(slot_owner[(size_t) sl] == -1, "staging ring overwrote an in-use slot");
                    slot_owner[(size_t) sl] = staged;
                    stage_of[(size_t) staged] = sl;
                }
                ++staged;
            }
            if (!is_resident(u)) {
                check(stage_of[(size_t) u] >= 0 && stage_of[(size_t) u] < stage_n,
                      "non-resident expert has valid ring slot");
                check(slot_owner[(size_t) stage_of[(size_t) u]] == u,
                      "staged slot still belongs to active expert until group release");
            }
        }
        // Group completes: release all staged slots used by this group.
        for (int u = gp.u0; u < gp.u1; ++u) {
            if (stage_of[(size_t) u] >= 0) {
                check(slot_owner[(size_t) stage_of[(size_t) u]] == u, "slot intact at group release");
                slot_owner[(size_t) stage_of[(size_t) u]] = -1;
            }
        }
    }
}

}  // namespace

int main() {
    check(strata::core::lm_max_grp_staged(16, 20) == 10, "STAGE_GRP=20 caps at 10");
    check(strata::core::lm_max_grp_staged(16, 32) == 16, "STAGE_GRP=32 allows full 16");
    check(strata::core::lm_max_grp_staged(16, 4) == 2, "small ring caps at half");
    check(strata::core::lm_max_grp_staged(16, 1) == 1, "degenerate ring floor is 1");
    check(strata::core::lm_lookahead(true, 20, 10) == 9, "lookahead for 20/10 is 9");
    check(strata::core::lm_lookahead(false, 4, 2) == 3, "non-group lookahead is stage_n - 1");

    // Exhaustive simulation over ring depths and non-resident ratios (100% non-resident, 80%, 50%, 25%).
    for (int stage_n : {4, 8, 16, 20, 24, 32}) {
        for (int res_period : {0, 2, 3, 5, 11}) {
            simulate_ring(stage_n, 16, 96, res_period);
        }
    }

    std::printf("lm_stage_plan_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
