#include "strata/spec/lookup_mask.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void check_exact_set(const strata::spec::LookupMask& m, int max_t, const std::vector<int>& expect, const char* label) {
    for (int t = 1; t <= max_t; ++t) {
        bool want = false;
        for (int e : expect) {
            if (e == t) { want = true; break; }
        }
        if (m.has(t) != want) {
            std::fprintf(stderr, "FAIL [%s]: t=%d got=%d want=%d\n", label, t, (int) m.has(t), (int) want);
            ++g_fail;
        }
    }
}

}  // namespace

int main() {
    using strata::spec::compute_lookup_size_mask;

    // Disabled lookup_max_t -> all bits on
    {
        auto m = compute_lookup_size_mask(0, 3, 12, "");
        check(m.has(1) && m.has(8) && m.has(16) && m.has(32) && m.has(64), "disabled returns all bits");
    }

    // max_t = 12 (default sm_89 W=auto): must include bucket 8
    {
        auto m = compute_lookup_size_mask(12, 3, 12, "");
        check_exact_set(m, 32, {1, 2, 3, 4, 5, 8, 12}, "max_t=12 mtp=3");
    }

    // max_t = 16: must include buckets 8 and 16
    {
        auto m = compute_lookup_size_mask(16, 3, 16, "");
        check_exact_set(m, 32, {1, 2, 3, 4, 5, 8, 16}, "max_t=16 mtp=3");
    }

    // max_t = 32: must include buckets 8, 16, and 32 (fixes T08 fup16 padding regression)
    {
        auto m = compute_lookup_size_mask(32, 3, 32, "");
        check_exact_set(m, 32, {1, 2, 3, 4, 5, 8, 16, 32}, "max_t=32 mtp=3");
    }

    // max_t = 20: boundary where bucket 16 turns on
    {
        auto m = compute_lookup_size_mask(20, 3, 20, "");
        check_exact_set(m, 32, {1, 2, 3, 4, 5, 8, 16, 20}, "max_t=20 mtp=3");
    }

    // Explicit --lookup-sizes overrides default buckets
    {
        auto m = compute_lookup_size_mask(32, 3, 32, "6,10,24");
        check_exact_set(m, 32, {1, 2, 3, 6, 10, 24}, "explicit lookup_sizes");
    }

    if (g_fail > 0) {
        std::fprintf(stderr, "lookup_size_mask_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("lookup_size_mask_test: ALL PASSED (6 cases: off, 12, 16, 20, 32, explicit)\n");
    return 0;
}
