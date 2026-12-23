#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::spec {

struct LookupMask {
    uint64_t lo = 0;
    uint64_t hi = 0;
    void set(int t) {
        if (t >= 1 && t < 64) lo |= 1ull << t;
        else if (t >= 64 && t < 128) hi |= 1ull << (t - 64);
    }
    bool has(int t) const {
        if (t < 1 || t >= 128) return false;
        return t < 64 ? (((lo >> t) & 1ull) != 0) : (((hi >> (t - 64)) & 1ull) != 0);
    }
};

inline LookupMask compute_lookup_size_mask(int lookup_max_t, int mtp_max_t, int spec,
                                           const std::string& lookup_sizes) {
    if (lookup_max_t <= 0) return {~0ull, ~0ull};
    const int s_mtp = mtp_max_t > 0 ? std::min(mtp_max_t, spec) : spec;
    LookupMask m;
    for (int t = 1; t <= s_mtp && t < 128; ++t) m.set(t);
    if (lookup_sizes.empty()) {
        for (int t : {s_mtp + 1, s_mtp + 2, spec})
            if (t <= spec && t < 128) m.set(t);
        if (lookup_max_t >= 12 && 8 <= lookup_max_t && 8 <= spec) m.set(8);
        if (lookup_max_t >= 20 && 16 <= lookup_max_t && 16 <= spec) m.set(16);
    } else {
        size_t at = 0;
        while (at < lookup_sizes.size()) {
            const int t = std::atoi(lookup_sizes.c_str() + at);
            if (t >= 2 && t <= spec && t < 128) m.set(t);
            const size_t c = lookup_sizes.find(',', at);
            if (c == std::string::npos) break;
            at = c + 1;
        }
    }
    return m;
}

}  // namespace strata::spec
