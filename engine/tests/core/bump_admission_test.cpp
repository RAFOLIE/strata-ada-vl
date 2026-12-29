// tests/core/bump_admission_test.cpp - Unit tests for Layer 1 BumpPacker, AdmissionLedger, and SubstrateLayout.
#include "strata/core/admission_ledger.hpp"
#include "strata/core/bump_packer.hpp"
#include "strata/core/substrate_layout.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using strata::core::AdmissionLedger;
using strata::core::BumpMode;
using strata::core::BumpPacker;
using strata::core::CheckedMath;
using strata::core::SessionSubstrateView;
using strata::core::WeightSubstrateView;
using strata::core::compute_session_layout_hash;
using strata::core::compute_weight_layout_hash;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct Shape {
    uint64_t prefill_rows = 0;
    uint64_t verify_rows = 0;
    uint64_t hidden_dim = 0;
    uint64_t ffn_dim = 0;
    uint64_t vocab_dim = 0;
};

struct BoundPtrs {
    void* pf_hidden = nullptr;
    void* pf_ffn = nullptr;
    void* vf_hidden = nullptr;
    void* vf_logits = nullptr;
    void* vf_extra = nullptr;
};

void pack_workspace(BumpPacker& p, const Shape& s, BoundPtrs& out, bool inject_uncounted_verify = false) {
    {
        BumpPacker::SequentialPhaseScope pf_scope(p);
        out.pf_hidden = p.alloc("prefill_hidden", s.prefill_rows * s.hidden_dim, sizeof(float), 256);
        out.pf_ffn = p.alloc("prefill_ffn", s.prefill_rows * s.ffn_dim, sizeof(float), 256);
    }
    {
        BumpPacker::SequentialPhaseScope vf_scope(p);
        out.vf_hidden = p.alloc("verify_hidden", s.verify_rows * s.hidden_dim, sizeof(float), 256);
        out.vf_logits = p.alloc("verify_logits", s.verify_rows * s.vocab_dim, sizeof(float), 256);
        if (inject_uncounted_verify) {
            out.vf_extra = p.alloc("verify_uncounted_slack", 1024, sizeof(float), 256);
        }
    }
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

void test_checked_math() {
    uint64_t out = 0;
    CHECK(!CheckedMath::add_u64(std::numeric_limits<uint64_t>::max(), 1, out), "add_u64 overflow");
    CHECK(!CheckedMath::mul_u64(std::numeric_limits<uint64_t>::max() / 2 + 1, 2, out), "mul_u64 overflow");
    CHECK(!CheckedMath::align_up(100, 0, out), "align_up zero align");
    CHECK(!CheckedMath::align_up(100, 3, out), "align_up non-power-of-two");
    CHECK(!CheckedMath::align_up(std::numeric_limits<uint64_t>::max() - 10, 256, out), "align_up overflow");
    CHECK(CheckedMath::align_up(257, 256, out) && out == 512, "align_up 257->512");
}

void test_bump_packer_1024_shapes() {
    uint64_t rng = 0x1337C0DECAFEBABEull;
    uint8_t* const fake_base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(0x10000000ull));

    for (int i = 0; i < 1024; ++i) {
        Shape s{};
        s.prefill_rows = 64 + (splitmix64(rng) % 512);
        s.verify_rows = 1 + (splitmix64(rng) % 16);
        s.hidden_dim = 256 + (splitmix64(rng) % 8) * 128;
        s.ffn_dim = 512 + (splitmix64(rng) % 16) * 256;
        s.vocab_dim = 1024 + (splitmix64(rng) % 8) * 1024;

        BumpPacker count_p(BumpMode::Count);
        BoundPtrs count_out{};
        pack_workspace(count_p, s, count_out, false);
        CHECK(!count_p.failed() && count_p.finalize(), "Count mode must succeed");
        CHECK(count_p.current_cursor() == 0, "SequentialPhaseScope must restore cursor to 0");

        // Verify sequential reuse takes max(phase_A, phase_B), not sum.
        uint64_t phase_a_end = count_p.records()[1].offset + count_p.records()[1].bytes;
        uint64_t phase_b_end = count_p.records()[3].offset + count_p.records()[3].bytes;
        uint64_t expected_peak = phase_a_end > phase_b_end ? phase_a_end : phase_b_end;
        CHECK(count_p.peak_bytes() == expected_peak, "peak must equal max(prefill, verify)");

        // Exact-cap Bind with lockstep expected_plan must succeed and match every offset.
        BumpPacker bind_p(BumpMode::Bind, fake_base, count_p.peak_bytes(), &count_p);
        BoundPtrs bind_out{};
        pack_workspace(bind_p, s, bind_out, false);
        CHECK(!bind_p.failed() && bind_p.finalize(), "Exact-cap lockstep Bind must succeed");
        CHECK(bind_p.peak_bytes() == count_p.peak_bytes(), "Bind peak must equal Count peak");
        CHECK(bind_out.pf_hidden == fake_base + count_p.records()[0].offset, "pf_hidden offset match");
        CHECK(bind_out.vf_hidden == fake_base + count_p.records()[2].offset, "vf_hidden offset match");

        // 1-byte short negative control must fail cleanly.
        BumpPacker short_p(BumpMode::Bind, fake_base, count_p.peak_bytes() - 1, &count_p);
        BoundPtrs short_out{};
        pack_workspace(short_p, s, short_out, false);
        CHECK(short_p.failed() && !short_p.finalize(), "1-byte short Bind must fail");
    }
}

void test_l1_01b_uncounted_smaller_phase_blocked() {
    // Prefill is much larger than Verify, so an extra 4 KiB buffer in Verify fits inside peak_bytes,
    // yet must be caught by Count/Bind lockstep verification (L1-01b).
    Shape s{};
    s.prefill_rows = 2048;
    s.verify_rows = 4;
    s.hidden_dim = 1024;
    s.ffn_dim = 4096;
    s.vocab_dim = 4096;

    BumpPacker count_p(BumpMode::Count);
    BoundPtrs count_out{};
    pack_workspace(count_p, s, count_out, false);
    CHECK(!count_p.failed() && count_p.finalize(), "L1-01b Count must succeed");

    uint8_t* const fake_base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(0x20000000ull));
    BumpPacker bad_bind(BumpMode::Bind, fake_base, count_p.peak_bytes(), &count_p);
    BoundPtrs bad_out{};
    pack_workspace(bad_bind, s, bad_out, /*inject_uncounted_verify=*/true);
    CHECK(bad_bind.failed() && !bad_bind.finalize(), "L1-01b uncounted Verify allocation must be rejected");
}

void test_admission_ledger() {
    constexpr uint64_t MiB = 1024ull * 1024ull;

    // 10 free + 15 completed return, floor 20 => 5 MiB admitted ok, 6 MiB rejected.
    {
        AdmissionLedger ledger(20 * MiB, 100 * MiB);
        ledger.observe_snapshot(10 * MiB, 0);
        // Pretend we previously owned 15 MiB and fenced-released it.
        AdmissionLedger l2(20 * MiB, 100 * MiB);
        l2.observe_snapshot(50 * MiB, 0);
        CHECK(l2.acquire(15 * MiB), "initial acquire 15 MiB");
        l2.observe_snapshot(10 * MiB, 15 * MiB);
        l2.release_fenced(15 * MiB);
        CHECK(l2.can_admit(5 * MiB), "10 free + 15 return - 20 floor = 5 MiB must admit");
        CHECK(!l2.can_admit(6 * MiB), "6 MiB must fail floor inequality");
        CHECK(l2.max_reversible_fill_slots(1 * MiB) == 5, "max reversible fill slots == 5");
    }

    // L1-02: 48 + 32 > 64 process ownership cap breach masked by external process freeing 32 MiB.
    {
        AdmissionLedger ledger(16 * MiB, 64 * MiB);
        ledger.observe_snapshot(100 * MiB, 48 * MiB);
        // External process frees 32 MiB while our opaque CUDA Graph capture allocates 32 MiB:
        // Global free stays flat at 100 MiB (>= 16 MiB floor), but scoped process used jumps 48 -> 80 MiB (> 64 MiB cap).
        CHECK(!ledger.verify_after_opaque_fenced(100 * MiB, 80 * MiB),
              "L1-02: 48+32>64 must be rejected even when global free stays flat");
        CHECK(ledger.verify_after_opaque_fenced(100 * MiB, 64 * MiB),
              "exact 64 MiB cap with 100 MiB free must pass");
        CHECK(!ledger.verify_after_opaque_fenced(15 * MiB, 48 * MiB),
              "below global floor must fail even under ownership cap");
    }
}

void test_substrate_layout_hashes() {
    WeightSubstrateView w1{};
    w1.d_dense_bytes = 3650000000ull;
    w1.n_layers = 40;
    w1.n_experts_per_layer = 256;
    w1.n_embd = 2048;
    w1.n_vocab = 248320;
    w1.expert_topk = 8;
    w1.kv_mode = 1;

    WeightSubstrateView w2 = w1;
    CHECK(compute_weight_layout_hash(w1) == compute_weight_layout_hash(w2), "identical weight view hash");
    w2.kv_mode = 0;
    CHECK(compute_weight_layout_hash(w1) != compute_weight_layout_hash(w2), "kv_mode change must change hash");

    SessionSubstrateView s1{};
    s1.d_main_session_bytes = 600ull << 20;
    s1.main_max_cells = 1048576;
    s1.sgf_preset = 2;
    s1.n_batch_slots = 8;
    s1.batch_max_cells = 16384;

    SessionSubstrateView s2 = s1;
    CHECK(compute_session_layout_hash(s1) == compute_session_layout_hash(s2), "identical session view hash");
    s2.n_batch_slots = 4;
    CHECK(compute_session_layout_hash(s1) != compute_session_layout_hash(s2), "batch slot change must change hash");
}

}  // namespace

int main() {
    test_checked_math();
    test_bump_packer_1024_shapes();
    test_l1_01b_uncounted_smaller_phase_blocked();
    test_admission_ledger();
    test_substrate_layout_hashes();
    std::printf("bump_admission_test: PASS (1024 lockstep shapes + L1-01b + L1-02 + layout hashes)\n");
    return 0;
}
