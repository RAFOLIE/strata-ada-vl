#include "strata/core/sgf_orbital.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using strata::core::OrbitalConfig;
using strata::core::OrbitalStats;
using strata::core::RehydrationPlan;
using strata::core::RehydrationQuery;
using strata::core::RehydrationSpan;
using strata::core::SgfOrbitalMemory;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                    \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

// Simple deterministic reversible word/UTF-8 piece tokenizer for whitebox tests.
class TestTokenizer {
public:
    TestTokenizer() {
        // Reserve special chat markers
        im_start_id = intern("<|im_start|>");
        im_end_id = intern("<|im_end|>");
        eos_id = intern("<|endoftext|>");
    }

    int32_t intern(std::string_view piece) {
        std::string s(piece);
        auto it = str_to_id_.find(s);
        if (it != str_to_id_.end()) return it->second;
        const int32_t id = static_cast<int32_t>(id_to_str_.size());
        id_to_str_.push_back(s);
        str_to_id_.emplace(std::move(s), id);
        return id;
    }

    std::vector<int32_t> encode(std::string_view text) {
        std::vector<int32_t> out;
        size_t i = 0;
        while (i < text.size()) {
            // Check special chat tokens
            if (text.substr(i).starts_with("<|im_start|>")) {
                out.push_back(im_start_id);
                i += 12;
                continue;
            }
            if (text.substr(i).starts_with("<|im_end|>")) {
                out.push_back(im_end_id);
                i += 10;
                continue;
            }
            if (text.substr(i).starts_with("<|endoftext|>")) {
                out.push_back(eos_id);
                i += 13;
                continue;
            }

            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (c >= 0x80u) {
                // One UTF-8 character per token (realistic for CJK)
                size_t len = 1;
                if ((c & 0xE0u) == 0xC0u) len = 2;
                else if ((c & 0xF0u) == 0xE0u) len = 3;
                else if ((c & 0xF8u) == 0xF0u) len = 4;
                len = std::min(len, text.size() - i);
                out.push_back(intern(text.substr(i, len)));
                i += len;
                continue;
            }
            if (c == '\n') {
                out.push_back(intern("\n"));
                ++i;
                continue;
            }
            // Group optional leading space + word/symbol chunk
            size_t st = i;
            if (c == ' ') ++i;
            if (i < text.size()) {
                const unsigned char ch = static_cast<unsigned char>(text[i]);
                if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_') {
                    while (i < text.size()) {
                        const unsigned char k = static_cast<unsigned char>(text[i]);
                        if ((k >= 'A' && k <= 'Z') || (k >= 'a' && k <= 'z') || (k >= '0' && k <= '9') || k == '_') {
                            ++i;
                        } else {
                            break;
                        }
                    }
                } else if (ch != '\n' && ch < 0x80u) {
                    ++i;
                }
            }
            if (i == st) ++i;
            out.push_back(intern(text.substr(st, i - st)));
        }
        return out;
    }

    std::string decode(const int32_t* ids, size_t n) const {
        std::string out;
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] >= 0 && static_cast<size_t>(ids[i]) < id_to_str_.size()) {
                out.append(id_to_str_[static_cast<size_t>(ids[i])]);
            }
        }
        return out;
    }

    const std::vector<std::string>& vocab() const { return id_to_str_; }

    int32_t im_start_id = 0;
    int32_t im_end_id = 1;
    int32_t eos_id = 2;

private:
    std::vector<std::string> id_to_str_;
    std::unordered_map<std::string, int32_t> str_to_id_;
};

std::string plan_text(const TestTokenizer& tok, const RehydrationPlan& plan) {
    std::string all;
    for (const auto& sp : plan.spans) {
        all.append(tok.decode(sp.record_tokens.data(), sp.record_tokens.size()));
        all.push_back('\n');
    }
    return all;
}

void verify_exact_token_slices(const std::vector<int32_t>& corpus,
                               const RehydrationPlan& plan,
                               int32_t max_recalled_tokens,
                               int64_t anchor_end,
                               int64_t window_start) {
    int32_t sum_rec = 0;
    int32_t sum_pre = 0;
    for (const auto& sp : plan.spans) {
        CHECK(sp.orig_pos >= anchor_end);
        CHECK(sp.orig_end_pos <= window_start);
        CHECK(sp.orig_end_pos == sp.orig_pos + static_cast<int64_t>(sp.record_tokens.size()));
        CHECK(sp.orig_pos >= 0 && sp.orig_end_pos <= static_cast<int64_t>(corpus.size()));
        for (size_t i = 0; i < sp.record_tokens.size(); ++i) {
            CHECK(sp.record_tokens[i] == corpus[static_cast<size_t>(sp.orig_pos) + i]);
        }
        CHECK(sp.prefix_orig_pos == sp.orig_pos - static_cast<int64_t>(sp.prefix_tokens.size()));
        CHECK(sp.prefix_orig_pos >= 0);
        for (size_t i = 0; i < sp.prefix_tokens.size(); ++i) {
            CHECK(sp.prefix_tokens[i] == corpus[static_cast<size_t>(sp.prefix_orig_pos) + i]);
        }
        sum_rec += static_cast<int32_t>(sp.record_tokens.size());
        sum_pre += static_cast<int32_t>(sp.prefix_tokens.size());
    }
    CHECK(sum_rec == plan.total_record_tokens);
    CHECK(sum_pre == plan.total_prefix_tokens);
    CHECK(plan.total_record_tokens <= max_recalled_tokens);
}

// -----------------------------------------------------------------------------
// Test 1: 1M-token synthetic haystack (single-needle, multi-key, multi-value,
//         multi-query, EN + ZH) -> 100% recall in < 5 ms!
// -----------------------------------------------------------------------------
void test_1m_haystack_ruler() {
    std::printf("[Test 1] 1M-token synthetic haystack (EN + ZH, single/multi-key/multi-value/multi-query)...\n");
    TestTokenizer tok;

    // Diverse filler paragraphs (realistic prose + benign log/code boilerplate)
    const std::vector<std::string> fillers = {
        "The autumn wind moved quietly across the valley while distant clouds drifted past the ridge.\n",
        "Engineers reviewed routine telemetry metrics from the morning batch without noticing anomalies.\n",
        "Standard background processing continued smoothly across all worker queues during the afternoon.\n",
        "Every chapter of the manual explains general guidelines for archival storage and routine audits.\n",
        "\xE4\xBB\x8A\xE5\xA4\xA9\xE7\x9A\x84\xE5\xB8\xB8\xE8\xA7\x84\xE6\x97\xA5\xE5\xBF\x97\xE6\x98\xBE\xE7\xA4\xBA\xE7\xB3\xBB\xE7\xBB\x9F\xE8\xBF\x90\xE8\xA1\x8C\xE5\xB9\xB3\xE7\xA8\xB3\xEF\xBC\x8C\xE6\xB2\xA1\xE6\x9C\x89\xE5\x8F\x91\xE7\x94\x9F\xE6\x98\x8E\xE6\x98\xBE\xE6\xB3\xA2\xE5\x8A\xA8\xE3\x80\x82\n",  // 今天的常规日志显示系统运行平稳，没有发生明显波动。
    };
    std::vector<std::vector<int32_t>> filler_toks;
    for (const auto& s : fillers) filler_toks.push_back(tok.encode(s));

    struct Needle {
        size_t target_pos;
        std::string text;
        bool planted = false;
    };
    std::vector<Needle> needles = {
        {155000, "\nNote: The secret launch passkey for project Nebula is K9X-47128.\n"},
        {210000, "\nOne of the special magic numbers for sapphire-fox is: 19234.\n"},
        {280000, "\nThe magic number for emerald-falcon is 41829.\n"},
        {390000, "\nThe magic number for crimson-otter is 99210.\n"},
        {525000, "\n\xE9\x87\x8D\xE8\xA6\x81\xE5\xA4\x87\xE5\xBF\x98\xEF\xBC\x9A\xE6\x98\x9F\xE6\xB2\xB3\xE8\xAE\xA1\xE5\x88\x92\xE7\x9A\x84\xE5\x86\x85\xE9\x83\xA8\xE5\xAF\x86\xE9\x92\xA5\xE4\xB8\xBA ZH-994817\xEF\xBC\x8C\xE8\xAF\xB7\xE5\xA6\xA5\xE5\x96\x84\xE4\xBF\x9D\xE5\xAD\x98\xE3\x80\x82\n"},  // 重要备忘：星河计划的内部密钥为 ZH-994817，请妥善保存。
        {560000, "\nOne of the special magic numbers for sapphire-fox is: 48219.\n"},
        {640000, "\nThe magic number for cobalt-lynx is 55103.\n"},
        {750000, "\nThe magic number for amber-wolf is 77341.\n"},
        {825000, "\nOne of the special magic numbers for sapphire-fox is: 77105.\n"},
        {890000, "\nThe magic number for silver-crane is 60492.\n"},
    };
    std::vector<std::vector<int32_t>> needle_toks;
    for (const auto& nd : needles) needle_toks.push_back(tok.encode(nd.text));

    constexpr size_t kTargetTokens = 1048576;
    std::vector<int32_t> corpus;
    corpus.reserve(kTargetTokens + 256);

    size_t fidx = 0;
    size_t next_nd = 0;
    while (corpus.size() < kTargetTokens) {
        if (next_nd < needles.size() && corpus.size() >= needles[next_nd].target_pos) {
            const auto& nt = needle_toks[next_nd];
            corpus.insert(corpus.end(), nt.begin(), nt.end());
            needles[next_nd].planted = true;
            ++next_nd;
        } else {
            const auto& ft = filler_toks[fidx % filler_toks.size()];
            corpus.insert(corpus.end(), ft.begin(), ft.end());
            ++fidx;
        }
    }
    corpus.resize(kTargetTokens);
    for (const auto& nd : needles) CHECK(nd.planted);

    OrbitalConfig cfg;
    cfg.budget_bytes = 64ULL << 20;
    SgfOrbitalMemory mem(cfg);
    mem.set_vocab(tok.vocab(), false);

    // Ingest 1M tokens in realistic 64K chunks (just like chunked prefill!)
    const auto t_ing0 = std::chrono::steady_clock::now();
    constexpr size_t kChunk = 65536;
    for (size_t pos = 0; pos < corpus.size(); pos += kChunk) {
        const size_t n = std::min(kChunk, corpus.size() - pos);
        mem.ingest_tokens(corpus.data() + pos, n, static_cast<int64_t>(pos), 0);
    }
    const double ing_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ing0).count();
    const OrbitalStats st = mem.stats();
    CHECK(st.bytes_used <= cfg.budget_bytes);
    CHECK(st.total_ingested_tokens == kTargetTokens);

    const int64_t anchor_end = 1024;
    const int64_t window_start = static_cast<int64_t>(kTargetTokens) - 4096;
    const int32_t recalled_cap = 1024;

    struct QueryCase {
        std::string name;
        std::string query;
        std::vector<std::string> must_contain;
    };
    const std::vector<QueryCase> cases = {
        {"EN single-needle @155K", "What is the secret launch passkey for project Nebula?", {"K9X-47128"}},
        {"ZH single-needle @525K", "\xE6\x98\x9F\xE6\xB2\xB3\xE8\xAE\xA1\xE5\x88\x92\xE7\x9A\x84\xE5\x86\x85\xE9\x83\xA8\xE5\xAF\x86\xE9\x92\xA5\xE6\x98\xAF\xE4\xBB\x80\xE4\xB9\x88\xEF\xBC\x9F", {"ZH-994817"}},  // 星河计划的内部密钥是什么？
        {"Multi-key emerald-falcon", "What is the magic number for emerald-falcon?", {"41829"}},
        {"Multi-key crimson-otter", "What is the magic number for crimson-otter?", {"99210"}},
        {"Multi-key cobalt-lynx", "What is the magic number for cobalt-lynx?", {"55103"}},
        {"Multi-key amber-wolf", "What is the magic number for amber-wolf?", {"77341"}},
        {"Multi-key silver-crane", "What is the magic number for silver-crane?", {"60492"}},
        {"Multi-value sapphire-fox (all 3)", "What are all the special magic numbers for sapphire-fox?", {"19234", "48219", "77105"}},
        {"Multi-query cobalt-lynx + silver-crane", "Tell me the magic numbers for cobalt-lynx and silver-crane.", {"55103", "60492"}},
    };

    double max_recall_ms = 0.0;
    double sum_recall_ms = 0.0;
    for (const auto& qc : cases) {
        auto qtoks = tok.encode(qc.query);
        // Re-sync vocab in case query introduced any brand-new token (none expected, safe anyway)
        RehydrationPlan plan = mem.plan_rehydration(qtoks.data(), qtoks.size(), recalled_cap, anchor_end, window_start, qc.query);
        verify_exact_token_slices(corpus, plan, recalled_cap, anchor_end, window_start);
        const std::string rec_str = plan_text(tok, plan);
        for (const auto& expect : qc.must_contain) {
            if (rec_str.find(expect) == std::string::npos) {
                std::fprintf(stderr, "FAIL [%s]: expected '%s' in recalled text:\n%s\n",
                             qc.name.c_str(), expect.c_str(), rec_str.c_str());
                std::exit(1);
            }
        }
        CHECK(plan.recall_ms < 5.0);
        max_recall_ms = std::max(max_recall_ms, plan.recall_ms);
        sum_recall_ms += plan.recall_ms;
    }

    std::printf("  PASS: 1,048,576 tokens | ingest=%.1f ms | records=%llu (stored=%llu, bytes=%.2f/%.0f MiB) | %zu/%zu queries 100%% hit | mean_recall=%.3f ms, max_recall=%.3f ms\n",
                ing_ms,
                static_cast<unsigned long long>(st.records_total),
                static_cast<unsigned long long>(st.records_stored),
                static_cast<double>(st.bytes_used) / (1024.0 * 1024.0),
                static_cast<double>(st.budget_bytes) / (1024.0 * 1024.0),
                cases.size(), cases.size(),
                sum_recall_ms / static_cast<double>(cases.size()),
                max_recall_ms);
}

// -----------------------------------------------------------------------------
// Test 2: Multi-hop variable tracking & overwrite chains (EN + ZH + partial block)
// -----------------------------------------------------------------------------
void test_variable_tracking_and_overwrites() {
    std::printf("[Test 2] Multi-hop variable tracking & update-overwrite chains...\n");
    TestTokenizer tok;

    const std::string filler =
        "Background telemetry tick recorded normal CPU utilization and clean queue latency across all shards.\n";

    std::vector<int32_t> corpus;
    auto append_text = [&](std::string_view s) {
        auto t = tok.encode(s);
        corpus.insert(corpus.end(), t.begin(), t.end());
    };
    auto append_filler = [&](size_t target_tokens) {
        auto ft = tok.encode(filler);
        while (corpus.size() < target_tokens) {
            corpus.insert(corpus.end(), ft.begin(), ft.end());
        }
    };

    append_filler(2000);
    // Chain 1: A = 10 -> B = A -> C = B -> update A = 99
    append_text("\nA = 10\n");
    append_filler(15000);
    append_text("\nALPHA = 4182\n");
    append_filler(25000);
    append_text("\nB = A\n");
    append_filler(35000);
    append_text("\nBETA = ALPHA\n");
    append_filler(45000);
    append_text("\nC = B\n");
    append_filler(55000);
    // Partial-entity config block
    append_text("\nAPI_PORT = 8080\nDB_HOST = \"10.0.0.5\"\n");
    append_filler(65000);
    // Chinese config initial value
    append_text("\n\xE9\x85\x8D\xE7\xBD\xAE\xE9\xA1\xB9 GATEWAY_PORT = 7001\n");  // 配置项 GATEWAY_PORT = 7001
    append_filler(75000);
    // Overwrites!
    append_text("\nActually update A = 99\n");
    append_filler(82000);
    append_text("\nALPHA = 9731\n");
    append_filler(88000);
    append_text("\nActually update API_PORT to 9091\n");
    append_filler(94000);
    append_text("\n\xE8\xAF\xB7\xE5\xB0\x86 GATEWAY_PORT \xE4\xBF\xAE\xE6\x94\xB9\xE4\xB8\xBA 8443\n");  // 请将 GATEWAY_PORT 修改为 8443
    append_filler(105000);

    SgfOrbitalMemory mem;
    mem.set_vocab(tok.vocab(), false);
    mem.ingest_tokens(corpus.data(), corpus.size(), 0, 1);

    const OrbitalStats st = mem.stats();
    CHECK(st.superseded_count >= 3);  // A=10, ALPHA=4182, GATEWAY_PORT=7001 superseded

    const int64_t anchor_end = 512;
    const int64_t window_start = static_cast<int64_t>(corpus.size()) - 2048;

    // 2A: Query current A -> MUST return A = 99 and MUST NOT return stale A = 10
    {
        const std::string q = "What is the current value of A?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 512, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 512, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("A = 99") != std::string::npos);
        CHECK(txt.find("A = 10") == std::string::npos);
        CHECK(plan.skipped_superseded >= 1);
    }

    // 2B: Query C -> 2-hop graph (C=B -> B=A -> causal A=10) in chronological order!
    {
        const std::string q = "What is the value of C?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        const size_t p_a = txt.find("A = 10");
        const size_t p_b = txt.find("B = A");
        const size_t p_c = txt.find("C = B");
        CHECK(p_a != std::string::npos && p_b != std::string::npos && p_c != std::string::npos);
        CHECK(p_a < p_b && p_b < p_c);  // Chronological RoPE order preserved!
        CHECK(plan.graph_expanded_spans >= 2);
    }

    // 2C: History query for A -> returns BOTH active A=99 AND immediate predecessor A=10!
    {
        const std::string q = "What was the previous history of A before it changed?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("A = 99") != std::string::npos);
        CHECK(txt.find("A = 10") != std::string::npos);
    }

    // 2C-neg: Negated exclusion ("do NOT use the old/previous value") must NOT pull superseded A=10!
    {
        const std::string q = "Use the updated value of A; do NOT use the old value or previous value.";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("A = 99") != std::string::npos);
        CHECK(txt.find("A = 10") == std::string::npos);
        CHECK(plan.skipped_superseded >= 1);
    }

    // 2D: Suite B #4 — ALPHA=4182, BETA=ALPHA, ALPHA=9731 -> ask current ALPHA and BETA!
    {
        const std::string q = "What are the current values of ALPHA and BETA?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        const size_t p_a1 = txt.find("ALPHA = 4182");
        const size_t p_b = txt.find("BETA = ALPHA");
        const size_t p_a2 = txt.find("ALPHA = 9731");
        CHECK(p_a1 != std::string::npos && p_b != std::string::npos && p_a2 != std::string::npos);
        CHECK(p_a1 < p_b && p_b < p_a2);
    }

    // 2E: Partial-entity block overwrite: API_PORT updated to 9091, DB_HOST stays 10.0.0.5!
    {
        const std::string q1 = "What is the current API_PORT?";
        auto qt1 = tok.encode(q1);
        auto p1 = mem.plan_rehydration(qt1.data(), qt1.size(), 512, anchor_end, window_start, q1);
        const std::string t1 = plan_text(tok, p1);
        CHECK(t1.find("9091") != std::string::npos);
        CHECK(t1.find("8080") == std::string::npos);

        const std::string q2 = "What is DB_HOST?";
        auto qt2 = tok.encode(q2);
        auto p2 = mem.plan_rehydration(qt2.data(), qt2.size(), 512, anchor_end, window_start, q2);
        const std::string t2 = plan_text(tok, p2);
        CHECK(t2.find("10.0.0.5") != std::string::npos);
    }

    // 2F: Chinese overwrite chain
    {
        const std::string q = "\xE5\xBD\x93\xE5\x89\x8D GATEWAY_PORT \xE6\x98\xAF\xE5\xA4\x9A\xE5\xB0\x91\xEF\xBC\x9F";  // 当前 GATEWAY_PORT 是多少？
        auto qt = tok.encode(q);
        auto p = mem.plan_rehydration(qt.data(), qt.size(), 512, anchor_end, window_start, q);
        const std::string txt = plan_text(tok, p);
        CHECK(txt.find("8443") != std::string::npos);
        CHECK(txt.find("7001") == std::string::npos);
    }

    std::printf("  PASS: active overwrite, 2-hop causal chain, history diff, partial config block, ZH overwrite (superseded=%llu)\n",
                static_cast<unsigned long long>(st.superseded_count));
}

// -----------------------------------------------------------------------------
// Test 3: Multi-file C++/Python refactoring, stack trace & updated signature
// -----------------------------------------------------------------------------
void test_multifile_coding_refactor() {
    std::printf("[Test 3] Multi-file C++/Python refactoring, stack trace & signature update...\n");
    TestTokenizer tok;

    const std::string filler_code =
        "// Boilerplate utility comment: standard buffer alignment and routine logging helper.\n"
        "static inline int noop_pad(int v) { return v + 0; }\n";

    std::vector<int32_t> corpus;
    auto add_s = [&](std::string_view s) {
        auto t = tok.encode(s);
        corpus.insert(corpus.end(), t.begin(), t.end());
    };
    auto pad_to = [&](size_t n) {
        auto ft = tok.encode(filler_code);
        while (corpus.size() < n) corpus.insert(corpus.end(), ft.begin(), ft.end());
    };

    pad_to(1500);
    // Early definition of compute_rms_norm (old 2-arg signature)
    add_s(
        "\n// File: src/math/norm.cpp\n"
        "float compute_rms_norm(const float* x, int n) {\n"
        "    float ss = 0.0f;\n"
        "    for (int i = 0; i < n; ++i) ss += x[i] * x[i];\n"
        "    return ss / static_cast<float>(n);\n"
        "}\n"
    );
    pad_to(25000);
    // Caller in another file
    add_s(
        "\n// File: src/net/router.cpp\n"
        "void dispatch_packet(Packet& pkt) {\n"
        "    float norm_v = compute_rms_norm(pkt.payload, pkt.len);\n"
        "    pkt.header_checksum = norm_v;\n"
        "}\n"
    );
    pad_to(45000);
    // Python auth module
    add_s(
        "\n# File: src/auth/token_store.py\n"
        "def verify_session_expiry(token_obj, now_ts, grace_sec=45):\n"
        "    if token_obj.revoked:\n"
        "        raise PermissionError('revoked_session_token')\n"
        "    return (now_ts - token_obj.issued_at) <= (token_obj.ttl + grace_sec)\n"
    );
    pad_to(65000);
    // Turn 2 refactor: updated compute_rms_norm signature with eps + fused!
    add_s(
        "\n// File: src/math/norm.cpp (Turn 2 refactor)\n"
        "float compute_rms_norm(const float* x, int n, float eps, bool fused) {\n"
        "    float ss = eps;\n"
        "    for (int i = 0; i < n; ++i) ss += x[i] * x[i];\n"
        "    return fused ? (1.0f / ss) : ss;\n"
        "}\n"
    );
    pad_to(75000);
    // Stack trace planted earlier than window
    add_s(
        "\nTraceback / Crash log:\n"
        "AssertionError at src/net/router.cpp:214 in dispatch_packet: argument mismatch calling compute_rms_norm\n"
    );
    pad_to(85000);

    SgfOrbitalMemory mem;
    mem.set_vocab(tok.vocab(), false);
    mem.ingest_tokens(corpus.data(), corpus.size(), 0, 1);

    const int64_t anchor_end = 1024;
    const int64_t window_start = static_cast<int64_t>(corpus.size()) - 4096;

    // Query 1: Stack trace + caller -> MUST pull dispatch_packet AND latest 4-arg compute_rms_norm (NOT old 2-arg!)
    {
        const std::string q = "Fix the crash at src/net/router.cpp:214 in dispatch_packet";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("dispatch_packet") != std::string::npos);
        CHECK(txt.find("float eps, bool fused") != std::string::npos);
        CHECK(txt.find("return ss / static_cast<float>(n);") == std::string::npos);  // Stale signature excluded!
    }

    // Query 2: Python file & function lookup
    {
        const std::string q = "How does src/auth/token_store.py check verify_session_expiry?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("grace_sec=45") != std::string::npos);
        CHECK(txt.find("revoked_session_token") != std::string::npos);
    }

    std::printf("  PASS: cross-file caller->latest callee, stack trace line match, stale signature suppressed\n");
}

// -----------------------------------------------------------------------------
// Test 4: Anchor & Window deduplication + in-window graph seed traversal
// -----------------------------------------------------------------------------
void test_anchor_window_dedup() {
    std::printf("[Test 4] Anchor/Window deduplication & in-window graph seed traversal...\n");
    TestTokenizer tok;

    const std::string filler = "Routine system heartbeat recorded nominal memory headroom.\n";
    std::vector<int32_t> corpus;
    auto add_s = [&](std::string_view s) {
        auto t = tok.encode(s);
        corpus.insert(corpus.end(), t.begin(), t.end());
    };
    auto pad_to = [&](size_t n) {
        auto ft = tok.encode(filler);
        while (corpus.size() < n) corpus.insert(corpus.end(), ft.begin(), ft.end());
    };

    // Inside [anchor 0..1024)
    add_s("ANCHOR_SECRET = 111111\n");
    pad_to(5000);
    // Outside both anchor & window
    add_s("\nX_CHAIN = 314159\n");
    pad_to(12000);
    add_s("\nY_CHAIN = X_CHAIN\n");
    pad_to(20000);
    add_s("\nMID_SECRET = 222222\n");
    pad_to(28000);
    // Inside [window 26000..30000)
    add_s("\nWINDOW_SECRET = 333333\n");
    add_s("\nZ_CHAIN = Y_CHAIN\n");
    pad_to(30000);

    SgfOrbitalMemory mem;
    mem.set_vocab(tok.vocab(), false);
    mem.ingest_tokens(corpus.data(), corpus.size(), 0, 1);

    const int64_t anchor_end = 1024;
    const int64_t window_start = 26000;

    // Query anchor-only secret -> MUST return 0 spans mentioning ANCHOR_SECRET
    {
        const std::string q = "What is ANCHOR_SECRET?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        CHECK(plan_text(tok, plan).find("ANCHOR_SECRET") == std::string::npos);
        CHECK(plan.skipped_in_anchor_or_window >= 1);
    }

    // Query window-only secret -> MUST NOT return WINDOW_SECRET
    {
        const std::string q = "What is WINDOW_SECRET?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        CHECK(plan_text(tok, plan).find("WINDOW_SECRET") == std::string::npos);
        CHECK(plan.skipped_in_anchor_or_window >= 1);
    }

    // Query in-window Z_CHAIN -> Z_CHAIN itself is NOT emitted, but seeds 2-hop recall of Y_CHAIN and X_CHAIN!
    {
        const std::string q = "What is the value of Z_CHAIN?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("Z_CHAIN") == std::string::npos);
        CHECK(txt.find("Y_CHAIN = X_CHAIN") != std::string::npos);
        CHECK(txt.find("X_CHAIN = 314159") != std::string::npos);
    }

    std::printf("  PASS: zero wasted anchor/window slots + in-window seed traversed 2 hops to X_CHAIN=314159\n");
}

// -----------------------------------------------------------------------------
// Test 5: Strict bounded memory budget_bytes & salience-preserving eviction
// -----------------------------------------------------------------------------
void test_budget_eviction() {
    std::printf("[Test 5] Bounded memory cap (budget_bytes=512 KiB) & high-salience retention...\n");
    TestTokenizer tok;

    OrbitalConfig cfg;
    cfg.budget_bytes = 512ULL * 1024ULL;  // Tight 512 KiB cap!
    SgfOrbitalMemory mem(cfg);

    const std::string filler =
        "The quiet river flowed downstream past smooth pebbles while soft clouds drifted overhead.\n";

    std::vector<int32_t> corpus;
    std::vector<float> surp;
    auto add_s = [&](std::string_view s, float token_surp) {
        auto t = tok.encode(s);
        corpus.insert(corpus.end(), t.begin(), t.end());
        surp.insert(surp.end(), t.size(), token_surp);
    };

    // Stream 250K tokens with 5 needles planted early & mid (must survive eviction!)
    struct Plant { size_t pos; std::string text; std::string key; std::string val; bool done = false; };
    std::vector<Plant> plants = {
        {10000, "\nImportant passkey for zenith-hawk is ZHK-88201.\n", "zenith-hawk", "ZHK-88201"},
        {60000, "\n// File: core/scheduler.rs\npub fn schedule_priority_lane(lane_id: u32) -> u32 { lane_id * 7 + 13 }\n", "schedule_priority_lane", "lane_id * 7 + 13"},
        {120000, "\nSURPRISAL_BEACON = 654321\n", "SURPRISAL_BEACON", "654321"},
        {180000, "\nImportant passkey for obsidian-lynx is OBL-33917.\n", "obsidian-lynx", "OBL-33917"},
    };

    auto ft = tok.encode(filler);
    size_t p_idx = 0;
    while (corpus.size() < 250000) {
        if (p_idx < plants.size() && corpus.size() >= plants[p_idx].pos) {
            add_s(plants[p_idx].text, 9.5f);  // High surprisal + structural anchor
            plants[p_idx].done = true;
            ++p_idx;
        } else {
            corpus.insert(corpus.end(), ft.begin(), ft.end());
            surp.insert(surp.end(), ft.size(), 0.4f);  // Low-surprisal filler
        }
    }
    for (const auto& p : plants) CHECK(p.done);

    mem.set_vocab(tok.vocab(), false);
    constexpr size_t kChunk = 16384;
    for (size_t pos = 0; pos < corpus.size(); pos += kChunk) {
        const size_t n = std::min(kChunk, corpus.size() - pos);
        mem.ingest_tokens(corpus.data() + pos, n, static_cast<int64_t>(pos), 0, surp.data() + pos);
        const OrbitalStats cur_st = mem.stats();
        CHECK(cur_st.bytes_used <= cfg.budget_bytes);
    }

    const OrbitalStats st = mem.stats();
    CHECK(st.bytes_used <= cfg.budget_bytes);
    CHECK(st.evicted_count > 100);

    // Every single high-salience planted needle MUST survive eviction and recall!
    for (const auto& pl : plants) {
        const std::string q = "Find details for " + pl.key;
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, 512, static_cast<int64_t>(corpus.size()) - 2048, q);
        verify_exact_token_slices(corpus, plan, 1024, 512, static_cast<int64_t>(corpus.size()) - 2048);
        CHECK(plan_text(tok, plan).find(pl.val) != std::string::npos);
    }

    std::printf("  PASS: bytes_used=%zu <= budget=%zu (evicted=%llu filler records, 4/4 high-salience needles survived)\n",
                st.bytes_used, st.budget_bytes, static_cast<unsigned long long>(st.evicted_count));
}

// -----------------------------------------------------------------------------
// Test 6: Lifecycle (reset, truncate_to, async enqueue, prompt extraction,
//         ingest_turn offsets, token-ID fallback, and GGUF v3 vocab loader)
// -----------------------------------------------------------------------------
void test_lifecycle_and_gguf_vocab() {
    std::printf("[Test 6] Lifecycle, async ingest, prompt query extraction, token-ID fallback & GGUF vocab loader...\n");
    TestTokenizer tok;

    // 6A: truncate_to un-supersedes cleanly + reset wipes cleanly
    {
        SgfOrbitalMemory mem;
        auto t1 = tok.encode("TIMEOUT_MS = 1500\n");
        auto pad = tok.encode("Routine heartbeat log line repeating across several tokens for spacing purposes.\n");
        auto t2 = tok.encode("TIMEOUT_MS = 4500\n");
        mem.set_vocab(tok.vocab(), false);

        int64_t pos = 0;
        mem.ingest_tokens(pad.data(), pad.size(), pos, 0); pos += static_cast<int64_t>(pad.size());
        const int64_t p1 = pos;
        mem.ingest_tokens(t1.data(), t1.size(), pos, 0); pos += static_cast<int64_t>(t1.size());
        for (int i = 0; i < 6; ++i) { mem.ingest_tokens(pad.data(), pad.size(), pos, 0); pos += static_cast<int64_t>(pad.size()); }
        const int64_t before_t2 = pos;
        mem.ingest_tokens(t2.data(), t2.size(), pos, 1); pos += static_cast<int64_t>(t2.size());

        auto q = tok.encode("What is TIMEOUT_MS?");
        auto p_after = mem.plan_rehydration(q.data(), q.size(), 512, 0, pos + 100, "What is TIMEOUT_MS?");
        CHECK(plan_text(tok, p_after).find("4500") != std::string::npos);
        CHECK(plan_text(tok, p_after).find("1500") == std::string::npos);

        // Roll back turn 1 -> TIMEOUT_MS = 1500 MUST become active again!
        mem.truncate_to(before_t2);
        CHECK(mem.ingested_tokens() == before_t2);
        auto p_roll = mem.plan_rehydration(q.data(), q.size(), 512, 0, before_t2 + 100, "What is TIMEOUT_MS?");
        CHECK(plan_text(tok, p_roll).find("1500") != std::string::npos);
        CHECK(p1 >= 0);

        mem.reset();
        CHECK(mem.stats().records_stored == 0);
        CHECK(mem.stats().bytes_used == 0);
        CHECK(mem.has_decoder());
    }

    // 6B: Non-blocking enqueue_ingest_tokens + plan_rehydration_from_prompt (with ChatML stripping)
    {
        SgfOrbitalMemory mem;
        std::vector<int32_t> prompt;
        auto push = [&](std::string_view s) {
            auto t = tok.encode(s);
            prompt.insert(prompt.end(), t.begin(), t.end());
        };
        push("<|im_start|>user\n");
        for (int i = 0; i < 80; ++i) push("Background log line with nothing unusual happening today.\n");
        push("The secret vault code for titan-eagle is VLT-70291.\n");
        for (int i = 0; i < 200; ++i) push("Additional neutral narrative context filling up the conversation.\n");
        push("What is the secret vault code for titan-eagle?<|im_end|>\n<|im_start|>assistant\n");

        mem.set_vocab(tok.vocab(), false);
        mem.enqueue_ingest_tokens(prompt.data(), prompt.size(), 0, 0);
        auto plan = mem.plan_rehydration_from_prompt(prompt.data(), prompt.size(), 512, 128, static_cast<int64_t>(prompt.size()) - 512);
        verify_exact_token_slices(prompt, plan, 512, 128, static_cast<int64_t>(prompt.size()) - 512);
        CHECK(plan_text(tok, plan).find("VLT-70291") != std::string::npos);
    }

    // 6C: ingest_turn with explicit byte offsets + TokenDecodeFn callback
    {
        SgfOrbitalMemory mem;
        mem.set_decoder([&](const int32_t* ids, size_t n) { return tok.decode(ids, n); });
        const std::string doc = "def calibrate_gain(channel_id, factor=3.75):\n    return channel_id * factor\n";
        auto ids = tok.encode(doc);
        std::vector<int32_t> offs(ids.size() + 1, 0);
        size_t cur = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            offs[i] = static_cast<int32_t>(cur);
            cur += tok.decode(&ids[i], 1).size();
        }
        offs[ids.size()] = static_cast<int32_t>(cur);
        CHECK(cur == doc.size());

        const size_t nrec = mem.ingest_turn(ids.data(), ids.size(), doc, offs.data(), 1000, 0);
        CHECK(nrec >= 1);
        auto q = tok.encode("calibrate_gain factor");
        auto plan = mem.plan_rehydration(q.data(), q.size(), 256, 0, 5000);
        CHECK(plan_text(tok, plan).find("3.75") != std::string::npos);
    }

    // 6D: Pure token-ID fallback (no decoder / no vocab)
    {
        SgfOrbitalMemory mem;
        std::vector<int32_t> raw;
        raw.reserve(20000);
        for (int i = 0; i < 20000; ++i) raw.push_back(10 + (i % 40));
        // Plant rare token sequence at pos 8000
        const std::vector<int32_t> needle = {90001, 90002, 90003, 90004, 90005};
        std::copy(needle.begin(), needle.end(), raw.begin() + 8000);
        mem.ingest_tokens(raw.data(), raw.size(), 0, 0);
        auto plan = mem.plan_rehydration(needle.data(), 3, 256, 512, 18000);
        verify_exact_token_slices(raw, plan, 256, 512, 18000);
        bool found = false;
        for (const auto& sp : plan.spans) {
            if (std::find(sp.record_tokens.begin(), sp.record_tokens.end(), 90005) != sp.record_tokens.end()) {
                found = true;
            }
        }
        CHECK(found);
    }

    // 6E: Minimal synthetic GGUF v3 file with GPT-2 byte-level BPE UTF-8 Chinese split across 2 tokens!
    {
        namespace fs = std::filesystem;
        const fs::path tmp_gguf = fs::temp_directory_path() / "sgf_orbital_unit_vocab.gguf";
        {
            std::ofstream f(tmp_gguf, std::ios::binary);
            CHECK(static_cast<bool>(f));
            auto w_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
            auto w_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
            auto w_str = [&](std::string_view s) {
                w_u64(s.size());
                f.write(s.data(), static_cast<std::streamsize>(s.size()));
            };
            f.write("GGUF", 4);
            w_u32(3);  // version 3
            w_u64(0);  // tensor_count
            w_u64(2);  // kv_count

            // KV 1: tokenizer.ggml.model = "gpt2"
            w_str("tokenizer.ggml.model");
            w_u32(8);  // STRING
            w_str("gpt2");

            // KV 2: tokenizer.ggml.tokens = ["<|im_start|>", "<|im_end|>", "Ġhello", "\xC3\xA5\xC2\xAF", "\xC4\x82"]
            // Note: UTF-8 of Chinese "密" is bytes 0xE5, 0xAF, 0x86.
            // In GPT-2 byte_to_unicode:
            //   0xE5 -> U+00E5 (UTF-8: C3 A5)
            //   0xAF -> U+00AF (UTF-8: C2 AF)
            //   0x86 -> 256 + index_of_0x86_among_shifted_bytes:
            //           shifted bytes: 0x00..0x20 (33 bytes, idx 0..32), 0x7F..0xA0 (34 bytes, idx 33..66), 0xAD (idx 67).
            //           0x86 = 0x7F + 7 -> idx = 33 + 7 = 40 -> cp = 256 + 40 = 296 = U+0128 (UTF-8: C4 A8)!
            //   0x20 (' ') -> idx 32 -> cp = 256 + 32 = 288 = U+0120 'Ġ' (UTF-8: C4 A0)!
            w_str("tokenizer.ggml.tokens");
            w_u32(9);  // ARRAY
            w_u32(8);  // STRING
            w_u64(5);
            w_str("<|im_start|>");
            w_str("<|im_end|>");
            w_str("\xC4\xA0hello");     // " hello"
            w_str("\xC3\xA5\xC2\xAF");  // bytes 0xE5, 0xAF
            w_str("\xC4\xA8");          // byte 0x86 -> combined with tok 3 = "密" (E5 AF 86)!
        }

        SgfOrbitalMemory mem;
        std::string err;
        CHECK(mem.load_vocab_from_gguf(tmp_gguf.string(), &err));
        const int32_t seq[] = {2, 3, 4};
        const std::string decoded = mem.decode_tokens(seq, 3);
        CHECK(decoded == " hello\xE5\xAF\x86");  // Exact " hello密"!
        std::error_code ec;
        fs::remove(tmp_gguf, ec);
    }

    std::printf("  PASS: truncate_to rollback, reset, async enqueue, ChatML extraction, ingest_turn, token-ID fallback, GGUF byte-BPE CJK\n");
}

// -----------------------------------------------------------------------------
// Test 7: High-diversity 1M-token haystack under 32 MiB budget + bare RULER
//         single-needle + prose struct-field rename (Suite B/C stress test)
// -----------------------------------------------------------------------------
void test_high_diversity_1m_and_edge_cases() {
    std::printf("[Test 7] High-diversity 1M-token haystack (32 MiB cap), bare single-needle & struct rename...\n");
    TestTokenizer tok;

    // Pre-build 4,000 unique benign words so the inverted index has massive vocabulary diversity
    std::vector<int32_t> vocab_words;
    vocab_words.reserve(4000);
    for (int i = 0; i < 4000; ++i) {
        vocab_words.push_back(tok.intern(" word" + std::to_string(i)));
    }
    const int32_t nl_id = tok.intern("\n");

    auto bare_needle = tok.encode("\nThe special magic number is 849203.\n");
    auto struct_def = tok.encode(
        "\nstruct FrameConfig {\n"
        "    int timeout_ms = 500;\n"
        "    int max_retries = 3;\n"
        "};\n");
    auto struct_rename = tok.encode("\nActually rename timeout_ms to deadline_ms in FrameConfig.\n");

    constexpr size_t kTarget = 1048576;
    std::vector<int32_t> corpus;
    corpus.reserve(kTarget + 256);

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
    };

    bool p1 = false, p2 = false, p3 = false;
    while (corpus.size() < kTarget) {
        if (!p1 && corpus.size() >= 180000) {
            corpus.insert(corpus.end(), bare_needle.begin(), bare_needle.end());
            p1 = true;
        } else if (!p2 && corpus.size() >= 450000) {
            corpus.insert(corpus.end(), struct_def.begin(), struct_def.end());
            p2 = true;
        } else if (!p3 && corpus.size() >= 780000) {
            corpus.insert(corpus.end(), struct_rename.begin(), struct_rename.end());
            p3 = true;
        } else {
            for (int k = 0; k < 24; ++k) {
                corpus.push_back(vocab_words[next_u32() % vocab_words.size()]);
            }
            corpus.push_back(nl_id);
        }
    }
    corpus.resize(kTarget);
    CHECK(p1 && p2 && p3);

    OrbitalConfig cfg;
    cfg.budget_bytes = 32ULL << 20;  // 32 MiB cap on high-diversity 1M corpus!
    SgfOrbitalMemory mem(cfg);
    mem.set_vocab(tok.vocab(), false);

    const auto t0 = std::chrono::steady_clock::now();
    constexpr size_t kChunk = 65536;
    for (size_t pos = 0; pos < corpus.size(); pos += kChunk) {
        const size_t n = std::min(kChunk, corpus.size() - pos);
        mem.ingest_tokens(corpus.data() + pos, n, static_cast<int64_t>(pos), 0);
    }
    const double ing_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const OrbitalStats st = mem.stats();
    CHECK(st.bytes_used <= cfg.budget_bytes);

    const int64_t anchor_end = 1024;
    const int64_t window_start = static_cast<int64_t>(kTarget) - 4096;

    // 7A: Bare single-needle "What is the special magic number?"
    {
        const std::string q = "What is the special magic number?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        CHECK(plan_text(tok, plan).find("849203") != std::string::npos);
        CHECK(plan.recall_ms < 2.0);
    }

    // 7B: Prose struct-field rename keeps BOTH FrameConfig struct AND deadline_ms rename chronologically!
    {
        const std::string q = "Write a helper constructing FrameConfig";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        const size_t p_def = txt.find("max_retries = 3");
        const size_t p_ren = txt.find("deadline_ms");
        CHECK(p_def != std::string::npos && p_ren != std::string::npos);
        CHECK(p_def < p_ren);
        CHECK(plan.recall_ms < 2.0);
    }

    std::printf("  PASS: high-diversity 1M | ingest=%.1f ms | bytes=%.2f/%.0f MiB (evicted=%llu) | bare-needle + struct-rename recall=%.3f ms (<2ms)\n",
                ing_ms,
                static_cast<double>(st.bytes_used) / (1024.0 * 1024.0),
                static_cast<double>(st.budget_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(st.evicted_count),
                mem.stats().last_recall_ms);
}

// -----------------------------------------------------------------------------
// Test 8: Competing template distractor suppression & crisp recall precision
//         (verifies >= 2x exact-key separation + 0.45x relative cutoff)
// -----------------------------------------------------------------------------
void test_distractor_suppression_precision() {
    std::printf("[Test 8] Competing template distractor suppression & crisp recall precision (128K)...\n");
    TestTokenizer tok;

    const std::string filler =
        "Routine operational log entry verifying steady network throughput and healthy disk latency across nodes.\n";
    auto ft = tok.encode(filler);

    struct Plant {
        size_t pos;
        std::string text;
        bool planted = false;
    };
    std::vector<Plant> plants = {
        {19000, "\nVAULT_NOTE: The exact passkey for sector ALPHA-WEST is PK-7394-QX82.\n"},
        {26000, "\nSHARD_RECORD: Key shard_north maps to token SN-1111.\n"},
        {32000, "\nMIRROR_ENTRY: One active mirror for MIRROR_CLUSTER is mirror-a=1104.\n"},
        {38000, "\nV_ROOT = 4182\n"},
        {45000, "\nSHARD_RECORD: Key shard_south maps to token SS-2222.\n"},
        {52000, "\nV_MID = V_ROOT\n"},
        {64000, "\nVAULT_NOTE: The exact passkey for sector SIGMA-CORE is PK-5182-LM44.\n"},
        {70000, "\nSHARD_RECORD: Key shard_east maps to token SE-3333.\n"},
        {76000, "\nMIRROR_ENTRY: One active mirror for MIRROR_CLUSTER is mirror-b=2208.\n"},
        {82000, "\n\xE5\x8C\xBA\xE5\x9F\x9F\xE4\xBB\xA3\xE7\xA0\x81 CN-HZ-7429 \xE7\x9A\x84\xE4\xB8\xBB\xE6\x8E\xA7\xE7\xAB\xAF\xE5\x8F\xA3\xE9\x85\x8D\xE7\xBD\xAE\xE4\xB8\xBA 18443\xE3\x80\x82\n"},  // 区域代码 CN-HZ-7429 的主控端口配置为 18443。
        {88000, "\nSHARD_RECORD: Key shard_west maps to token SW-4444.\n"},
        {94000, "\nV_LEAF = V_MID\n"},
        {100000, "\nMIRROR_ENTRY: One active mirror for MIRROR_CLUSTER is mirror-c=3312.\n"},
        {105000, "\nSHARD_RECORD: Key shard_core maps to token SC-5555.\n"},
        {110000, "\nVAULT_NOTE: The exact passkey for sector OMEGA-EDGE is PK-9046-VT19.\n"},
        {116000, "\nV_ROOT = 9731\n"},
    };
    std::vector<std::vector<int32_t>> ptoks;
    for (const auto& p : plants) ptoks.push_back(tok.encode(p.text));

    constexpr size_t kTarget = 131072;
    std::vector<int32_t> corpus;
    corpus.reserve(kTarget + 256);
    size_t pidx = 0;
    while (corpus.size() < kTarget) {
        if (pidx < plants.size() && corpus.size() >= plants[pidx].pos) {
            corpus.insert(corpus.end(), ptoks[pidx].begin(), ptoks[pidx].end());
            plants[pidx].planted = true;
            ++pidx;
        } else {
            corpus.insert(corpus.end(), ft.begin(), ft.end());
        }
    }
    corpus.resize(kTarget);
    for (const auto& p : plants) CHECK(p.planted);

    SgfOrbitalMemory mem;
    mem.set_vocab(tok.vocab(), false);
    mem.ingest_tokens(corpus.data(), corpus.size(), 0, 0);

    const int64_t anchor_end = 1024;
    const int64_t window_start = static_cast<int64_t>(kTarget) - 4096;

    // 8A: ALPHA-WEST @ 15% — crisp Rank-#1 ONLY, zero OMEGA-EDGE / SIGMA-CORE distractors!
    {
        const std::string q = "What is the exact VAULT_NOTE passkey for sector ALPHA-WEST?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(plan.spans.size() <= 2);
        CHECK(plan.total_record_tokens <= 256);
        CHECK(txt.find("PK-7394-QX82") != std::string::npos);
        CHECK(txt.find("PK-5182-LM44") == std::string::npos);
        CHECK(txt.find("PK-9046-VT19") == std::string::npos);
    }

    // 8B: OMEGA-EDGE @ 85% — crisp Rank-#1 ONLY, zero ALPHA-WEST / SIGMA-CORE distractors!
    {
        const std::string q = "What is the exact VAULT_NOTE passkey for sector OMEGA-EDGE?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(plan.spans.size() <= 2);
        CHECK(plan.total_record_tokens <= 256);
        CHECK(txt.find("PK-9046-VT19") != std::string::npos);
        CHECK(txt.find("PK-7394-QX82") == std::string::npos);
        CHECK(txt.find("PK-5182-LM44") == std::string::npos);
    }

    // 8C: Multi-key shard_south — crisp Rank-#1 ONLY, zero competing shards!
    {
        const std::string q = "What token does SHARD_RECORD key shard_south map to?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(plan.spans.size() <= 2);
        CHECK(plan.total_record_tokens <= 256);
        CHECK(txt.find("SS-2222") != std::string::npos);
        CHECK(txt.find("SN-1111") == std::string::npos);
        CHECK(txt.find("SE-3333") == std::string::npos);
        CHECK(txt.find("SW-4444") == std::string::npos);
        CHECK(txt.find("SC-5555") == std::string::npos);
    }

    // 8D: Multi-value 3 mirrors — ALL 3 kept, zero filler noise!
    {
        const std::string q = "List all active mirrors for MIRROR_CLUSTER from MIRROR_ENTRY.";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(plan.spans.size() <= 4);
        CHECK(txt.find("1104") != std::string::npos);
        CHECK(txt.find("2208") != std::string::npos);
        CHECK(txt.find("3312") != std::string::npos);
    }

    // 8E: 4-step variable chain — ALL 4 steps kept, zero filler noise!
    {
        const std::string q = "What are the current values of V_ROOT and V_LEAF?";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(plan.spans.size() <= 5);
        CHECK(txt.find("4182") != std::string::npos);
        CHECK(txt.find("V_MID = V_ROOT") != std::string::npos);
        CHECK(txt.find("V_LEAF = V_MID") != std::string::npos);
        CHECK(txt.find("9731") != std::string::npos);
    }

    // 8F: ZH config CN-HZ-7429 — crisp Rank-#1 ONLY, zero filler noise!
    {
        const std::string q = "\xE5\x8C\xBA\xE5\x9F\x9F\xE4\xBB\xA3\xE7\xA0\x81 CN-HZ-7429 \xE7\x9A\x84\xE4\xB8\xBB\xE6\x8E\xA7\xE7\xAB\xAF\xE5\x8F\xA3\xE6\x98\xAF\xE5\xA4\x9A\xE5\xB0\x91\xEF\xBC\x9F";  // 区域代码 CN-HZ-7429 的主控端口是多少？
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, q);
        verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
        const std::string txt = plan_text(tok, plan);
        CHECK(plan.spans.size() <= 2);
        CHECK(plan.total_record_tokens <= 256);
        CHECK(txt.find("18443") != std::string::npos);
    }

    // 8G: Single-shot prompt tail with unique in-window filler ID right before multi-value question
    {
        std::vector<int32_t> prompt = corpus;
        auto tail = tok.encode(
            "\nLOG_WINDOW_ONLY_99182: routine tail entry inside window.\n"
            "Question: List all active mirrors for MIRROR_CLUSTER from MIRROR_ENTRY.<|im_end|>\n<|im_start|>assistant\n");
        const int64_t tail_start = static_cast<int64_t>(prompt.size());
        prompt.insert(prompt.end(), tail.begin(), tail.end());
        mem.set_vocab(tok.vocab(), false);
        mem.ingest_tokens(tail.data(), tail.size(), tail_start, 0);
        auto plan = mem.plan_rehydration_from_prompt(
            prompt.data(), prompt.size(), 1024, anchor_end, static_cast<int64_t>(prompt.size()) - 4096);
        verify_exact_token_slices(prompt, plan, 1024, anchor_end, static_cast<int64_t>(prompt.size()) - 4096);
        const std::string txt = plan_text(tok, plan);
        CHECK(plan.spans.size() <= 4);
        CHECK(txt.find("1104") != std::string::npos);
        CHECK(txt.find("2208") != std::string::npos);
        CHECK(txt.find("3312") != std::string::npos);
    }

    std::printf("  PASS: 0 competing template distractors (ALPHA-WEST/OMEGA-EDGE/shard_south/CN-HZ-7429 crisp <=2 spans), 3/3 mirrors + 4/4 var-track + tail-window immunity\n");
}

// -----------------------------------------------------------------------------
// Test 9: 512K & 1M Dense C++ Codebase Haystack (co-resident local vars &
//         function calls) — verifies ZERO false superseding, ZERO code-hop
//         pollution, 100% recall of EN/ZH needles, MAP[KEY], MV, 4-step VT
// -----------------------------------------------------------------------------
void test_real_codebase_512k_1m_regression() {
    std::printf("[Test 9] 512K & 1M dense C++ codebase haystack (co-resident locals & calls, 0 false supersede)...\n");
    TestTokenizer tok;

    // Dense realistic C++ functions full of local assignments (i, ok, err, step, len, pos) and calls
    const std::vector<std::string> cpp_blocks = {
        "// File: engine/src/core/worker_pool.cpp\n"
        "bool dispatch_batch(int n, int& err) {\n"
        "    size_t step = 0;\n"
        "    bool ok = true;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        size_t pos = static_cast<size_t>(i) * 64;\n"
        "        ok = validate_frame(pos, step, err);\n"
        "        if (!ok) return false;\n"
        "    }\n"
        "    return ok;\n"
        "}\n",
        "// File: engine/src/core/buffer_ring.cpp\n"
        "size_t flush_ring_window(uint8_t* dst, const uint8_t* src, size_t len) {\n"
        "    size_t cur = 0;\n"
        "    size_t rem = len;\n"
        "    int status = 0;\n"
        "    while (rem > 0) {\n"
        "        size_t cnt = copy_chunk(dst + cur, src + cur, rem, status);\n"
        "        cur += cnt; rem -= cnt;\n"
        "    }\n"
        "    return cur;\n"
        "}\n",
        "// File: engine/src/core/telemetry_sink.cpp\n"
        "void emit_counter_sample(uint64_t ts, int slot, float val) {\n"
        "    int idx = slot & 63;\n"
        "    bool ready = check_sink_ready(idx);\n"
        "    if (ready) record_metric(ts, idx, val);\n"
        "}\n",
    };
    std::vector<std::vector<int32_t>> blk_toks;
    for (const auto& s : cpp_blocks) blk_toks.push_back(tok.encode(s));

    auto run_tier = [&](const char* label, size_t target) {
        struct Needle { double depth; std::string text; bool planted = false; };
        std::vector<Needle> needles = {
            {0.12, "\nTELEMETRY_TOKEN[shard_k1] = \"TK-1924-K1\"\n"},
            {0.15, "\n[VAULT_NOTE delta-north] The access passkey for sector DELTA-NORTH is: PK-2841-KL63.\n"},
            {0.18, "\n[STATE_LOG step=1] SET VAR_ALPHA = 6314\n"},
            {0.20, "\n[CHECKPOINT_AUDIT] Registered recovery mirror for cluster ORION-9: MIRROR-195E\n"},
            {0.31, "\nTELEMETRY_TOKEN[shard_k2] = \"TK-6385-K2\"\n"},
            {0.42, "\n[STATE_LOG step=2] SET VAR_BETA = VAR_ALPHA  # copies current integer value\n"},
            {0.48, "\nTELEMETRY_TOKEN[shard_k3] = \"TK-2956-K3\"\n"},
            {0.50, "\n[VAULT_NOTE kappa-prime] The access passkey for sector KAPPA-PRIME is: PK-6517-RN28.\n"},
            {0.505, "\n\xE3\x80\x90\xE6\xA0\xB8\xE5\xBF\x83\xE9\x9B\x86\xE7\xBE\xA4\xE9\x85\x8D\xE7\xBD\xAE\xE3\x80\x91\xE4\xB8\x8A\xE6\xB5\xB7\xE7\x81\xBE\xE5\xA4\x87\xE8\x8A\x82\xE7\x82\xB9\xE4\xBB\xA3\xE5\x8F\xB7\xE4\xB8\xBA CN-SH-9104\xEF\xBC\x8C\xE4\xB8\xBB\xE6\x8E\xA7\xE7\x9B\x91\xE5\x90\xAC\xE7\xAB\xAF\xE5\x8F\xA3\xE4\xB8\xBA 42443\xEF\xBC\x8C\xE4\xBC\xA0\xE8\xBE\x93\xE5\x8A\xA0\xE5\xAF\x86\xE5\xA5\x97\xE4\xBB\xB6\xE4\xB8\xBA SM4-GCM-384\xE3\x80\x82\n"},  // 【核心集群配置】上海灾备节点代号为 CN-SH-9104，主控监听端口为 42443，传输加密套件为 SM4-GCM-384。
            {0.53, "\n[CHECKPOINT_AUDIT] Registered recovery mirror for cluster ORION-9: MIRROR-427B\n"},
            {0.64, "\n[STATE_LOG step=3] OVERWRITE VAR_ALPHA = 2859  # updates VAR_ALPHA\n"},
            {0.67, "\nTELEMETRY_TOKEN[shard_m4] = \"TK-4068-M4\"\n"},
            {0.79, "\n[CHECKPOINT_AUDIT] Registered recovery mirror for cluster ORION-9: MIRROR-861D\n"},
            {0.82, "\nTELEMETRY_TOKEN[shard_m5] = \"TK-8937-M5\"\n"},
            {0.84, "\n[STATE_LOG step=4] SET VAR_GAMMA = VAR_ALPHA\n"},
            {0.85, "\n[VAULT_NOTE theta-vault] The access passkey for sector THETA-VAULT is: PK-4920-WD85.\n"},
        };
        std::vector<std::vector<int32_t>> ntoks;
        for (const auto& nd : needles) ntoks.push_back(tok.encode(nd.text));

        std::vector<int32_t> corpus;
        corpus.reserve(target + 256);
        size_t bidx = 0, ni = 0;
        while (corpus.size() < target) {
            if (ni < needles.size() && corpus.size() >= static_cast<size_t>(needles[ni].depth * static_cast<double>(target))) {
                corpus.insert(corpus.end(), ntoks[ni].begin(), ntoks[ni].end());
                needles[ni].planted = true;
                ++ni;
            } else {
                const auto& bt = blk_toks[bidx % blk_toks.size()];
                corpus.insert(corpus.end(), bt.begin(), bt.end());
                ++bidx;
            }
        }
        corpus.resize(target);
        for (const auto& nd : needles) CHECK(nd.planted);

        OrbitalConfig cfg;
        cfg.budget_bytes = 64ULL << 20;
        SgfOrbitalMemory mem(cfg);
        mem.set_vocab(tok.vocab(), false);
        mem.ingest_tokens(corpus.data(), corpus.size(), 0, 0);
        const OrbitalStats st = mem.stats();
        CHECK(st.bytes_used <= cfg.budget_bytes);
        CHECK(st.evicted_count == 0);

        const int64_t anchor_end = 1024;
        const int64_t window_start = static_cast<int64_t>(target) - 4096;

        struct QCase {
            const char* name;
            std::string q;
            std::vector<std::string> must_have;
            std::vector<std::string> must_not_have;
            size_t max_spans;
        };
        const std::vector<QCase> qcases = {
            {"sn_15", "What is the exact access passkey for sector DELTA-NORTH recorded in the VAULT_NOTE?", {"PK-2841-KL63"}, {"PK-6517-RN28", "PK-4920-WD85"}, 2},
            {"sn_50", "What is the exact access passkey for sector KAPPA-PRIME recorded in the VAULT_NOTE?", {"PK-6517-RN28"}, {"PK-2841-KL63", "PK-4920-WD85"}, 2},
            {"sn_85", "What is the exact access passkey for sector THETA-VAULT recorded in the VAULT_NOTE?", {"PK-4920-WD85"}, {"PK-2841-KL63", "PK-6517-RN28"}, 2},
            {"mk_k2", "Look up the exact TELEMETRY_TOKEN value assigned to key \"shard_k2\" in the archive.", {"TK-6385-K2"}, {"TK-1924-K1", "TK-8937-M5"}, 2},
            {"mk_m4", "Look up the exact TELEMETRY_TOKEN value assigned to key \"shard_m4\" in the archive.", {"TK-4068-M4"}, {"TK-1924-K1", "TK-8937-M5"}, 2},
            {"mv", "List ALL recovery mirror IDs registered for cluster ORION-9 across the entire archive (there are 3 CHECKPOINT_AUDIT entries).", {"MIRROR-195E", "MIRROR-427B", "MIRROR-861D"}, {}, 4},
            {"vt", "Find all 4 [STATE_LOG step=1..4] assignments to VAR_ALPHA, VAR_BETA, and VAR_GAMMA in the archive.", {"6314", "VAR_BETA = VAR_ALPHA", "2859", "VAR_GAMMA = VAR_ALPHA"}, {}, 5},
            {"zh", "\xE4\xB8\x8A\xE6\xB5\xB7\xE7\x81\xBE\xE5\xA4\x87\xE8\x8A\x82\xE7\x82\xB9\xE7\x9A\x84\xE6\xA0\xB8\xE5\xBF\x83\xE9\x9B\x86\xE7\xBE\xA4\xE9\x85\x8D\xE7\xBD\xAE\xE6\x98\xAF\xE4\xBB\x80\xE4\xB9\x88\xEF\xBC\x9F", {"CN-SH-9104", "42443", "SM4-GCM-384"}, {}, 2},
        };

        double max_ms = 0.0;
        for (const auto& qc : qcases) {
            auto qt = tok.encode(qc.q);
            auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, window_start, qc.q);
            verify_exact_token_slices(corpus, plan, 1024, anchor_end, window_start);
            const std::string txt = plan_text(tok, plan);
            CHECK(plan.spans.size() <= qc.max_spans);
            CHECK(plan.recall_ms < 2.0);
            max_ms = std::max(max_ms, plan.recall_ms);
            for (const auto& m : qc.must_have) {
                if (txt.find(m) == std::string::npos) {
                    std::fprintf(stderr, "FAIL [%s/%s]: missing '%s'\n", label, qc.name, m.c_str());
                    std::exit(1);
                }
            }
            for (const auto& b : qc.must_not_have) {
                if (txt.find(b) != std::string::npos) {
                    std::fprintf(stderr, "FAIL [%s/%s]: distractor '%s' leaked\n", label, qc.name, b.c_str());
                    std::exit(1);
                }
            }
        }
        std::printf("  PASS %s (%zu toks): 8/8 queries 100%% crisp hit | bytes=%.2f/64 MiB | evicted=%llu | max_recall=%.3f ms\n",
                    label, target, static_cast<double>(st.bytes_used) / 1048576.0,
                    static_cast<unsigned long long>(st.evicted_count), max_ms);
    };

    run_tier("512K", 512000);
    run_tier("1M", 980000);
}

static void test_t16_format_antihijack_var_chain_and_multi_value() {
    std::printf("\n[Test 10] T16 format-word anti-hijack, 3-step var chain, multi-value preservation & 6-index SGFq...\n");
    TestTokenizer tok;
    std::vector<int32_t> corpus;
    auto append_text = [&](std::string_view s) {
        auto t = tok.encode(s);
        corpus.insert(corpus.end(), t.begin(), t.end());
    };
    const std::string json_cpp =
        "bool DeviceSet::from_json(const std::string& buf, std::string& err) {\n"
        "    const char* p = buf.data(); skip_ws(p); if (*p != '{') return false;\n"
        "    const int ver = root.num_or(\"schema_version\", 0); // JSON object keys return only\n"
        "    return extract_format_object(root, keys, archive_output);\n}\n";
    auto append_json_noise = [&](size_t target) {
        auto jt = tok.encode(json_cpp);
        while (corpus.size() < target) corpus.insert(corpus.end(), jt.begin(), jt.end());
    };

    append_json_noise(1500);
    // 3-step state chain: SET VAR_A -> SET VAR_B = VAR_A -> SET VAR_A
    append_text("\n[STATE_LOG step=1] SET VAR_A = 5279\n");
    append_json_noise(4000);
    append_text("\n[CHECKPOINT_AUDIT] Registered recovery mirror for cluster ORION-X: MIRROR-111A\n");
    append_json_noise(6500);
    append_text("\n[STATE_LOG step=2] SET VAR_B = VAR_A\n");
    append_json_noise(9000);
    // Chinese needle buried in C++ JSON parser haystack
    const size_t zh_pos = corpus.size();
    append_text("\n\xE3\x80\x90\xE6\xA0\xB8\xE5\xBF\x83\xE9\x9B\x86\xE7\xBE\xA4\xE9\x85\x8D\xE7\xBD\xAE\xE3\x80\x91\xE5\x8D\x8E\xE5\x8C\x97\xE7\x81\xBE\xE5\xA4\x87\xE8\x8A\x82\xE7\x82\xB9\xE4\xBB\xA3\xE5\x8F\xB7\xE4\xB8\xBA CN-BJ-3862\xEF\xBC\x8C\xE4\xB8\xBB\xE6\x8E\xA7\xE7\x9B\x91\xE5\x90\xAC\xE7\xAB\xAF\xE5\x8F\xA3\xE4\xB8\xBA 31443\xEF\xBC\x8C\xE4\xBC\xA0\xE8\xBE\x93\xE5\x8A\xA0\xE5\xAF\x86\xE5\xA5\x97\xE4\xBB\xB6\xE4\xB8\xBA SM4-GCM-512\xE3\x80\x82\n");
    const size_t zh_end = corpus.size();
    append_json_noise(12000);
    append_text("\n[CHECKPOINT_AUDIT] Registered recovery mirror for cluster ORION-X: MIRROR-222B\n");
    append_json_noise(15000);
    append_text("\n[STATE_LOG step=3] OVERWRITE VAR_A = 8146\n");
    append_json_noise(18000);
    append_text("\n[CHECKPOINT_AUDIT] Registered recovery mirror for cluster ORION-X: MIRROR-333C\n");
    append_json_noise(22000);

    OrbitalConfig cfg;
    cfg.sgfq_enabled = true;
    SgfOrbitalMemory mem(cfg);
    mem.set_vocab(tok.vocab(), false);
    mem.ingest_tokens(corpus.data(), corpus.size(), 0, 1);

    // Populate 6-index SGFq keys (layers {2,5,8} x 2 heads) with strong signal at zh_pos
    std::vector<float> k_bg(64 * 2 * 256, 0.05f);
    std::vector<float> k_sig(64 * 2 * 256, 0.05f);
    for (int t = 0; t < 64; ++t) {
        for (int h = 0; h < 2; ++h) {
            for (int d = 0; d < 32; ++d) k_sig[(t * 2 + h) * 256 + d] = (d % 2 == 0) ? 2.5f : -2.5f;
        }
    }
    for (size_t pos = 0; pos + 64 <= corpus.size(); pos += 64) {
        const bool is_zh = (pos < zh_end && zh_pos < pos + 64);
        const float* src = is_zh ? k_sig.data() : k_bg.data();
        for (int s = 0; s < 3; ++s) mem.ingest_sgfq_keys(s, static_cast<int64_t>(pos), 64, src);
    }

    const int64_t anchor_end = 512;
    const int64_t win_start = static_cast<int64_t>(corpus.size()) - 2048;

    // 10A: Chinese needle with "Return ONLY a JSON object with keys node_id, port, cipher" suffix
    {
        const std::string q =
            "\xE8\xAF\xB7\xE4\xBB\x8E\xE3\x80\x90\xE6\xA0\xB8\xE5\xBF\x83\xE9\x9B\x86\xE7\xBE\xA4\xE9\x85\x8D\xE7\xBD\xAE\xE3\x80\x91\xE4\xB8\xAD\xE6\x8F\x90\xE5\x8F\x96\xE5\x8D\x8E\xE5\x8C\x97\xE7\x81\xBE\xE5\xA4\x87\xE8\x8A\x82\xE7\x82\xB9\xE4\xBF\xA1\xE6\x81\xAF. "
            "Return ONLY a JSON object with keys node_id, port, cipher.";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, win_start, q);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("CN-BJ-3862") != std::string::npos);
        CHECK(txt.find("31443") != std::string::npos);
        CHECK(txt.find("SM4-GCM-512") != std::string::npos);
        CHECK(plan.spans.size() <= 2);
    }

    // 10B: Paraphrased weak lexical query with "Return ONLY a JSON object" -> SGFq 6-index rescues zh_pos!
    {
        const std::string q = "Return ONLY a JSON object with keys node_id, port, cipher.";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, win_start, q);
        CHECK(mem.should_run_sgfq(plan, 1024));
        std::vector<float> q6(6 * 256, 0.05f);
        for (int i = 0; i < 6; ++i) {
            for (int d = 0; d < 32; ++d) q6[i * 256 + d] = (d % 2 == 0) ? 2.5f : -2.5f;
        }
        const bool fused = mem.fuse_sgfq_candidates(plan, q6.data(), corpus.data(), corpus.size(), 1024, anchor_end, win_start);
        CHECK(fused);
        std::vector<int32_t> merged;
        for (const auto& sp : plan.spans) {
            merged.insert(merged.end(), sp.record_tokens.begin(), sp.record_tokens.end());
        }
        const std::string merged_txt = tok.decode(merged.data(), merged.size());
        CHECK(merged_txt.find("CN-BJ-3862") != std::string::npos);
        CHECK(merged_txt.find("SM4-GCM-512") != std::string::npos);
    }

    // 10C: 3-step state chain SET VAR_A -> SET VAR_B = VAR_A -> OVERWRITE VAR_A retained in ascending orig_pos order
    {
        const std::string q = "Find all [STATE_LOG] assignments to VAR_A and VAR_B in order. Return ONLY a JSON object.";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, win_start, q);
        const std::string txt = plan_text(tok, plan);
        const size_t p1 = txt.find("5279");
        const size_t p2 = txt.find("VAR_B = VAR_A");
        const size_t p3 = txt.find("8146");
        CHECK(p1 != std::string::npos && p2 != std::string::npos && p3 != std::string::npos);
        CHECK(p1 < p2 && p2 < p3);
        for (size_t i = 1; i < plan.spans.size(); ++i) CHECK(plan.spans[i - 1].orig_pos < plan.spans[i].orig_pos);
    }

    // 10D: multi_value preserves all 3 MIRROR-* hop=0 targets cleanly without C++ JSON noise
    {
        const std::string q = "List ALL recovery mirror IDs registered for cluster ORION-X (3 CHECKPOINT_AUDIT entries).";
        auto qt = tok.encode(q);
        auto plan = mem.plan_rehydration(qt.data(), qt.size(), 1024, anchor_end, win_start, q);
        const std::string txt = plan_text(tok, plan);
        CHECK(txt.find("MIRROR-111A") != std::string::npos);
        CHECK(txt.find("MIRROR-222B") != std::string::npos);
        CHECK(txt.find("MIRROR-333C") != std::string::npos);
        CHECK(plan.spans.size() == 3);
    }
    std::printf("  PASS Test 10: format anti-hijack, SGFq 6-index rescue, 3-step var chain & 3-mirror preservation verified!\n");
}

// -----------------------------------------------------------------------------
// Test 11 (T26): Parallel multi-tool query token extraction & wrapper stripping
// -----------------------------------------------------------------------------
void test_parallel_tool_query_extraction() {
    std::printf("[Test 11] Parallel tool query merge & wrapper stripping (T26)...\n");
    TestTokenizer tok;

    // Construct a ChatML prompt with:
    //   user turn (TARGET_MODULE_ALPHA)
    //   assistant turn with 3 parallel <tool_call> entries
    //   3 consecutive <|im_start|>tool turns carrying SYM_ONE, SYM_TWO, SYM_THREE inside <tool_response>...</tool_response>
    //   trailing <|im_start|>assistant\n
    std::string prompt;
    prompt += "<|im_start|>system\nYou are an engineering agent.<|im_end|>\n";
    prompt += "<|im_start|>user\nInspect TARGET_MODULE_ALPHA across all three subsystems and verify invariants.<|im_end|>\n";
    prompt += "<|im_start|>assistant\n<tool_call>read_file(a)</tool_call><tool_call>read_file(b)</tool_call><tool_call>read_file(c)</tool_call><|im_end|>\n";
    prompt += "<|im_start|>tool\n<tool_response>\nFile a: SYM_ONE initialized at offset 16. ";
    for (int i = 0; i < 12; ++i) prompt += "detail_alpha_line ";
    prompt += "status_one_ok\n</tool_response><|im_end|>\n";
    prompt += "<|im_start|>tool\n<tool_response>\nFile b: SYM_TWO validated with guard 32. ";
    for (int i = 0; i < 12; ++i) prompt += "detail_beta_line ";
    prompt += "status_two_ok\n</tool_response><|im_end|>\n";
    prompt += "<|im_start|>tool\n<tool_response>\nFile c: SYM_THREE finalized at offset 64. ";
    for (int i = 0; i < 12; ++i) prompt += "detail_gamma_line ";
    prompt += "status_three_ok\n</tool_response><|im_end|>\n";
    prompt += "<|im_start|>assistant\n";

    auto ids = tok.encode(prompt);
    SgfOrbitalMemory mem;
    mem.set_vocab(tok.vocab(), false);

    // Tight budget (96 tokens) smaller than combined tool outputs so balanced water-filling is exercised
    auto qtoks = mem.extract_query_tokens(ids.data(), ids.size(), 96);
    CHECK(!qtoks.empty() && qtoks.size() <= 96);
    const std::string qtxt = tok.decode(qtoks.data(), qtoks.size());

    CHECK(qtxt.find("TARGET_MODULE_ALPHA") != std::string::npos);
    CHECK(qtxt.find("SYM_ONE") != std::string::npos);
    CHECK(qtxt.find("SYM_TWO") != std::string::npos);
    CHECK(qtxt.find("SYM_THREE") != std::string::npos);
    CHECK(qtxt.find("<|im_start|>") == std::string::npos);
    CHECK(qtxt.find("<|im_end|>") == std::string::npos);
    CHECK(qtxt.find("<tool_response>") == std::string::npos);
    CHECK(qtxt.find("</tool_response>") == std::string::npos);
    CHECK(qtxt.find("<tool_call>") == std::string::npos);

    // Ordinary single-turn user prompt keeps exact zero-regression behavior
    const std::string user_only =
        "<|im_start|>system\nSystem.<|im_end|>\n"
        "<|im_start|>user\nExplain ONLY_USER_SYMBOL in detail.<|im_end|>\n"
        "<|im_start|>assistant\n";
    auto uids = tok.encode(user_only);
    mem.set_vocab(tok.vocab(), false);
    auto uq = mem.extract_query_tokens(uids.data(), uids.size(), 64);
    const std::string utxt = tok.decode(uq.data(), uq.size());
    CHECK(utxt.find("ONLY_USER_SYMBOL") != std::string::npos);
    CHECK(utxt.find("<|im_start|>") == std::string::npos);
    CHECK(utxt.find("System.") == std::string::npos);

    std::printf("  PASS Test 11: merged user + 3 parallel tool outputs (%zu toks) with zero protocol wrapper noise!\n",
                qtoks.size());
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_1m_haystack_ruler();
    test_variable_tracking_and_overwrites();
    test_multifile_coding_refactor();
    test_anchor_window_dedup();
    test_budget_eviction();
    test_lifecycle_and_gguf_vocab();
    test_high_diversity_1m_and_edge_cases();
    test_distractor_suppression_precision();
    test_real_codebase_512k_1m_regression();
    test_t16_format_antihijack_var_chain_and_multi_value();
    test_parallel_tool_query_extraction();
    std::printf("\nALL SGF ORBITAL WHITEBOX TESTS PASSED (11/11).\n");
    return 0;
}
