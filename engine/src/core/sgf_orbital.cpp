#include "strata/core/sgf_orbital.hpp"
#include "strata/core/sgfq_index.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

namespace {

using SteadyClock = std::chrono::steady_clock;

// -----------------------------------------------------------------------------
// Fast 64-bit FNV-1a hashing with namespace tags (zero heap string keys in index)
// -----------------------------------------------------------------------------
enum class TermKind : uint8_t {
    Word = 1,
    Symbol = 2,
    File = 3,
    Entity = 4,
    Number = 5,
    Cjk1 = 6,
    Cjk2 = 7,
    Cjk3 = 8,
    TokenId = 9,
    TokenBigram = 10,
};

enum class EntityKind : uint8_t {
    Variable = 1,
    CodeSymbol = 2,
    ConfigKey = 3,
    FilePath = 4,
};

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline uint64_t fnv1a_bytes(const void* data, size_t len, uint64_t seed = kFnvOffset) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint64_t hash_term(TermKind kind, std::string_view text) noexcept {
    uint8_t tag = static_cast<uint8_t>(kind);
    uint64_t h = fnv1a_bytes(&tag, 1, kFnvOffset);
    h = fnv1a_bytes(text.data(), text.size(), h);
    return h;
}

inline uint64_t hash_term_lower(TermKind kind, std::string_view text) noexcept {
    uint8_t tag = static_cast<uint8_t>(kind);
    uint64_t h = fnv1a_bytes(&tag, 1, kFnvOffset);
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        h ^= static_cast<uint64_t>(c);
        h *= kFnvPrime;
    }
    return h;
}

inline uint64_t hash_u32_pair(TermKind kind, uint32_t a, uint32_t b) noexcept {
    uint8_t buf[9];
    buf[0] = static_cast<uint8_t>(kind);
    std::memcpy(buf + 1, &a, 4);
    std::memcpy(buf + 5, &b, 4);
    return fnv1a_bytes(buf, sizeof(buf), kFnvOffset);
}

inline uint64_t hash_u32_triple(TermKind kind, uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint8_t buf[13];
    buf[0] = static_cast<uint8_t>(kind);
    std::memcpy(buf + 1, &a, 4);
    std::memcpy(buf + 5, &b, 4);
    std::memcpy(buf + 9, &c, 4);
    return fnv1a_bytes(buf, sizeof(buf), kFnvOffset);
}

inline uint64_t hash_entity(EntityKind kind, std::string_view canon_lower) noexcept {
    uint8_t tag = static_cast<uint8_t>(0x80u | static_cast<uint8_t>(kind));
    uint64_t h = fnv1a_bytes(&tag, 1, kFnvOffset);
    h = fnv1a_bytes(canon_lower.data(), canon_lower.size(), h);
    return h;
}

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool is_ascii_alpha(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_ascii_digit(unsigned char c) noexcept {
    return c >= '0' && c <= '9';
}

inline bool is_ascii_alnum(unsigned char c) noexcept {
    return is_ascii_alpha(c) || is_ascii_digit(c);
}

inline bool is_ident_start(unsigned char c) noexcept {
    return is_ascii_alpha(c) || c == '_';
}

inline bool is_ident_char(unsigned char c) noexcept {
    return is_ascii_alnum(c) || c == '_';
}

inline bool is_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

inline std::string to_lower_copy(std::string_view s) {
    std::string out;
    out.resize(s.size());
    for (size_t i = 0; i < s.size(); ++i) out[i] = ascii_lower(s[i]);
    return out;
}

inline bool contains_ci(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty() || hay.size() < needle.size()) return false;
    const size_t lim = hay.size() - needle.size();
    for (size_t i = 0; i <= lim; ++i) {
        size_t j = 0;
        for (; j < needle.size(); ++j) {
            if (ascii_lower(hay[i + j]) != ascii_lower(needle[j])) break;
        }
        if (j == needle.size()) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// UTF-8 decoding & CJK classification
// -----------------------------------------------------------------------------
inline uint32_t next_utf8_cp(std::string_view s, size_t& i) noexcept {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80u) {
        ++i;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if ((c1 & 0xC0u) == 0x80u) {
            i += 2;
            return ((static_cast<uint32_t>(c0 & 0x1Fu) << 6) | static_cast<uint32_t>(c1 & 0x3Fu));
        }
    } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            i += 3;
            return ((static_cast<uint32_t>(c0 & 0x0Fu) << 12) |
                    (static_cast<uint32_t>(c1 & 0x3Fu) << 6) |
                    static_cast<uint32_t>(c2 & 0x3Fu));
        }
    } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            i += 4;
            return ((static_cast<uint32_t>(c0 & 0x07u) << 18) |
                    (static_cast<uint32_t>(c1 & 0x3Fu) << 12) |
                    (static_cast<uint32_t>(c2 & 0x3Fu) << 6) |
                    static_cast<uint32_t>(c3 & 0x3Fu));
        }
    }
    ++i;
    return 0xFFFDu;
}

inline bool is_cjk_cp(uint32_t cp) noexcept {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0x3040u && cp <= 0x30FFu) ||
           (cp >= 0xAC00u && cp <= 0xD7AFu);
}

// -----------------------------------------------------------------------------
// GPT-2 / Qwen byte-level BPE inverse map (exact match to strata_tokenizer.py)
// -----------------------------------------------------------------------------
const std::array<int16_t, 512>& gpt2_unicode_to_byte() noexcept {
    static const std::array<int16_t, 512> tbl = [] {
        std::array<int16_t, 512> a{};
        a.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = 0x21; b <= 0x7E; ++b) { direct[static_cast<size_t>(b)] = true; a[static_cast<size_t>(b)] = static_cast<int16_t>(b); }
        for (int b = 0xA1; b <= 0xAC; ++b) { direct[static_cast<size_t>(b)] = true; a[static_cast<size_t>(b)] = static_cast<int16_t>(b); }
        for (int b = 0xAE; b <= 0xFF; ++b) { direct[static_cast<size_t>(b)] = true; a[static_cast<size_t>(b)] = static_cast<int16_t>(b); }
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!direct[static_cast<size_t>(b)]) {
                a[static_cast<size_t>(256 + n)] = static_cast<int16_t>(b);
                ++n;
            }
        }
        return a;
    }();
    return tbl;
}

std::string decode_gpt2_bpe_piece(std::string_view piece) {
    const auto& tbl = gpt2_unicode_to_byte();
    std::string out;
    out.reserve(piece.size());
    size_t i = 0;
    while (i < piece.size()) {
        const uint32_t cp = next_utf8_cp(piece, i);
        if (cp < tbl.size() && tbl[cp] >= 0) {
            out.push_back(static_cast<char>(static_cast<uint8_t>(tbl[cp])));
        } else {
            return std::string(piece);  // Not a pure GPT-2 byte-mapped piece (e.g. raw UTF-8/special)
        }
    }
    return out;
}

std::string decode_spm_piece(std::string_view piece) {
    std::string out;
    out.reserve(piece.size());
    for (size_t i = 0; i < piece.size();) {
        if (i + 2 < piece.size() &&
            static_cast<unsigned char>(piece[i]) == 0xE2u &&
            static_cast<unsigned char>(piece[i + 1]) == 0x96u &&
            static_cast<unsigned char>(piece[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(piece[i]);
            ++i;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Stop-word & language keyword filters (zero heap allocation, fast hash lookup)
// -----------------------------------------------------------------------------
bool is_en_stopword(std::string_view lw) noexcept {
    static const std::unordered_set<std::string_view> kStop = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "been", "will", "would", "could", "should", "into",
        "onto", "about", "there", "their", "they", "them", "then", "than", "what",
        "when", "where", "which", "while", "some", "such", "also", "only", "just",
        "more", "most", "very", "much", "many", "each", "other", "over", "under",
        "your", "our", "its", "not", "but", "can", "you", "who", "how", "why",
        "does", "did", "doing", "done", "here", "these", "those", "being", "through",
        "during", "between", "after", "above", "below", "because", "please", "tell",
        "give", "find", "show", "make", "using", "used",
    };
    return kStop.find(lw) != kStop.end();
}

bool is_code_keyword(std::string_view lw) noexcept {
    static const std::unordered_set<std::string_view> kKw = {
        "if", "else", "elif", "for", "while", "do", "switch", "case", "default",
        "break", "continue", "return", "try", "catch", "except", "finally", "throw",
        "raise", "import", "from", "as", "pass", "yield", "await", "async", "with",
        "and", "or", "not", "in", "is", "true", "false", "none", "null", "nullptr",
        "void", "int", "int32_t", "int64_t", "uint32_t", "uint64_t", "size_t", "float",
        "double", "bool", "char", "auto", "const", "constexpr", "static", "inline",
        "extern", "virtual", "override", "final", "public", "private", "protected",
        "struct", "class", "enum", "union", "typedef", "using", "namespace", "template",
        "typename", "sizeof", "decltype", "new", "delete", "this", "self", "super",
        "let", "var", "mut", "pub", "fn", "func", "function", "def", "impl", "trait",
        "interface", "type", "export", "module", "package", "require", "include",
        "define", "ifdef", "ifndef", "endif", "pragma", "std", "print", "printf",
        "fprintf", "console", "log", "len", "str", "list", "dict", "set", "map",
        "vector", "string", "assert", "static_cast", "reinterpret_cast", "const_cast",
        "the", "and", "for", "that", "this", "what", "when", "where", "which", "who",
        "now", "then", "also", "here", "there", "please", "update", "change", "rename",
        "actually", "instead", "current", "latest", "new", "old", "value", "values",
        "note", "file", "line", "error", "warning", "info", "debug", "return",
    };
    return kKw.find(lw) != kKw.end();
}

bool is_query_format_stopword(std::string_view lw) noexcept {
    static const std::unordered_set<std::string_view> kFmt = {
        "json", "yaml", "yml", "xml", "csv", "markdown", "object", "objects",
        "key", "keys", "only", "all", "return", "extract", "format", "archive",
        "output", "reply", "provide", "find", "list", "entire", "across",
        "entry", "entries", "following", "separated", "commas", "comma",
        "exact", "directly", "compute", "sequentially", "order", "step",
        "section", "document", "text", "string", "integer", "integers",
        "number", "numbers", "line", "lines", "single", "final", "each",
        "copies", "copy", "current", "right", "hand", "side", "after",
    };
    return kFmt.find(lw) != kFmt.end();
}

bool is_known_code_ext(std::string_view ext) noexcept {
    static const std::unordered_set<std::string_view> kExt = {
        "cpp", "cc", "cxx", "c", "hpp", "hh", "hxx", "h", "cu", "cuh", "hip",
        "py", "pyi", "rs", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java",
        "kt", "swift", "cs", "rb", "php", "lua", "sh", "bash", "ps1", "bat",
        "json", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "xml", "sql",
        "cmake", "mk", "md", "txt", "csv", "tsv", "proto", "thrift", "graphql",
    };
    return kExt.find(ext) != kExt.end();
}

float term_kind_weight(TermKind k) noexcept {
    switch (k) {
        case TermKind::Entity: return 3.2f;
        case TermKind::File: return 2.8f;
        case TermKind::Symbol: return 2.4f;
        case TermKind::Cjk3: return 2.4f;
        case TermKind::Number: return 2.0f;
        case TermKind::Cjk2: return 1.8f;
        case TermKind::TokenBigram: return 1.8f;
        case TermKind::Word: return 1.0f;
        case TermKind::TokenId: return 1.0f;
        case TermKind::Cjk1: return 0.65f;
    }
    return 1.0f;
}

// -----------------------------------------------------------------------------
// Extracted per-record / per-query features
// -----------------------------------------------------------------------------
struct TermCount {
    uint64_t hash = 0;
    uint16_t tf = 0;
    TermKind kind = TermKind::Word;
};

struct EntityDef {
    uint64_t key_hash = 0;
    EntityKind kind = EntityKind::Variable;
    bool is_overwrite = false;
};

struct EntityRef {
    uint64_t key_hash = 0;
    EntityKind kind = EntityKind::Variable;
};

struct ExtractedFeatures {
    std::vector<TermCount> terms;
    std::vector<EntityDef> defined_entities;
    std::vector<EntityRef> referenced_entities;
    std::vector<uint64_t> query_entity_hashes;
    std::string detected_file_basename;
    float salience = 0.0f;
};

void add_term_count(std::unordered_map<uint64_t, std::pair<uint16_t, TermKind>>& acc,
                    uint64_t h, TermKind kind, uint16_t inc = 1) {
    auto it = acc.find(h);
    if (it == acc.end()) {
        acc.emplace(h, std::make_pair(inc, kind));
    } else {
        uint32_t v = static_cast<uint32_t>(it->second.first) + inc;
        it->second.first = static_cast<uint16_t>(std::min<uint32_t>(v, 65535u));
        if (term_kind_weight(kind) > term_kind_weight(it->second.second)) {
            it->second.second = kind;
        }
    }
}

void emit_sub_identifiers(std::string_view raw,
                          std::unordered_map<uint64_t, std::pair<uint16_t, TermKind>>& acc,
                          bool is_query) {
    // Split on '_', '-', '/', '.', ':' AND CamelCase boundaries.
    size_t start = 0;
    for (size_t i = 0; i <= raw.size(); ++i) {
        bool sep = (i == raw.size());
        bool camel = false;
        if (!sep) {
            const unsigned char c = static_cast<unsigned char>(raw[i]);
            if (c == '_' || c == '-' || c == '/' || c == '\\' || c == '.' || c == ':') {
                sep = true;
            } else if (i > start && c >= 'A' && c <= 'Z') {
                const unsigned char prev = static_cast<unsigned char>(raw[i - 1]);
                if (prev >= 'a' && prev <= 'z') {
                    camel = true;
                } else if (i + 1 < raw.size()) {
                    const unsigned char next = static_cast<unsigned char>(raw[i + 1]);
                    if (prev >= 'A' && prev <= 'Z' && next >= 'a' && next <= 'z') {
                        camel = true;
                    }
                }
            }
        }
        if (sep || camel) {
            if (i > start) {
                std::string_view part = raw.substr(start, i - start);
                if (part.size() >= 2 && part.size() <= 48) {
                    std::string lw = to_lower_copy(part);
                    if (!is_en_stopword(lw)) {
                        add_term_count(acc, hash_term(TermKind::Word, lw), TermKind::Word);
                    }
                    bool all_dig = true;
                    for (unsigned char ch : part) {
                        if (!is_ascii_digit(ch)) { all_dig = false; break; }
                    }
                    if (all_dig && part.size() >= 2) {
                        add_term_count(acc, hash_term(TermKind::Number, lw), TermKind::Number);
                    }
                } else if (is_query && part.size() == 1 && is_ascii_alpha(static_cast<unsigned char>(part[0]))) {
                    // Single letter sub-token in e.g. var_x -> already covered by full symbol
                }
            }
            start = sep ? (i + 1) : i;
        }
    }
}

bool is_generic_local_var(std::string_view lw) noexcept {
    static const std::unordered_set<std::string_view> kLocals = {
        "it", "id", "ok", "rc", "fd", "sz", "hi", "lo", "st", "en", "ch", "ln", "pt", "fn",
        "op", "rv", "ret", "res", "err", "out", "val", "idx", "cnt", "pos", "len", "end",
        "cur", "tmp", "buf", "ptr", "dst", "src", "sum", "max", "min", "cap", "row", "col",
        "off", "bit", "key", "tag", "msg", "str", "num", "avg", "acc", "top", "rem", "lim",
        "gap", "dir", "ext", "cfg", "dev", "ctx", "req", "rsp", "vec", "obj", "arg", "opt",
        "env", "log", "hit", "run", "act", "age", "raw", "mid", "pre", "sub", "ref", "def",
        "var", "sym", "tok", "tid", "pid", "uid", "gid", "eof", "step", "size", "count",
        "index", "value", "error", "state", "result", "bytes", "offset", "status", "found",
        "ready", "valid", "total", "start", "first", "second", "next", "prev", "last", "flag",
        "mode", "name", "path", "line", "text", "data", "item", "node", "slot", "rank", "head",
        "tail", "base", "mask", "done", "keep", "need", "want", "used", "free", "left", "right",
    };
    return kLocals.find(lw) != kLocals.end();
}

bool is_plausible_var_name(std::string_view tok) noexcept {
    if (tok.empty() || tok.size() > 64) return false;
    if (!is_ident_start(static_cast<unsigned char>(tok[0]))) return false;
    for (unsigned char c : tok) {
        if (!is_ident_char(c)) return false;
    }
    if (tok.size() == 1) {
        // Allow uppercase single-letter variables (A, B, C, X, Y, Z) only (skip C++ loop vars i,j,k,n,x,y,z).
        const unsigned char c = static_cast<unsigned char>(tok[0]);
        return (c >= 'A' && c <= 'Z');
    }
    std::string lw = to_lower_copy(tok);
    if (is_code_keyword(lw)) return false;
    // Allow ALL_CAPS / snake_case / CamelCase even if lowercase stem is common, skip plain lowercase generic locals.
    bool has_upper_or_under = false;
    for (unsigned char c : tok) {
        if (c == '_' || (c >= 'A' && c <= 'Z')) { has_upper_or_under = true; break; }
    }
    if (!has_upper_or_under && is_generic_local_var(lw)) return false;
    return true;
}

bool has_update_verb(std::string_view line) noexcept {
    // English & Chinese explicit update/overwrite cues.
    static constexpr std::string_view kEnCues[] = {
        "update", "updated", "change", "changed", "rename", "renamed", "replace",
        "replaced", "overwrite", "overwritten", "reassign", "reassigned", "actually",
        "instead", "new value", "set ", "now ", "switched to", "migrated to",
    };
    for (auto cue : kEnCues) {
        if (contains_ci(line, cue)) return true;
    }
    static constexpr std::string_view kZhCues[] = {
        "\xE4\xBF\xAE\xE6\x94\xB9",  // 修改
        "\xE6\x9B\xB4\xE6\x96\xB0",  // 更新
        "\xE6\x94\xB9\xE4\xB8\xBA",  // 改为
        "\xE6\x9B\xBF\xE6\x8D\xA2",  // 替换
        "\xE9\x87\x8D\xE5\x91\xBD\xE5\x90\x8D",  // 重命名
        "\xE5\x8F\x98\xE6\x9B\xB4",  // 变更
        "\xE8\xA6\x86\xE7\x9B\x96",  // 覆盖
    };
    for (auto cue : kZhCues) {
        if (line.find(cue) != std::string_view::npos) return true;
    }
    return false;
}

bool is_history_or_diff_query(std::string_view q) noexcept {
    static constexpr std::string_view kEnUnconditional[] = {
        "history", "diff", "changelog", "changed from", "used to",
    };
    for (auto cue : kEnUnconditional) {
        if (contains_ci(q, cue)) return true;
    }
    // Temporal/legacy cues that can appear in negated exclusions like
    // "do NOT use the old superseded parameter names or old dataclass field names".
    // Only treat as a history query when an occurrence is NOT preceded by a negation
    // in the same sentence/clause (up to 64 bytes back).
    static constexpr std::string_view kEnNegatable[] = {
        "previous", "previously", "earlier", "before", "old ", "old_",
        "original", "former", "prior",
    };
    static constexpr std::string_view kNegCues[] = {
        "not ", "n't ", "never ", "avoid ", "without ", "instead of ", "rather than ", "no longer ",
    };
    const std::string lq = to_lower_copy(q);
    for (auto cue : kEnNegatable) {
        size_t pos = 0;
        while ((pos = lq.find(cue, pos)) != std::string::npos) {
            size_t clause_start = (pos > 64) ? (pos - 64) : 0;
            for (size_t k = pos; k > clause_start; --k) {
                const char ch = lq[k - 1];
                if (ch == '.' || ch == '!' || ch == '?' || ch == ';' || ch == '\n') {
                    clause_start = k;
                    break;
                }
            }
            const std::string_view prefix(lq.data() + clause_start, pos - clause_start);
            bool negated = false;
            for (auto nc : kNegCues) {
                if (prefix.find(nc) != std::string_view::npos) {
                    negated = true;
                    break;
                }
            }
            if (!negated) return true;
            pos += cue.size();
        }
    }
    static constexpr std::string_view kZh[] = {
        "\xE5\x8E\x86\xE5\x8F\xB2",  // 历史
        "\xE4\xB9\x8B\xE5\x89\x8D",  // 之前
        "\xE5\x8E\x9F\xE6\x9D\xA5",  // 原来
        "\xE5\x8E\x9F\xE5\x80\xBC",  // 原值
        "\xE6\x97\xA7",              // 旧
        "\xE5\x8F\x98\xE6\x9B\xB4",  // 变更
        "\xE5\xAF\xB9\xE6\xAF\x94",  // 对比
    };
    for (auto cue : kZh) {
        if (q.find(cue) != std::string_view::npos) return true;
    }
    return false;
}

bool is_all_values_query(std::string_view q) noexcept {
    static constexpr std::string_view kEn[] = {
        "all ", "every ", "list all", "all the", "multiple", "both ", "each of",
        "extract all", "find all", "what are the values", "values for", "all values",
    };
    for (auto cue : kEn) {
        if (contains_ci(q, cue)) return true;
    }
    static constexpr std::string_view kZh[] = {
        "\xE6\x89\x80\xE6\x9C\x89",  // 所有
        "\xE5\x85\xA8\xE9\x83\xA8",  // 全部
        "\xE5\x88\x97\xE5\x87\xBA",  // 列出
        "\xE5\x88\x86\xE5\x88\xAB",  // 分别
    };
    for (auto cue : kZh) {
        if (q.find(cue) != std::string_view::npos) return true;
    }
    return false;
}

// Fast zero-regex feature, salience, and entity/relation extractor.
ExtractedFeatures extract_features(std::string_view text,
                                   const int32_t* tokens,
                                   size_t tok_count,
                                   bool is_query,
                                   std::string_view inherited_file_basename = {}) {
    ExtractedFeatures feat;
    std::unordered_map<uint64_t, std::pair<uint16_t, TermKind>> term_acc;
    term_acc.reserve(std::min<size_t>(256, 16 + text.size() / 6));

    std::unordered_set<uint64_t> def_seen;
    std::unordered_set<uint64_t> ref_seen;
    std::unordered_set<uint64_t> qent_seen;

    auto add_def = [&](EntityKind kind, std::string_view name, bool is_overwrite) {
        if (name.empty() || name.size() > 96) return;
        std::string lw = to_lower_copy(name);
        const uint64_t eh = hash_entity(kind, lw);
        if (def_seen.insert(eh).second) {
            feat.defined_entities.push_back({eh, kind, is_overwrite});
        }
        add_term_count(term_acc, hash_term(TermKind::Entity, lw), TermKind::Entity);
    };

    auto add_ref = [&](EntityKind kind, std::string_view name) {
        if (name.empty() || name.size() > 96) return;
        std::string lw = to_lower_copy(name);
        const uint64_t eh = hash_entity(kind, lw);
        if (ref_seen.insert(eh).second) {
            feat.referenced_entities.push_back({eh, kind});
        }
        if (is_query) {
            if (qent_seen.insert(eh).second) {
                feat.query_entity_hashes.push_back(eh);
            }
            add_term_count(term_acc, hash_term(TermKind::Entity, lw), TermKind::Entity);
        }
    };

    // Fallback: pure token-ID indexing when decoded text is empty.
    if (text.empty()) {
        if (tokens != nullptr && tok_count > 0) {
            for (size_t i = 0; i < tok_count; ++i) {
                const uint32_t id = static_cast<uint32_t>(tokens[i]);
                add_term_count(term_acc, hash_u32_pair(TermKind::TokenId, id, 0), TermKind::TokenId);
                if (i + 1 < tok_count) {
                    const uint32_t id2 = static_cast<uint32_t>(tokens[i + 1]);
                    add_term_count(term_acc, hash_u32_pair(TermKind::TokenBigram, id, id2), TermKind::TokenBigram);
                }
            }
            feat.salience = 0.5f;
        }
        feat.terms.reserve(term_acc.size());
        for (const auto& kv : term_acc) {
            feat.terms.push_back({kv.first, kv.second.first, kv.second.second});
        }
        return feat;
    }

    bool has_file_anchor = false;
    bool has_code_def = false;
    bool has_error_trace = false;
    bool has_var_assign = false;
    bool has_config_kv = false;
    bool has_needle_cue = false;
    int rare_sym_count = 0;
    int number_count = 0;
    int quoted_count = 0;

    std::string active_file_base(inherited_file_basename);

    // ---- Pass 1: Lexical scan (words, symbols, hyphen-keys, paths, numbers, quotes, CJK) ----
    std::vector<uint32_t> cjk_run;
    cjk_run.reserve(32);

    auto flush_cjk = [&]() {
        const size_t n = cjk_run.size();
        if (n == 0) return;
        if (n == 1) {
            add_term_count(term_acc, hash_u32_pair(TermKind::Cjk1, cjk_run[0], 0), TermKind::Cjk1);
        } else {
            for (size_t j = 0; j + 1 < n; ++j) {
                add_term_count(term_acc, hash_u32_pair(TermKind::Cjk2, cjk_run[j], cjk_run[j + 1]), TermKind::Cjk2);
            }
            for (size_t j = 0; j + 2 < n; ++j) {
                add_term_count(term_acc, hash_u32_triple(TermKind::Cjk3, cjk_run[j], cjk_run[j + 1], cjk_run[j + 2]), TermKind::Cjk3);
            }
            if (is_query && n <= 4) {
                for (uint32_t cp : cjk_run) {
                    add_term_count(term_acc, hash_u32_pair(TermKind::Cjk1, cp, 0), TermKind::Cjk1);
                }
            }
        }
        cjk_run.clear();
    };

    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);

        // Quoted strings / backticked symbols boost
        if (c == '"' || c == '\'' || c == '`') {
            flush_cjk();
            const char qch = static_cast<char>(c);
            size_t j = i + 1;
            while (j < text.size() && j - i <= 80 && text[j] != qch && text[j] != '\n') ++j;
            if (j < text.size() && text[j] == qch && j > i + 1) {
                std::string_view inner = text.substr(i + 1, j - i - 1);
                ++quoted_count;
                if (qch == '`' && inner.size() >= 1 && inner.size() <= 64) {
                    bool simple_sym = true;
                    for (unsigned char ch : inner) {
                        if (!(is_ident_char(ch) || ch == '-' || ch == '.' || ch == '/' || ch == ':')) {
                            simple_sym = false;
                            break;
                        }
                    }
                    if (simple_sym) {
                        std::string lw = to_lower_copy(inner);
                        add_term_count(term_acc, hash_term(TermKind::Symbol, lw), TermKind::Symbol);
                        if (is_plausible_var_name(inner)) {
                            add_ref(EntityKind::Variable, inner);
                            add_ref(EntityKind::CodeSymbol, inner);
                        }
                    }
                }
            }
            ++i;
            continue;
        }

        // Non-ASCII UTF-8 (Chinese/CJK)
        if (c >= 0x80u) {
            const uint32_t cp = next_utf8_cp(text, i);
            if (is_cjk_cp(cp)) {
                cjk_run.push_back(cp);
            } else {
                flush_cjk();
            }
            continue;
        }

        flush_cjk();

        // File path or compound identifier/symbol/number
        if (is_ascii_alnum(c) || c == '_' ||
            ((c == '.' || c == '/') && i + 1 < text.size() &&
             (is_ascii_alnum(static_cast<unsigned char>(text[i + 1])) || text[i + 1] == '_' || text[i + 1] == '/'))) {
            const size_t start = i;
            bool has_slash = false;
            bool has_dot = false;
            bool has_dash = false;
            bool has_under = false;
            bool has_upper = false;
            bool has_lower = false;
            bool has_digit = false;
            while (i < text.size()) {
                const unsigned char ch = static_cast<unsigned char>(text[i]);
                if (is_ascii_alnum(ch) || ch == '_') {
                    if (ch == '_') has_under = true;
                    else if (ch >= 'A' && ch <= 'Z') has_upper = true;
                    else if (ch >= 'a' && ch <= 'z') has_lower = true;
                    else if (ch >= '0' && ch <= '9') has_digit = true;
                    ++i;
                } else if ((ch == '-' || ch == '.' || ch == '/' || ch == '\\') &&
                           (i > start || ch == '.' || ch == '/') &&
                           i + 1 < text.size() &&
                           (is_ascii_alnum(static_cast<unsigned char>(text[i + 1])) || text[i + 1] == '_' || text[i + 1] == '/')) {
                    if (ch == '/') has_slash = true;
                    else if (ch == '\\') has_slash = true;
                    else if (ch == '.') has_dot = true;
                    else if (ch == '-') has_dash = true;
                    ++i;
                } else {
                    break;
                }
            }
            if (i == start) {
                ++i;
                continue;
            }

            std::string_view tok = text.substr(start, i - start);
            // Strip leading punctuation dots/slashes
            while (!tok.empty() && (tok.front() == '.' || tok.front() == '/')) tok.remove_prefix(1);
            if (tok.empty() || tok.size() > 128) continue;

            // Check if file path (has extension or slash+extension)
            bool is_file = false;
            if (has_dot) {
                const size_t dot_pos = tok.rfind('.');
                if (dot_pos != std::string_view::npos && dot_pos + 1 < tok.size() && tok.size() - dot_pos - 1 <= 8) {
                    std::string ext = to_lower_copy(tok.substr(dot_pos + 1));
                    if (is_known_code_ext(ext)) {
                        is_file = true;
                    }
                }
            }
            if (is_file) {
                has_file_anchor = true;
                std::string norm;
                norm.reserve(tok.size());
                for (char ch : tok) norm.push_back(ch == '\\' ? '/' : ascii_lower(ch));
                add_term_count(term_acc, hash_term(TermKind::File, norm), TermKind::File);
                const size_t sl = norm.rfind('/');
                std::string_view base = (sl == std::string::npos) ? std::string_view(norm) : std::string_view(norm).substr(sl + 1);
                add_term_count(term_acc, hash_term(TermKind::File, base), TermKind::File);
                if (feat.detected_file_basename.empty()) feat.detected_file_basename = std::string(base);
                active_file_base = std::string(base);
                add_ref(EntityKind::FilePath, norm);
                add_ref(EntityKind::FilePath, base);
                emit_sub_identifiers(norm, term_acc, is_query);

                // Check for `:line_number` right after file path (stack trace!)
                if (i + 1 < text.size() && text[i] == ':' && is_ascii_digit(static_cast<unsigned char>(text[i + 1]))) {
                    size_t ln_end = i + 1;
                    while (ln_end < text.size() && is_ascii_digit(static_cast<unsigned char>(text[ln_end]))) ++ln_end;
                    std::string_view ln = text.substr(i + 1, ln_end - (i + 1));
                    add_term_count(term_acc, hash_term(TermKind::Number, ln), TermKind::Number);
                    has_error_trace = true;
                }
                continue;
            }

            // Pure number or hex literal (e.g. 0x1a2b, 849203, 9091)
            const bool is_hex = (tok.size() >= 3 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X'));
            const bool is_pure_num = (!has_upper && !has_lower && !has_under && !has_slash && has_digit);
            if (is_hex || is_pure_num) {
                if (tok.size() >= 2) {
                    std::string lw = to_lower_copy(tok);
                    add_term_count(term_acc, hash_term(TermKind::Number, lw), TermKind::Number);
                    if (tok.size() >= 3) ++number_count;
                }
                continue;
            }

            // Single-letter identifier (e.g. A, B, C, X, Y, Z)
            if (tok.size() == 1) {
                if (is_query && is_plausible_var_name(tok)) {
                    // In queries like "What is A?" or "current ALPHA and B"
                    const unsigned char ch0 = static_cast<unsigned char>(tok[0]);
                    if (ch0 >= 'A' && ch0 <= 'Z') {
                        add_ref(EntityKind::Variable, tok);
                    }
                }
                continue;
            }

            // Compound symbol / CamelCase / snake_case / kebab-case / ALL_CAPS / alnum code
            const bool is_camel = has_upper && has_lower &&
                                  (tok[0] >= 'a' && tok[0] <= 'z' ? true : [&]() {
                                      for (size_t k = 1; k < tok.size(); ++k) {
                                          if (tok[k] >= 'A' && tok[k] <= 'Z' && tok[k - 1] >= 'a' && tok[k - 1] <= 'z') return true;
                                      }
                                      return false;
                                  }());
            const bool is_all_caps = has_upper && !has_lower && tok.size() >= 2;
            const bool is_alnum_code = has_digit && (has_upper || has_lower);
            const bool is_symbol = has_under || has_dash || is_camel || is_all_caps || is_alnum_code || has_dot || has_slash;

            std::string lw = to_lower_copy(tok);
            if (is_query && is_query_format_stopword(lw)) {
                // Prevent generic output-format instructions ("Return ONLY a JSON object with keys...")
                // from hijacking lexical retrieval with C++ parser / boilerplate matches.
                continue;
            }
            if (is_symbol) {
                ++rare_sym_count;
                add_term_count(term_acc, hash_term(TermKind::Symbol, lw), TermKind::Symbol);
                emit_sub_identifiers(tok, term_acc, is_query);
                if (is_query && !is_code_keyword(lw)) {
                    if (is_all_caps || has_under || is_camel) {
                        add_ref(EntityKind::Variable, tok);
                        add_ref(EntityKind::CodeSymbol, tok);
                        add_ref(EntityKind::ConfigKey, tok);
                    }
                }
            } else {
                if (!is_en_stopword(lw)) {
                    add_term_count(term_acc, hash_term(TermKind::Word, lw), TermKind::Word);
                }
                // Capitalized proper/variable token in query (e.g. "ALPHA", "Beta", "Nebula")
                if (is_query && tok[0] >= 'A' && tok[0] <= 'Z' && !is_code_keyword(lw) && !is_en_stopword(lw)) {
                    add_ref(EntityKind::Variable, tok);
                    add_ref(EntityKind::CodeSymbol, tok);
                }
            }
            continue;
        }
        ++i;
    }
    flush_cjk();

    // ---- Pass 2: Line-level coding anchors, assignments, overwrite defs & graph references ----
    size_t line_start = 0;
    while (line_start < text.size()) {
        size_t line_end = text.find('\n', line_start);
        if (line_end == std::string_view::npos) line_end = text.size();
        std::string_view line = text.substr(line_start, line_end - line_start);
        line_start = (line_end < text.size()) ? (line_end + 1) : text.size();

        // Trim leading whitespace
        while (!line.empty() && is_space(static_cast<unsigned char>(line.front()))) line.remove_prefix(1);
        while (!line.empty() && is_space(static_cast<unsigned char>(line.back()))) line.remove_suffix(1);
        if (line.empty()) continue;

        const bool line_has_update = has_update_verb(line);

        // Error / traceback / assertion detection
        if (contains_ci(line, "traceback") || contains_ci(line, "assertion") ||
            contains_ci(line, "exception") || contains_ci(line, "error:") ||
            contains_ci(line, "segfault") || contains_ci(line, "panic:") ||
            contains_ci(line, "failed:") || contains_ci(line, "stack trace") ||
            line.find("\xE6\x8A\xA5\xE9\x94\x99") != std::string_view::npos ||  // 报错
            line.find("\xE5\xBC\x82\xE5\xB8\xB8") != std::string_view::npos) {  // 异常
            has_error_trace = true;
        }

        // Needle / passkey / Chinese fact anchor cues
        if (contains_ci(line, "passkey") || contains_ci(line, "magic number") ||
            contains_ci(line, "secret") || contains_ci(line, "password") ||
            contains_ci(line, "api_key") || contains_ci(line, "endpoint") ||
            contains_ci(line, "port") || contains_ci(line, "remember") ||
            contains_ci(line, "important") || contains_ci(line, "signature") ||
            line.find("\xE5\xAF\x86\xE7\xA0\x81") != std::string_view::npos ||  // 密码
            line.find("\xE5\xAF\x86\xE9\x92\xA5") != std::string_view::npos ||  // 密钥
            line.find("\xE5\x8F\x98\xE9\x87\x8F") != std::string_view::npos ||  // 变量
            line.find("\xE9\x85\x8D\xE7\xBD\xAE") != std::string_view::npos ||  // 配置
            line.find("\xE4\xBF\xAE\xE6\x94\xB9\xE4\xB8\xBA") != std::string_view::npos ||  // 修改为
            line.find("\xE6\x9B\xB4\xE6\x96\xB0\xE4\xB8\xBA") != std::string_view::npos) {  // 更新为
            has_needle_cue = true;
        }

        if (is_query) {
            // In queries, also capture explicit `var =` or function calls `foo(` as entity targets
            for (size_t p = 0; p < line.size(); ++p) {
                if (line[p] == '(' && p > 0) {
                    size_t end_id = p;
                    while (end_id > 0 && line[end_id - 1] == ' ') --end_id;
                    size_t st = end_id;
                    while (st > 0 && is_ident_char(static_cast<unsigned char>(line[st - 1]))) --st;
                    if (end_id > st) {
                        std::string_view fn = line.substr(st, end_id - st);
                        std::string lw = to_lower_copy(fn);
                        if (fn.size() >= 2 && !is_code_keyword(lw)) {
                            add_ref(EntityKind::CodeSymbol, fn);
                        }
                    }
                }
            }
            continue;
        }

        // ---- Record-only definition & relation parsing ----
        // Split statements on ';' for lines like `A = 10; B = A; C = B`
        size_t stmt_pos = 0;
        while (stmt_pos < line.size()) {
            size_t semi = line.find(';', stmt_pos);
            if (semi == std::string_view::npos) semi = line.size();
            std::string_view stmt = line.substr(stmt_pos, semi - stmt_pos);
            stmt_pos = (semi < line.size()) ? (semi + 1) : line.size();

            while (!stmt.empty() && is_space(static_cast<unsigned char>(stmt.front()))) stmt.remove_prefix(1);
            while (!stmt.empty() && is_space(static_cast<unsigned char>(stmt.back()))) stmt.remove_suffix(1);
            if (stmt.empty() || stmt.starts_with("//")) continue;

            // Helper: tokenize leading words of stmt
            auto next_ident_at = [&](size_t& pos) -> std::string_view {
                while (pos < stmt.size() && !is_ident_start(static_cast<unsigned char>(stmt[pos]))) ++pos;
                size_t s = pos;
                while (pos < stmt.size() && is_ident_char(static_cast<unsigned char>(stmt[pos]))) ++pos;
                return stmt.substr(s, pos - s);
            };

            // 1) Explicit code definition keywords at start of statement:
            //    def / async def / class / struct / enum / fn / pub fn / function / interface / template
            {
                size_t p = 0;
                std::string_view w0 = next_ident_at(p);
                std::string lw0 = to_lower_copy(w0);
                // Skip leading visibility / storage qualifiers
                while (lw0 == "pub" || lw0 == "public" || lw0 == "private" || lw0 == "protected" ||
                       lw0 == "async" || lw0 == "export" || lw0 == "static" || lw0 == "inline" ||
                       lw0 == "virtual" || lw0 == "extern" || lw0 == "constexpr") {
                    w0 = next_ident_at(p);
                    lw0 = to_lower_copy(w0);
                }
                if (lw0 == "def" || lw0 == "class" || lw0 == "struct" || lw0 == "enum" ||
                    lw0 == "fn" || lw0 == "func" || lw0 == "function" || lw0 == "interface" ||
                    lw0 == "trait" || lw0 == "type") {
                    std::string_view name = next_ident_at(p);
                    if (to_lower_copy(name) == "class" && lw0 == "enum") {
                        name = next_ident_at(p);
                    }
                    if (name.size() >= 2 && !is_code_keyword(to_lower_copy(name))) {
                        has_code_def = true;
                        add_def(EntityKind::CodeSymbol, name, true);
                        if (!active_file_base.empty()) {
                            std::string scoped = active_file_base + "::" + to_lower_copy(name);
                            add_def(EntityKind::CodeSymbol, scoped, true);
                        }
                    }
                } else if (lw0 == "template") {
                    has_code_def = true;
                } else {
                    // C/C++ style function definition: `<ret_type> [Cls::]func_name(...)`
                    const size_t lparen = stmt.find('(');
                    const size_t eq_pos = stmt.find('=');
                    if (lparen != std::string_view::npos && lparen > 2 &&
                        (eq_pos == std::string_view::npos || lparen < eq_pos)) {
                        size_t id_end = lparen;
                        while (id_end > 0 && stmt[id_end - 1] == ' ') --id_end;
                        size_t id_st = id_end;
                        while (id_st > 0 && is_ident_char(static_cast<unsigned char>(stmt[id_st - 1]))) --id_st;
                        if (id_end > id_st && id_st > 0) {
                            std::string_view fn_name = stmt.substr(id_st, id_end - id_st);
                            std::string lfn = to_lower_copy(fn_name);
                            // Must have a return type token before fn_name (not a bare call `foo(...)`)
                            size_t pre = id_st;
                            while (pre > 0 && (stmt[pre - 1] == ' ' || stmt[pre - 1] == '*' ||
                                               stmt[pre - 1] == '&' || stmt[pre - 1] == ':')) --pre;
                            const bool has_ret_or_scope = (pre > 0 && (is_ident_char(static_cast<unsigned char>(stmt[pre - 1])) ||
                                                                       stmt[pre - 1] == '>'));
                            const bool looks_like_def =
                                has_ret_or_scope &&
                                (stmt.find('{') != std::string_view::npos ||
                                 stmt.back() == ')' ||
                                 contains_ci(stmt, "const") ||
                                 contains_ci(stmt, "noexcept") ||
                                 contains_ci(stmt, "override"));
                            if (looks_like_def && fn_name.size() >= 2 && !is_code_keyword(lfn) &&
                                lw0 != "return" && lw0 != "if" && lw0 != "while" && lw0 != "for" && lw0 != "switch") {
                                has_code_def = true;
                                add_def(EntityKind::CodeSymbol, fn_name, true);
                                if (!active_file_base.empty()) {
                                    std::string scoped = active_file_base + "::" + lfn;
                                    add_def(EntityKind::CodeSymbol, scoped, true);
                                }
                            }
                        }
                    }
                }
            }

            // 2) Variable / Config / Map-Subscript assignments: `LHS = RHS`, `LHS := RHS`, `MAP[KEY] = RHS`
            //    Scan ALL assignments in stmt (do NOT stop at `step=1` in `[STATE_LOG step=1] SET VAR_ALPHA = 4182`!)
            for (size_t k = 1; k + 1 < stmt.size(); ++k) {
                if (!(stmt[k] == '=' &&
                      stmt[k - 1] != '=' && stmt[k - 1] != '!' &&
                      stmt[k - 1] != '<' && stmt[k - 1] != '>' &&
                      stmt[k + 1] != '=' && stmt[k + 1] != '>')) {
                    continue;
                }
                const size_t eq = k;
                size_t lhs_end = eq;
                if (lhs_end > 0 && stmt[lhs_end - 1] == ':') --lhs_end;
                while (lhs_end > 0 && is_space(static_cast<unsigned char>(stmt[lhs_end - 1]))) --lhs_end;

                // Subscript / Map assignment: `TELEMETRY_TOKEN[shard_delta] = "TK-8361-DE"`
                if (lhs_end > 2 && stmt[lhs_end - 1] == ']') {
                    size_t lb = lhs_end - 1;
                    while (lb > 0 && stmt[lb] != '[' && (lhs_end - lb) <= 64) --lb;
                    if (stmt[lb] == '[' && lb + 1 < lhs_end - 1) {
                        std::string_view key = stmt.substr(lb + 1, lhs_end - 1 - (lb + 1));
                        while (!key.empty() && (is_space(static_cast<unsigned char>(key.front())) || key.front() == '"' || key.front() == '\'')) key.remove_prefix(1);
                        while (!key.empty() && (is_space(static_cast<unsigned char>(key.back())) || key.back() == '"' || key.back() == '\'')) key.remove_suffix(1);
                        if (key.size() >= 2 && key.size() <= 64 && is_plausible_var_name(key)) {
                            has_var_assign = true;
                            has_config_kv = true;
                            add_def(EntityKind::ConfigKey, key, true);
                            add_def(EntityKind::Variable, key, true);
                        }
                    }
                    continue;
                }

                size_t lhs_st = lhs_end;
                while (lhs_st > 0 && is_ident_char(static_cast<unsigned char>(stmt[lhs_st - 1]))) --lhs_st;
                if (lhs_end > lhs_st) {
                    std::string_view lhs = stmt.substr(lhs_st, lhs_end - lhs_st);
                    std::string_view prefix = stmt.substr(0, lhs_st);
                    while (!prefix.empty() && is_space(static_cast<unsigned char>(prefix.back()))) prefix.remove_suffix(1);
                    size_t pre_word_st = prefix.size();
                    while (pre_word_st > 0 && is_ident_char(static_cast<unsigned char>(prefix[pre_word_st - 1]))) --pre_word_st;
                    std::string pre_lw = to_lower_copy(prefix.substr(pre_word_st));
                    const bool valid_lhs_ctx =
                        prefix.empty() ||
                        prefix.back() == '.' || prefix.back() == '>' || prefix.back() == ':' || prefix.back() == ']' ||
                        pre_lw == "let" || pre_lw == "const" || pre_lw == "var" || pre_lw == "mut" ||
                        pre_lw == "auto" || pre_lw == "int" || pre_lw == "float" || pre_lw == "double" ||
                        pre_lw == "bool" || pre_lw == "string" || pre_lw == "export" || pre_lw == "set" ||
                        pre_lw == "overwrite" || pre_lw == "update" || pre_lw == "now" || pre_lw == "then" ||
                        pre_lw == "finally" || pre_lw == "assign" || pre_lw == "reassign" || pre_lw == "define" ||
                        prefix.size() <= 48;

                    if (valid_lhs_ctx && is_plausible_var_name(lhs)) {
                        has_var_assign = true;
                        add_def(EntityKind::Variable, lhs, true);
                        add_def(EntityKind::ConfigKey, lhs, true);

                        // Parse RHS identifiers up to comment (`#` or `//`) or next `=` as variable dependencies
                        std::string_view rhs = stmt.substr(eq + 1);
                        const size_t hash_cmt = rhs.find('#');
                        const size_t sl_cmt = rhs.find("//");
                        const size_t cmt_end = std::min(hash_cmt, sl_cmt);
                        if (cmt_end != std::string_view::npos) rhs = rhs.substr(0, cmt_end);
                        for (size_t r = 0; r < rhs.size();) {
                            if (rhs[r] == '=') break;
                            if (is_ident_start(static_cast<unsigned char>(rhs[r]))) {
                                size_t rs = r;
                                while (r < rhs.size() && is_ident_char(static_cast<unsigned char>(rhs[r]))) ++r;
                                std::string_view rtok = rhs.substr(rs, r - rs);
                                if (rtok != lhs && is_plausible_var_name(rtok)) {
                                    add_ref(EntityKind::Variable, rtok);
                                }
                            } else {
                                ++r;
                            }
                        }
                    }
                }
            }

            // 3) JSON / YAML config `"key": val` or `KEY_NAME: val`
            {
                const size_t colon = stmt.find(':');
                if (colon != std::string_view::npos && colon > 0 && colon + 1 < stmt.size() &&
                    stmt[colon + 1] != ':') {
                    std::string_view kpart = stmt.substr(0, colon);
                    while (!kpart.empty() && (is_space(static_cast<unsigned char>(kpart.front())) ||
                                              kpart.front() == '"' || kpart.front() == '\'' || kpart.front() == '{' || kpart.front() == '-')) {
                        kpart.remove_prefix(1);
                    }
                    while (!kpart.empty() && (is_space(static_cast<unsigned char>(kpart.back())) ||
                                              kpart.back() == '"' || kpart.back() == '\'')) {
                        kpart.remove_suffix(1);
                    }
                    if (kpart.size() >= 2 && kpart.size() <= 48) {
                        bool valid_k = true;
                        bool has_upper_or_under = false;
                        for (unsigned char ch : kpart) {
                            if (!(is_ident_char(ch) || ch == '-' || ch == '.')) { valid_k = false; break; }
                            if (ch == '_' || (ch >= 'A' && ch <= 'Z')) has_upper_or_under = true;
                        }
                        std::string lwk = to_lower_copy(kpart);
                        if (valid_k && !is_code_keyword(lwk) &&
                            (stmt.front() == '"' || has_upper_or_under || line_has_update)) {
                            has_config_kv = true;
                            // Only overwrite-supersede on explicit config/JSON/update lines, NOT prose labels
                            const bool overwrite = (stmt.front() == '"' || line_has_update);
                            add_def(EntityKind::ConfigKey, kpart, overwrite);
                        }
                    }
                }
            }

            // 4) Natural-language explicit updates ("update API_PORT to 9091", "rename foo to bar",
            //    "修改 API_PORT 为 9091", "更新变量 X 为 99")
            if (line_has_update) {
                // Find the first identifier/backticked symbol after an update verb
                for (size_t k = 0; k < stmt.size();) {
                    if (is_ident_start(static_cast<unsigned char>(stmt[k]))) {
                        size_t ks = k;
                        while (k < stmt.size() && is_ident_char(static_cast<unsigned char>(stmt[k]))) ++k;
                        std::string_view id = stmt.substr(ks, k - ks);
                        if (is_plausible_var_name(id)) {
                            bool looks_ent = (id.size() == 1 && id[0] >= 'A' && id[0] <= 'Z');
                            for (unsigned char ch : id) {
                                if (ch == '_' || (ch >= 'A' && ch <= 'Z')) { looks_ent = true; break; }
                            }
                            if (!looks_ent && ks > 0 && stmt[ks - 1] == '`') looks_ent = true;
                            if (looks_ent) {
                                has_var_assign = true;
                                add_def(EntityKind::Variable, id, true);
                                add_def(EntityKind::ConfigKey, id, true);
                                add_ref(EntityKind::CodeSymbol, id);
                            }
                        }
                    } else {
                        ++k;
                    }
                }
            }

            // 5) Function call sites `callee(` & typed signature references (`-> TypeName`, `: TypeName`) -> CodeSymbol graph references
            for (size_t k = 0; k < stmt.size(); ++k) {
                if (stmt[k] == '(' && k > 0) {
                    size_t end_id = k;
                    while (end_id > 0 && stmt[end_id - 1] == ' ') --end_id;
                    size_t st = end_id;
                    while (st > 0 && is_ident_char(static_cast<unsigned char>(stmt[st - 1]))) --st;
                    if (end_id > st) {
                        std::string_view callee = stmt.substr(st, end_id - st);
                        std::string lw = to_lower_copy(callee);
                        if (callee.size() >= 2 && !is_code_keyword(lw)) {
                            const uint64_t eh = hash_entity(EntityKind::CodeSymbol, lw);
                            if (def_seen.find(eh) == def_seen.end()) {
                                add_ref(EntityKind::CodeSymbol, callee);
                            }
                        }
                    }
                } else if ((k > 0 && stmt[k - 1] == '-' && stmt[k] == '>') || stmt[k] == ':') {
                    size_t ts = k + 1;
                    while (ts < stmt.size() && (stmt[ts] == ' ' || stmt[ts] == '[' || stmt[ts] == '*')) ++ts;
                    if (ts < stmt.size() && stmt[ts] >= 'A' && stmt[ts] <= 'Z') {
                        size_t te = ts;
                        bool has_lower = false;
                        while (te < stmt.size() && is_ident_char(static_cast<unsigned char>(stmt[te]))) {
                            if (stmt[te] >= 'a' && stmt[te] <= 'z') has_lower = true;
                            ++te;
                        }
                        if (has_lower && te - ts >= 3) {
                            std::string_view tname = stmt.substr(ts, te - ts);
                            std::string lw = to_lower_copy(tname);
                            if (!is_code_keyword(lw)) {
                                const uint64_t eh = hash_entity(EntityKind::CodeSymbol, lw);
                                if (def_seen.find(eh) == def_seen.end()) {
                                    add_ref(EntityKind::CodeSymbol, tname);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- Pass 3: Coding-Aware Write-Gate Salience Score ----
    float sal = 0.25f;
    if (has_file_anchor) sal += 2.5f;
    if (has_code_def) sal += 3.2f;
    if (has_error_trace) sal += 3.0f;
    if (has_var_assign) sal += 2.6f;
    if (has_config_kv) sal += 2.2f;
    if (has_needle_cue) sal += 2.8f;
    sal += std::min(2.0f, 0.30f * static_cast<float>(rare_sym_count));
    sal += std::min(1.6f, 0.40f * static_cast<float>(number_count));
    sal += std::min(1.0f, 0.25f * static_cast<float>(quoted_count));
    feat.salience = sal;

    feat.terms.reserve(term_acc.size());
    for (const auto& kv : term_acc) {
        feat.terms.push_back({kv.first, kv.second.first, kv.second.second});
    }
    return feat;
}

// -----------------------------------------------------------------------------
// Fast GGUF v2/v3 Header-Only Vocab Loader (zero tensor I/O, <30 ms)
// -----------------------------------------------------------------------------
struct GgufVocabLoad {
    std::vector<std::string> pieces;
    int32_t im_start_id = -1;
    int32_t im_end_id = -1;
    int32_t eos_id = -1;
};

template <typename T>
bool read_pod(std::ifstream& f, T& out) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_gguf_str(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(f, len) || len > (1ULL << 26)) return false;
    out.resize(static_cast<size_t>(len));
    if (len == 0) return true;
    return static_cast<bool>(f.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skip_gguf_str(std::ifstream& f) {
    uint64_t len = 0;
    if (!read_pod(f, len) || len > (1ULL << 28)) return false;
    if (len == 0) return true;
    f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
    return static_cast<bool>(f);
}

size_t gguf_scalar_size(uint32_t vtype) noexcept {
    switch (vtype) {
        case 0: case 1: case 7: return 1;      // U8, I8, BOOL
        case 2: case 3: return 2;              // U16, I16
        case 4: case 5: case 6: return 4;      // U32, I32, F32
        case 10: case 11: case 12: return 8;   // U64, I64, F64
        default: return 0;
    }
}

bool skip_gguf_value(std::ifstream& f, uint32_t vtype, int depth = 0) {
    if (depth > 4) return false;
    if (vtype == 8) return skip_gguf_str(f);
    if (vtype == 9) {
        uint32_t etype = 0;
        uint64_t count = 0;
        if (!read_pod(f, etype) || !read_pod(f, count)) return false;
        const size_t sc = gguf_scalar_size(etype);
        if (sc > 0) {
            f.seekg(static_cast<std::streamoff>(count * sc), std::ios::cur);
            return static_cast<bool>(f);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(f, etype, depth + 1)) return false;
        }
        return true;
    }
    const size_t sc = gguf_scalar_size(vtype);
    if (sc == 0) return false;
    f.seekg(static_cast<std::streamoff>(sc), std::ios::cur);
    return static_cast<bool>(f);
}

bool load_gguf_vocab_file(const std::string& path_or_dir, GgufVocabLoad& out, std::string* err) {
    namespace fs = std::filesystem;
    std::string file_path = path_or_dir;
    std::error_code ec;
    if (fs::is_directory(path_or_dir, ec)) {
        std::vector<std::string> candidates;
        for (const auto& entry : fs::directory_iterator(path_or_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            auto p = entry.path();
            if (p.extension() == ".gguf") {
                candidates.push_back(p.string());
            }
        }
        std::sort(candidates.begin(), candidates.end());
        if (candidates.empty()) {
            if (err) *err = "sgf_orbital: no .gguf file found in " + path_or_dir;
            return false;
        }
        file_path = candidates.front();
        for (const auto& c : candidates) {
            if (c.find("-00001-of-") != std::string::npos) {
                file_path = c;
                break;
            }
        }
    }

    std::ifstream f(file_path, std::ios::binary);
    if (!f) {
        if (err) *err = "sgf_orbital: cannot open GGUF file: " + file_path;
        return false;
    }

    char magic[4] = {};
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !read_pod(f, version) || (version != 2 && version != 3) ||
        !read_pod(f, tensor_count) || !read_pod(f, kv_count)) {
        if (err) *err = "sgf_orbital: invalid GGUF header in " + file_path;
        return false;
    }

    std::string tok_model;
    std::vector<std::string> raw_tokens;
    std::vector<int32_t> tok_types;
    std::string key;

    for (uint64_t i = 0; i < kv_count; ++i) {
        uint32_t vtype = 0;
        if (!read_gguf_str(f, key) || !read_pod(f, vtype)) {
            if (err) *err = "sgf_orbital: truncated GGUF KV metadata";
            return false;
        }
        if (key == "tokenizer.ggml.model" && vtype == 8) {
            if (!read_gguf_str(f, tok_model)) return false;
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!read_pod(f, etype) || !read_pod(f, count) || etype != 8 || count > (1ULL << 22)) {
                if (err) *err = "sgf_orbital: malformed tokenizer.ggml.tokens";
                return false;
            }
            raw_tokens.resize(static_cast<size_t>(count));
            for (uint64_t t = 0; t < count; ++t) {
                if (!read_gguf_str(f, raw_tokens[static_cast<size_t>(t)])) return false;
            }
        } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!read_pod(f, etype) || !read_pod(f, count) || count > (1ULL << 22)) return false;
            if (etype == 5 || etype == 4) {
                tok_types.resize(static_cast<size_t>(count));
                if (!f.read(reinterpret_cast<char*>(tok_types.data()),
                            static_cast<std::streamsize>(count * sizeof(int32_t)))) {
                    return false;
                }
            } else {
                const size_t sc = gguf_scalar_size(etype);
                if (sc == 0) return false;
                f.seekg(static_cast<std::streamoff>(count * sc), std::ios::cur);
            }
        } else {
            if (!skip_gguf_value(f, vtype)) {
                if (err) *err = "sgf_orbital: failed skipping GGUF metadata key " + key;
                return false;
            }
        }
    }

    if (raw_tokens.empty()) {
        if (err) *err = "sgf_orbital: tokenizer.ggml.tokens absent in " + file_path;
        return false;
    }

    const bool is_gpt2 = (tok_model == "gpt2");
    const bool is_spm = (tok_model == "llama" || tok_model == "spm");

    out.pieces.resize(raw_tokens.size());
    out.im_start_id = -1;
    out.im_end_id = -1;
    out.eos_id = -1;

    for (size_t id = 0; id < raw_tokens.size(); ++id) {
        const std::string& raw = raw_tokens[id];
        if (raw == "<|im_start|>" || raw == "<|start_header_id|>") {
            if (out.im_start_id < 0) out.im_start_id = static_cast<int32_t>(id);
        } else if (raw == "<|im_end|>" || raw == "<|eot_id|>") {
            if (out.im_end_id < 0) out.im_end_id = static_cast<int32_t>(id);
        } else if (raw == "<|endoftext|>" || raw == "</s>") {
            if (out.eos_id < 0) out.eos_id = static_cast<int32_t>(id);
        }

        const bool is_control = (id < tok_types.size() && (tok_types[id] == 3 || tok_types[id] == 4));
        if (is_control) {
            out.pieces[id] = raw;
        } else if (is_gpt2) {
            out.pieces[id] = decode_gpt2_bpe_piece(raw);
        } else if (is_spm) {
            out.pieces[id] = decode_spm_piece(raw);
        } else {
            out.pieces[id] = raw;
        }
    }
    return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// SgfOrbitalMemory::Impl
// -----------------------------------------------------------------------------
struct SgfOrbitalMemory::Impl {
    struct Record {
        uint64_t id = 0;
        int64_t orig_pos = 0;
        int64_t orig_end_pos = 0;
        int64_t prefix_orig_pos = 0;
        int32_t turn_id = 0;
        uint32_t doc_len_terms = 0;
        uint16_t term_count = 0;
        float salience = 0.0f;
        uint64_t supersedes_id = 0;         // Earlier record overwritten by this record (0 = none)
        uint64_t superseded_by_id = 0;      // Later record overwriting this record (0 = active)
        bool alive = false;
        bool superseded = false;            // True when all overwrite-def entities have been superseded
        size_t bytes = 0;

        std::vector<int32_t> prefix_tokens;
        std::vector<int32_t> record_tokens;
        std::vector<EntityDef> defined_entities;
        std::vector<EntityRef> referenced_entities;
    };

    struct Posting {
        uint32_t slot = 0;
        uint16_t tf = 0;
        uint8_t kind = 0;
        uint8_t pad = 0;
    };

    struct EvictNode {
        float priority = 0.0f;   // Lower = evicted earlier
        uint64_t id = 0;
        uint32_t slot = 0;
        bool operator>(const EvictNode& o) const noexcept {
            if (priority != o.priority) return priority > o.priority;
            return id > o.id;
        }
    };

    struct AsyncJob {
        std::vector<int32_t> tokens;
        std::vector<float> surprisal;
        int64_t start_pos = 0;
        int32_t turn_id = 0;
    };

    OrbitalConfig cfg_;
    TokenDecodeFn decoder_;
    std::vector<std::string> vocab_;
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;
    int32_t eos_id_ = -1;

    mutable std::mutex mu_;

    // Core storage
    std::vector<Record> records_;                      // Slot-addressed storage
    std::vector<uint32_t> free_slots_;
    std::unordered_map<uint64_t, uint32_t> id_to_slot_;
    std::unordered_map<uint64_t, std::vector<Posting>> inv_index_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> entity_versions_;  // key_hash -> chronological rec_ids
    std::unordered_map<uint64_t, uint64_t> entity_latest_active_;          // key_hash -> latest alive rec_id
    std::priority_queue<EvictNode, std::vector<EvictNode>, std::greater<EvictNode>> evict_heap_;

    // Rolling session continuity state
    std::vector<int32_t> tail_tokens_;
    int64_t tail_end_pos_ = 0;
    int64_t ingested_tokens_ = 0;
    std::string active_file_basename_;
    uint64_t next_record_id_ = 1;

    // Exact RAM & telemetry counters
    uint64_t records_total_ = 0;
    uint64_t records_stored_ = 0;
    uint64_t records_active_ = 0;
    uint64_t superseded_count_ = 0;
    uint64_t evicted_count_ = 0;
    uint64_t total_doc_terms_ = 0;
    size_t record_bytes_ = 0;
    size_t posting_entries_total_ = 0;
    size_t dead_postings_ = 0;
    size_t entity_version_entries_ = 0;
    double last_ingest_ms_ = 0.0;
    mutable double last_recall_ms_ = 0.0;
    mutable int32_t last_recalled_tokens_ = 0;
    mutable int32_t last_recalled_spans_ = 0;

    // O(1)-reset scratch buffers for <2 ms retrieval
    mutable uint32_t query_gen_ = 1;
    mutable std::vector<uint32_t> slot_gen_;
    mutable std::vector<float> slot_score_;
    mutable std::vector<uint16_t> slot_match_cnt_;
    mutable std::vector<uint8_t> slot_spec_tier_;
    mutable std::vector<uint32_t> touched_slots_;

    // Lazy async ingestion thread
    mutable std::mutex q_mu_;
    mutable std::condition_variable q_cv_;
    mutable std::deque<AsyncJob> async_queue_;
    mutable bool async_busy_ = false;
    bool worker_started_ = false;
    bool worker_stop_ = false;
    std::thread worker_;

    // T07 SGFq: 2 representative QSA layers ({3, 7}) x 2 KV heads = 4 head-aligned indices.
    struct SgfqPendingBlock {
        int64_t pos0 = 0;
        int32_t count = 0;
        std::array<float, kSgfqKeyDim> k_min{};
        std::array<float, kSgfqKeyDim> k_max{};
        std::array<float, kSgfqKeyDim> k_sum{};
    };
    std::array<std::unique_ptr<SgfqKeyIndex>, kSgfqNumIndices> sgfq_idx_{};
    std::array<SgfqPendingBlock, kSgfqNumIndices> sgfq_pend_{};
    uint64_t sgfq_next_block_id_ = 1;

    void init_sgfq_indices_locked() {
        SgfqConfig sc{};
        sc.enabled = cfg_.sgfq_enabled;
        sc.key_budget_bytes = std::max<size_t>(64ULL << 10, cfg_.sgfq_budget_bytes / kSgfqNumIndices);
        sc.block_tokens = std::clamp(cfg_.sgfq_block_tokens, 16, 256);
        sc.lexical_bypass_score = cfg_.sgfq_lexical_bypass_score;
        sc.max_semantic_candidates = std::clamp(cfg_.sgfq_max_candidates, 1, 32);
        for (size_t i = 0; i < kSgfqNumIndices; ++i) {
            sgfq_idx_[i] = std::make_unique<SgfqKeyIndex>(sc);
            sgfq_pend_[i] = SgfqPendingBlock{};
        }
        sgfq_next_block_id_ = 1;
    }

    explicit Impl(const OrbitalConfig& cfg) : cfg_(cfg) {
        sanitize_config();
        init_sgfq_indices_locked();
    }

    ~Impl() {
        stop_worker();
    }

    void sanitize_config() {
        cfg_.min_record_tokens = std::clamp(cfg_.min_record_tokens, 8, 256);
        cfg_.max_record_tokens = std::clamp(cfg_.max_record_tokens, cfg_.min_record_tokens, 512);
        cfg_.target_record_tokens = std::clamp(cfg_.target_record_tokens, cfg_.min_record_tokens, cfg_.max_record_tokens);
        cfg_.prefix_tokens = std::clamp(cfg_.prefix_tokens, 0, 128);
        cfg_.max_hops = std::clamp(cfg_.max_hops, 0, 3);
        cfg_.max_recalled_spans = std::clamp(cfg_.max_recalled_spans, 1, 64);
        if (cfg_.budget_bytes < 64ULL * 1024ULL) {
            cfg_.budget_bytes = 64ULL * 1024ULL;
        }
    }

    void stop_worker() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (!worker_started_) return;
            worker_stop_ = true;
        }
        q_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        worker_started_ = false;
        worker_stop_ = false;
    }

    void start_worker_locked() {
        if (worker_started_) return;
        worker_stop_ = false;
        worker_started_ = true;
        worker_ = std::thread([this]() {
            while (true) {
                AsyncJob job;
                {
                    std::unique_lock<std::mutex> lk(q_mu_);
                    q_cv_.wait(lk, [&]() { return worker_stop_ || !async_queue_.empty(); });
                    if (worker_stop_ && async_queue_.empty()) break;
                    job = std::move(async_queue_.front());
                    async_queue_.pop_front();
                    async_busy_ = true;
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ingest_tokens_locked(job.tokens.data(), job.tokens.size(), job.start_pos, job.turn_id,
                                         job.surprisal.empty() ? nullptr : job.surprisal.data(), {});
                }
                {
                    std::lock_guard<std::mutex> lk(q_mu_);
                    async_busy_ = false;
                }
                q_cv_.notify_all();
            }
        });
    }

    void flush_ingest() const {
        std::unique_lock<std::mutex> lk(q_mu_);
        if (!worker_started_) return;
        q_cv_.wait(lk, [&]() { return async_queue_.empty() && !async_busy_; });
    }

    size_t compute_record_bytes(const Record& r) const noexcept {
        return sizeof(Record) +
               r.prefix_tokens.capacity() * sizeof(int32_t) +
               r.record_tokens.capacity() * sizeof(int32_t) +
               r.defined_entities.capacity() * sizeof(EntityDef) +
               r.referenced_entities.capacity() * sizeof(EntityRef);
    }

    size_t total_bytes_used_locked() const noexcept {
        const size_t idx_bytes =
            posting_entries_total_ * sizeof(Posting) +
            inv_index_.size() * 48ULL;
        const size_t graph_bytes =
            entity_version_entries_ * sizeof(uint64_t) +
            entity_versions_.size() * 48ULL +
            entity_latest_active_.size() * 32ULL +
            id_to_slot_.size() * 32ULL;
        const size_t slot_meta_bytes = records_.size() * 8ULL;
        return record_bytes_ + idx_bytes + graph_bytes + slot_meta_bytes;
    }

    std::string decode_tokens_locked(const int32_t* ids, size_t n) const {
        if (ids == nullptr || n == 0) return {};
        if (decoder_) {
            return decoder_(ids, n);
        }
        if (!vocab_.empty()) {
            std::string out;
            out.reserve(n * 4);
            const size_t vsz = vocab_.size();
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = ids[i];
                if (id >= 0 && static_cast<size_t>(id) < vsz) {
                    out.append(vocab_[static_cast<size_t>(id)]);
                }
            }
            return out;
        }
        return {};
    }

    void reset_locked() {
        records_.clear();
        free_slots_.clear();
        id_to_slot_.clear();
        inv_index_.clear();
        entity_versions_.clear();
        entity_latest_active_.clear();
        evict_heap_ = {};
        tail_tokens_.clear();
        tail_end_pos_ = 0;
        ingested_tokens_ = 0;
        for (size_t i = 0; i < kSgfqNumIndices; ++i) {
            if (sgfq_idx_[i]) sgfq_idx_[i]->reset();
            sgfq_pend_[i] = SgfqPendingBlock{};
        }
        sgfq_next_block_id_ = 1;
        active_file_basename_.clear();
        next_record_id_ = 1;
        records_total_ = 0;
        records_stored_ = 0;
        records_active_ = 0;
        superseded_count_ = 0;
        evicted_count_ = 0;
        total_doc_terms_ = 0;
        record_bytes_ = 0;
        posting_entries_total_ = 0;
        dead_postings_ = 0;
        entity_version_entries_ = 0;
        last_ingest_ms_ = 0.0;
        last_recall_ms_ = 0.0;
        last_recalled_tokens_ = 0;
        last_recalled_spans_ = 0;
        slot_gen_.clear();
        slot_score_.clear();
        slot_match_cnt_.clear();
        slot_spec_tier_.clear();
        touched_slots_.clear();
        query_gen_ = 1;
    }

    void compact_inverted_index_locked() {
        size_t new_total = 0;
        for (auto it = inv_index_.begin(); it != inv_index_.end();) {
            auto& vec = it->second;
            size_t w = 0;
            for (size_t r = 0; r < vec.size(); ++r) {
                const uint32_t s = vec[r].slot;
                if (s < records_.size() && records_[s].alive) {
                    vec[w++] = vec[r];
                }
            }
            if (w == 0) {
                it = inv_index_.erase(it);
            } else {
                vec.resize(w);
                vec.shrink_to_fit();
                new_total += vec.size();
                ++it;
            }
        }
        posting_entries_total_ = new_total;
        dead_postings_ = 0;

        // Also prune dead record IDs from entity_versions_
        size_t new_ev = 0;
        for (auto it = entity_versions_.begin(); it != entity_versions_.end();) {
            auto& v = it->second;
            size_t w = 0;
            for (uint64_t rid : v) {
                if (id_to_slot_.find(rid) != id_to_slot_.end()) {
                    v[w++] = rid;
                }
            }
            if (w == 0) {
                entity_latest_active_.erase(it->first);
                it = entity_versions_.erase(it);
            } else {
                v.resize(w);
                v.shrink_to_fit();
                entity_latest_active_[it->first] = v.back();
                new_ev += v.size();
                ++it;
            }
        }
        entity_version_entries_ = new_ev;
    }

    void evict_slot_locked(uint32_t slot, bool count_as_evicted) {
        if (slot >= records_.size()) return;
        Record& r = records_[slot];
        if (!r.alive) return;

        r.alive = false;
        id_to_slot_.erase(r.id);
        if (records_stored_ > 0) --records_stored_;
        if (r.superseded) {
            if (superseded_count_ > 0) --superseded_count_;
        } else {
            if (records_active_ > 0) --records_active_;
        }
        if (count_as_evicted) ++evicted_count_;
        if (total_doc_terms_ >= r.doc_len_terms) total_doc_terms_ -= r.doc_len_terms;
        else total_doc_terms_ = 0;
        if (record_bytes_ >= r.bytes) record_bytes_ -= r.bytes;
        else record_bytes_ = 0;
        dead_postings_ += r.term_count;

        // Update entity_latest_active_ if this record was the active head
        for (const auto& ed : r.defined_entities) {
            if (!ed.is_overwrite) continue;
            auto lat = entity_latest_active_.find(ed.key_hash);
            if (lat != entity_latest_active_.end() && lat->second == r.id) {
                auto vit = entity_versions_.find(ed.key_hash);
                uint64_t replacement = 0;
                if (vit != entity_versions_.end()) {
                    for (auto rit = vit->second.rbegin(); rit != vit->second.rend(); ++rit) {
                        if (*rit != r.id && id_to_slot_.find(*rit) != id_to_slot_.end()) {
                            replacement = *rit;
                            break;
                        }
                    }
                }
                if (replacement != 0) {
                    lat->second = replacement;
                    auto sit = id_to_slot_.find(replacement);
                    if (sit != id_to_slot_.end()) {
                        Record& prev = records_[sit->second];
                        if (prev.superseded) {
                            prev.superseded = false;
                            prev.superseded_by_id = 0;
                            if (superseded_count_ > 0) --superseded_count_;
                            ++records_active_;
                        }
                    }
                } else {
                    entity_latest_active_.erase(lat);
                }
            }
        }

        std::vector<int32_t>().swap(r.prefix_tokens);
        std::vector<int32_t>().swap(r.record_tokens);
        std::vector<EntityDef>().swap(r.defined_entities);
        std::vector<EntityRef>().swap(r.referenced_entities);
        r.term_count = 0;
        r.bytes = 0;
        free_slots_.push_back(slot);
    }

    float compute_evict_priority(const Record& r) const noexcept {
        const float age_norm = static_cast<float>(r.orig_pos) /
                               static_cast<float>(std::max<int64_t>(1, ingested_tokens_));
        if (r.superseded) {
            // Immediate predecessor of an active record gets higher survival than ancient superseded records
            const bool is_immediate_pred = (r.superseded_by_id != 0 && id_to_slot_.find(r.superseded_by_id) != id_to_slot_.end());
            return (is_immediate_pred ? -100.0f : -1000.0f) + age_norm;
        }
        return r.salience + 0.50f * age_norm;
    }

    void enforce_budget_locked() {
        if (total_bytes_used_locked() <= cfg_.budget_bytes) return;

        // First reclaim dead postings if substantial before dropping live records
        if (dead_postings_ * sizeof(Posting) > std::max<size_t>(4096ULL, cfg_.budget_bytes / 16ULL)) {
            compact_inverted_index_locked();
            if (total_bytes_used_locked() <= cfg_.budget_bytes) return;
        }

        size_t evicted_batch = 0;
        while (total_bytes_used_locked() > cfg_.budget_bytes && records_stored_ > 1) {
            if (evict_heap_.empty()) {
                // Rebuild heap from live records if stale entries drained it
                for (uint32_t s = 0; s < records_.size(); ++s) {
                    if (records_[s].alive) {
                        evict_heap_.push({compute_evict_priority(records_[s]), records_[s].id, s});
                    }
                }
                if (evict_heap_.empty()) break;
            }
            const EvictNode top = evict_heap_.top();
            evict_heap_.pop();
            if (top.slot >= records_.size()) continue;
            const Record& r = records_[top.slot];
            if (!r.alive || r.id != top.id) continue;
            // Re-check if priority changed (e.g. became superseded after insertion)
            const float cur_p = compute_evict_priority(r);
            if (cur_p > top.priority + 0.25f) {
                evict_heap_.push({cur_p, r.id, top.slot});
                continue;
            }
            evict_slot_locked(top.slot, true);
            ++evicted_batch;
            if (evicted_batch >= 32 || dead_postings_ * sizeof(Posting) > std::max<size_t>(2048ULL, cfg_.budget_bytes / 16ULL)) {
                compact_inverted_index_locked();
                evicted_batch = 0;
            }
        }
        if (dead_postings_ > 0 && total_bytes_used_locked() > cfg_.budget_bytes) {
            compact_inverted_index_locked();
        }
    }

    void truncate_to_locked(int64_t pos) {
        if (pos <= 0) {
            reset_locked();
            return;
        }
        bool any_removed = false;
        for (uint32_t s = 0; s < records_.size(); ++s) {
            if (records_[s].alive && records_[s].orig_end_pos > pos) {
                evict_slot_locked(s, false);
                any_removed = true;
            }
        }
        if (any_removed) {
            compact_inverted_index_locked();
        }
        for (size_t i = 0; i < kSgfqNumIndices; ++i) {
            if (sgfq_idx_[i]) sgfq_idx_[i]->truncate_to(pos);
            if (sgfq_pend_[i].count > 0 && sgfq_pend_[i].pos0 + sgfq_pend_[i].count > pos) {
                sgfq_pend_[i] = SgfqPendingBlock{};
            }
        }
        if (ingested_tokens_ > pos) ingested_tokens_ = pos;
        if (tail_end_pos_ > pos) {
            const int64_t excess = tail_end_pos_ - pos;
            if (excess >= static_cast<int64_t>(tail_tokens_.size())) {
                tail_tokens_.clear();
            } else {
                tail_tokens_.resize(tail_tokens_.size() - static_cast<size_t>(excess));
            }
            tail_end_pos_ = pos;
        }
    }

    // Recomputes whether `r` is completely superseded (all its overwrite_def entities have a newer active record).
    void refresh_superseded_flag_locked(Record& r, uint64_t new_rec_id) {
        size_t total_ow = 0;
        size_t superseded_ow = 0;
        for (const auto& ed : r.defined_entities) {
            if (!ed.is_overwrite) continue;
            ++total_ow;
            auto it = entity_latest_active_.find(ed.key_hash);
            if (it != entity_latest_active_.end() && it->second != r.id) {
                ++superseded_ow;
            }
        }
        if (total_ow > 0 && superseded_ow == total_ow) {
            r.superseded_by_id = new_rec_id;
            if (!r.superseded) {
                r.superseded = true;
                if (records_active_ > 0) --records_active_;
                ++superseded_count_;
                // Push updated lower eviction priority so superseded records evict before active records
                auto sit = id_to_slot_.find(r.id);
                if (sit != id_to_slot_.end()) {
                    evict_heap_.push({compute_evict_priority(r), r.id, sit->second});
                }
            }
        }
    }

    bool add_record_locked(const int32_t* all_tokens,
                           size_t tok_start,
                           size_t tok_end,
                           int64_t base_pos,
                           int32_t turn_id,
                           std::string_view rec_text,
                           const float* surprisal) {
        if (tok_end <= tok_start) return false;
        const size_t rec_len = tok_end - tok_start;
        const int64_t orig_pos = base_pos + static_cast<int64_t>(tok_start);
        const int64_t orig_end = base_pos + static_cast<int64_t>(tok_end);

        ExtractedFeatures feat = extract_features(rec_text, all_tokens + tok_start, rec_len, false, active_file_basename_);
        if (!feat.detected_file_basename.empty()) {
            active_file_basename_ = feat.detected_file_basename;
        }

        // Surprisal write-gate boost (mean + peak surprisal)
        if (surprisal != nullptr) {
            float sum = 0.0f;
            float max_s = 0.0f;
            for (size_t i = tok_start; i < tok_end; ++i) {
                const float s = std::isfinite(surprisal[i]) ? std::clamp(surprisal[i], 0.0f, 20.0f) : 0.0f;
                sum += s;
                if (s > max_s) max_s = s;
            }
            const float mean_s = sum / static_cast<float>(rec_len);
            feat.salience += 0.75f * std::min(mean_s, 8.0f) + 0.45f * std::min(std::max(0.0f, max_s - mean_s), 10.0f);
        }

        // Explicit write-gate threshold
        if (cfg_.write_gate_threshold > 0.0f && feat.salience < cfg_.write_gate_threshold) {
            return false;
        }

        // Fast-path admission filter when memory is already near budget: skip pure filler if
        // its salience is below current eviction floor (saves massive churn on 1M repetitive haystacks!)
        if (records_stored_ >= 64 && total_bytes_used_locked() * 100ULL >= cfg_.budget_bytes * 92ULL) {
            if (!evict_heap_.empty()) {
                const EvictNode& floor = evict_heap_.top();
                if (feat.defined_entities.empty() && feat.salience + 0.50f < floor.priority) {
                    ++evicted_count_;
                    return false;
                }
            }
        }

        // Allocate slot
        uint32_t slot = 0;
        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        } else {
            slot = static_cast<uint32_t>(records_.size());
            records_.emplace_back();
        }

        Record& rec = records_[slot];
        rec = Record{};
        rec.id = next_record_id_++;
        rec.orig_pos = orig_pos;
        rec.orig_end_pos = orig_end;
        rec.turn_id = turn_id;
        rec.salience = feat.salience;
        rec.alive = true;

        // Populate exact record tokens
        rec.record_tokens.assign(all_tokens + tok_start, all_tokens + tok_end);
        rec.record_tokens.shrink_to_fit();

        // Populate authentic preceding_context prefix_tokens (bridging rolling tail across chunks/turns!)
        const size_t want_pre = static_cast<size_t>(cfg_.prefix_tokens);
        if (want_pre > 0) {
            const size_t from_cur = std::min(want_pre, tok_start);
            const size_t need_tail = want_pre - from_cur;
            rec.prefix_tokens.reserve(want_pre);
            if (need_tail > 0 && !tail_tokens_.empty() && tail_end_pos_ == base_pos) {
                const size_t take_tail = std::min(need_tail, tail_tokens_.size());
                rec.prefix_tokens.insert(rec.prefix_tokens.end(),
                                         tail_tokens_.end() - static_cast<ptrdiff_t>(take_tail),
                                         tail_tokens_.end());
            }
            if (from_cur > 0) {
                rec.prefix_tokens.insert(rec.prefix_tokens.end(),
                                         all_tokens + (tok_start - from_cur),
                                         all_tokens + tok_start);
            }
            rec.prefix_tokens.shrink_to_fit();
            rec.prefix_orig_pos = orig_pos - static_cast<int64_t>(rec.prefix_tokens.size());
        } else {
            rec.prefix_orig_pos = orig_pos;
        }

        // Terms & inverted index postings + zero-cost lexical novelty salience boost
        // (unique/rare symbols, passkeys, configs, and CJK3 tags outrank repetitive codebase boilerplate!)
        uint32_t doc_terms = 0;
        uint32_t novel_spec_terms = 0;
        rec.term_count = static_cast<uint16_t>(std::min<size_t>(feat.terms.size(), 65535u));
        for (const auto& tc : feat.terms) {
            doc_terms += tc.tf;
            auto& plist = inv_index_[tc.hash];
            if (plist.empty() &&
                (tc.kind == TermKind::Symbol || tc.kind == TermKind::Entity ||
                 tc.kind == TermKind::Number || tc.kind == TermKind::Cjk3)) {
                ++novel_spec_terms;
            }
            plist.push_back({slot, tc.tf, static_cast<uint8_t>(tc.kind), 0});
            ++posting_entries_total_;
        }
        rec.salience += std::min(6.0f, 1.25f * static_cast<float>(novel_spec_terms));
        rec.doc_len_terms = std::max<uint32_t>(1u, doc_terms);
        total_doc_terms_ += rec.doc_len_terms;

        // Entity definitions, overwrite-chain linking & graph references
        rec.defined_entities = std::move(feat.defined_entities);
        rec.defined_entities.shrink_to_fit();
        rec.referenced_entities = std::move(feat.referenced_entities);
        rec.referenced_entities.shrink_to_fit();

        id_to_slot_[rec.id] = slot;

        for (const auto& ed : rec.defined_entities) {
            if (!ed.is_overwrite) continue;
            auto& versions = entity_versions_[ed.key_hash];
            auto lat_it = entity_latest_active_.find(ed.key_hash);
            if (lat_it != entity_latest_active_.end()) {
                const uint64_t prev_id = lat_it->second;
                auto prev_slot_it = id_to_slot_.find(prev_id);
                if (prev_slot_it != id_to_slot_.end()) {
                    Record& prev_rec = records_[prev_slot_it->second];
                    if (prev_rec.alive && prev_rec.orig_pos < rec.orig_pos) {
                        if (rec.supersedes_id == 0 || prev_rec.orig_pos > records_[id_to_slot_[rec.supersedes_id]].orig_pos) {
                            rec.supersedes_id = prev_id;
                        }
                        lat_it->second = rec.id;
                        refresh_superseded_flag_locked(prev_rec, rec.id);
                    }
                } else {
                    lat_it->second = rec.id;
                }
            } else {
                entity_latest_active_[ed.key_hash] = rec.id;
            }
            versions.push_back(rec.id);
            ++entity_version_entries_;
        }

        rec.bytes = compute_record_bytes(rec);
        record_bytes_ += rec.bytes;
        ++records_total_;
        ++records_stored_;
        ++records_active_;

        evict_heap_.push({compute_evict_priority(rec), rec.id, slot});
        enforce_budget_locked();
        return true;
    }

    // Determines structural boundary score at byte offset `b` inside `text`.
    int boundary_bonus(std::string_view text, size_t b) const noexcept {
        if (b == 0 || b >= text.size()) return 100;
        const char prev = text[b - 1];
        const char cur = text[b];
        // Chat turn boundary
        if (b + 12 <= text.size() && text.substr(b, 12) == "<|im_start|>") return 100;
        if (prev == '\n') {
            if (cur == '\n') return 80;
            std::string_view rest = text.substr(b, std::min<size_t>(24, text.size() - b));
            if (rest.starts_with("def ") || rest.starts_with("class ") || rest.starts_with("struct ") ||
                rest.starts_with("enum ") || rest.starts_with("fn ") || rest.starts_with("function ") ||
                rest.starts_with("template") || rest.starts_with("// File") || rest.starts_with("# File") ||
                rest.starts_with("### ") || rest.starts_with("--- ") || rest.starts_with("Traceback")) {
                return 90;
            }
            return 45;
        }
        if (prev == ';' || prev == '}' || prev == '.') return 20;
        return 0;
    }

    size_t ingest_with_offsets_locked(const int32_t* tokens,
                                      size_t count,
                                      std::string_view utf8_text,
                                      const int32_t* tok_offsets,
                                      int64_t start_pos,
                                      int32_t turn_id,
                                      const float* surprisal) {
        if (!cfg_.enabled || tokens == nullptr || count == 0) return 0;
        const auto t0 = SteadyClock::now();

        if (start_pos < ingested_tokens_) {
            truncate_to_locked(start_pos);
        }

        const size_t min_t = static_cast<size_t>(cfg_.min_record_tokens);
        const size_t tgt_t = static_cast<size_t>(cfg_.target_record_tokens);
        const size_t max_t = static_cast<size_t>(cfg_.max_record_tokens);

        auto byte_at = [&](size_t tok_idx) -> size_t {
            if (utf8_text.empty()) return 0;
            if (tok_offsets != nullptr) {
                const int32_t off = tok_offsets[tok_idx];
                return static_cast<size_t>(std::clamp<int64_t>(off, 0, static_cast<int64_t>(utf8_text.size())));
            }
            return static_cast<size_t>((static_cast<uint64_t>(tok_idx) * utf8_text.size()) / std::max<size_t>(1, count));
        };

        size_t created = 0;
        size_t cur = 0;
        while (cur < count) {
            const size_t rem = count - cur;
            size_t next = count;
            if (rem > max_t) {
                const size_t lo = cur + min_t;
                const size_t hi = std::min(count, cur + max_t);
                const size_t ideal = cur + tgt_t;
                int best_score = INT_MIN;
                size_t best_pos = std::min(hi, ideal);
                for (size_t cand = lo; cand <= hi; ++cand) {
                    const size_t b = byte_at(cand);
                    const int bonus = boundary_bonus(utf8_text, b);
                    const int dist = static_cast<int>(cand > ideal ? (cand - ideal) : (ideal - cand));
                    const int sc = bonus * 4 - dist;
                    if (sc > best_score) {
                        best_score = sc;
                        best_pos = cand;
                    }
                }
                next = best_pos;
            } else if (rem > tgt_t + min_t / 2) {
                // Split into two balanced pieces if a strong boundary exists near the midpoint
                const size_t lo = cur + min_t;
                const size_t hi = count - min_t / 2;
                const size_t ideal = cur + rem / 2;
                int best_bonus = 35;
                size_t best_pos = count;
                for (size_t cand = lo; cand <= hi; ++cand) {
                    const int bonus = boundary_bonus(utf8_text, byte_at(cand));
                    if (bonus > best_bonus) {
                        best_bonus = bonus;
                        best_pos = cand;
                    } else if (bonus == best_bonus && best_pos != count) {
                        const size_t d1 = cand > ideal ? cand - ideal : ideal - cand;
                        const size_t d0 = best_pos > ideal ? best_pos - ideal : ideal - best_pos;
                        if (d1 < d0) best_pos = cand;
                    }
                }
                next = best_pos;
            }

            const size_t b0 = byte_at(cur);
            const size_t b1 = byte_at(next);
            std::string_view slice = (b1 > b0 && b1 <= utf8_text.size())
                                         ? utf8_text.substr(b0, b1 - b0)
                                         : std::string_view{};
            if (add_record_locked(tokens, cur, next, start_pos, turn_id, slice, surprisal)) {
                ++created;
            }
            cur = next;
        }

        // Update rolling tail_tokens_ for seamless next-chunk/next-turn prefix_tokens
        const size_t keep_tail = static_cast<size_t>(cfg_.prefix_tokens);
        if (keep_tail > 0) {
            if (count >= keep_tail) {
                tail_tokens_.assign(tokens + (count - keep_tail), tokens + count);
            } else {
                if (tail_end_pos_ != start_pos) tail_tokens_.clear();
                tail_tokens_.insert(tail_tokens_.end(), tokens, tokens + count);
                if (tail_tokens_.size() > keep_tail) {
                    tail_tokens_.erase(tail_tokens_.begin(),
                                       tail_tokens_.begin() + static_cast<ptrdiff_t>(tail_tokens_.size() - keep_tail));
                }
            }
            tail_end_pos_ = start_pos + static_cast<int64_t>(count);
        }
        ingested_tokens_ = std::max(ingested_tokens_, start_pos + static_cast<int64_t>(count));
        last_ingest_ms_ = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
        return created;
    }

    size_t ingest_tokens_locked(const int32_t* tokens,
                                size_t count,
                                int64_t start_pos,
                                int32_t turn_id,
                                const float* surprisal,
                                std::string_view decoded_text) {
        if (!cfg_.enabled || tokens == nullptr || count == 0) return 0;

        // Case 1: caller supplied decoded_text directly
        if (!decoded_text.empty()) {
            return ingest_with_offsets_locked(tokens, count, decoded_text, nullptr, start_pos, turn_id, surprisal);
        }

        // Case 2: built-in vocab_ loaded (fastest exact per-token UTF-8 byte offsets!)
        if (!vocab_.empty() && !decoder_) {
            std::string text;
            text.reserve(count * 4);
            std::vector<int32_t> offsets;
            offsets.resize(count + 1);
            const size_t vsz = vocab_.size();
            for (size_t i = 0; i < count; ++i) {
                offsets[i] = static_cast<int32_t>(text.size());
                const int32_t id = tokens[i];
                if (id >= 0 && static_cast<size_t>(id) < vsz) {
                    text.append(vocab_[static_cast<size_t>(id)]);
                }
            }
            offsets[count] = static_cast<int32_t>(text.size());
            return ingest_with_offsets_locked(tokens, count, text, offsets.data(), start_pos, turn_id, surprisal);
        }

        // Case 3: external TokenDecodeFn callback (e.g. PackBpeCodec::decode).
        // Decode in micro-blocks of 8..16 tokens so UTF-8 multi-byte CJK stays intact AND
        // boundary resolution is crisp while keeping callback overhead tiny even at 1M tokens.
        if (decoder_) {
            const size_t micro = (count <= 8192) ? 8 : 16;
            std::string text;
            text.reserve(count * 4);
            std::vector<int32_t> offsets(count + 1, 0);
            for (size_t i = 0; i < count; i += micro) {
                const size_t step = std::min(micro, count - i);
                const size_t b0 = text.size();
                text.append(decoder_(tokens + i, step));
                const size_t b1 = text.size();
                for (size_t k = 0; k < step; ++k) {
                    offsets[i + k] = static_cast<int32_t>(b0 + ((b1 - b0) * k) / step);
                }
            }
            offsets[count] = static_cast<int32_t>(text.size());
            return ingest_with_offsets_locked(tokens, count, text, offsets.data(), start_pos, turn_id, surprisal);
        }

        // Case 4: pure token-ID fallback (no decoder, no vocab, no text)
        return ingest_with_offsets_locked(tokens, count, {}, nullptr, start_pos, turn_id, surprisal);
    }

    // ---- Retrieval & Rehydration Planner (<2 ms target) ----
    RehydrationPlan plan_rehydration_locked(const RehydrationQuery& q) const {
        RehydrationPlan plan;
        const auto t0 = SteadyClock::now();

        const int32_t max_toks = (q.max_recalled_tokens > 0) ? q.max_recalled_tokens : 1024;
        if (!cfg_.enabled || records_stored_ == 0 || max_toks <= 0) {
            plan.recall_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
            last_recall_ms_ = plan.recall_ms;
            last_recalled_tokens_ = 0;
            last_recalled_spans_ = 0;
            return plan;
        }

        // Resolve query UTF-8 text
        std::string decoded_q_buf;
        std::string_view q_text = q.query_text;
        if (q_text.empty() && q.query_tokens != nullptr && q.query_count > 0) {
            decoded_q_buf = decode_tokens_locked(q.query_tokens, q.query_count);
            q_text = decoded_q_buf;
        }

        const bool history_q = q.allow_history_predecessors && cfg_.include_superseded_on_history_query &&
                               !q_text.empty() && is_history_or_diff_query(q_text);
        const bool all_values_q = !q_text.empty() && is_all_values_query(q_text);

        ExtractedFeatures qfeat = extract_features(q_text, q.query_tokens, q.query_count, true);
        if (qfeat.terms.empty()) {
            plan.recall_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
            last_recall_ms_ = plan.recall_ms;
            last_recalled_tokens_ = 0;
            last_recalled_spans_ = 0;
            return plan;
        }

        const double N = static_cast<double>(std::max<uint64_t>(1, records_stored_));
        const double avg_dl = std::max(1.0, static_cast<double>(total_doc_terms_) / N);

        // Prepare query terms sorted by ascending DF (rarest / sharpest terms first!)
        struct QTerm {
            const std::vector<Posting>* plist = nullptr;
            float idf = 0.0f;
            float kind_w = 1.0f;
            size_t df = 0;
            TermKind kind = TermKind::Word;
        };
        std::vector<QTerm> qterms;
        qterms.reserve(qfeat.terms.size());
        for (const auto& qt : qfeat.terms) {
            auto it = inv_index_.find(qt.hash);
            if (it == inv_index_.end() || it->second.empty()) continue;
            const size_t df = it->second.size();
            const float idf = static_cast<float>(std::log(1.0 + (N - static_cast<double>(std::min<size_t>(df, static_cast<size_t>(N))) + 0.5) /
                                                                (static_cast<double>(df) + 0.5)));
            qterms.push_back({&it->second, idf, term_kind_weight(qt.kind), df, qt.kind});
        }

        if (qterms.empty()) {
            plan.recall_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
            last_recall_ms_ = plan.recall_ms;
            last_recalled_tokens_ = 0;
            last_recalled_spans_ = 0;
            return plan;
        }

        std::sort(qterms.begin(), qterms.end(), [](const QTerm& a, const QTerm& b) {
            return a.df < b.df;
        });

        // Ensure O(1)-reset scratch buffers cover all slots
        const size_t n_slots = records_.size();
        if (slot_gen_.size() < n_slots) {
            slot_gen_.resize(n_slots, 0);
            slot_score_.resize(n_slots, 0.0f);
            slot_match_cnt_.resize(n_slots, 0);
            slot_spec_tier_.resize(n_slots, 0);
        }
        ++query_gen_;
        if (query_gen_ == 0) {
            std::fill(slot_gen_.begin(), slot_gen_.end(), 0);
            query_gen_ = 1;
        }
        touched_slots_.clear();

        // Skip ultra-common boilerplate terms (df > 45% of corpus) when sharper terms exist
        const size_t df_cap = (records_stored_ > 200) ? static_cast<size_t>(N * 0.45) : SIZE_MAX;
        const bool has_sharp = (qterms.front().df <= df_cap);

        // Identify the sharpest distinguishing specificity tier (exact rare symbol/entity/file/number/CJK3)
        // using out_df (postings outside [anchor] and [window]) so stray tokens in the trailing [window]
        // of a single-shot prompt never skew min_spec_df, while exact-key spans beat template distractors >= 2.5x.
        const size_t spec_df_max = std::max<size_t>(16, static_cast<size_t>(N * 0.05));
        auto is_primary_spec = [](TermKind k) noexcept {
            return k == TermKind::Symbol || k == TermKind::Entity || k == TermKind::File ||
                   k == TermKind::Number || k == TermKind::Cjk3;
        };
        auto count_out_df = [&](const std::vector<Posting>& plist) -> size_t {
            size_t cnt = 0;
            for (const auto& post : plist) {
                if (post.slot >= n_slots) continue;
                const Record& r = records_[post.slot];
                if (!r.alive) continue;
                if (r.orig_end_pos <= q.anchor_end_pos || r.orig_pos >= q.window_start_pos) continue;
                ++cnt;
            }
            return cnt;
        };
        std::vector<size_t> qt_out_df(qterms.size(), 0);
        size_t min_spec_df = SIZE_MAX;
        bool use_primary_spec = false;
        for (size_t qi = 0; qi < qterms.size(); ++qi) {
            const auto& qt = qterms[qi];
            if (qt.df <= spec_df_max) {
                const size_t odf = count_out_df(*qt.plist);
                qt_out_df[qi] = odf;
                if (is_primary_spec(qt.kind) && odf > 0) {
                    min_spec_df = std::min(min_spec_df, odf);
                    use_primary_spec = true;
                }
            }
        }
        if (!use_primary_spec) {
            for (size_t qi = 0; qi < qterms.size(); ++qi) {
                if (qt_out_df[qi] > 0) {
                    min_spec_df = std::min(min_spec_df, qt_out_df[qi]);
                }
            }
        }

        constexpr float k1 = 1.2f;
        constexpr float b = 0.65f;
        const float inv_avg_dl = static_cast<float>(1.0 / avg_dl);

        for (size_t qi = 0; qi < qterms.size(); ++qi) {
            const auto& qt = qterms[qi];
            if (has_sharp && qt.df > df_cap && qt.kind != TermKind::Entity && qt.kind != TermKind::File) {
                continue;
            }
            const float w = qt.idf * qt.kind_w;
            if (w <= 0.001f) continue;

            uint8_t qt_tier = 0;
            const size_t odf = qt_out_df[qi];
            if (min_spec_df < SIZE_MAX && odf > 0 && (!use_primary_spec || is_primary_spec(qt.kind))) {
                if (odf <= min_spec_df) {
                    qt_tier = 2;
                } else if (min_spec_df >= 2 && odf <= min_spec_df + 1) {
                    qt_tier = 1;
                }
            }

            for (const auto& post : *qt.plist) {
                const uint32_t s = post.slot;
                if (s >= n_slots) continue;
                const Record& r = records_[s];
                if (!r.alive) continue;

                const float tf = static_cast<float>(post.tf);
                const float dl_norm = static_cast<float>(r.doc_len_terms) * inv_avg_dl;
                const float bm25 = w * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * dl_norm)));

                if (slot_gen_[s] != query_gen_) {
                    slot_gen_[s] = query_gen_;
                    slot_score_[s] = bm25;
                    slot_match_cnt_[s] = 1;
                    slot_spec_tier_[s] = qt_tier;
                    touched_slots_.push_back(s);
                } else {
                    slot_score_[s] += bm25;
                    if (slot_match_cnt_[s] < 65535u) ++slot_match_cnt_[s];
                    if (qt_tier > slot_spec_tier_[s]) slot_spec_tier_[s] = qt_tier;
                }
            }
        }

        // Also seed directly from exact entity keys mentioned in the query (even for 1-letter vars A, B, C!)
        // When `all_values_q` is set (e.g. "Find all 4 assignments to VAR_ALPHA, VAR_BETA, VAR_GAMMA"),
        // seed all alive versions in small entity chains (<= 8) at tier 2 so earlier steps aren't pruned.
        std::unordered_set<uint64_t> q_ent_set(qfeat.query_entity_hashes.begin(), qfeat.query_entity_hashes.end());
        auto seed_entity_slot = [&](uint64_t rec_id) {
            auto sit = id_to_slot_.find(rec_id);
            if (sit == id_to_slot_.end()) return;
            const uint32_t s = sit->second;
            if (!records_[s].alive) return;
            const float boost = 6.5f;
            if (slot_gen_[s] != query_gen_) {
                slot_gen_[s] = query_gen_;
                slot_score_[s] = boost;
                slot_match_cnt_[s] = 2;
                slot_spec_tier_[s] = 2;
                touched_slots_.push_back(s);
            } else {
                slot_score_[s] += boost;
                slot_spec_tier_[s] = 2;
            }
        };
        for (uint64_t eh : qfeat.query_entity_hashes) {
            if (all_values_q) {
                auto vit = entity_versions_.find(eh);
                if (vit != entity_versions_.end() && vit->second.size() <= 8) {
                    for (uint64_t rid : vit->second) seed_entity_slot(rid);
                    continue;
                }
            }
            auto lat = entity_latest_active_.find(eh);
            if (lat != entity_latest_active_.end()) {
                seed_entity_slot(lat->second);
            }
        }

        plan.candidates_scored = static_cast<uint32_t>(touched_slots_.size());

        const int64_t total_pos = std::max<int64_t>(1, q.current_total_pos > 0 ? q.current_total_pos : ingested_tokens_);

        // Helper: query-scoped superseding check.
        // NEVER suppress a record merely because an unrelated co-resident local variable was redefined
        // elsewhere in a 1M codebase — suppress ONLY when at least one entity the query actually asks
        // about (`q_ent_set`) is defined in `r` AND all such queried entities in `r` are superseded!
        auto is_superseded_for_query = [&](const Record& r) -> bool {
            if (all_values_q) return false;
            size_t matched_q_ent = 0;
            size_t superseded_q_ent = 0;
            for (const auto& ed : r.defined_entities) {
                if (!ed.is_overwrite) continue;
                if (q_ent_set.find(ed.key_hash) != q_ent_set.end()) {
                    ++matched_q_ent;
                    auto lat = entity_latest_active_.find(ed.key_hash);
                    if (lat != entity_latest_active_.end() && lat->second != r.id) {
                        ++superseded_q_ent;
                    }
                }
            }
            return (matched_q_ent > 0 && superseded_q_ent == matched_q_ent);
        };

        struct Cand {
            uint32_t slot = 0;
            float score = 0.0f;
            uint32_t hop = 0;
            bool is_superseded = false;
            bool in_anchor_or_window = false;
        };

        std::vector<Cand> direct_cands;
        direct_cands.reserve(touched_slots_.size());

        for (uint32_t s : touched_slots_) {
            const Record& r = records_[s];
            if (!r.alive) continue;

            float sc = slot_score_[s];
            // Multi-term coverage bonus (crushes single-word coincidences in multi-key lookups)
            if (slot_match_cnt_[s] >= 2) {
                const uint16_t extra = std::min<uint16_t>(static_cast<uint16_t>(slot_match_cnt_[s] - 1), 6u);
                sc *= (1.0f + 0.35f * static_cast<float>(extra));
            }
            // Distinguishing rare-key specificity multiplier:
            // - For multi-value / var-tracking (`all_values_q`), apply 4.8x so rare cluster/var identifiers
            //   decisively eliminate template-only C++ noise spans.
            // - For coding / multi-chunk file queries (`!all_values_q`), keep 2.5x so sibling chunks in the
            //   same file (e.g. top-of-file constants + bottom-of-file function) are preserved together.
            if (slot_spec_tier_[s] >= 2) {
                sc *= all_values_q ? 4.8f : 2.5f;
            } else if (slot_spec_tier_[s] == 1) {
                sc *= all_values_q ? 1.7f : 1.35f;
            }
            // Gentle salience & recency tie-break
            sc += 0.12f * std::min(r.salience, 10.0f);
            sc += 0.20f * static_cast<float>(static_cast<double>(r.orig_pos) / static_cast<double>(total_pos));

            const bool sup = is_superseded_for_query(r);
            const bool resident = (r.orig_end_pos <= q.anchor_end_pos) || (r.orig_pos >= q.window_start_pos);

            if (sup && !history_q) {
                ++plan.skipped_superseded;
                // Only mask an older anchor record when superseded by a strictly later conversation turn
                // (never mask same-turn repo definitions during initial single-turn queries).
                if (!all_values_q && r.orig_end_pos > q.anchor_end_pos) {
                    bool cross_turn_sup = false;
                    for (const auto& ed : r.defined_entities) {
                        if (!ed.is_overwrite) continue;
                        if (q_ent_set.find(ed.key_hash) == q_ent_set.end()) continue;
                        auto lat = entity_latest_active_.find(ed.key_hash);
                        if (lat == entity_latest_active_.end() || lat->second == r.id) continue;
                        auto lsit = id_to_slot_.find(lat->second);
                        if (lsit != id_to_slot_.end() && records_[lsit->second].turn_id > r.turn_id) {
                            cross_turn_sup = true;
                            break;
                        }
                    }
                    if (cross_turn_sup) {
                        plan.superseded_anchor_ranges.emplace_back(r.orig_pos, r.orig_end_pos);
                    }
                }
                continue;
            }
            if (sup && history_q) {
                // Only keep if it's an immediate predecessor of an active record
                if (r.superseded_by_id == 0) {
                    ++plan.skipped_superseded;
                    continue;
                }
                sc *= 0.72f;
            }
            direct_cands.push_back({s, sc, 0u, sup, resident});
        }

        // Sort direct candidates descending (deterministic tie-break)
        auto cand_cmp = [&](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            const Record& ra = records_[a.slot];
            const Record& rb = records_[b.slot];
            if (ra.orig_pos != rb.orig_pos) return ra.orig_pos > rb.orig_pos;
            return ra.id < rb.id;
        };
        const size_t top_k_keep = std::min<size_t>(direct_cands.size(), 64);
        if (direct_cands.size() > top_k_keep) {
            std::partial_sort(direct_cands.begin(), direct_cands.begin() + static_cast<ptrdiff_t>(top_k_keep),
                              direct_cands.end(), cand_cmp);
            direct_cands.resize(top_k_keep);
        } else {
            std::sort(direct_cands.begin(), direct_cands.end(), cand_cmp);
        }

        // Collect final candidate pool keyed by slot -> best Cand
        std::unordered_map<uint32_t, Cand> pool;
        pool.reserve(64);
        for (const auto& c : direct_cands) {
            if (c.in_anchor_or_window) {
                ++plan.skipped_in_anchor_or_window;
            } else {
                pool[c.slot] = c;
            }
        }

        // History query explicit predecessor pull: for top direct active hits, ensure immediate predecessor is in pool
        if (history_q && !direct_cands.empty()) {
            const size_t check_n = std::min<size_t>(direct_cands.size(), 4);
            for (size_t i = 0; i < check_n; ++i) {
                const Record& r = records_[direct_cands[i].slot];
                if (r.supersedes_id != 0) {
                    auto pit = id_to_slot_.find(r.supersedes_id);
                    if (pit != id_to_slot_.end()) {
                        const uint32_t ps = pit->second;
                        const Record& pr = records_[ps];
                        if (pr.alive && !(pr.orig_end_pos <= q.anchor_end_pos || pr.orig_pos >= q.window_start_pos)) {
                            const float pscore = direct_cands[i].score * 0.78f;
                            auto it = pool.find(ps);
                            if (it == pool.end() || pscore > it->second.score) {
                                pool[ps] = {ps, pscore, 1u, true, false};
                            }
                        }
                    }
                }
            }
        }

        // ---- 1-2 Hop Entity / Variable / File Graph Expansion ----
        // Note: We seed from top direct candidates INCLUDING in-window hits (e.g. if `C = B` is in [window],
        // we still traverse hop 1 -> `B = A` and hop 2 -> `A = 10` outside [window]!).
        // Skip noisy graph expansion when `all_values_q` already has >= 3 tier-2 direct hits
        // (e.g. multi_value 3-mirror or var_track 4-step chains already completely matched directly).
        size_t tier2_direct_cnt = 0;
        for (const auto& dc : direct_cands) {
            if (!dc.in_anchor_or_window && slot_spec_tier_[dc.slot] >= 2) ++tier2_direct_cnt;
        }
        if (cfg_.max_hops > 0 && !direct_cands.empty() && !(all_values_q && tier2_direct_cnt >= 3)) {
            const float top_score = direct_cands.front().score;
            std::vector<Cand> frontier;
            const size_t seed_lim = std::min<size_t>(direct_cands.size(), 6);
            for (size_t i = 0; i < seed_lim; ++i) {
                if (direct_cands[i].score >= top_score * 0.45f) {
                    frontier.push_back(direct_cands[i]);
                }
            }

            std::unordered_set<uint32_t> visited_seeds;
            for (const auto& f : frontier) visited_seeds.insert(f.slot);

            for (int hop = 1; hop <= cfg_.max_hops && !frontier.empty(); ++hop) {
                const float decay = (hop == 1) ? 0.78f : 0.62f;
                std::vector<Cand> next_frontier;

                for (const auto& seed : frontier) {
                    const Record& sr = records_[seed.slot];
                    for (const auto& ref : sr.referenced_entities) {
                        uint64_t target_id = 0;
                        if (ref.kind == EntityKind::Variable) {
                            // Only traverse causal variable dependency from a record that defines a
                            // queried variable (at hop 1) or is itself on a variable dependency chain (hop >= 2).
                            bool allow_var_edge = (hop >= 2);
                            if (!allow_var_edge) {
                                for (const auto& ed : sr.defined_entities) {
                                    if (ed.kind == EntityKind::Variable && ed.key_hash != ref.key_hash &&
                                        q_ent_set.find(ed.key_hash) != q_ent_set.end()) {
                                        allow_var_edge = true;
                                        break;
                                    }
                                }
                            }
                            if (!allow_var_edge) continue;

                            // Causal assignment resolution: find latest definition of `ref` BEFORE `sr.orig_pos`!
                            // (Handles `ALPHA = 4182` -> `BETA = ALPHA` -> `ALPHA = 9731` accurately!)
                            auto vit = entity_versions_.find(ref.key_hash);
                            if (vit != entity_versions_.end()) {
                                int64_t best_pos = -1;
                                for (uint64_t rid : vit->second) {
                                    auto sit = id_to_slot_.find(rid);
                                    if (sit == id_to_slot_.end()) continue;
                                    const Record& cand_r = records_[sit->second];
                                    if (!cand_r.alive) continue;
                                    if (cand_r.orig_pos < sr.orig_pos && cand_r.orig_pos > best_pos) {
                                        best_pos = cand_r.orig_pos;
                                        target_id = rid;
                                    }
                                }
                            }
                            // Fallback to latest active if none earlier
                            if (target_id == 0) {
                                auto lat = entity_latest_active_.find(ref.key_hash);
                                if (lat != entity_latest_active_.end()) target_id = lat->second;
                            }
                        } else {
                            // CodeSymbol / ConfigKey / FilePath: only traverse caller -> callee edges when
                            // the seed itself matches a queried code symbol or file path (never expand
                            // incidental surrounding C++ function calls on non-code / variable-tracking queries!).
                            bool allow_code_edge = (hop >= 2);
                            if (!allow_code_edge) {
                                for (const auto& ed : sr.defined_entities) {
                                    if (ed.kind == EntityKind::CodeSymbol &&
                                        q_ent_set.find(ed.key_hash) != q_ent_set.end()) {
                                        allow_code_edge = true;
                                        break;
                                    }
                                }
                            }
                            if (!allow_code_edge && ref.kind == EntityKind::CodeSymbol) {
                                for (const auto& sref : sr.referenced_entities) {
                                    if (sref.kind == EntityKind::FilePath &&
                                        q_ent_set.find(sref.key_hash) != q_ent_set.end()) {
                                        allow_code_edge = true;
                                        break;
                                    }
                                }
                            }
                            if (!allow_code_edge) continue;

                            auto lat = entity_latest_active_.find(ref.key_hash);
                            if (lat != entity_latest_active_.end()) target_id = lat->second;
                        }

                        if (target_id == 0 || target_id == sr.id) continue;
                        auto tsit = id_to_slot_.find(target_id);
                        if (tsit == id_to_slot_.end()) continue;
                        const uint32_t ts = tsit->second;
                        const Record& tr = records_[ts];
                        if (!tr.alive) continue;

                        const float nscore = seed.score * decay;
                        const bool tres = (tr.orig_end_pos <= q.anchor_end_pos) || (tr.orig_pos >= q.window_start_pos);
                        if (!tres) {
                            auto pit = pool.find(ts);
                            if (pit == pool.end()) {
                                pool[ts] = {ts, nscore, static_cast<uint32_t>(hop), tr.superseded, false};
                            } else if (nscore > pit->second.score) {
                                pit->second.score = nscore;
                            }
                        }
                        if (visited_seeds.insert(ts).second) {
                            next_frontier.push_back({ts, nscore, static_cast<uint32_t>(hop), tr.superseded, tres});
                        }
                    }
                }
                frontier = std::move(next_frontier);
            }
        }

        // Flatten pool and sort deterministically by descending score
        std::vector<Cand> ranked;
        ranked.reserve(pool.size());
        for (const auto& kv : pool) ranked.push_back(kv.second);
        std::sort(ranked.begin(), ranked.end(), cand_cmp);

        // Greedy budget selection strictly capped at <= max_recalled_tokens,
        // applying relative-score cutoff (>= 0.45x top1 for direct hits; >= 0.30x top1 for graph hops)
        // to eliminate weak noise and competing template distractors while preserving multi-value
        // ties and 1-2 hop causal chains.
        const float top1_score = ranked.empty() ? 0.0f : ranked.front().score;
        const float direct_floor = std::max(1.0f, top1_score * (all_values_q ? 0.40f : 0.45f));
        const float graph_floor = std::max(0.75f, top1_score * 0.30f);

        std::vector<std::pair<int64_t, int64_t>> selected_intervals;
        int32_t used_rec_toks = 0;
        int32_t used_pre_toks = 0;

        for (const auto& c : ranked) {
            if (static_cast<int32_t>(plan.spans.size()) >= cfg_.max_recalled_spans) break;
            if (used_rec_toks >= max_toks) break;
            if (c.score < graph_floor) break;
            if (c.hop == 0 && c.score < direct_floor) continue;

            const Record& r = records_[c.slot];
            // Clip against anchor_end_pos and window_start_pos
            int64_t clip_s = std::max(r.orig_pos, q.anchor_end_pos);
            int64_t clip_e = std::min(r.orig_end_pos, q.window_start_pos);
            if (clip_e <= clip_s) {
                ++plan.skipped_in_anchor_or_window;
                continue;
            }

            // Skip if heavily overlapping an already-selected span
            bool overlap = false;
            for (const auto& iv : selected_intervals) {
                if (clip_s < iv.second && clip_e > iv.first) {
                    overlap = true;
                    break;
                }
            }
            if (overlap) continue;

            const int64_t off = clip_s - r.orig_pos;
            int64_t len = clip_e - clip_s;
            if (len < 4 && (r.orig_end_pos - r.orig_pos) >= 8) {
                ++plan.skipped_in_anchor_or_window;
                continue;
            }

            const int32_t rem = max_toks - used_rec_toks;
            if (len > rem) {
                // Only truncate if this is a high-priority span and enough room remains; else skip to try smaller span
                if (rem >= 24 && plan.spans.size() < 2) {
                    len = rem;
                    clip_e = clip_s + len;
                } else {
                    continue;
                }
            }

            RehydrationSpan span;
            span.record_id = r.id;
            span.orig_pos = clip_s;
            span.orig_end_pos = clip_e;
            span.score = c.score;
            span.hop_depth = c.hop;
            span.is_superseded = c.is_superseded;
            span.record_tokens.assign(r.record_tokens.begin() + static_cast<ptrdiff_t>(off),
                                      r.record_tokens.begin() + static_cast<ptrdiff_t>(off + len));

            // Authentic prefix_tokens ending right at clip_s
            if (off == 0) {
                span.prefix_tokens = r.prefix_tokens;
                span.prefix_orig_pos = r.prefix_orig_pos;
            } else {
                const size_t want_pre = static_cast<size_t>(cfg_.prefix_tokens);
                const size_t from_rec = std::min<size_t>(want_pre, static_cast<size_t>(off));
                const size_t from_pre = std::min<size_t>(want_pre - from_rec, r.prefix_tokens.size());
                span.prefix_tokens.reserve(from_pre + from_rec);
                if (from_pre > 0) {
                    span.prefix_tokens.insert(span.prefix_tokens.end(),
                                              r.prefix_tokens.end() - static_cast<ptrdiff_t>(from_pre),
                                              r.prefix_tokens.end());
                }
                if (from_rec > 0) {
                    span.prefix_tokens.insert(span.prefix_tokens.end(),
                                              r.record_tokens.begin() + static_cast<ptrdiff_t>(off - static_cast<int64_t>(from_rec)),
                                              r.record_tokens.begin() + static_cast<ptrdiff_t>(off));
                }
                span.prefix_orig_pos = clip_s - static_cast<int64_t>(span.prefix_tokens.size());
            }

            used_rec_toks += static_cast<int32_t>(span.record_tokens.size());
            used_pre_toks += static_cast<int32_t>(span.prefix_tokens.size());
            if (c.hop > 0) ++plan.graph_expanded_spans;
            selected_intervals.emplace_back(clip_s, clip_e);
            plan.spans.push_back(std::move(span));
        }

        if (q.sort_chronologically) {
            std::sort(plan.spans.begin(), plan.spans.end(), [](const RehydrationSpan& a, const RehydrationSpan& b) {
                if (a.orig_pos != b.orig_pos) return a.orig_pos < b.orig_pos;
                return a.record_id < b.record_id;
            });
        }

        plan.total_record_tokens = used_rec_toks;
        plan.total_prefix_tokens = used_pre_toks;

        // Collect older cross-turn superseded CodeSymbol definitions associated with active selected spans or
        // top active in-window seeds (and their 1-hop referenced CodeSymbols), so stale pre-refactor copies
        // resident in GPU [anchor] ([sink_cap, n_anchor)) are cleanly masked without touching Turn-1 repos.
        if (!history_q && !all_values_q) {
            auto collect_older_versions = [&](uint64_t key_hash) {
                auto lat = entity_latest_active_.find(key_hash);
                if (lat == entity_latest_active_.end()) return;
                const uint64_t latest_id = lat->second;
                auto lsit = id_to_slot_.find(latest_id);
                if (lsit == id_to_slot_.end()) return;
                const int32_t latest_turn = records_[lsit->second].turn_id;
                auto vit = entity_versions_.find(key_hash);
                if (vit == entity_versions_.end() || vit->second.size() < 2) return;
                for (uint64_t rid : vit->second) {
                    if (rid == latest_id) continue;
                    auto sit = id_to_slot_.find(rid);
                    if (sit == id_to_slot_.end()) continue;
                    const Record& old_r = records_[sit->second];
                    if (old_r.alive && old_r.turn_id < latest_turn && old_r.orig_end_pos > q.anchor_end_pos) {
                        plan.superseded_anchor_ranges.emplace_back(old_r.orig_pos, old_r.orig_end_pos);
                    }
                }
            };
            auto collect_for_record = [&](const Record& rec) {
                for (const auto& ed : rec.defined_entities) {
                    if (ed.kind == EntityKind::CodeSymbol && ed.is_overwrite) {
                        collect_older_versions(ed.key_hash);
                    }
                }
                for (const auto& ref : rec.referenced_entities) {
                    if (ref.kind == EntityKind::CodeSymbol) {
                        collect_older_versions(ref.key_hash);
                    }
                }
            };
            for (const auto& sp : plan.spans) {
                auto sit = id_to_slot_.find(sp.record_id);
                if (sit != id_to_slot_.end()) collect_for_record(records_[sit->second]);
            }
            if (!direct_cands.empty()) {
                const float seed_min = direct_cands.front().score * 0.45f;
                const size_t lim = std::min<size_t>(direct_cands.size(), 6);
                for (size_t i = 0; i < lim; ++i) {
                    if (direct_cands[i].score >= seed_min && !direct_cands[i].is_superseded) {
                        collect_for_record(records_[direct_cands[i].slot]);
                    }
                }
            }
            if (!plan.superseded_anchor_ranges.empty()) {
                auto& rngs = plan.superseded_anchor_ranges;
                std::sort(rngs.begin(), rngs.end());
                std::vector<std::pair<int64_t, int64_t>> merged;
                merged.reserve(rngs.size());
                for (const auto& iv : rngs) {
                    if (iv.second <= iv.first) continue;
                    if (!merged.empty() && iv.first <= merged.back().second + 32) {
                        merged.back().second = std::max(merged.back().second, iv.second);
                    } else {
                        merged.push_back(iv);
                    }
                }
                rngs = std::move(merged);
            }
        }
        if (!plan.spans.empty()) {
            float top_direct = 0.0f;
            float sum_scores = 0.0f;
            int direct_cnt = 0;
            for (const auto& sp : plan.spans) {
                sum_scores += sp.score;
                if (sp.hop_depth == 0) {
                    ++direct_cnt;
                    if (sp.score > top_direct) top_direct = sp.score;
                }
            }
            const float avg_score = sum_scores / static_cast<float>(plan.spans.size());
            plan.top_direct_score = top_direct;
            // True 4-region density log-bias + anti-refusal max cap are computed directly on device
            // in compute_recalled_log_bias() using actual n_anchor + comp + n_window and n_recalled.
            // recommended_bias_scale carries only retrieval confidence in [0.75, 1.00].
            plan.recommended_bias_scale = (top_direct > 0.0f && avg_score > 0.0f) ? 1.00f : 0.75f;
        } else {
            plan.top_direct_score = 0.0f;
            plan.recommended_bias_scale = 0.75f;
        }
        plan.recall_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();

        last_recall_ms_ = plan.recall_ms;
        last_recalled_tokens_ = used_rec_toks;
        last_recalled_spans_ = static_cast<int32_t>(plan.spans.size());
        return plan;
    }

    std::vector<int32_t> extract_query_tokens_locked(const int32_t* prompt_tokens,
                                                     size_t prompt_len,
                                                     size_t max_query_tokens) const {
        if (prompt_tokens == nullptr || prompt_len == 0 || max_query_tokens == 0) return {};

        auto trim_ws = [](std::string_view sv) -> std::string_view {
            while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
                sv.remove_prefix(1);
            while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
                sv.remove_suffix(1);
            return sv;
        };
        auto to_lower_ascii = [](std::string_view sv) -> std::string {
            std::string s(sv);
            for (char& ch : s) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            return s;
        };
        auto is_trailing_pad = [&](int32_t tok) -> bool {
            if (tok == im_end_id_ || tok == eos_id_) return true;
            if (decoder_ || !vocab_.empty()) {
                const std::string p = decode_tokens_locked(&tok, 1);
                if (p == "\n" || p == "\r\n" || p == " " || p == "<|im_end|>" || p == "<|endoftext|>") return true;
            }
            return false;
        };

        size_t end = prompt_len;
        // 1) Strip trailing assistant turn header if chat markers are known
        if (im_start_id_ >= 0) {
            const size_t scan_lo = (end > 32) ? (end - 32) : 0;
            for (size_t i = end; i > scan_lo; --i) {
                if (prompt_tokens[i - 1] == im_start_id_) {
                    // Check if the tokens after im_start_id_ start with "assistant"
                    std::string tail = decode_tokens_locked(prompt_tokens + i, std::min<size_t>(6, end - i));
                    if (contains_ci(tail, "assistant")) {
                        end = i - 1;
                    }
                    break;
                }
            }
        }
        // Strip trailing im_end / eos / whitespace tokens
        while (end > 0 && is_trailing_pad(prompt_tokens[end - 1])) {
            --end;
        }
        if (end == 0) end = prompt_len;

        // 2) Locate the start of the active turn within max_query_tokens (or merge parallel tool blocks + user query)
        size_t start = (end > max_query_tokens) ? (end - max_query_tokens) : 0;
        if (im_start_id_ >= 0) {
            // Find the role of the immediately active block (may be > max_query_tokens back if a tool output is long).
            const size_t role_scan_lo = (end > std::max<size_t>(max_query_tokens * 16, 4096))
                                            ? (end - std::max<size_t>(max_query_tokens * 16, 4096))
                                            : 0;
            size_t last_im_start = SIZE_MAX;
            for (size_t i = end; i > role_scan_lo; --i) {
                if (prompt_tokens[i - 1] == im_start_id_) {
                    last_im_start = i - 1;
                    break;
                }
            }

            auto parse_role_and_body = [&](size_t im_pos, size_t blk_end, std::string& role_out,
                                           size_t& body_start_out, size_t& body_end_out) {
                role_out.clear();
                body_start_out = std::min(im_pos + 1, blk_end);
                body_end_out = blk_end;
                while (body_end_out > body_start_out && is_trailing_pad(prompt_tokens[body_end_out - 1])) {
                    --body_end_out;
                }
                if (body_start_out >= body_end_out) return;
                const size_t hdr_n = std::min<size_t>(4, body_end_out - body_start_out);
                const std::string hdr = decode_tokens_locked(prompt_tokens + body_start_out, hdr_n);
                const std::string low = to_lower_ascii(trim_ws(hdr));
                auto starts_with_role = [&](std::string_view r) {
                    if (low.size() < r.size() || low.compare(0, r.size(), r) != 0) return false;
                    if (low.size() == r.size()) return true;
                    const char next = low[r.size()];
                    return next == '\n' || next == '\r' || next == ' ' || next == '\t' || next == '<';
                };
                if (starts_with_role("tool")) role_out = "tool";
                else if (starts_with_role("user")) role_out = "user";
                else if (starts_with_role("assistant")) role_out = "assistant";
                else if (starts_with_role("system")) role_out = "system";

                if (!role_out.empty() && body_start_out < body_end_out) {
                    // Advance past the role piece(s) and optional newline
                    size_t p = body_start_out;
                    std::string acc;
                    while (p < body_end_out && p < body_start_out + 4) {
                        acc += decode_tokens_locked(prompt_tokens + p, 1);
                        ++p;
                        if (to_lower_ascii(trim_ws(acc)).rfind(role_out, 0) == 0 && acc.size() >= role_out.size()) {
                            break;
                        }
                    }
                    if (p < body_end_out) {
                        const std::string nl = decode_tokens_locked(prompt_tokens + p, 1);
                        if (nl == "\n" || nl == "\r\n" || nl == " ") ++p;
                    }
                    body_start_out = std::min(p, body_end_out);
                }
            };

            std::string last_role;
            size_t last_body_start = 0, last_body_end = end;
            if (last_im_start != SIZE_MAX) {
                parse_role_and_body(last_im_start, end, last_role, last_body_start, last_body_end);
            }

            if (last_role == "tool") {
                // Parallel tool response turn: walk backward across consecutive `tool` blocks,
                // optionally skip the triggering `assistant` tool-call block, and include the recent `user` query.
                auto clean_block_tokens = [&](size_t b_start, size_t b_end, bool is_tool) -> std::vector<int32_t> {
                    size_t lo = b_start;
                    size_t hi = b_end;
                    if (is_tool && (decoder_ || !vocab_.empty())) {
                        // Strip leading `<tool_response>` (handles single special token or multi-token BPE split)
                        const size_t head_lim = std::min<size_t>(hi, lo + 8);
                        std::string acc;
                        for (size_t p = lo; p < head_lim; ++p) {
                            acc += decode_tokens_locked(prompt_tokens + p, 1);
                            const std::string low = to_lower_ascii(trim_ws(acc));
                            if (low == "<tool_response>") {
                                lo = p + 1;
                                while (lo < hi && is_trailing_pad(prompt_tokens[lo])) ++lo;
                                break;
                            }
                            if (low.size() > 16) break;
                        }
                        // Strip trailing `</tool_response>`
                        const size_t tail_lim = (hi > lo + 8) ? (hi - 8) : lo;
                        for (size_t p = hi; p > tail_lim; --p) {
                            const std::string suf = decode_tokens_locked(prompt_tokens + (p - 1), hi - (p - 1));
                            const std::string low = to_lower_ascii(trim_ws(suf));
                            if (low == "</tool_response>") {
                                hi = p - 1;
                                while (hi > lo && is_trailing_pad(prompt_tokens[hi - 1])) --hi;
                                break;
                            }
                            if (low.size() > 18) break;
                        }
                    }
                    std::vector<int32_t> cleaned;
                    cleaned.reserve(hi > lo ? hi - lo : 0);
                    for (size_t p = lo; p < hi; ++p) {
                        const int32_t t = prompt_tokens[p];
                        if (t == im_start_id_ || t == im_end_id_ || t == eos_id_) continue;
                        if (is_tool && (decoder_ || !vocab_.empty())) {
                            const std::string piece = to_lower_ascii(trim_ws(decode_tokens_locked(&t, 1)));
                            if (piece == "<tool_response>" || piece == "</tool_response>" ||
                                piece == "<|im_start|>" || piece == "<|im_end|>") {
                                continue;
                            }
                        }
                        cleaned.push_back(t);
                    }
                    return cleaned;
                };

                constexpr size_t kMaxToolBlocks = 12;
                const size_t multi_scan_lo = (end > 16384) ? (end - 16384) : 0;
                std::vector<std::vector<int32_t>> tool_blocks_rev;
                std::vector<int32_t> user_block;

                size_t cur_im = last_im_start;
                size_t cur_end = end;
                bool skipped_assistant = false;
                while (cur_im != SIZE_MAX) {
                    std::string r;
                    size_t bs = 0, be = cur_end;
                    parse_role_and_body(cur_im, cur_end, r, bs, be);
                    if (r == "tool" && !skipped_assistant && tool_blocks_rev.size() < kMaxToolBlocks) {
                        auto toks = clean_block_tokens(bs, be, true);
                        if (!toks.empty()) tool_blocks_rev.push_back(std::move(toks));
                    } else if (r == "assistant" && !skipped_assistant) {
                        skipped_assistant = true;
                    } else if (r == "user") {
                        user_block = clean_block_tokens(bs, be, false);
                        break;
                    } else {
                        break;
                    }
                    if (cur_im <= multi_scan_lo) break;
                    cur_end = cur_im;
                    size_t prev_im = SIZE_MAX;
                    for (size_t i = cur_im; i > multi_scan_lo; --i) {
                        if (prompt_tokens[i - 1] == im_start_id_) {
                            prev_im = i - 1;
                            break;
                        }
                    }
                    cur_im = prev_im;
                }

                // Assemble segments in chronological order: [optional user_block, tool_0, tool_1, ...]
                std::vector<std::vector<int32_t>> segments;
                std::vector<bool> seg_is_tool;
                if (!user_block.empty()) {
                    segments.push_back(std::move(user_block));
                    seg_is_tool.push_back(false);
                }
                for (auto it = tool_blocks_rev.rbegin(); it != tool_blocks_rev.rend(); ++it) {
                    segments.push_back(std::move(*it));
                    seg_is_tool.push_back(true);
                }

                if (!segments.empty()) {
                    // Balanced water-filling allocation across user query + all parallel tool blocks
                    std::vector<size_t> alloc(segments.size(), 0);
                    size_t rem = max_query_tokens;
                    while (rem > 0) {
                        size_t active = 0;
                        for (size_t k = 0; k < segments.size(); ++k) {
                            if (alloc[k] < segments[k].size()) ++active;
                        }
                        if (active == 0) break;
                        const size_t share = std::max<size_t>(1, rem / active);
                        for (size_t k = 0; k < segments.size() && rem > 0; ++k) {
                            if (alloc[k] >= segments[k].size()) continue;
                            const size_t take = std::min({share, segments[k].size() - alloc[k], rem});
                            alloc[k] += take;
                            rem -= take;
                        }
                    }

                    std::vector<int32_t> merged;
                    merged.reserve(max_query_tokens);
                    for (size_t k = 0; k < segments.size(); ++k) {
                        const auto& seg = segments[k];
                        const size_t take = alloc[k];
                        if (take == 0) continue;
                        if (take >= seg.size()) {
                            merged.insert(merged.end(), seg.begin(), seg.end());
                        } else if (!seg_is_tool[k]) {
                            // Triggering user query: keep its tail (most specific question)
                            merged.insert(merged.end(), seg.end() - static_cast<std::ptrdiff_t>(take), seg.end());
                        } else {
                            // Tool output: keep balanced head + tail so both opening header/symbol and final result survive
                            const size_t head_n = take / 2;
                            const size_t tail_n = take - head_n;
                            if (head_n > 0) merged.insert(merged.end(), seg.begin(), seg.begin() + static_cast<std::ptrdiff_t>(head_n));
                            if (tail_n > 0) merged.insert(merged.end(), seg.end() - static_cast<std::ptrdiff_t>(tail_n), seg.end());
                        }
                    }
                    if (!merged.empty()) return merged;
                }
            }

            // Default single-turn user path (exact zero-regression behavior)
            const size_t scan_lo = (end > max_query_tokens + 16) ? (end - max_query_tokens - 16) : 0;
            for (size_t i = end; i > scan_lo; --i) {
                if (prompt_tokens[i - 1] == im_start_id_) {
                    // Advance past `<|im_start|>user\n` (~2-3 tokens)
                    size_t body = i;
                    std::string hdr = decode_tokens_locked(prompt_tokens + i, std::min<size_t>(4, end - i));
                    if (contains_ci(hdr, "user") && body + 1 < end) {
                        body += 1;
                        if (body < end) {
                            std::string nl = decode_tokens_locked(prompt_tokens + body, 1);
                            if (nl == "\n" || nl == "\r\n") ++body;
                        }
                    }
                    start = std::max(start, std::min(body, end));
                    break;
                }
            }
        } else if (decoder_ || !vocab_.empty()) {
            // Even without known special token IDs, strip trailing "<|im_start|>assistant" by decoded text
            const size_t tail_n = std::min<size_t>(end, 24);
            std::string tail_txt = decode_tokens_locked(prompt_tokens + (end - tail_n), tail_n);
            const size_t asst_pos = tail_txt.rfind("<|im_start|>assistant");
            if (asst_pos != std::string::npos && tail_txt.size() > 0) {
                const size_t keep_toks = (asst_pos * tail_n) / tail_txt.size();
                if (keep_toks < tail_n && (end - tail_n + keep_toks) > 0) {
                    end = end - tail_n + keep_toks;
                    start = (end > max_query_tokens) ? (end - max_query_tokens) : 0;
                }
            }
        }

        if (end <= start) return {};
        return std::vector<int32_t>(prompt_tokens + start, prompt_tokens + end);
    }
};

// -----------------------------------------------------------------------------
// SgfOrbitalMemory public facade
// -----------------------------------------------------------------------------
SgfOrbitalMemory::SgfOrbitalMemory(const OrbitalConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

SgfOrbitalMemory::~SgfOrbitalMemory() = default;
SgfOrbitalMemory::SgfOrbitalMemory(SgfOrbitalMemory&&) noexcept = default;
SgfOrbitalMemory& SgfOrbitalMemory::operator=(SgfOrbitalMemory&&) noexcept = default;

void SgfOrbitalMemory::configure(const OrbitalConfig& cfg) {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    impl_->cfg_ = cfg;
    impl_->sanitize_config();
    impl_->enforce_budget_locked();
}

const OrbitalConfig& SgfOrbitalMemory::config() const noexcept {
    return impl_->cfg_;
}

void SgfOrbitalMemory::set_decoder(TokenDecodeFn fn) {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    impl_->decoder_ = std::move(fn);
}

bool SgfOrbitalMemory::load_vocab_from_gguf(const std::string& gguf_path_or_dir, std::string* err) {
    impl_->flush_ingest();
    GgufVocabLoad loaded;
    if (!load_gguf_vocab_file(gguf_path_or_dir, loaded, err)) return false;
    std::lock_guard<std::mutex> lk(impl_->mu_);
    impl_->vocab_ = std::move(loaded.pieces);
    impl_->im_start_id_ = loaded.im_start_id;
    impl_->im_end_id_ = loaded.im_end_id;
    impl_->eos_id_ = loaded.eos_id;
    return true;
}

void SgfOrbitalMemory::set_vocab(std::vector<std::string> pieces, bool byte_level_bpe) {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    impl_->im_start_id_ = -1;
    impl_->im_end_id_ = -1;
    impl_->eos_id_ = -1;
    for (size_t id = 0; id < pieces.size(); ++id) {
        if (pieces[id] == "<|im_start|>" && impl_->im_start_id_ < 0) impl_->im_start_id_ = static_cast<int32_t>(id);
        else if (pieces[id] == "<|im_end|>" && impl_->im_end_id_ < 0) impl_->im_end_id_ = static_cast<int32_t>(id);
        else if (pieces[id] == "<|endoftext|>" && impl_->eos_id_ < 0) impl_->eos_id_ = static_cast<int32_t>(id);
        else if (byte_level_bpe) pieces[id] = decode_gpt2_bpe_piece(pieces[id]);
    }
    impl_->vocab_ = std::move(pieces);
}

bool SgfOrbitalMemory::has_decoder() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return static_cast<bool>(impl_->decoder_) || !impl_->vocab_.empty();
}

std::string SgfOrbitalMemory::decode_tokens(const int32_t* ids, size_t n) const {
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->decode_tokens_locked(ids, n);
}

void SgfOrbitalMemory::reset() {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    impl_->reset_locked();
}

void SgfOrbitalMemory::truncate_to(int64_t pos) {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    impl_->truncate_to_locked(pos);
}

std::unique_ptr<SgfOrbitalMemory> SgfOrbitalMemory::clone_state() const {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    auto out = std::make_unique<SgfOrbitalMemory>(impl_->cfg_);
    auto& d = *out->impl_;
    d.decoder_ = impl_->decoder_;
    d.vocab_ = impl_->vocab_;
    d.im_start_id_ = impl_->im_start_id_;
    d.im_end_id_ = impl_->im_end_id_;
    d.eos_id_ = impl_->eos_id_;
    d.records_ = impl_->records_;
    d.free_slots_ = impl_->free_slots_;
    d.id_to_slot_ = impl_->id_to_slot_;
    d.inv_index_ = impl_->inv_index_;
    d.entity_versions_ = impl_->entity_versions_;
    d.entity_latest_active_ = impl_->entity_latest_active_;
    d.evict_heap_ = impl_->evict_heap_;
    d.tail_tokens_ = impl_->tail_tokens_;
    d.tail_end_pos_ = impl_->tail_end_pos_;
    d.ingested_tokens_ = impl_->ingested_tokens_;
    d.active_file_basename_ = impl_->active_file_basename_;
    d.next_record_id_ = impl_->next_record_id_;
    d.records_total_ = impl_->records_total_;
    d.records_stored_ = impl_->records_stored_;
    d.records_active_ = impl_->records_active_;
    d.superseded_count_ = impl_->superseded_count_;
    d.evicted_count_ = impl_->evicted_count_;
    d.total_doc_terms_ = impl_->total_doc_terms_;
    d.record_bytes_ = impl_->record_bytes_;
    d.posting_entries_total_ = impl_->posting_entries_total_;
    d.dead_postings_ = impl_->dead_postings_;
    d.entity_version_entries_ = impl_->entity_version_entries_;
    d.last_ingest_ms_ = impl_->last_ingest_ms_;
    d.last_recall_ms_ = impl_->last_recall_ms_;
    d.last_recalled_tokens_ = impl_->last_recalled_tokens_;
    d.last_recalled_spans_ = impl_->last_recalled_spans_;
    for (size_t i = 0; i < kSgfqNumIndices; ++i) {
        d.sgfq_idx_[i] = impl_->sgfq_idx_[i] ? impl_->sgfq_idx_[i]->clone_state() : nullptr;
        d.sgfq_pend_[i] = impl_->sgfq_pend_[i];
    }
    d.sgfq_next_block_id_ = impl_->sgfq_next_block_id_;
    return out;
}

int64_t SgfOrbitalMemory::ingested_tokens() const noexcept {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->ingested_tokens_;
}

size_t SgfOrbitalMemory::ingest_tokens(const int32_t* tokens, size_t count, int64_t start_pos,
                                       int32_t turn_id, const float* surprisal,
                                       std::string_view decoded_text) {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->ingest_tokens_locked(tokens, count, start_pos, turn_id, surprisal, decoded_text);
}

size_t SgfOrbitalMemory::ingest_turn(const int32_t* tokens, size_t count, std::string_view utf8_text,
                                     const int32_t* token_byte_offsets, int64_t start_pos,
                                     int32_t turn_id, const float* surprisal) {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->ingest_with_offsets_locked(tokens, count, utf8_text, token_byte_offsets, start_pos, turn_id, surprisal);
}

void SgfOrbitalMemory::enqueue_ingest_tokens(const int32_t* tokens, size_t count, int64_t start_pos,
                                             int32_t turn_id, const float* surprisal) {
    if (!impl_->cfg_.enabled || tokens == nullptr || count == 0) return;
    Impl::AsyncJob job;
    job.tokens.assign(tokens, tokens + count);
    if (surprisal != nullptr) job.surprisal.assign(surprisal, surprisal + count);
    job.start_pos = start_pos;
    job.turn_id = turn_id;
    {
        std::lock_guard<std::mutex> lk(impl_->q_mu_);
        impl_->start_worker_locked();
        impl_->async_queue_.push_back(std::move(job));
    }
    impl_->q_cv_.notify_one();
}

void SgfOrbitalMemory::flush_ingest() const {
    impl_->flush_ingest();
}

RehydrationPlan SgfOrbitalMemory::plan_rehydration(const int32_t* query_tokens, size_t query_count,
                                                   int32_t max_recalled_tokens,
                                                   int64_t anchor_end_pos, int64_t window_start_pos,
                                                   std::string_view query_text) const {
    RehydrationQuery q;
    q.query_tokens = query_tokens;
    q.query_count = query_count;
    q.query_text = query_text;
    q.max_recalled_tokens = max_recalled_tokens;
    q.anchor_end_pos = anchor_end_pos;
    q.window_start_pos = window_start_pos;
    return plan_rehydration(q);
}

RehydrationPlan SgfOrbitalMemory::plan_rehydration(const RehydrationQuery& query) const {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->plan_rehydration_locked(query);
}

RehydrationPlan SgfOrbitalMemory::plan_rehydration_from_prompt(const int32_t* prompt_tokens, size_t prompt_len,
                                                               int32_t max_recalled_tokens,
                                                               int64_t anchor_end_pos,
                                                               int64_t window_start_pos) const {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    std::vector<int32_t> qtoks = impl_->extract_query_tokens_locked(prompt_tokens, prompt_len, 256);
    RehydrationQuery q;
    q.query_tokens = qtoks.data();
    q.query_count = qtoks.size();
    q.max_recalled_tokens = max_recalled_tokens;
    q.anchor_end_pos = anchor_end_pos;
    q.window_start_pos = window_start_pos;
    q.current_total_pos = static_cast<int64_t>(prompt_len);
    return impl_->plan_rehydration_locked(q);
}

std::vector<int32_t> SgfOrbitalMemory::extract_query_tokens(const int32_t* prompt_tokens, size_t prompt_len,
                                                            size_t max_query_tokens) const {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    return impl_->extract_query_tokens_locked(prompt_tokens, prompt_len, max_query_tokens);
}

void SgfOrbitalMemory::ingest_sgfq_keys(int layer_slot, int64_t pos0, size_t n_tokens, const float* k_nx2x256) {
    if (!k_nx2x256 || n_tokens == 0 || layer_slot < 0 || layer_slot >= static_cast<int>(kSgfqNumLayers)) return;
    std::lock_guard<std::mutex> lk(impl_->mu_);
    if (!impl_->cfg_.sgfq_enabled) return;
    const int32_t blk_len = std::clamp(impl_->cfg_.sgfq_block_tokens, 16, 256);
    for (int h = 0; h < static_cast<int>(kSgfqNumHeads); ++h) {
        const size_t idx_i = static_cast<size_t>(layer_slot * static_cast<int>(kSgfqNumHeads) + h);
        auto& idx = impl_->sgfq_idx_[idx_i];
        if (!idx) continue;
        auto& pend = impl_->sgfq_pend_[idx_i];
        // Reset partial block on non-contiguous jump (e.g. rollback)
        if (pend.count > 0 && pend.pos0 + pend.count != pos0) {
            pend = Impl::SgfqPendingBlock{};
        }
        for (size_t t = 0; t < n_tokens; ++t) {
            const float* kv = k_nx2x256 + (t * kSgfqNumHeads + static_cast<size_t>(h)) * kSgfqKeyDim;
            if (pend.count == 0) {
                pend.pos0 = pos0 + static_cast<int64_t>(t);
                for (size_t d = 0; d < kSgfqKeyDim; ++d) {
                    const float v = kv[d];
                    pend.k_min[d] = v;
                    pend.k_max[d] = v;
                    pend.k_sum[d] = v;
                }
                pend.count = 1;
            } else {
                for (size_t d = 0; d < kSgfqKeyDim; ++d) {
                    const float v = kv[d];
                    if (v < pend.k_min[d]) pend.k_min[d] = v;
                    if (v > pend.k_max[d]) pend.k_max[d] = v;
                    pend.k_sum[d] += v;
                }
                ++pend.count;
            }
            if (pend.count >= blk_len) {
                float k_mean[kSgfqKeyDim];
                const float inv_c = 1.0f / static_cast<float>(pend.count);
                for (size_t d = 0; d < kSgfqKeyDim; ++d) k_mean[d] = pend.k_sum[d] * inv_c;
                const uint64_t bid = impl_->sgfq_next_block_id_++;
                idx->ingest_block(bid, pend.pos0, pend.pos0 + pend.count,
                                  pend.k_min.data(), pend.k_max.data(), k_mean, 0.5f);
                pend = Impl::SgfqPendingBlock{};
            }
        }
    }
}

bool SgfOrbitalMemory::should_run_sgfq(const RehydrationPlan& plan, int32_t max_recalled_tokens) const noexcept {
    if (!impl_->cfg_.sgfq_enabled || max_recalled_tokens <= 0) return false;
    if (plan.spans.empty()) return true;
    const float bypass = std::max(120.0f, impl_->cfg_.sgfq_lexical_bypass_score);
    if (plan.top_direct_score < bypass) return true;
    bool has_hop = false;
    float sum_sc = 0.0f;
    for (const auto& sp : plan.spans) {
        if (sp.hop_depth > 0) has_hop = true;
        sum_sc += sp.score;
    }
    if (has_hop && plan.spans.size() >= 3) return true;
    if (plan.spans.size() >= 3 && plan.top_direct_score < 250.0f) {
        const float avg_sc = sum_sc / static_cast<float>(plan.spans.size());
        if (avg_sc > 0.0f && plan.top_direct_score < 1.35f * avg_sc) return true;
    }
    return false;
}

bool SgfOrbitalMemory::fuse_sgfq_candidates(RehydrationPlan& plan,
                                            const float* q_mean_3x2x256,
                                            const int32_t* all_prompt_tokens,
                                            size_t prompt_len,
                                            int32_t max_recalled_tokens,
                                            int64_t anchor_end_pos,
                                            int64_t window_start_pos) const {
    if (!q_mean_3x2x256 || !all_prompt_tokens || prompt_len == 0 || max_recalled_tokens <= 0) return false;
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    if (!impl_->cfg_.sgfq_enabled) return false;

    const float bypass = std::max(120.0f, impl_->cfg_.sgfq_lexical_bypass_score);
    const bool weak_lexical = plan.spans.empty() || plan.top_direct_score < 12.0f;
    const bool mid_or_flat_lexical = !weak_lexical && (plan.top_direct_score < bypass || [&]() {
        if (plan.spans.size() < 3 || plan.top_direct_score >= 250.0f) return false;
        float sum = 0.0f;
        for (const auto& sp : plan.spans) sum += sp.score;
        const float avg = sum / static_cast<float>(plan.spans.size());
        return avg > 0.0f && plan.top_direct_score < 1.35f * avg;
    }());
    const bool multi_span_rerank = !weak_lexical && plan.spans.size() >= 3;
    if (!weak_lexical && !mid_or_flat_lexical && !multi_span_rerank) return false;

    const int32_t k_cand = std::clamp(impl_->cfg_.sgfq_max_candidates, 1, 32);
    const int32_t scan_k = multi_span_rerank ? std::max<int32_t>(k_cand * 4, 32) : std::max<int32_t>(k_cand * 3, 24);

    // Score all 6 (layer_slot, kv_head) indices concurrently via SgfqFanoutPool so 1M aggregation <= 2.0 ms.
    const SgfqKeyIndex* raw_idxs[kSgfqNumIndices]{};
    for (size_t i = 0; i < kSgfqNumIndices; ++i) raw_idxs[i] = impl_->sgfq_idx_[i].get();
    std::vector<SgfqAggHit> ranked = sgfq_score_and_aggregate(
        raw_idxs, kSgfqNumIndices, q_mean_3x2x256, scan_k, anchor_end_pos, window_start_pos);
    if (ranked.empty()) return false;

    constexpr float kInvIdx = 1.0f / static_cast<float>(kSgfqNumIndices);

    if (multi_span_rerank) {
        // Prune ONLY hop_depth > 0 graph-expanded noise spans that lack semantic overlap with top SGFq hits.
        // NEVER hard-prune hop_depth == 0 direct lexical targets (protects multi-value / var_track peaks).
        auto sem_bonus_for = [&](int64_t s, int64_t e) -> float {
            float best = 0.0f;
            for (const auto& cand : ranked) {
                if (cand.pos0 < e && cand.pos1 > s) {
                    const float sc = cand.score_sum * kInvIdx + 0.08f * static_cast<float>(cand.votes);
                    if (sc > best) best = sc;
                }
            }
            return best;
        };
        std::vector<RehydrationSpan> kept;
        int32_t used_rec = 0, used_pre = 0;
        for (auto& sp : plan.spans) {
            const float sb = sem_bonus_for(sp.orig_pos, sp.orig_end_pos);
            if (sp.hop_depth > 0 && sb <= 0.0f) continue;
            sp.score += sb * 25.0f;
            used_rec += static_cast<int32_t>(sp.record_tokens.size());
            used_pre += static_cast<int32_t>(sp.prefix_tokens.size());
            kept.push_back(std::move(sp));
        }
        if (!kept.empty()) {
            plan.spans = std::move(kept);
            plan.total_record_tokens = used_rec;
            plan.total_prefix_tokens = used_pre;
        }
    }

    auto overlaps_existing = [&](int64_t s, int64_t e) -> bool {
        for (const auto& sp : plan.spans) {
            if (s < sp.orig_end_pos && e > sp.orig_pos) return true;
        }
        return false;
    };

    const int64_t plen_i64 = static_cast<int64_t>(prompt_len);
    const int32_t pref_toks = impl_->cfg_.prefix_tokens;

    if (weak_lexical) {
        const int32_t sem_reserve = std::min<int32_t>(max_recalled_tokens,
                                                      std::max<int32_t>(max_recalled_tokens / 2,
                                                                        k_cand * impl_->cfg_.sgfq_block_tokens));
        const int32_t lex_cap = max_recalled_tokens - sem_reserve;
        if (plan.total_record_tokens > lex_cap && !plan.spans.empty()) {
            std::sort(plan.spans.begin(), plan.spans.end(), [](const RehydrationSpan& a, const RehydrationSpan& b) {
                return a.score > b.score;
            });
            std::vector<RehydrationSpan> kept;
            int32_t used_rec = 0, used_pre = 0;
            for (auto& sp : plan.spans) {
                const int32_t rlen = static_cast<int32_t>(sp.record_tokens.size());
                if (used_rec + rlen <= lex_cap) {
                    used_rec += rlen;
                    used_pre += static_cast<int32_t>(sp.prefix_tokens.size());
                    kept.push_back(std::move(sp));
                }
            }
            plan.spans = std::move(kept);
            plan.total_record_tokens = used_rec;
            plan.total_prefix_tokens = used_pre;
        }
    } else if (mid_or_flat_lexical) {
        bool has_high_vote_novel = false;
        for (const auto& cand : ranked) {
            if (cand.votes < 2) continue;
            const int64_t s = std::clamp<int64_t>(cand.pos0, anchor_end_pos, plen_i64);
            const int64_t e = std::clamp<int64_t>(cand.pos1, s, std::min<int64_t>(window_start_pos, plen_i64));
            if (e - s >= 16 && !overlaps_existing(s, e)) {
                has_high_vote_novel = true;
                break;
            }
        }
        if (has_high_vote_novel) {
            const int32_t sem_reserve = std::clamp<int32_t>((max_recalled_tokens * 35) / 100, 128, max_recalled_tokens / 2);
            const int32_t lex_cap = std::max<int32_t>(0, max_recalled_tokens - sem_reserve);
            if (plan.total_record_tokens > lex_cap && !plan.spans.empty()) {
                std::sort(plan.spans.begin(), plan.spans.end(), [](const RehydrationSpan& a, const RehydrationSpan& b) {
                    if (a.hop_depth != b.hop_depth) return a.hop_depth < b.hop_depth;
                    return a.score > b.score;
                });
                std::vector<RehydrationSpan> kept;
                int32_t used_rec = 0, used_pre = 0;
                for (auto& sp : plan.spans) {
                    const int32_t rlen = static_cast<int32_t>(sp.record_tokens.size());
                    if (kept.empty() || used_rec + rlen <= lex_cap) {
                        used_rec += rlen;
                        used_pre += static_cast<int32_t>(sp.prefix_tokens.size());
                        kept.push_back(std::move(sp));
                    }
                }
                plan.spans = std::move(kept);
                plan.total_record_tokens = used_rec;
                plan.total_prefix_tokens = used_pre;
            }
        }
    }

    const int32_t max_add = weak_lexical ? k_cand : (mid_or_flat_lexical ? std::max<int32_t>(2, k_cand / 2) : 0);
    int added = 0;
    auto try_inject = [&](int min_votes) {
        for (const auto& cand : ranked) {
            if (added >= max_add) break;
            if (cand.votes < min_votes) continue;
            const int64_t s = std::clamp<int64_t>(cand.pos0, anchor_end_pos, plen_i64);
            const int64_t e = std::clamp<int64_t>(cand.pos1, s, std::min<int64_t>(window_start_pos, plen_i64));
            if (e <= s) continue;
            if (overlaps_existing(s, e)) continue;
            const int32_t avail = max_recalled_tokens - plan.total_record_tokens;
            if (avail < 16) break;
            const int64_t clip_e = std::min<int64_t>(e, s + avail);
            const int64_t pre_s = std::max<int64_t>(0, s - pref_toks);

            RehydrationSpan sp;
            sp.record_id = 0x8000000000000000ULL | static_cast<uint64_t>(s);
            sp.orig_pos = s;
            sp.orig_end_pos = clip_e;
            sp.prefix_orig_pos = pre_s;
            if (s > pre_s) {
                sp.prefix_tokens.assign(all_prompt_tokens + pre_s, all_prompt_tokens + s);
            }
            sp.record_tokens.assign(all_prompt_tokens + s, all_prompt_tokens + clip_e);
            sp.score = cand.score_sum * kInvIdx + 0.08f * static_cast<float>(cand.votes);
            sp.hop_depth = 0;
            sp.is_superseded = false;

            plan.total_record_tokens += static_cast<int32_t>(sp.record_tokens.size());
            plan.total_prefix_tokens += static_cast<int32_t>(sp.prefix_tokens.size());
            plan.spans.push_back(std::move(sp));
            ++added;
        }
    };
    if (max_add > 0) {
        try_inject(2);
        if (weak_lexical && added < max_add) {
            try_inject(1);
        }
    }

    if (added > 0 || multi_span_rerank) {
        std::sort(plan.spans.begin(), plan.spans.end(), [](const RehydrationSpan& a, const RehydrationSpan& b) {
            if (a.orig_pos != b.orig_pos) return a.orig_pos < b.orig_pos;
            return a.record_id < b.record_id;
        });
    }
    return added > 0 || multi_span_rerank;
}

size_t SgfOrbitalMemory::sgfq_bytes_used() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu_);
    size_t sum = 0;
    for (size_t i = 0; i < kSgfqNumIndices; ++i) {
        if (impl_->sgfq_idx_[i]) sum += impl_->sgfq_idx_[i]->bytes_used();
    }
    return sum;
}

OrbitalStats SgfOrbitalMemory::stats() const {
    impl_->flush_ingest();
    std::lock_guard<std::mutex> lk(impl_->mu_);
    OrbitalStats st;
    st.records_total = impl_->records_total_;
    st.records_stored = impl_->records_stored_;
    st.records_active = impl_->records_active_;
    st.superseded_count = impl_->superseded_count_;
    st.evicted_count = impl_->evicted_count_;
    st.total_ingested_tokens = static_cast<uint64_t>(impl_->ingested_tokens_);
    st.bytes_used = impl_->total_bytes_used_locked();
    st.budget_bytes = impl_->cfg_.budget_bytes;
    st.last_ingest_ms = impl_->last_ingest_ms_;
    st.last_recall_ms = impl_->last_recall_ms_;
    st.last_recalled_tokens = impl_->last_recalled_tokens_;
    st.last_recalled_spans = impl_->last_recalled_spans_;
    return st;
}

}  // namespace strata::core
