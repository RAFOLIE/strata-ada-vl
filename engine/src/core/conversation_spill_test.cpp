// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
constexpr uint64_t GiB = uint64_t(1) << 30;
void touch(const fs::path& p) { std::ofstream(p) << "x"; }
}  // namespace

int main() {
    // the budget: min(32 GiB, 25% of the free space), never into the floor
    check(spill_default_budget(400 * GiB, 4 * GiB) == 32 * GiB, "400 GiB free: 32 GiB");
    check(spill_default_budget(40 * GiB, 4 * GiB) == 10 * GiB, "40 GiB free: a quarter, 10 GiB");
    check(spill_default_budget(5 * GiB, 4 * GiB) == 1 * GiB, "5 GiB free, floor 4: the 1 GiB above the floor");
    check(spill_default_budget(4 * GiB, 4 * GiB) == 0 && spill_default_budget(3 * GiB, 4 * GiB) == 0, "at or under the floor: none");
    SpillBudget b{10 * GiB, 0, 0};
    check(b.reserve(6 * GiB) && !b.reserve(5 * GiB) && b.reserve(4 * GiB), "reservations count until the writes end");
    b.finish(6 * GiB, 5 * GiB);
    check(b.used == 5 * GiB && b.reserved == 4 * GiB && !b.over(), "a write ends: its reservation goes, its bytes stay");
    b.finish(4 * GiB, 0);
    check(b.used == 5 * GiB && b.reserved == 0, "a failed write leaves nothing");
    check(!b.reserve(6 * GiB) && b.reserve(5 * GiB), "the cap includes what is written");
    b.finish(5 * GiB, 6 * GiB);
    check(b.over(), "a file larger than its reservation shows as over the cap");
    b.drop(6 * GiB);
    check(!b.over() && b.used == 5 * GiB, "a dropped entry gives its bytes back");
    check(!SpillBudget{0, 0, 0}.reserve(1), "no budget: nothing");

    // the names a clean may touch
    check(spill_detail::is_namespace_name("123-0123456789abcdef"), "pid-16 hex");
    for (const char* n : {"123-0123456789ABCDEF", "123-0123456789abcde", "-0123456789abcdef", "12a-0123456789abcdef",
                          "notes", "123-0123456789abcdef0", "123_0123456789abcdef"})
        check(!spill_detail::is_namespace_name(n), n);

    // the folders: two live engines on one root keep each other's folder; a dead one's goes; nothing else is touched
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("strata-spill-test-" + std::to_string(std::random_device{}()));
    {   // --conversation-spill-persist: a stable folder per model fingerprint; entries survive a restart, LRU at the cap, a grown conversation replaces its prefix
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);
            s.cvec = true;
            return s;
        };
        const fs::path proot = fs::temp_directory_path() / ("strata-spill-persist-" + std::to_string(std::random_device{}()));
        fs::remove_all(proot, ec);
        const SessionFileIdentity A{0xa1, 5}, B{0xb2, 5}, A2{0xa1, 6};
        const uint64_t cap = uint64_t(5) << 20;   // three entries (about 1 MiB each, 2 MiB reserved per write)
        std::string e;
        size_t cleaned = 0, adopted = 99;
        {   // run 0: another model leaves an entry
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && s.persistent() && adopted == 0, "persist: a first run on a new root");
            check(s.put(img({90, 91}, 1), B, e) && s.size() == 1, "persist: model B's entry");
        }
        check(fs::exists(proot / spill_detail::persist_name(B.model)), "persist: the stable folder outlives the run");
        {   // run 1: model A
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && s.persistent() && adopted == 0 && cleaned == 1, "persist: model A's start removes B's folder");
            check(!fs::exists(proot / spill_detail::persist_name(B.model)) && s.dir().filename() == spill_detail::persist_name(A.model), "persist: B's folder gone, A's is fp-<hex>");
            check(s.put(img({1, 2, 3, 4}, 7), A, e) && s.put(img({10, 11}, 8), A, e) && s.put(img({20, 21}, 9), A, e) && s.size() == 3, "persist: three entries written");
            ConversationSpill other;   // a second live engine of the same model: falls back to its own per-process folder
            check(other.open(proot, cap, e, nullptr, &A, &adopted) && !other.persistent() && adopted == 0 && other.dir() != s.dir(), "persist: a second engine of the model gets its own folder");
            other.close();
        }
        {   // run 2: a restart, same fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && adopted == 3 && s.size() == 3 && s.bytes() > 0, "restart: the three entries are adopted");
            auto m = s.best(std::vector<int32_t>{1, 2, 3, 4, 9}, {}, true);
            check(m.tokens == 4 && m.live, "restart: found by token prefix");
            SavedConversation back;
            check(s.take_serial(m.serial, A, {}, back, e) && back.live.ids == std::vector<int32_t>({1, 2, 3, 4}) &&
                  back.live.gdn == std::vector<uint8_t>(1 << 20, 7), "restart: read back byte for byte");
            check(s.size() == 3 && s.find(m.serial), "a read leaves the entry in place");
            // least recently USED goes at the cap: {10,11} was written after {1,2,3,4} but the read made {1,2,3,4} the freshest
            check(s.put(img({30, 31}, 4), A, e) && s.size() == 3, "LRU: a fourth at the cap");
            check(s.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "LRU: the least recently used ({10,11}) went");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true).tokens == 4 && s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 &&
                  s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2, "LRU: the read one and the others stay");
            // supersede: the same conversation grown replaces its prefix; an entry that is no prefix is never removed for it
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            check(s.put(img({1, 2, 3, 4, 5, 6}, 6), A, e) && s.size() == 3 && !fs::exists(oldf) && !s.find(old.serial), "supersede: P+Q replaces P");
            check(s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 && s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2,
                  "supersede: entries that are no prefix stay");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 0}, {}, true).tokens == 6, "supersede: the grown one serves the resume");
        }
        {   // a snapshot parked in RAM that extends a spilled one deletes it (file, index file, entry) at once; a restart finds the newest
            ConversationSpill s;
            std::string e2;
            size_t ad = 0;
            check(s.open(proot, cap, e2, nullptr, &A, &ad), "drop: open");
            while (s.size() > 0) s.drop(0);
            check(s.put(img({1, 2, 3}, 1), A, e2) && s.put(img({50, 51}, 2), A, e2) && s.size() == 2, "drop: two spilled");
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            const fs::path oldm = fs::path(oldf).replace_extension(".meta");
            check(fs::exists(oldf) && fs::exists(oldm), "drop: the files are there");
            check(s.drop_superseded({1, 2}, {}, true).empty() && s.drop_superseded({1, 2, 3, 4}, {}, false).empty() && s.size() == 2,
                  "drop: a shorter or a differently steered image supersedes nothing");
            const auto gone = s.drop_superseded({1, 2, 3, 4, 5}, {}, true);
            check(gone == std::vector<size_t>({3}) && s.size() == 1 && !fs::exists(oldf) && !fs::exists(oldm) && !s.find(old.serial),
                  "drop: the superseded spill is deleted with its index file and entry");
            check(s.put(img({1, 2, 3, 4, 5, 6}, 3), A, e2) && s.size() == 2, "drop: the newest is spilled later");
        }
        {   // restart adoption: only the newest snapshot of the conversation is found
            ConversationSpill s;
            size_t ad = 0;
            check(s.open(proot, cap, e, nullptr, &A, &ad) && ad == 2 && s.size() == 2, "adopt: two entries after the drop");
            bool short_one = false;
            for (size_t k = 0; k < s.size(); ++k) if (s.entry(k).live.ids.size() == 3) short_one = true;
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, {}, true).tokens == 6 && !short_one, "adopt: the newest serves the conversation");
        }
        {   // #6833: two agents on one engine for a long time: the folder never passes the cap, and an appending conversation keeps one entry
            ConversationSpill s;
            std::string e3;
            size_t ad = 0;
            check(s.open(proot, cap, e3, nullptr, &A, &ad), "churn: open");
            while (s.size() > 0) s.drop(0);
            auto files_on_disk = [&]() {
                size_t n = 0;
                std::error_code fec;
                for (const auto& f : fs::directory_iterator(s.dir(), fec))
                    if (f.is_regular_file() && f.path().filename() != ".lock") ++n;
                return n;
            };
            bool within_cap = true, files_bounded = true;
            uint64_t peak = 0;
            size_t most_files = 0;
            std::vector<int32_t> x = {1, 2, 3}, y = {500, 501, 502};
            for (int turn = 0; turn < 40; ++turn) {   // agent X and agent Y, each appending a turn, parked one whole snapshot per turn
                x.push_back(10 + turn);
                (void) s.drop_superseded(x, {}, true);
                SavedConversation sx = img(x, 1);
                within_cap = within_cap && s.put(std::move(sx), A, e3);
                y.push_back(600 + turn);
                (void) s.drop_superseded(y, {}, true);
                SavedConversation sy = img(y, 2);
                within_cap = within_cap && s.put(std::move(sy), A, e3);
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
                files_bounded = files_bounded && s.bytes() <= cap;
            }
            check(within_cap && files_bounded && peak <= cap, "churn: 80 parked snapshots of two appending agents never pass the cap");
            check(s.size() == 2 && files_on_disk() == 4, "churn: one entry (file and index file) per conversation is left");
            check(most_files <= 6, "churn: the folder never holds more than the cap's three entries");
            std::vector<int32_t> px = x, py = y;   // (the next turn's prompt: the parked tokens and one more)
            px.push_back(-1);
            py.push_back(-1);
            check(s.best(px, {}, true).tokens == (int64_t) x.size() && s.best(py, {}, true).tokens == (int64_t) y.size(),
                  "churn: each agent's resume finds its newest snapshot");
            // many unrelated conversations (the evictions of a busy engine): the oldest-used go at the cap, their files with them
            for (int c = 0; c < 40; ++c) {
                SavedConversation sc = img({7000 + c, 7001 + c, 7002 + c}, 3);
                check(s.put(std::move(sc), A, e3), "churn: an unrelated conversation spills");
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
            }
            check(peak <= cap && s.size() <= 3 && files_on_disk() <= 6, "churn: forty unrelated conversations: the LRU tier stays under the cap");
        }
        {   // the same model, other settings: the files are not this run's
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A2, &adopted) && adopted == 0 && s.size() == 0, "restart: another config fingerprint adopts nothing");
        }
        {   // restart: another model fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && adopted == 0 && s.size() == 0 && cleaned == 1, "restart: another model fingerprint deletes the entries");
            check(!fs::exists(proot / spill_detail::persist_name(A.model)), "restart: the old folder is gone");
        }
        {   // a damaged index file: that entry is dropped, the others are adopted
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A, &adopted) && s.put(img({1, 2}, 1), A, e) && s.put(img({3, 4}, 1), A, e), "damage: two entries");
            const fs::path f0 = s.entry(0).file;
            s.close();
            fs::resize_file(fs::path(f0).replace_extension(".meta"), 9, ec);
            ConversationSpill t;
            check(t.open(proot, cap, e, nullptr, &A, &adopted) && adopted == 1 && !fs::exists(f0), "damage: a cut index file drops its entry");
        }
        {   // A stale index can point at a different, valid, checksummed session of the same size.
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A), "stale index: open");
            s.clear();
            SavedConversation good;
            good.live.ids = {1, 2, 3, 4};
            good.live.imgs = {{0, 42}};
            good.live.gdn.resize(8);
            good.checkpoints.resize(1);
            good.checkpoints[0].ids = {1, 2};
            good.checkpoints[0].imgs = good.live.imgs;
            good.kv.resize(3);
            for (auto& k : good.kv) k.cells = 8;
#ifdef STRATA_WITH_LOOP
            good.loop_key = 7;
#endif
            auto stale = [&](auto change, bool truncate = false) {
                if (!s.put(good, A, e)) return false;
                const auto entry = s.entry(0);
                auto other = good;
                change(other);
                size_t bytes = 0;
                if (!session_file_write(entry.file.string(), other, A, bytes, e) || bytes != entry.bytes) return false;
                s.close();
                if (!s.open(proot, cap, e, nullptr, &A, &adopted) || adopted != 1) return false;
                if (truncate) fs::resize_file(entry.file, bytes - 1);
                SavedConversation out;
                out.live.ids = {91};
                e.clear();
                return !s.take_serial(entry.serial, A, {}, out, e) && !e.empty() && out.live.ids == std::vector<int32_t>{91}
                       && s.size() == 0 && !fs::exists(entry.file);
            };
            check(stale([](auto& x) { x.live.ids.push_back(5); x.live.gdn.resize(4); }), "index shorter than image");
            check(stale([](auto& x) { x.live.ids.pop_back(); x.live.gdn.resize(12); }), "index longer than image");
            check(stale([](auto& x) { x.live.ids.back()++; }), "live token mismatch");
            check(stale([](auto& x) { x.live.imgs[0].hash++; }), "live picture mismatch");
            check(stale([](auto& x) { x.checkpoints[0].ids.back()++; }), "checkpoint token mismatch");
            check(stale([](auto& x) { x.checkpoints[0].imgs[0].hash++; }), "checkpoint picture mismatch");
            check(stale([](auto& x) { x.cvec = !x.cvec; }), "steering mismatch");
#ifdef STRATA_WITH_LOOP
            check(stale([](auto& x) { x.loop_key++; }), "loop mismatch");
#endif
            check(stale([](auto&) {}, true), "persistent session truncated after adoption");
            SavedConversation out;
            check(s.put(good, A, e) && s.take(0, A, {}, out, e) && s.size() == 1, "intact persistent read after failures");
            const std::vector<int32_t> branch{1, 2, 9};
            check(conversation_image_prefix(out, branch, good.live.imgs, true
#ifdef STRATA_WITH_LOOP
                                            , good.loop_key
#endif
                                            ) == std::make_pair(int64_t(2), false), "valid checkpoint branch");
            struct State { int64_t host_cells = 8; } draft;
            struct Session { int qsa_ord0 = 1, qsa_alloc = 2; State qsa_states[3]; } session;
            session.qsa_states[0].host_cells = 1; // outside the owned carve
            check(conversation_restore_backed(out, session, &draft, e), "all rounded pages fit");
            session.qsa_states[2].host_cells = 7;
            check(!conversation_restore_backed(out, session, &draft, e), "late layer exceeds physical capacity");
            session.qsa_states[2].host_cells = 8;
            draft.host_cells = 7;
            check(!conversation_restore_backed(out, session, &draft, e), "draft exceeds physical capacity");
            const auto entry = s.entry(0);
            s.close();
            const fs::path index = fs::path(entry.file).replace_extension(".meta");
            {   // Replace the live count in an otherwise intact SPM1/SPM2 index.
                std::fstream f(index, std::ios::in | std::ios::out | std::ios::binary);
                char magic[4]{};
                f.read(magic, sizeof magic);
                f.seekp(4 + 2 * 8 + 1 + (magic[3] == '2' ? 8 : 0) + 8);
                const uint64_t count = UINT64_MAX;
                f.write(reinterpret_cast<const char*>(&count), sizeof count);
                check(f.good(), "damage: overwrite index count");
            }
            check(s.open(proot, cap, e, nullptr, &A, &adopted) && adopted == 0 &&
                  !fs::exists(index) && !fs::exists(entry.file), "damage: impossible count rejected before allocation");
        }
        fs::remove_all(proot, ec);
    }
    fs::remove_all(root, ec);
    {
        SpillNamespace a, b2;
        std::string err;
        check(a.open(root, err) && a.is_open() && fs::is_directory(a.dir()), "the first engine's folder");
        touch(a.file_for(7));
        const fs::path dead = root / "4242-0123456789abcdef";
        fs::create_directories(dead);
        touch(dead / "conv-1.session");                               // a crashed engine's file, no lock file left
        const fs::path dead2 = root / "4243-fedcba9876543210";
        fs::create_directories(dead2);
        touch(dead2 / ".lock");                                       // a crashed engine's lock file, nobody holds it
        fs::create_directories(root / "keepme");
        touch(root / "keepme" / "conv-1.session");
        touch(root / "notes.txt");
        size_t cleaned = 99;
        check(b2.open(root, err, &cleaned), "a second engine on the same root");
        check(cleaned == 2 && !fs::exists(dead) && !fs::exists(dead2), "the two dead folders went");
        check(fs::exists(a.file_for(7)), "the first engine's live folder and file stay");
        check(fs::exists(root / "keepme" / "conv-1.session") && fs::exists(root / "notes.txt"), "nothing else under the root is touched");
        check(a.dir() != b2.dir() && a.file_for(7) != b2.file_for(7), "each engine writes its own files");
#if !defined(_WIN32)
        const fs::path outside = fs::temp_directory_path() / ("strata-spill-outside-" + std::to_string(std::random_device{}()));
        fs::create_directories(outside);
        touch(outside / "keep.txt");
        fs::create_directory_symlink(outside, root / "4244-0123456789abcdef", ec);
        check(!ec && SpillNamespace::clean_dead(root) == 0 && fs::exists(outside / "keep.txt"), "a link named like a folder is never followed");
        fs::remove(root / "4244-0123456789abcdef", ec);
        fs::remove_all(outside, ec);
#endif
        const fs::path adir = a.dir();
        a.close();
        check(!fs::exists(adir) && fs::exists(b2.dir()), "an orderly end removes its own folder only");
    }
    check(fs::exists(root) && !fs::exists(root / "4242-0123456789abcdef"), "both engines ended");
    std::string err;
    check(!SpillNamespace().open(root / "notes.txt" / "sub", err) && !err.empty(), "a root that cannot be a folder is refused with a reason");

    // the entries: written as session files, the oldest go first, matched like the RAM cache, read back exactly
    {
        auto img = [](std::vector<int32_t> ids, uint8_t fill, std::vector<int32_t> ckpt = {}) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);                  // 1 MiB of running state
            s.cvec = true;
            if (!ckpt.empty()) { ConversationCheckpoint c; c.ids = ckpt; c.gdn.assign(4096, (uint8_t) (fill + 1)); s.checkpoints.push_back(c); }
            return s;
        };
        const SessionFileIdentity id{11, 22};
        ConversationSpill sp;
        // room for two entries of ~2 MiB each (1 MiB payload + the 1 MiB margin per write)
        check(sp.open(root, (uint64_t(7) << 19), err) && sp.enabled(), "the tier opens");
        check(sp.put(img({1, 2, 3, 4}, 7, {1, 2}), id, err) && sp.put(img({5, 6, 7}, 9), id, err) && sp.size() == 2, "two entries written");
        const fs::path first = sp.entry(0).file;
        check(fs::exists(first) && fs::exists(sp.entry(1).file), "their files exist");
        check(sp.bytes() == sp.entry(0).bytes + sp.entry(1).bytes && sp.budget().reserved == 0, "the budget counts what is written");
        check(sp.put(img({8, 9}, 3), id, err) && sp.size() == 2 && !fs::exists(first), "a third pushes out the oldest, its file deleted");
        auto m = sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, true);
        check(m.tokens == 3 && m.live && sp.entry(m.index).live.ids == std::vector<int32_t>({5, 6, 7}), "a prompt finds the entry it continues");
        check(sp.best(std::vector<int32_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a dropped entry is not found");
        check(sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, false).tokens == 0, "other steering: not found");
        SavedConversation back;
        const fs::path taken = sp.entry(m.index).file;
        check(sp.take(m.index, id, {}, back, err) && back.live.ids == std::vector<int32_t>({5, 6, 7}) &&
              back.live.gdn == std::vector<uint8_t>(1 << 20, 9), "taken back byte for byte");
        check(sp.size() == 1 && !fs::exists(taken) && sp.bytes() == sp.entry(0).bytes, "a taken entry leaves the tier");
        // a checkpoint match
        check(sp.put(img({20, 21, 22, 23}, 5, {20, 21}), id, err), "an entry with a checkpoint");
        auto mc = sp.best(std::vector<int32_t>{20, 21, 99}, {}, true);
        check(mc.tokens == 2 && !mc.live, "a prompt that shares only the checkpoint finds it");
        // another model's identity: refused, the entry goes, out unchanged
        SavedConversation keep = img({1}, 1);
        check(!sp.take(mc.index, SessionFileIdentity{11, 23}, {}, keep, err) && keep.live.ids == std::vector<int32_t>({1}), "another identity: refused");
        check(sp.size() == 1, "the refused entry is gone");
        // a cut file: refused by the bounded read
        {
            const fs::path f = sp.entry(0).file;
            fs::resize_file(f, fs::file_size(f) / 2, ec);
            SavedConversation x;
            check(!ec && !sp.take(0, id, {}, x, err) && sp.size() == 0 && !fs::exists(f), "a cut file is refused and removed");
        }
        // larger than the whole tier: refused, nothing written
        ConversationSpill small;
        std::string e2;
        check(small.open(root, 1 << 20, e2) && !small.put(img({1, 2}, 4), id, e2) && !e2.empty(), "an image larger than the tier is refused");
        size_t files = 0;
        for (auto& x : fs::directory_iterator(small.dir())) if (x.path().filename() != ".lock") ++files;
        check(files == 0, "nothing of a refused put is left on the disk");
        small.close();
        // #879: clear() drops every entry and its file, the tier stays open
        check(sp.put(img({30, 31}, 2), id, err) && sp.put(img({40, 41}, 2), id, err) && sp.size() == 2, "two more entries");
        const fs::path c0 = sp.entry(0).file, c1 = sp.entry(1).file;
        check(sp.clear() == 2 && sp.size() == 0 && sp.bytes() == 0 && !fs::exists(c0) && !fs::exists(c1), "clear() drops them and their files");
        check(sp.enabled() && fs::is_directory(sp.dir()) && sp.put(img({50}, 1), id, err) && sp.size() == 1, "the tier stays open after clear()");
        sp.close();
    }
    {   // the cost rule, with l620's measured speeds (a 236 MB image written in 120 ms, read back in 220 ms; 5 prompt tokens per ms)
        SpillCost c;
        check(c.reread_tokens_per_ms == 2.0 && c.round_trip_ms(2000000) == 4.0, "the defaults: 2 tokens per ms, 1 GB/s each way");
        for (int i = 0; i < 40; ++i) {
            c.saw_prompt(8000, 1600.0);
            c.saw_write(236000000, 120.0);
            c.saw_read(236000000, 220.0);
        }
        check(c.reread_tokens_per_ms > 4.99 && c.reread_tokens_per_ms < 5.01, "the prompt speed converges to the measured one");
        check(c.round_trip_ms(236000000) > 339.0 && c.round_trip_ms(236000000) < 341.0, "the round trip converges to 120 + 220 ms");
        check(!c.worth(51, 236000000), "a 51-token conversation is not worth the disk (re-read about 10 ms of tokens)");
        check(!c.worth(2000, 264000000), "a 2K one is not either here (below the 8192-token SSD spill floor)");
        check(!c.worth(8191, 350000000), "a 8191-token conversation stays below the 8192-token SSD spill floor");
        check(c.worth(8192, 350000000), "an 8192-token one is worth the disk (1638 ms against about 1.25 x 504 ms)");
        const SpillCost before = c;
        c.saw_prompt(100, 1.0);       // fewer than kMinTokens: a request's fixed costs, not the prompt speed
        c.saw_prompt(4000, 0.0);      // no time: ignored
        c.saw_write(0, 5.0);          // nothing written: ignored
        c.saw_read(1000, -1.0);       // a clock that went back: ignored
        check(c.reread_tokens_per_ms == before.reread_tokens_per_ms && c.write_bytes_per_ms == before.write_bytes_per_ms &&
              c.read_bytes_per_ms == before.read_bytes_per_ms, "samples that say nothing about the speeds are ignored");
        SpillCost slow;   // a card that reads prompts at 1 token per ms: <8192 still never spills to SSD; >=8192 does
        for (int i = 0; i < 40; ++i) { slow.saw_prompt(2000, 2000.0); slow.saw_write(264000000, 130.0); slow.saw_read(264000000, 250.0); }
        check(!slow.worth(2000, 264000000), "even on a slower card, a 2K side request does not churn SSD");
        check(slow.worth(8192, 264000000), "on a slower card an 8192-token conversation is worth the disk");
        check(!c.worth(0, 1) && !slow.worth(0, 1), "an empty conversation never is");
    }
    {   // 2c: the background writer
        using namespace std::chrono_literals;
        struct Gate {   // holds the writer inside a write until opened
            std::mutex mu; std::condition_variable cv; bool open = false; int entered = 0;
            void enter() { std::unique_lock<std::mutex> lk(mu); ++entered; cv.notify_all(); cv.wait(lk, [&] { return open; }); }
            void release() { { std::lock_guard<std::mutex> lk(mu); open = true; } cv.notify_all(); }
            void wait_entered(int n) { std::unique_lock<std::mutex> lk(mu); cv.wait_for(lk, 5s, [&] { return entered >= n; }); }
        };
        Gate gate;
        std::vector<int> order;
        std::mutex order_mu;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t {
                gate.enter();
                std::lock_guard<std::mutex> lk(order_mu);
                order.push_back(v);
                return v == 3 ? 0 : (uint64_t) v * 10;   // item 3: a failed write
            });
            w.push(1);
            gate.wait_entered(1);
            w.push(2);   // one waits behind the one in flight
            std::atomic<bool> third_in{false};
            std::thread t([&] { w.push(3); third_in = true; });
            std::this_thread::sleep_for(150ms);
            check(!third_in.load(), "a third push waits while one is in flight and one is queued");
            int held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 2 && !w.idle(), "the queued one and the one in flight are held");
            gate.release();
            t.join();
            w.wait_idle();
            check(third_in.load() && w.idle(), "the queue drains");
            auto done = w.take_done();
            check(done.size() == 3 && done[0].item == 1 && done[0].serial == 10 && done[1].item == 2 && done[1].serial == 20 &&
                  done[2].item == 3 && done[2].serial == 0, "written in order, each handed back with its serial (0: failed)");
            check(order == std::vector<int>({1, 2, 3}) && w.take_done().empty(), "handed back once");
        }
        Gate g2;
        std::vector<int> written;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { g2.enter(); written.push_back(v); return 1; });
            w.push(7);
            g2.wait_entered(1);
            w.push(8);
            auto queued = w.take_queued();
            check(queued.size() == 1 && queued[0] == 8, "take_queued gives the queued one back unwritten");
            w.push(9);   // and the writer takes more after it
            g2.release();
        }   // the destructor: 7 finishes, 9 is not written (queued at the end)
        check(written == std::vector<int>({7}) || written == std::vector<int>({7, 9}),
              "the destructor finishes the write in flight and does not hang");
        // a SavedConversation through the real SSD tier, while the serve thread matches and takes by serial
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 18, fill);
            s.cvec = true;
            return s;
        };
        const SessionFileIdentity id{31, 41};
        ConversationSpill sp;
        std::string err;
        check(sp.open(root, uint64_t(64) << 20, err), "a tier for the writer");
        {
            BackgroundWriter<SavedConversation> w([&](const SavedConversation& s) -> uint64_t {
                uint64_t serial = 0;
                std::string e;
                return sp.put(s, id, e, &serial) ? serial : 0;
            });
            for (int k = 0; k < 6; ++k) w.push(img({k, k + 1, k + 2}, (uint8_t) k));
            for (int k = 0; k < 200; ++k) {   // the serve thread matching while the writer puts
                const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
                if (m.tokens > 0) (void) sp.find(m.serial);   // (may be gone or not yet listed: it must only not crash or race)
            }
            w.wait_idle();
            auto done = w.take_done();
            check(done.size() == 6 && sp.size() == 6, "six written, six listed");
            const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
            check(m.tokens == 3, "the entry a prompt continues is found");
            const auto e = sp.find(m.serial);
            check(e && e->live.ids == std::vector<int32_t>({2, 3, 4}), "found by its serial");
            SavedConversation back;
            check(sp.take_serial(m.serial, id, {}, back, err) && back.live.gdn == std::vector<uint8_t>(1 << 18, 2) &&
                  !sp.find(m.serial) && sp.size() == 5, "taken by its serial, byte for byte; it leaves the list");
            check(!sp.take_serial(m.serial, id, {}, back, err) && !sp.drop_serial(m.serial), "a gone serial: nothing");
            check(sp.drop_serial(done[0].serial) && sp.size() == 4, "dropped by its serial");
            // a written image still in RAM: the prefix it gives, by the RAM cache's rule
            const auto p = conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7, 1}, {}, true);
            check(p.first == 3 && p.second, "a held image's live prefix");
            check(conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7}, {}, false).first == 0, "other steering: none");
        }
        // v7 M2 regression: CoW-shared + truncated multi-segment K/V (including 713 KiB pooled buffer) round-trips
        // cleanly through conversation_file.cpp (session_file_write + session_file_read resize_for_overwrite).
        {
            const size_t seg = ConversationBuffer::segment_bytes;
            SavedConversation donor;
            donor.live.ids = {100, 101, 102, 103};
            donor.live.gdn.assign(4096, 0x1A);
            donor.cvec = true;
            donor.kv.emplace_back();
            donor.kv[0].cells = 64;
            donor.kv[0].page_size = 64;
            donor.kv[0].k.resize(seg + 4096, 0x2B);
            donor.kv[0].pooled.resize(713216, 0x3C);

            SavedConversation child;
            child.live.ids = {100, 101, 202, 203};
            child.live.gdn.assign(4096, 0x4D);
            child.cvec = true;
            child.kv.push_back(donor.kv[0].share_cow());
            const size_t keep_k = 1024 * 1024;
            child.kv[0].k.truncate_shared_prefix(keep_k);
            child.kv[0].k.resize_for_overwrite(keep_k + 8192);
            check(child.kv[0].k.visit(keep_k, 8192, [](uint8_t* p, size_t n, size_t) {
                if (p == nullptr) return false;
                std::fill_n(p, n, uint8_t(0x5E));
                return true;
            }), "CoW child tail populated before SSD spill");

            uint64_t cow_serial = 0;
            check(sp.put(child, id, err, &cow_serial) && cow_serial != 0, "CoW-shared multi-segment image spills to SSD");
            SavedConversation restored;
            check(sp.take_serial(cow_serial, id, {}, restored, err) &&
                  restored.kv.size() == 1 && restored.kv[0].k == child.kv[0].k &&
                  restored.kv[0].pooled == child.kv[0].pooled &&
                  !restored.kv[0].k.has_shared_segments(),
                  "CoW-shared multi-segment image restores byte-for-byte from SSD");
            uint8_t dchk = 0;
            check(donor.kv[0].k.read(&dchk, keep_k, 1) && dchk == 0x2B &&
                  donor.kv[0].pooled.read(&dchk, 713215, 1) && dchk == 0x3C,
                  "donor remains completely intact after CoW child spill and restore");
        }
        sp.close();
    }
    {
        // v9 P0-2 Layer 1 (Bug 3 + longest_tokens) & Layer 2 (SPDLT1 delta spill + zero-copy RAM-donor CoW restore
        // + SSD base fallback + refcount cleanup + persistent SPM3 restart + M2 VA safety)
        const SessionFileIdentity id{0xCAFE, 0xBEEF};
        const fs::path droot = fs::temp_directory_path() / ("strata-spill-v9-delta-" + std::to_string(std::random_device{}()));
        fs::remove_all(droot, ec);

        // Helper building a realistic multi-layer SavedConversation with deterministic bytes across all 5 KV parts + GDN + checkpoints.
        auto make_agent = [](size_t prefix_tok, size_t suffix_tok, int32_t agent_id, const SavedConversation* cow_from = nullptr) {
            const size_t total_tok = prefix_tok + suffix_tok;
            const int64_t page_size = 4;
            const int64_t cells = (int64_t) (((total_tok + (size_t) page_size - 1) / (size_t) page_size) * (size_t) page_size);
            const int64_t heads = 2, head_dim = 64, idx_dim = 8;
            const size_t k_row = (size_t) heads * (size_t) head_dim;           // 128 B/cell
            const size_t s_row = (size_t) heads * (size_t) (head_dim / 64) * 2; // 4 B/cell
            const int64_t pooled_rows = (int64_t) total_tok / page_size + 1;
            const size_t p_row = (size_t) idx_dim * sizeof(float);             // 32 B/row

            SavedConversation s;
            s.geometry = {2048, 40, 4, 128, 16, 16, 4, 2048, 2048, 16, heads, head_dim, 4, idx_dim, 4, 256, 256, 512};
            s.layer_lo = 0; s.layer_hi = 40; s.cvec = true;
#ifdef STRATA_WITH_LOOP
            s.loop_key = 0x12345;
#endif
            s.live.ids.resize(total_tok);
            for (size_t i = 0; i < prefix_tok; ++i) s.live.ids[i] = 100 + (int32_t) i;
            for (size_t i = 0; i < suffix_tok; ++i) s.live.ids[prefix_tok + i] = agent_id * 100000 + (int32_t) i;
            s.live.imgs = {{4, 0xABCD01}, {(int64_t) prefix_tok + 2, (uint64_t) (0xEE00 + agent_id)}};
            s.live.gdn.resize(8192);
            for (size_t i = 0; i < s.live.gdn.size(); ++i) s.live.gdn[i] = (uint8_t) ((i * 7 + agent_id) & 0xFF);
            s.live.ple.assign(128, (uint8_t) (agent_id + 3));
            s.live.tails.assign(256, (uint8_t) (agent_id + 5));
            s.live.dead.assign(64, (uint8_t) (agent_id + 7));
            s.live.block_pos.assign(8, (uint8_t) (agent_id + 9));
            s.live.used = (uint64_t) agent_id;

            ConversationCheckpoint cp;
            cp.ids.assign(s.live.ids.begin(), s.live.ids.begin() + (std::ptrdiff_t) prefix_tok);
            cp.imgs = {{4, 0xABCD01}};
            cp.gdn.assign(8192, (uint8_t) (0x33 + agent_id));
            cp.ple.assign(128, 0x44); cp.tails.assign(256, 0x55); cp.dead.assign(64, 0x66); cp.block_pos.assign(8, 0x77);
            cp.used = 1;
            s.checkpoints.push_back(std::move(cp));

            auto fill_pattern = [](ConversationBuffer& buf, size_t off, size_t len, uint32_t seed) {
                buf.visit(off, len, [seed](uint8_t* p, size_t n, size_t at) {
                    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) (((at + i) * 31u + seed) & 0xFFu);
                    return true;
                });
            };
            // 2 QSA layers + 1 draft layer (no pooled)
            s.kv.resize(3);
            for (size_t j = 0; j < 3; ++j) {
                const bool is_qsa = j < 2;
                auto& kv = s.kv[j];
                kv.format = 1; kv.cells = cells; kv.heads = heads; kv.head_dim = head_dim;
                kv.page_size = page_size; kv.pooled_rows = is_qsa ? pooled_rows : 0; kv.idx_dim = idx_dim;
                const size_t k_tot = (size_t) cells * k_row;
                const size_t s_tot = (size_t) cells * s_row;
                const size_t p_tot = is_qsa ? (size_t) pooled_rows * p_row : 0;
                if (cow_from != nullptr) {
                    const size_t keep_k = prefix_tok * k_row;
                    const size_t keep_s = prefix_tok * s_row;
                    const size_t keep_p = is_qsa ? (prefix_tok / (size_t) page_size) * p_row : 0;
                    kv = cow_from->kv[j].share_cow();
                    kv.cells = cells; kv.pooled_rows = is_qsa ? pooled_rows : 0;
                    kv.k.truncate_shared_prefix(keep_k); kv.k.resize_for_overwrite(k_tot);
                    kv.v.truncate_shared_prefix(keep_k); kv.v.resize_for_overwrite(k_tot);
                    kv.k_scale.truncate_shared_prefix(keep_s); kv.k_scale.resize_for_overwrite(s_tot);
                    kv.v_scale.truncate_shared_prefix(keep_s); kv.v_scale.resize_for_overwrite(s_tot);
                    if (is_qsa) { kv.pooled.truncate_shared_prefix(keep_p); kv.pooled.resize_for_overwrite(p_tot); }
                    fill_pattern(kv.k, keep_k, k_tot - keep_k, (uint32_t) (agent_id * 100 + j * 10 + 1));
                    fill_pattern(kv.v, keep_k, k_tot - keep_k, (uint32_t) (agent_id * 100 + j * 10 + 2));
                    fill_pattern(kv.k_scale, keep_s, s_tot - keep_s, (uint32_t) (agent_id * 100 + j * 10 + 3));
                    fill_pattern(kv.v_scale, keep_s, s_tot - keep_s, (uint32_t) (agent_id * 100 + j * 10 + 4));
                    if (is_qsa) fill_pattern(kv.pooled, keep_p, p_tot - keep_p, (uint32_t) (agent_id * 100 + j * 10 + 5));
                } else {
                    kv.k.resize(k_tot); kv.v.resize(k_tot); kv.k_scale.resize(s_tot); kv.v_scale.resize(s_tot);
                    if (is_qsa) kv.pooled.resize(p_tot);
                    const size_t keep_k = prefix_tok * k_row;
                    const size_t keep_s = prefix_tok * s_row;
                    const size_t keep_p = is_qsa ? (prefix_tok / (size_t) page_size) * p_row : 0;
                    fill_pattern(kv.k, 0, keep_k, (uint32_t) (j * 10 + 1));
                    fill_pattern(kv.v, 0, keep_k, (uint32_t) (j * 10 + 2));
                    fill_pattern(kv.k_scale, 0, keep_s, (uint32_t) (j * 10 + 3));
                    fill_pattern(kv.v_scale, 0, keep_s, (uint32_t) (j * 10 + 4));
                    if (is_qsa) fill_pattern(kv.pooled, 0, keep_p, (uint32_t) (j * 10 + 5));
                    fill_pattern(kv.k, keep_k, k_tot - keep_k, (uint32_t) (agent_id * 100 + j * 10 + 1));
                    fill_pattern(kv.v, keep_k, k_tot - keep_k, (uint32_t) (agent_id * 100 + j * 10 + 2));
                    fill_pattern(kv.k_scale, keep_s, s_tot - keep_s, (uint32_t) (agent_id * 100 + j * 10 + 3));
                    fill_pattern(kv.v_scale, keep_s, s_tot - keep_s, (uint32_t) (agent_id * 100 + j * 10 + 4));
                    if (is_qsa) fill_pattern(kv.pooled, keep_p, p_tot - keep_p, (uint32_t) (agent_id * 100 + j * 10 + 5));
                }
            }
            return s;
        };
        auto exact_equal = [](const SavedConversation& a, const SavedConversation& b) -> bool {
            if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi ||
                a.cvec != b.cvec || a.kv.size() != b.kv.size() || a.checkpoints.size() != b.checkpoints.size())
                return false;
#ifdef STRATA_WITH_LOOP
            if (a.loop_key != b.loop_key) return false;
#endif
            auto cp_eq = [](const ConversationCheckpoint& x, const ConversationCheckpoint& y) {
                return x.ids == y.ids && x.imgs == y.imgs && x.gdn == y.gdn && x.ple == y.ple &&
                       x.tails == y.tails && x.dead == y.dead && x.block_pos == y.block_pos && x.used == y.used;
            };
            if (!cp_eq(a.live, b.live)) return false;
            for (size_t i = 0; i < a.checkpoints.size(); ++i) if (!cp_eq(a.checkpoints[i], b.checkpoints[i])) return false;
            for (size_t j = 0; j < a.kv.size(); ++j) {
                const auto& x = a.kv[j]; const auto& y = b.kv[j];
                if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim ||
                    x.page_size != y.page_size || x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim ||
                    !(x.k == y.k) || !(x.v == y.v) || !(x.k_scale == y.k_scale) ||
                    !(x.v_scale == y.v_scale) || !(x.pooled == y.pooled))
                    return false;
            }
            return true;
        };

        // 1) Bug 3: transient SessionError::memory on legacy STRSESS preserves entry & SSD file so retry succeeds!
        {
            ConversationSpill sp;
            std::string e;
            check(sp.open(droot, uint64_t(64) << 20, e), "bug3: open spill");
            sp.set_cow_delta(false);
            SavedConversation orig = make_agent(128, 32, 1);
            uint64_t ser = 0;
            check(sp.put(orig, id, e, &ser) && sp.size() == 1 && sp.longest_tokens() == 160,
                  "bug3: spill entry and verify longest_tokens()");
            const fs::path f = sp.find(ser)->file;
            SessionReadLimits deny_mem;
            deny_mem.admit = [](uint64_t, std::string& w) { w = "transient low RAM"; return false; };
            SavedConversation out;
            SessionStatus st{};
            check(!sp.take_serial(ser, id, deny_mem, out, e, &st) && st.error == SessionError::memory,
                  "bug3: admit denial reports SessionError::memory");
            check(sp.size() == 1 && sp.find(ser).has_value() && fs::exists(f),
                  "bug3: transient SessionError::memory preserves SSD entry AND file on disk!");
            // Retry succeeds byte-for-byte once RAM is available!
            SessionStatus st2{};
            check(sp.take_serial(ser, id, {}, out, e, &st2) && st2.error == SessionError::none &&
                  exact_equal(orig, out) && sp.size() == 0 && !fs::exists(f) && sp.longest_tokens() == 0,
                  "bug3: retry after transient memory failure succeeds bit-for-bit and cleans up");
            sp.close();
        }

        // 2) Layer 2 SPDLT1 delta spill + RAM-donor zero-copy CoW restore + base fallback + refcount cleanup!
        {
            ConversationSpill sp;
            std::string e;
            check(sp.open(droot, uint64_t(256) << 20, e), "delta: open spill");
            sp.set_cow_delta(true);
            sp.set_min_delta_prefix_tokens(4096);

            // Real >=4096-token shared prefix (4096 prefix + 1024 unique suffix = 5120 tokens per agent)
            SavedConversation ram_donor = make_agent(4096, 1024, 1);
            SavedConversation agent_b = make_agent(4096, 1024, 2, &ram_donor);
            SavedConversation agent_c = make_agent(4096, 1536, 3, &ram_donor);

            // Park ram_donor in ConversationCache and feed prefix hints into spill (mirrors generate.cpp:22315)
            ConversationCache ram_cache(uint64_t(256) << 20, 8);
            uint64_t donor_serial = 0;
            check(ram_cache.put(SavedConversation(ram_donor), 0, &donor_serial), "delta: park RAM donor");
            sp.update_prefix_hints(spill_collect_prefix_hints(ram_cache, agent_b.live.ids, agent_b.live.imgs, agent_b.cvec
#ifdef STRATA_WITH_LOOP
                                                              , agent_b.loop_key
#endif
                                                              ));

            uint64_t ser_b = 0, ser_c = 0;
            check(sp.put(agent_b, id, e, &ser_b) && ser_b != 0, "delta: spill agent_b creates base + delta");
            const auto info_b = sp.delta_info(ser_b);
            check(info_b && info_b->is_delta && info_b->spec.base_tokens == 4096 &&
                  sp.base_count() == 1 && sp.base_refcount(info_b->base_id) == 1,
                  "delta: agent_b stored as SPDLT1 delta with refcount=1 base");
            check(info_b->delta_bytes < agent_b.bytes() / 2,
                  "delta: compact delta file is <50% of full snapshot size");

            // Spill agent_c -> MUST reuse the existing prefix-<base_id>.base (base_count stays 1, refcount becomes 2!)
            const uint64_t used_before_c = sp.bytes();
            check(sp.put(agent_c, id, e, &ser_c) && ser_c != 0, "delta: spill agent_c reuses existing base");
            const auto info_c = sp.delta_info(ser_c);
            check(info_c && info_c->is_delta && info_c->base_id == info_b->base_id &&
                  sp.base_count() == 1 && sp.base_refcount(info_b->base_id) == 2,
                  "delta: agent_c reuses identical base without rewriting it (refcount=2)");
            check(sp.bytes() - used_before_c == info_c->delta_bytes,
                  "delta: second delta only charges delta_bytes to SSD budget");
            check(sp.longest_tokens() == 5632, "delta: longest_tokens tracks longest delta entry (5632)");

            // Transient SessionError::memory on delta restore MUST preserve both .delta and .base!
            {
                SessionReadLimits deny;
                deny.admit = [](uint64_t, std::string& w) { w = "low RAM"; return false; };
                SavedConversation dummy;
                SessionStatus st{};
                check(!sp.take_serial(ser_b, id, deny, dummy, e, &st) && st.error == SessionError::memory &&
                      sp.find(ser_b).has_value() && sp.base_refcount(info_b->base_id) == 2,
                      "delta: transient SessionError::memory preserves delta entry, file, and base refcount");
            }

            // Fast path: find verified RAM donor in ram_cache & zero-copy CoW restore agent_b!
            SavedConversation donor_view;
            const uint64_t found_donor = spill_find_ram_cow_donor(ram_cache, *info_b, donor_view);
            check(found_donor == donor_serial, "delta: spill_find_ram_cow_donor locates exact verified RAM donor");

            uint64_t admitted_need_fast = 0;
            SessionReadLimits fast_lim;
            fast_lim.admit = [&](uint64_t need, std::string&) { admitted_need_fast = need; return true; };
            SavedConversation restored_b;
            SessionStatus st_b{};
            bool used_cow = false;
            check(sp.take_serial(ser_b, id, fast_lim, restored_b, e, &st_b, &donor_view, &used_cow) &&
                  st_b.error == SessionError::none && used_cow,
                  "delta: RAM-donor CoW fast-path restore succeeds");
            check(admitted_need_fast == session_read_peak_bytes(info_b->delta_bytes) &&
                  admitted_need_fast < session_read_peak_bytes(info_b->base_bytes + info_b->delta_bytes),
                  "delta: RAM-donor fast path admits ONLY delta peak RAM (not base + delta)");
            check(exact_equal(agent_b, restored_b),
                  "delta: RAM-donor CoW restored SavedConversation is 100% bit-exact across every KV/GDN/checkpoint/token buffer");
            check(restored_b.kv[0].k.has_shared_segments() && restored_b.kv[0].v.has_shared_segments(),
                  "delta: RAM-donor fast path shares prefix KV segments zero-copy via CoW");
            // Verify zero-copy pointer identity on segment 0 against donor_view!
            const void* donor_seg0 = nullptr; const void* rest_seg0 = nullptr;
            donor_view.kv[0].k.visit_segments([&](const void* p, size_t, bool) { if (!donor_seg0) donor_seg0 = p; });
            restored_b.kv[0].k.visit_segments([&](const void* p, size_t, bool) { if (!rest_seg0) rest_seg0 = p; });
            check(donor_seg0 != nullptr && donor_seg0 == rest_seg0,
                  "delta: restored buffer segment 0 shares exact physical address with RAM donor (0 copy!)");
            check(sp.base_count() == 1 && sp.base_refcount(info_b->base_id) == 1,
                  "delta: taking agent_b drops base refcount 2->1 and keeps base alive for agent_c");

            // Corrupted donor prefix test: flipping 1 bit in donor MUST reject donor via prefix_hash64 and seamlessly fall back to .base!
            SavedConversation bad_donor = make_agent(4096, 1024, 1);
            bad_donor.kv[1].v.visit(1024, 1, [](uint8_t* p, size_t, size_t) { p[0] ^= 0x01; return true; });
            uint64_t admitted_need_fallback = 0;
            SessionReadLimits fb_lim;
            fb_lim.admit = [&](uint64_t need, std::string&) { admitted_need_fallback = need; return true; };
            SavedConversation restored_c;
            SessionStatus st_c{};
            bool used_cow_c = true;
            const fs::path base_path = sp.dir() / ("prefix-" + std::to_string(info_c->base_id) + ".base");
            check(fs::exists(base_path), "delta: base file exists before last delta is taken");
            check(sp.take_serial(ser_c, id, fb_lim, restored_c, e, &st_c, &bad_donor, &used_cow_c) &&
                  st_c.error == SessionError::none && !used_cow_c,
                  "delta: corrupted RAM donor fails prefix_hash64 check and seamlessly falls back to SSD base!");
            check(admitted_need_fallback == session_read_peak_bytes(info_c->base_bytes + info_c->delta_bytes),
                  "delta: base fallback admits base + delta peak RAM");
            check(exact_equal(agent_c, restored_c) && !restored_c.kv[0].k.has_shared_segments(),
                  "delta: base fallback produces 100% bit-exact SavedConversation");
            check(sp.size() == 0 && sp.base_count() == 0 && sp.bytes() == 0 && !fs::exists(base_path),
                  "delta: last delta taken drops base refcount to 0, unlinks .base file, and zeros SSD budget!");

            // Verify M2 VA host_cells safety check on delta-restored image
            struct FakeState { int64_t host_cells = 0; } draft_st;
            struct FakeSess { int qsa_ord0 = 0, qsa_alloc = 2; FakeState qsa_states[2]; } fake_ss;
            fake_ss.qsa_states[0].host_cells = restored_c.kv[0].cells;
            fake_ss.qsa_states[1].host_cells = restored_c.kv[1].cells;
            draft_st.host_cells = restored_c.kv[2].cells;
            check(conversation_restore_backed(restored_c, fake_ss, &draft_st, e),
                  "M2 VA safety: delta-restored image passes conversation_restore_backed when host_cells covers cells");
            fake_ss.qsa_states[1].host_cells = restored_c.kv[1].cells - 4;
            check(!conversation_restore_backed(restored_c, fake_ss, &draft_st, e),
                  "M2 VA safety: delta-restored image rejected when host_cells < cells");

            sp.close();
        }

        // 3) Persistent mode SPM3 restart adoption for delta + base files
        {
            const fs::path proot = droot / "persist";
            SavedConversation a = make_agent(4096, 512, 10);
            SavedConversation b = make_agent(4096, 768, 11, &a);
            uint64_t bid = 0;
            {
                ConversationSpill sp;
                std::string e;
                size_t ad = 0;
                check(sp.open(proot, uint64_t(256) << 20, e, nullptr, &id, &ad) && sp.persistent(), "persist-delta: open");
                sp.set_cow_delta(true);
                sp.set_min_delta_prefix_tokens(4096);
                ConversationCache rc(uint64_t(256) << 20, 4);
                rc.put(SavedConversation(a));
                sp.update_prefix_hints(spill_collect_prefix_hints(rc, b.live.ids, b.live.imgs, b.cvec
#ifdef STRATA_WITH_LOOP
                                                                  , b.loop_key
#endif
                                                                  ));
                uint64_t s1 = 0, s2 = 0;
                check(sp.put(a, id, e, &s1) && sp.put(b, id, e, &s2) && sp.base_count() == 1, "persist-delta: write 2 deltas sharing 1 base");
                bid = sp.delta_info(s1)->base_id;
                check(sp.base_refcount(bid) == 2, "persist-delta: refcount=2 before close");
            }
            {
                ConversationSpill sp;
                std::string e;
                size_t ad = 0;
                check(sp.open(proot, uint64_t(256) << 20, e, nullptr, &id, &ad) && ad == 2 && sp.size() == 2 &&
                      sp.base_count() == 1 && sp.base_refcount(bid) == 2,
                      "persist-delta: restart adopts both SPM3 delta entries and shared base with refcount=2");
                auto m = sp.best(std::vector<int32_t>(b.live.ids.begin(), b.live.ids.end()), b.live.imgs, b.cvec
#ifdef STRATA_WITH_LOOP
                                 , b.loop_key
#endif
                                 );
                std::vector<int32_t> prompt_b = b.live.ids; prompt_b.push_back(999999);
                m = sp.best(prompt_b, b.live.imgs, b.cvec
#ifdef STRATA_WITH_LOOP
                            , b.loop_key
#endif
                            );
                SavedConversation out_b;
                check(m.tokens == (int64_t) b.live.ids.size() && sp.take_serial(m.serial, id, {}, out_b, e) &&
                      exact_equal(b, out_b) && sp.size() == 2 && sp.base_refcount(bid) == 2,
                      "persist-delta: adopted delta reads back bit-for-bit after restart and stays in persistent tier");
            }
        }
        fs::remove_all(droot, ec);
    }

    // T25: SGF sparse snapshot SSD spill round-trip (0-draft STRSESS, 1-draft STRSESS, and 1-draft SPDLT1 delta)
    {
        const fs::path sgf_root = root / "t25-sgf";
        fs::remove_all(sgf_root, ec);
        const SessionFileIdentity sgf_id{0x53474601ull, 0x1201ull};
        auto make_sgf_snap = [](int64_t logical_pos, int n_layers, uint8_t seed) {
            SgfSessionSnapshot snap;
            snap.logical_pos = logical_pos;
            snap.layers.resize((size_t) n_layers);
            for (int j = 0; j < n_layers; ++j) {
                auto& ls = snap.layers[(size_t) j];
                ls.host_n_anchor = 4096 + j;
                ls.host_n_gist = 512 + j * 3;
                ls.host_n_recalled = 128 + j;
                ls.host_n_window = 2048 + j * 5;
                ls.host_total_seen = logical_pos;
                ls.host_merges = 100 + j * 7;
                ls.host_absorbs = 12 + j;
                ls.expected_dev_bytes = uint64_t(48) << 20;
                ls.raw_bytes.resize(4096 + (size_t) j * 137);
                for (size_t k = 0; k < ls.raw_bytes.size(); ++k)
                    ls.raw_bytes[k] = (uint8_t) ((seed + j * 31 + k * 13) & 0xFF);
            }
            return snap;
        };
        auto sgf_equal = [](const SgfSessionSnapshot& a, const SgfSessionSnapshot& b) {
            if (a.logical_pos != b.logical_pos || a.layers.size() != b.layers.size()) return false;
            for (size_t j = 0; j < a.layers.size(); ++j) {
                const auto& x = a.layers[j];
                const auto& y = b.layers[j];
                if (x.host_n_anchor != y.host_n_anchor || x.host_n_gist != y.host_n_gist ||
                    x.host_n_recalled != y.host_n_recalled || x.host_n_window != y.host_n_window ||
                    x.host_total_seen != y.host_total_seen || x.host_merges != y.host_merges ||
                    x.host_absorbs != y.host_absorbs || x.expected_dev_bytes != y.expected_dev_bytes ||
                    x.raw_bytes != y.raw_bytes)
                    return false;
            }
            return true;
        };
        auto make_sgf_conv = [&](int n_tokens, int n_draft_kv, uint8_t seed) {
            SavedConversation s;
            s.geometry = {2048, 40, 4, 128, 16, 32, 4, 8192, 4096, 16, 2, 256, 4, 64, 1, 1, 256, 512};
            s.layer_lo = 0;
            s.layer_hi = 40;
            s.cvec = true;
            s.live.ids.resize((size_t) n_tokens);
            for (int i = 0; i < n_tokens; ++i) s.live.ids[(size_t) i] = 1000 + i;
            s.live.gdn.assign(16384, seed);
            s.live.ple.assign(512, (uint8_t) (seed ^ 0x55));
            s.live.sgf = make_sgf_snap(n_tokens, 10, seed);
            ConversationCheckpoint cp;
            cp.ids.assign(s.live.ids.begin(), s.live.ids.begin() + (n_tokens / 2));
            cp.gdn.assign(16384, (uint8_t) (seed + 1));
            cp.ple.assign(512, (uint8_t) (seed + 2));
            cp.sgf = make_sgf_snap(n_tokens / 2, 10, (uint8_t) (seed + 9));
            s.checkpoints.push_back(std::move(cp));
            if (n_draft_kv > 0) {
                ConversationKv d;
                d.format = 2; d.cells = n_tokens; d.heads = 2; d.head_dim = 256; d.page_size = 64;
                d.k.resize((size_t) n_tokens * 64, (uint8_t) (seed + 3));
                d.v.resize((size_t) n_tokens * 64, (uint8_t) (seed + 4));
                s.kv.push_back(std::move(d));
            }
            return s;
        };

        ConversationSpill sp;
        std::string e;
        check(sp.open(sgf_root, uint64_t(128) << 20, e), "t25-sgf: open spill tier");
        for (int n_draft : {0, 1}) {
            SavedConversation orig = make_sgf_conv(1024, n_draft, (uint8_t) (0x20 + n_draft * 7));
            uint64_t ser = 0;
            check(sp.put(orig, sgf_id, e, &ser) && ser != 0, "t25-sgf: spill SGF conversation to SSD");
            SessionReadLimits lim;
            lim.max_tokens = 2048;
            lim.max_checkpoints = 2;
            lim.max_kv_layers = 11;
            lim.max_state_bytes = {16384, 512, 0, 0, 0};
            lim.max_kv_bytes.assign(11, {uint64_t(1) << 20, uint64_t(1) << 20, 4096, 4096, 4096});
            lim.max_sgf_layers = 10;
            lim.max_sgf_layer_bytes = uint64_t(64) << 20;
            SavedConversation back;
            check(sp.take_serial(ser, sgf_id, lim, back, e), "t25-sgf: restore SGF conversation from SSD within limits");
            check(back.live.sgf.valid() && back.live.sgf.layers.size() == 10 &&
                  sgf_equal(orig.live.sgf, back.live.sgf),
                  "t25-sgf: live SgfSessionSnapshot (10 layers, counters & raw_bytes) matches byte-for-byte");
            check(back.checkpoints.size() == 1 && back.checkpoints[0].sgf.valid() &&
                  sgf_equal(orig.checkpoints[0].sgf, back.checkpoints[0].sgf),
                  "t25-sgf: checkpoint SgfSessionSnapshot matches byte-for-byte");
            check(back.kv.size() == (size_t) n_draft, "t25-sgf: draft KV layer count preserved");
            struct FakeState { int64_t host_cells = 2048; } draft_st;
            struct FakeSess { int qsa_ord0 = 0, qsa_alloc = 10; FakeState qsa_states[10]; } fake_ss;
            check(conversation_restore_backed(back, fake_ss, n_draft ? &draft_st : nullptr, e),
                  "t25-sgf: restored SGF conversation passes conversation_restore_backed");
        }
        // Verify SGF layer cap & raw_bytes cap reject oversized SGF files safely
        {
            SavedConversation orig = make_sgf_conv(1024, 1, 0x77);
            const fs::path p = sgf_root / "cap-test.session";
            size_t wbytes = 0, rbytes = 0;
            check(session_file_write(p.string(), orig, sgf_id, wbytes, e), "t25-sgf: write direct session file");
            SessionReadLimits bad_layers;
            bad_layers.max_sgf_layers = 9;
            SavedConversation dummy;
            check(!session_file_read(p.string(), sgf_id, dummy, rbytes, e, bad_layers),
                  "t25-sgf: rejects SGF file exceeding max_sgf_layers");
            SessionReadLimits bad_raw;
            bad_raw.max_sgf_layers = 10;
            bad_raw.max_sgf_layer_bytes = 2048;
            check(!session_file_read(p.string(), sgf_id, dummy, rbytes, e, bad_raw),
                  "t25-sgf: rejects SGF layer raw_bytes exceeding max_sgf_layer_bytes");
        }
        sp.close();
        fs::remove_all(sgf_root, ec);
    }

    // T25: Main long session shield against short & medium subagent evictions
    {
        auto make_sized = [](int32_t tag, size_t n_toks, size_t payload_bytes) {
            SavedConversation s;
            s.live.ids.resize(n_toks);
            for (size_t i = 0; i < n_toks; ++i) s.live.ids[i] = tag * 100000 + (int32_t) i;
            s.live.gdn.resize(payload_bytes, (uint8_t) (tag & 0xFF));
            s.cvec = true;
            return s;
        };
        const SavedConversation main_sample = make_sized(1, 48000, 1u << 20);
        const SavedConversation sub_sample = make_sized(2, 4000, 1u << 20);
        // Fixed capacity fits main (48K) + 2 short (4K) sessions; putting 4 short sessions forces 2 evictions.
        const size_t cap_bytes = main_sample.bytes() + 2 * sub_sample.bytes() + 65536;
        ConversationCache cache(cap_bytes, 3);
        std::vector<size_t> evicted_lens;
        cache.set_evict_sink([&](SavedConversation&& victim) {
            evicted_lens.push_back(victim.live.ids.size());
        });
        uint64_t main_serial = 0;
        check(cache.put(make_sized(1, 48000, 1u << 20), 0, &main_serial) && main_serial != 0,
              "t25-shield: park 48K main trunk session");
        for (int i = 0; i < 4; ++i) {
            check(cache.put(make_sized(10 + i, 4000, 1u << 20)), "t25-shield: park 4K subagent session");
        }
        check(cache.find(main_serial) != nullptr,
              "t25-shield: 48K main trunk session stays resident in RAM across 4 short subagents");
        check(evicted_lens.size() == 2 &&
              std::all_of(evicted_lens.begin(), evicted_lens.end(), [](size_t n) { return n == 4000; }),
              "t25-shield: all evicted sessions sent to evict_sink are 4K short subagents");

        // Medium subagents (12K, between 8K and 16K) also evict before the 48K main trunk session!
        evicted_lens.clear();
        for (int i = 0; i < 3; ++i) {
            check(cache.put(make_sized(30 + i, 12000, 1u << 20)), "t25-shield: park 12K medium subagent");
        }
        check(cache.find(main_serial) != nullptr,
              "t25-shield: 48K main trunk session stays resident in RAM across 12K medium subagents");
        check(!evicted_lens.empty() &&
              std::all_of(evicted_lens.begin(), evicted_lens.end(), [](size_t n) { return n < 16384; }),
              "t25-shield: medium/short subagents evict to SSD before 48K main trunk");
    }

    // T30 (#11116): ConversationSpill::put forwards SessionWriteOptions::progress and phase callbacks
    {
        const fs::path cb_root = root / "cb_spill";
        ConversationSpill sp;
        std::string e;
        check(sp.open(cb_root, 128ull << 20, e), "t30-cb: open spill");
        const SessionFileIdentity cb_id{0x54333000ull, 0x1202ull};
        SavedConversation img;
        img.live.ids = {10, 20, 30, 40};
        img.live.gdn.assign(65536, 0x3A);
        img.cvec = true;
        int prog_calls = 0;
        bool saw_flush = false;
        bool saw_publish = false;
        SessionWriteOptions wopts;
        wopts.progress = [&](uint64_t, uint64_t) { ++prog_calls; };
        wopts.phase = [&](const char* ph, uint64_t) {
            if (ph && std::strcmp(ph, "flush") == 0) saw_flush = true;
            if (ph && std::strcmp(ph, "publish") == 0) saw_publish = true;
        };
        uint64_t serial = 0;
        check(sp.put(img, cb_id, e, &serial, wopts) && serial != 0, "t30-cb: put with write_opts");
        check(prog_calls > 0, "t30-cb: progress callback invoked during spill put");
        check(saw_flush && saw_publish, "t30-cb: flush and publish phase callbacks invoked during spill put");
        sp.close();
        fs::remove_all(cb_root, ec);
    }

    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
