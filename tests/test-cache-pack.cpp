//
// the row-group store, with no model dependency: a group is bytes and a key, so dedup, the journal, hole punching
// and what a crash costs are all answerable against a temp directory. Each case below pins one of those.
//

#include "cache-pack.h"
#include "cache-vfs.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>

#include <unistd.h>

#include <fcntl.h>
#include <sys/mman.h>

static int n_failed = 0;
static int n_checks = 0;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        n_checks++;                                             \
        if (!(cond)) {                                          \
            n_failed++;                                         \
            printf("  FAIL %s:%d: ", __func__, __LINE__);       \
            printf(__VA_ARGS__);                                \
            printf("\n");                                       \
        }                                                       \
    } while (0)

#define SECTION(name) printf("%-46s", name)

static const std::string MODEL = "test-model-aaaa";
static const int32_t   WINDOW  = 8;

// a payload that differs per window and per version, and is long enough that a punch clipped by a neighbour would
// show up: it straddles two pages
static std::vector<uint8_t> make_payload(llama_pos pos_lo, int version, size_t n = 5120) {
    std::vector<uint8_t> out(n);

    uint64_t s = 0x9e3779b97f4a7c15ull * (uint64_t) (pos_lo + 1) + 0xbf58476d1ce4e5b9ull * (uint64_t) (version + 1);

    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;

        out[i] = (uint8_t) (s >> 32);
    }

    // a recognisable head, so a test can see which group it read back
    const std::string tag = "group@" + std::to_string(pos_lo) + "v" + std::to_string(version);

    memcpy(out.data(), tag.data(), std::min(tag.size(), n));

    return out;
}

static cache_group_key make_key(llama_pos pos_lo) {
    return cache_group_key { MODEL, pos_lo, WINDOW };
}

static int64_t test_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct test_dir {
    std::filesystem::path path;

    explicit test_dir(const std::string & name) {
        path = std::filesystem::temp_directory_path() / ("llama-cache-pack-" + name + "-" + std::to_string(::getpid()));

        std::error_code ec;

        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~test_dir() {
        std::error_code ec;

        std::filesystem::remove_all(path, ec);
    }

    std::string str() const { return path.string(); }
};

// the pack file this store has appended to, for the tests that look at the bytes rather than the API
static std::filesystem::path current_pack_path(const cache_pack_store & store) {
    for (const auto & item : std::filesystem::directory_iterator(store.dir())) {
        const std::string name = item.path().filename().string();

        if (name.size() > 5 && name.compare(name.size() - 5, 5, ".pack") == 0) {
            return item.path();
        }
    }

    return {};
}

// flip a byte of a file, so the test does not depend on what the payload happened to hold there
static void patch_byte(const std::filesystem::path & path, uint64_t offset) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);

    if (!f) {
        printf("  FAIL cannot open %s to patch it\n", path.string().c_str());
        n_failed++;
        return;
    }

    f.seekg((std::streamoff) offset);

    const int c = f.get();

    if (c < 0) {
        printf("  FAIL nothing at offset %llu of %s\n", (unsigned long long) offset, path.string().c_str());
        n_failed++;
        return;
    }

    f.seekp((std::streamoff) offset);
    f.put((char) (c ^ 0xFF));
}

//
// a group written twice costs one copy
//
static void test_dedup(const std::string & dir) {
    SECTION("same group twice is one copy");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const auto payload = make_payload(0, 0);

    cache_group_append a, b;

    if (!store.append(make_key(0), payload.data(), payload.size(), a, err)) {
        CHECK(false, "first append: %s", err.c_str());
        return;
    }

    const uint64_t size_after_first = store.stats().bytes_file;

    if (!store.append(make_key(0), payload.data(), payload.size(), b, err)) {
        CHECK(false, "second append: %s", err.c_str());
        return;
    }

    CHECK(a.bytes_written == payload.size(), "the first append wrote %zu, expected %zu", a.bytes_written, payload.size());
    CHECK(!a.deduped, "the first append reported itself as a duplicate");
    CHECK(b.deduped, "the second append did not report itself as a duplicate");
    CHECK(b.bytes_written == 0, "the duplicate wrote %zu bytes, expected 0", b.bytes_written);
    CHECK(b.id == a.id, "the duplicate landed under a different identity");

    const auto s = store.stats();

    CHECK(s.n_groups == 1, "the store holds %zu groups, expected 1", s.n_groups);
    CHECK(s.bytes_file == size_after_first, "the pack grew by %llu bytes for a duplicate",
          (unsigned long long) (s.bytes_file - size_after_first));

    printf("\n");
}

//
// two records that share a prefix share its groups
//
static void test_shared_prefix(const std::string & dir) {
    SECTION("two records sharing a prefix share groups");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    // record B is record A's windows plus one more - a conversation that continues another
    const std::vector<llama_pos> a_windows = { 0, WINDOW };
    const std::vector<llama_pos> b_windows = { 0, WINDOW, 2 * WINDOW };

    std::vector<cache_group_id> ids_a, ids_b;

    for (const llama_pos pos : a_windows) {
        const auto payload = make_payload(pos, 0);

        cache_group_append res;

        if (!store.append(make_key(pos), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %d: %s", pos, err.c_str());
            return;
        }

        ids_a.push_back(res.id);
    }

    const size_t groups_after_a = store.n_groups();

    for (const llama_pos pos : b_windows) {
        const auto payload = make_payload(pos, 0);

        cache_group_append res;

        if (!store.append(make_key(pos), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %d: %s", pos, err.c_str());
            return;
        }

        ids_b.push_back(res.id);
    }

    CHECK(store.n_groups() == groups_after_a + 1, "record B added %zu groups, expected 1",
          store.n_groups() - groups_after_a);

    // the shared windows are the same identity, which is what a record header can point at
    CHECK(ids_b[0] == ids_a[0] && ids_b[1] == ids_a[1], "record B did not reuse record A's groups");
    CHECK(!(ids_b[2] == ids_a[0]) && !(ids_b[2] == ids_a[1]), "record B's tail collided with the shared prefix");

    printf("\n");
}

//
// a group reads back as what went in, and a changed byte is caught
//
static void test_roundtrip_and_verify(const std::string & dir) {
    SECTION("read back, and a torn byte is caught");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const auto payload = make_payload(WINDOW, 0);

    cache_group_append res;

    if (!store.append(make_key(WINDOW), payload.data(), payload.size(), res, err)) {
        CHECK(false, "append: %s", err.c_str());
        return;
    }

    std::vector<uint8_t> out;

    if (!store.read(res.id, out, true, err)) {
        CHECK(false, "read: %s", err.c_str());
        return;
    }

    CHECK(out == payload, "the group read back as %zu bytes of something else", out.size());

    // now lose a byte of it, the way a torn write or a bad sector would. the journal still describes the group,
    // so only the hash says the rows are not the conversation's. offset 4096 is inside the group's own range
    const auto pack = current_pack_path(store);

    patch_byte(pack, 4096);

    std::vector<uint8_t> torn;

    CHECK(!store.read(res.id, torn, true, err), "a group with a byte changed under it still verified");
    CHECK(torn.empty(), "a failed read handed back %zu bytes", torn.size());

    // without verification the same read succeeds, which is the point: verify is what catches it, and the
    // alternative (restoring rows that are not this conversation's) is the failure the hash exists to prevent
    std::vector<uint8_t> raw;

    if (!store.read(res.id, raw, false, err)) {
        CHECK(false, "read without verification: %s", err.c_str());
        return;
    }

    CHECK(raw.size() == payload.size(), "the unverified read came back %zu bytes", raw.size());
    CHECK(raw != payload, "the patch did not reach the file, so this case proved nothing");

    printf("\n");
}

//
// the index is the journals alone, and a torn tail costs only the records after it
//
static void test_rebuild_and_torn_tail(const std::string & dir) {
    SECTION("index rebuilt from journals");

    std::vector<cache_group_id> ids;

    {
        cache_pack_store store(dir, MODEL, WINDOW);

        std::string err;

        if (!store.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        for (const llama_pos pos : { 0, WINDOW, 2 * WINDOW, 3 * WINDOW }) {
            const auto payload = make_payload(pos, 1);

            cache_group_append res;

            if (!store.append(make_key(pos), payload.data(), payload.size(), res, err)) {
                CHECK(false, "append %d: %s", pos, err.c_str());
                return;
            }

            ids.push_back(res.id);
        }
    }

    // a new store over the same directory, with nothing kept from the first one
    cache_pack_store reopened(dir, MODEL, WINDOW);

    std::string err;

    if (!reopened.open(err)) {
        CHECK(false, "reopen: %s", err.c_str());
        return;
    }

    CHECK(reopened.n_groups() == ids.size(), "the rebuilt index has %zu groups, expected %zu",
          reopened.n_groups(), ids.size());

    CHECK(reopened.stats().n_torn_records == 0, "a clean journal reported %zu torn records",
          reopened.stats().n_torn_records);

    for (const auto & id : ids) {
        std::vector<uint8_t> out;

        if (!reopened.read(id, out, true, err)) {
            CHECK(false, "read %d after reopen: %s", id.key.pos_lo, err.c_str());
            break;
        }
    }

    // and the write cursor is where the index says, so the next append does not land on top of a group
    const auto before = reopened.stats().bytes_cursor;

    cache_group_append next;

    const auto payload = make_payload(4 * WINDOW, 1);

    if (!reopened.append(make_key(4 * WINDOW), payload.data(), payload.size(), next, err)) {
        CHECK(false, "append after reopen: %s", err.c_str());
        return;
    }

    CHECK(reopened.stats().bytes_cursor == before + cache_pack_store::align_up(payload.size()),
          "the cursor after reopen moved to %llu, expected %llu",
          (unsigned long long) reopened.stats().bytes_cursor, (unsigned long long) (before + cache_pack_store::align_up(payload.size())));

    // now tear the journal the way a crash does: cut it in the middle of the last record. the records before the
    // cut are proof of groups that exist; everything after is untrustworthy and must be ignored rather than read
    SECTION("torn journal tail");

    std::filesystem::path journal;

    for (const auto & item : std::filesystem::directory_iterator(dir)) {
        const std::string name = item.path().filename().string();

        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".log") == 0) {
            journal = item.path();
        }
    }

    if (journal.empty()) {
        CHECK(false, "no journal file in %s", dir.c_str());
        return;
    }

    const auto jsize = std::filesystem::file_size(journal);

    // 20 bytes off the end is less than one record, so whatever the record size is, the last record is now torn
    std::filesystem::resize_file(journal, jsize - 20);

    cache_pack_store after_tear(dir, MODEL, WINDOW);

    if (!after_tear.open(err)) {
        CHECK(false, "open after tear: %s", err.c_str());
        return;
    }

    const auto s = after_tear.stats();

    CHECK(s.n_torn_records == 1, "a torn journal reported %zu torn records, expected 1", s.n_torn_records);
    CHECK(s.n_groups == ids.size(), "the rebuilt index has %zu groups, expected the %zu that were journalled",
          s.n_groups, ids.size());
    CHECK(s.n_groups < 5, "the group whose record was torn is still indexed");

    for (const auto & id : ids) {
        std::vector<uint8_t> out;

        if (!after_tear.read(id, out, true, err)) {
            CHECK(false, "read %d after the tear: %s", id.key.pos_lo, err.c_str());
            break;
        }
    }

    printf("\n");
}

//
// reclaim returns space and leaves its neighbours alone
//
static void test_punch(const std::string & dir) {
    SECTION("reclaim punches a hole, not a neighbour");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    // three groups back to back: the middle one goes, and the two on either side of the hole must read back
    // exactly what they were
    std::vector<cache_group_id> ids;
    std::vector<std::vector<uint8_t>> payloads;

    for (const llama_pos pos : { 0, WINDOW, 2 * WINDOW }) {
        const auto payload = make_payload(pos, 2);

        cache_group_append res;

        if (!store.append(make_key(pos), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %d: %s", pos, err.c_str());
            return;
        }

        ids.push_back(res.id);
        payloads.push_back(payload);
    }

    // a record holds the first and the last; the middle group belongs to nothing
    CHECK(store.ref(ids[0]), "ref of the first group failed");
    CHECK(store.ref(ids[2]), "ref of the last group failed");

    // until the caller says it has named everything it holds, nothing is reclaimable: at startup every group looks
    // unreferenced, and a store that punched on that would empty the cache directory of a working server
    CHECK(!store.seeded(), "a fresh store reported itself seeded");

    err.clear();
    CHECK(store.reclaim(err) == 0, "reclaim ran before the references were seeded (%s)", err.c_str());

    store.mark_seeded();

    const auto claimed = store.bytes_reclaimable();

    CHECK(claimed == payloads[1].size(), "%zu bytes reported reclaimable, expected the middle group's %zu",
          claimed, payloads[1].size());

    const uint64_t alloc_before = store.bytes_allocated();
    const uint64_t size_before  = store.stats().bytes_file;

    const size_t punched = store.reclaim(err);

    if (punched == 0) {
        // a filesystem that refuses fallocate keeps the group and its index entry. that is a supported outcome,
        // not a pass: say so, and let the rest of the case check the parts that do not need a hole
        printf("skipped (%s)\n", err.empty() ? "punching not supported here" : err.c_str());
        return;
    }

    CHECK(punched == payloads[1].size(), "reclaim returned %zu bytes, expected %zu", punched, payloads[1].size());
    CHECK(!store.exists(ids[1]), "the reclaimed group is still in the index");
    CHECK(store.exists(ids[0]) && store.exists(ids[2]), "reclaim took a referenced group with it");

    const uint64_t alloc_after = store.bytes_allocated();

    CHECK(alloc_after + cache_pack_store::align_up(payloads[1].size()) <= alloc_before,
          "the pack held %llu bytes before the punch and %llu after - the hole did not come back",
          (unsigned long long) alloc_before, (unsigned long long) alloc_after);

    CHECK(store.stats().bytes_file == size_before, "the pack's apparent size changed from %llu to %llu - a punch keeps it",
          (unsigned long long) size_before, (unsigned long long) store.stats().bytes_file);

    for (int i : { 0, 2 }) {
        std::vector<uint8_t> out;

        if (!store.read(ids[i], out, true, err)) {
            CHECK(false, "the %s group next to the hole no longer reads: %s", i == 0 ? "first" : "last", err.c_str());
            continue;
        }

        CHECK(out == payloads[i], "the %s group next to the hole came back as other bytes", i == 0 ? "first" : "last");
    }

    printf("\n");
}

//
// [copies] a punch is told to readers over the network through the pack's .holes
//
static void test_holes_reach_a_reader(const std::string & dir) {
    SECTION("a punched group leaves a reader's index through the pack's .holes");

    cache_pack_store store(dir, MODEL, WINDOW);
    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    std::vector<cache_group_id> ids;
    for (const llama_pos pos : { 0, WINDOW }) {
        const auto payload = make_payload(pos, 3);
        cache_group_append res;
        if (!store.append(make_key(pos), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %d: %s", pos, err.c_str());
            return;
        }
        ids.push_back(res.id);
    }
    CHECK(store.ref(ids[0]), "ref of the first group failed");

    // the reader indexed both groups before the punch: a reader over the network cannot ask the pack for holes
    cache_pack_store peer(dir, MODEL, WINDOW, 1ull << 30, "pkp-", /*read_only*/ true);
    if (!peer.open(err)) {
        CHECK(false, "peer open: %s", err.c_str());
        return;
    }
    CHECK(peer.n_copies(ids[1]) == 1, "the reader does not hold the second group before the punch");

    store.mark_seeded();
    if (store.reclaim(err) == 0) {
        printf("skipped (%s)\n", err.empty() ? "punching not supported here" : err.c_str());
        return;
    }

    bool holes = false;
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        holes = holes || e.path().extension() == ".holes";
    }
    CHECK(holes, "the punch left no .holes file next to its pack");

    peer.refresh(err);
    CHECK(peer.n_copies(ids[1]) == 0, "the reader still lists the punched group after a refresh");
    CHECK(peer.n_copies(ids[0]) == 1, "the refresh took the group a record holds");

    printf("\n");
}

//
// a dead tail is returned, then reused
//
static void test_dead_tail(const std::string & dir) {
    SECTION("a dead tail is returned, then reused");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const auto payload = make_payload(0, 3);

    cache_group_append res;

    if (!store.append(make_key(0), payload.data(), payload.size(), res, err)) {
        CHECK(false, "append: %s", err.c_str());
        return;
    }

    const uint64_t cursor = store.stats().bytes_cursor;
    const auto pack       = current_pack_path(store);

    // what a crash leaves: the payload of a group whose journal record never made it. bytes past the cursor are
    // no one's, and the next append has to be able to use them
    {
        std::ofstream f(pack, std::ios::binary | std::ios::app);

        f.write("dead space, no record anywhere", 28);
        f.write("and more of it", 14);
    }

    cache_pack_store reopened(dir, MODEL, WINDOW);

    if (!reopened.open(err)) {
        CHECK(false, "reopen: %s", err.c_str());
        return;
    }

    CHECK(reopened.n_groups() == 1, "the index has %zu groups after reopening a pack with a dead tail", reopened.n_groups());
    CHECK(reopened.stats().bytes_cursor == cursor, "the cursor is %llu, the index said %llu",
          (unsigned long long) reopened.stats().bytes_cursor, (unsigned long long) cursor);
    CHECK(reopened.bytes_reclaimable() >= 42, "%zu reclaimable, the 42-byte dead tail is not in it", reopened.bytes_reclaimable());

    // the group that is there is one this server holds, so it is named before anything is punched
    CHECK(reopened.ref(res.id), "ref of the group that survived the crash failed");

    reopened.mark_seeded();

    const size_t reclaimed = reopened.reclaim(err);

    CHECK(reclaimed >= 42, "reclaim returned %zu, expected at least the dead tail's 42", reclaimed);
    CHECK(reopened.exists(res.id), "reclaim took a referenced group along with the tail");

    // and the tail is space the next group lands in, not a hole the pack grows past
    cache_group_append next;

    const auto tail = make_payload(WINDOW, 3);

    if (!reopened.append(make_key(WINDOW), tail.data(), tail.size(), next, err)) {
        CHECK(false, "append after reclaim: %s", err.c_str());
        return;
    }

    std::vector<uint8_t> out;

    CHECK(reopened.read(next.id, out, true, err), "the group written after reclaim does not read back: %s", err.c_str());

    CHECK(reopened.read(res.id, out, true, err), "reclaim took the group that was there before it: %s", err.c_str());

    printf("\n");
}

//
// the window is part of the identity
//
static void test_window_is_part_of_the_key(const std::string & dir) {
    SECTION("the window is part of the identity");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const auto payload = make_payload(0, 4);

    cache_group_append a, b, c;

    if (!store.append(make_key(0), payload.data(), payload.size(), a, err)) {
        CHECK(false, "append: %s", err.c_str());
        return;
    }

    // the same bytes at another position: another window's rows, another group, even though the content matches
    cache_group_key elsewhere = make_key(WINDOW);

    if (!store.append(elsewhere, payload.data(), payload.size(), b, err)) {
        CHECK(false, "append at another position: %s", err.c_str());
        return;
    }

    CHECK(!(b.id == a.id), "the same bytes in another window were deduped into one group");

    // the same window with different bytes: also another group, because a rewritten window is not the old one
    const auto rewritten = make_payload(0, 5);

    if (!store.append(make_key(0), rewritten.data(), rewritten.size(), c, err)) {
        CHECK(false, "append of a rewritten window: %s", err.c_str());
        return;
    }

    CHECK(!(c.id == a.id), "a rewritten window replaced the group it rewrote");
    CHECK(store.n_groups() == 3, "the store holds %zu groups, expected 3", store.n_groups());

    std::vector<uint8_t> out;

    CHECK(store.read(a.id, out, true, err) && out == payload, "the original window no longer reads as itself");
    CHECK(store.read(c.id, out, true, err) && out == rewritten, "the rewritten window does not read as its new bytes");

    printf("\n");
}

//
// the restore reads a record's groups in one call: several in flight per pack file, directly into the buffers the
// install copies from. What that has to preserve is the old answer byte for byte - which is the test - including a
// group whose payload is not a multiple of the store's alignment, since a direct read is rounded up to it
//
static void test_read_many(const std::string & dir_a, const std::string & dir_b) {
    SECTION("the restore's batch read");

    std::error_code ec;

    std::filesystem::create_directories(dir_b, ec);

    cache_pack_store store({ dir_a, dir_b }, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    // 5120 is not a multiple of the 4096 the packs are aligned to and 100 is smaller than one page, so both end
    // inside the range a direct read has to ask the drive for
    const std::vector<size_t> sizes = { 5120, 4096, 100, 5120, 8192, 4096, 5120, 100 };

    std::vector<cache_group_id>       ids;
    std::vector<std::vector<uint8_t>> expect;

    for (size_t i = 0; i < sizes.size(); ++i) {
        const auto payload = make_payload((llama_pos) i * WINDOW, 0, sizes[i]);

        cache_group_append res;

        if (!store.append(make_key((llama_pos) i * WINDOW), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %zu: %s", i, err.c_str());
            return;
        }

        ids.push_back(res.id);
        expect.push_back(payload);
    }

    // a window this conversation held no rows in: the record names it, there is nothing to fetch for it, and the
    // group of it comes back empty rather than failing the restore
    cache_group_id no_rows;

    no_rows.key    = make_key(10 * WINDOW);
    no_rows.hash_hi = 0;
    no_rows.hash_lo = 0;

    ids.insert(ids.begin() + 2, no_rows);
    expect.insert(expect.begin() + 2, std::vector<uint8_t>());

    std::vector<cache_group_bytes> out;

    const size_t n_dev = store.read_many(ids, out, err);

    CHECK(err.empty(), "the batch read failed: %s", err.c_str());
    CHECK(out.size() == ids.size(), "the batch handed back %zu buffers for %zu groups", out.size(), ids.size());
    CHECK(n_dev == 2, "the read spanned %zu devices, expected the pool's 2", n_dev);

    for (size_t i = 0; i < ids.size() && i < out.size(); ++i) {
        CHECK(out[i].size() == expect[i].size(), "group %zu came back as %zu bytes, expected %zu", i,
              out[i].size(), expect[i].size());

        CHECK(out[i].size() == expect[i].size() &&
              (expect[i].empty() || memcmp(out[i].data(), expect[i].data(), expect[i].size()) == 0),
              "group %zu does not hold the bytes that were written", i);
    }

    // a byte changed under one group of the first device's pack: the batch fails as a whole and hands nothing
    // back, so a caller cannot install half a conversation
    const auto pack = current_pack_path(store);

    patch_byte(pack, 4096);

    std::vector<cache_group_bytes> torn;

    CHECK(store.read_many(ids, torn, err) == 0, "a group with a byte changed under it still read");
    CHECK(!err.empty(), "a batch that was refused said nothing about why");

    size_t left = 0;

    for (const auto & b : torn) {
        left += b.empty() ? 0 : 1;
    }

    CHECK(left == 0, "a refused batch handed back %zu buffers", left);

    printf("\n");
}

//
// a peer's store at the size production reaches: 350 packs and 50k journal records. What a replica pays to see
// one more group is the whole point - a full replay reads every record again, a refresh reads the tail.
//
static void test_refresh_scale(const std::string & dir) {
    SECTION("350 packs, 50k groups: replay against refresh");

    // the case writes a few hundred MB, so it runs when it is asked for
    if (std::getenv("LLAMA_TEST_PACK_SCALE") == nullptr) {
        printf("skipped (set LLAMA_TEST_PACK_SCALE=1)\n");
        return;
    }

    // the sizes are knobs so the case can be re-measured at another scale without editing it
    const size_t n_groups   = std::getenv("LLAMA_TEST_PACK_GROUPS") ? (size_t) std::atol(std::getenv("LLAMA_TEST_PACK_GROUPS")) : 45000;
    const size_t group_size = std::getenv("LLAMA_TEST_PACK_GROUP_SIZE") ? (size_t) std::atol(std::getenv("LLAMA_TEST_PACK_GROUP_SIZE")) : 8192;   // two aligned pages, so a pack of the 1 MiB floor holds 128
    const size_t pack_max   = 1ull << 20;

    {
        cache_pack_store writer(dir, MODEL, WINDOW, pack_max);

        std::string err;

        if (!writer.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        std::vector<cache_pack_store::group_write> batch;
        std::vector<uint8_t>                       bytes;

        batch.reserve(128);
        bytes.reserve(128 * group_size);   // the batch's data pointers are into `bytes`: it must not grow under them

        for (size_t g = 0; g < n_groups; ) {
            batch.clear();
            bytes.clear();

            for (size_t k = 0; k < 128 && g + k < n_groups; ++k) {
                const llama_pos pos = (llama_pos) ((g + k) * WINDOW);
                const auto      one = make_payload(pos, 0, group_size);

                bytes.insert(bytes.end(), one.begin(), one.end());

                cache_group_id id;

                id.key = make_key(pos);
                cache_pack_store::hash128(one.data(), one.size(), id.hash_hi, id.hash_lo);

                batch.push_back(cache_pack_store::group_write { id, bytes.data() + bytes.size() - one.size(), one.size() });
            }

            g += batch.size();

            std::vector<char> deduped, written;

            if (writer.append_groups(batch, deduped, written, err) == 0) {
                CHECK(false, "append_groups at %zu of %zu groups: %s", g, n_groups, err.c_str());
                return;
            }
        }

        printf("%zu packs, %zu groups | ", writer.n_packs(), writer.n_groups());
    }

    // what a replica does at startup, and what a re-open did on every refresh before refresh() existed
    cache_pack_store peer(dir, MODEL, WINDOW, pack_max, "pkp-", /*read_only*/ true);

    std::string err;

    const int64_t t_open = test_now_us();

    if (!peer.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const double open_ms = (test_now_us() - t_open) / 1000.0;

    CHECK(peer.n_groups() == n_groups, "the full replay indexed %zu of %zu groups", peer.n_groups(), n_groups);

    // the peer writes one more group, into the pack it is already appending to
    {
        cache_pack_store writer(dir, MODEL, WINDOW, pack_max);

        if (!writer.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        const auto one = make_payload((llama_pos) (n_groups * WINDOW), 0, group_size);

        cache_group_append out;

        if (!writer.append(make_key((llama_pos) (n_groups * WINDOW)), one.data(), one.size(), out, err)) {
            CHECK(false, "append: %s", err.c_str());
            return;
        }
    }

    const int64_t t_refresh = test_now_us();

    const size_t added = peer.refresh(err);

    const double refresh_ms = (test_now_us() - t_refresh) / 1000.0;

    CHECK(added == 1, "the refresh added %zu groups, not one", added);
    CHECK(err.empty(), "the refresh said %s", err.c_str());

    // and with nothing new, which is the case a reaper or a second request pays
    const int64_t t_idle = test_now_us();

    CHECK(peer.refresh(err) == 0, "a refresh found groups nobody wrote");

    const double idle_ms = (test_now_us() - t_idle) / 1000.0;

    // the server's own scan of the same directory: one entry and one stat per pack and journal
    const int64_t t_scan = test_now_us();
    std::error_code ec;
    size_t          n_scanned = 0;

    for (const auto & item : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = item.path().filename().string();

        if (name.rfind("pkp-", 0) == 0 || name.rfind("pkc-", 0) == 0) {
            const auto size = std::filesystem::file_size(item.path(), ec);

            n_scanned += ec ? 0 : size;   // the value is not the point: the stat is
        }
    }

    const double scan_ms = (test_now_us() - t_scan) / 1000.0;

    printf("open %.1f ms | refresh +1 %.2f ms | refresh idle %.2f ms | scan of %zu files %.2f ms\n",
           open_ms, refresh_ms, idle_ms, (size_t) (2 * peer.n_packs()), scan_ms);
    (void) n_scanned;
}

// the same batch read into memory the caller owns, which is how a restore's checkpoint states land in the buffers
// the resume reads from instead of in a copy in front of them. Three shapes of destination matter: one with room
// for the padding a direct read asks the drive for, one aligned but sized exactly to the payload, and one not on
// the grid at all - the last two come through a bounce and must still be byte for byte the group
//
static void test_read_many_into(const std::string & dir_a, const std::string & dir_b) {
    SECTION("a batch read into the caller's memory");

    std::error_code ec;

    std::filesystem::create_directories(dir_b, ec);

    cache_pack_store store({ dir_a, dir_b }, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const std::vector<size_t> sizes = { 4096, 5120, 100, 8192 };

    std::vector<cache_group_id>       ids;
    std::vector<std::vector<uint8_t>> expect;

    for (size_t i = 0; i < sizes.size(); ++i) {
        const auto payload = make_payload((llama_pos) i * WINDOW, 3, sizes[i]);

        cache_group_append res;

        if (!store.append(make_key((llama_pos) i * WINDOW), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %zu: %s", i, err.c_str());
            return;
        }

        ids.push_back(res.id);
        expect.push_back(payload);
    }

    std::vector<cache_group_bytes> roomy(ids.size());
    std::vector<uint8_t *>         tight(ids.size(), nullptr);
    std::vector<std::vector<uint8_t>> plain(ids.size());

    for (size_t i = 0; i < ids.size(); ++i) {
        if (!roomy[i].reserve((size_t) cache_pack_store::align_up(expect[i].size()))) {
            CHECK(false, "no room for group %zu", i);
        }

        void * p = nullptr;

        if (::posix_memalign(&p, cache_pack_store::ALIGN, expect[i].size()) != 0) {
            CHECK(false, "no aligned room for group %zu", i);
            p = nullptr;
        }

        tight[i] = (uint8_t *) p;
        plain[i].resize(expect[i].size());
    }

    const auto verify = [&](const char * what, const std::vector<cache_group_dst> & dsts) {
        for (size_t i = 0; i < dsts.size(); ++i) {
            CHECK(dsts[i].ptr != nullptr && memcmp(dsts[i].ptr, expect[i].data(), expect[i].size()) == 0,
                  "%s: group %zu did not land intact", what, i);
        }
    };

    std::vector<cache_group_dst> dsts(ids.size());

    for (size_t i = 0; i < ids.size(); ++i) {
        dsts[i] = cache_group_dst{ roomy[i].data(), expect[i].size(), roomy[i].capacity() };
    }

    err.clear();

    CHECK(store.read_many_into(ids, dsts, err) > 0, "the read into aligned destinations read nothing: %s",
          err.c_str());
    CHECK(err.empty(), "the read into aligned destinations failed: %s", err.c_str());

    verify("aligned", dsts);

    for (size_t i = 0; i < ids.size(); ++i) {
        dsts[i] = cache_group_dst{ tight[i], expect[i].size(), expect[i].size() };
    }

    err.clear();

    CHECK(store.read_many_into(ids, dsts, err) > 0, "the read into exact-size destinations read nothing: %s",
          err.c_str());

    verify("exact size", dsts);

    for (size_t i = 0; i < ids.size(); ++i) {
        dsts[i] = cache_group_dst{ plain[i].data(), expect[i].size(), plain[i].size() };
    }

    err.clear();

    CHECK(store.read_many_into(ids, dsts, err) > 0, "the read into a caller's vectors read nothing: %s", err.c_str());

    verify("unaligned", dsts);

    // a group the caller does not want: it is not read, and the rest of the batch still is
    const size_t skip = 1;

    std::fill(plain[skip].begin(), plain[skip].end(), 0xA5);

    dsts[skip] = cache_group_dst{ nullptr, 0, 0 };

    err.clear();

    CHECK(store.read_many_into(ids, dsts, err) > 0, "a batch with one destination skipped read nothing: %s",
          err.c_str());
    CHECK(err.empty(), "a batch with one destination skipped failed: %s", err.c_str());

    for (size_t i = 0; i < ids.size(); ++i) {
        if (i == skip) {
            CHECK(plain[i][0] == 0xA5, "the skipped group was written anyway");
            continue;
        }

        CHECK(memcmp(plain[i].data(), expect[i].data(), expect[i].size()) == 0,
              "the batch that skipped a group did not read group %zu intact", i);
    }

    // a destination that does not match the group is refused: the caller took the length off the record's header,
    // and a group of a different size behind that id is not the state the record means
    std::vector<cache_group_dst> wrong = dsts;

    wrong[0].ptr = plain[0].data();
    wrong[0].n   = expect[0].size() + 1;
    wrong[0].cap = plain[0].size();

    err.clear();

    CHECK(store.read_many_into(ids, wrong, err) == 0, "a destination sized for something else was accepted");
    CHECK(!err.empty(), "a refused destination said nothing about why");

    std::vector<cache_group_dst> short_room = dsts;

    short_room[0].ptr = plain[0].data();
    short_room[0].n   = expect[0].size();
    short_room[0].cap = plain[0].size() - 1;

    err.clear();

    CHECK(store.read_many_into(ids, short_room, err) == 0, "a destination with no room for the group was accepted");

    std::vector<cache_group_dst> no_dsts;

    err.clear();

    CHECK(store.read_many_into(ids, no_dsts, err) == 0,
          "a destination list of another length was accepted");

    // a byte changed under the first group: the batch is refused as a whole, and the caller's way back is to ask
    // for the states one by one and keep the ones that answer - which is what a restore does with them
    patch_byte(current_pack_path(store), 0);

    for (size_t i = 0; i < ids.size(); ++i) {
        dsts[i] = cache_group_dst{ plain[i].data(), expect[i].size(), plain[i].size() };
    }

    err.clear();

    CHECK(store.read_many_into(ids, dsts, err) == 0, "a group with a byte changed under it still read");
    CHECK(!err.empty(), "a batch that was refused said nothing about why");

    size_t survived = 0;

    for (size_t i = 0; i < ids.size(); ++i) {
        std::vector<cache_group_id>   one_id  { ids[i] };
        std::vector<cache_group_dst>  one_dst { dsts[i] };
        std::string                   one_err;

        if (store.read_many_into(one_id, one_dst, one_err) == 0 && !one_err.empty()) {
            continue;
        }

        CHECK(memcmp(plain[i].data(), expect[i].data(), expect[i].size()) == 0,
              "group %zu came back from a read of one, changed", i);
        survived++;
    }

    CHECK(survived > 0 && survived < ids.size(), "asking one by one kept %zu of %zu groups",
          survived, ids.size());

    for (auto * p : tight) {
        free(p);
    }

    printf("\n");
}

//
// a record's payload is not on the block grid, so a direct read of it lands the aligned blocks around it in a
// bounce and copies the part inside out of them. The bytes have to be exactly the range asked for, a range that
// ends where a file that does not end on a block ends still has to read, a range past the end is refused - and the
// pages a buffered read would have left behind are not there
//
static void test_read_direct_range() {
    SECTION("a direct read of an unaligned range");

    test_dir d("direct");

    const size_t      n_bytes = 4u << 20;
    const std::string path    = (d.path / "record.bin").string();

    std::vector<uint8_t> want(n_bytes);

    for (size_t i = 0; i < n_bytes; ++i) {
        want[i] = (uint8_t) (i * 31 + (i >> 12));
    }

    {
        std::ofstream f(path, std::ios::binary);

        f.write(reinterpret_cast<const char *>(want.data()), (std::streamsize) n_bytes);
    }

    bool      direct = false;
    const int fd     = cache_open_read(path, direct);

    if (fd < 0) {
        CHECK(false, "cannot open %s", path.c_str());
        return;
    }

    cache_group_bytes bounce;

    if (!bounce.reserve(256u << 10)) {
        CHECK(false, "no bounce buffer");
        cache_close_read(fd);
        return;
    }

    std::error_code ec;
    const uint64_t  size = std::filesystem::file_size(path, ec);

    struct span {
        uint64_t off;
        size_t   n;
    };

    const std::vector<span> spans = {
        { 0, n_bytes }, { 3, 1000 }, { 4096, 8192 }, { n_bytes - 7, 7 }, { n_bytes - 100000, 100000 },
    };

    for (const auto & s : spans) {
        std::vector<uint8_t> got(s.n, 0);
        std::string          why;

        const bool ok = cache_read_direct(fd, bounce.data(), bounce.capacity(), got.data(), s.off, s.n, size, why);

        CHECK(ok, "reading %llu+%zu directly failed: %s", (unsigned long long) s.off, s.n, why.c_str());
        CHECK(ok && memcmp(got.data(), want.data() + s.off, s.n) == 0,
              "the direct read of %llu+%zu is not the bytes that are there", (unsigned long long) s.off, s.n);
    }

    {
        std::vector<uint8_t> got(4096, 0);
        std::string          why;

        CHECK(!cache_read_direct(fd, bounce.data(), bounce.capacity(), got.data(), size - 10, 4096, size, why),
              "a range that runs past the end of the file was accepted");
        CHECK(!why.empty(), "a range past the end said nothing about it");
    }

    cache_close_read(fd);

    // a file that does not end on a block boundary: O_DIRECT cannot return its last partial block, so a range that
    // ends there is refused and the caller reads that tail off the buffered stream. The two together have to give
    // the file's own bytes - a section ending inside the final block came back with its tail missing once
    {
        const size_t      odd_size = (4u << 20) + 1234;
        const std::string odd_path = (d.path / "odd.bin").string();

        std::vector<uint8_t> odd_want(odd_size);

        for (size_t i = 0; i < odd_size; ++i) {
            odd_want[i] = (uint8_t) (i * 7 + 3);
        }

        {
            std::ofstream f(odd_path, std::ios::binary);

            f.write(reinterpret_cast<const char *>(odd_want.data()), (std::streamsize) odd_size);
        }

        bool      odd_direct = false;
        const int odd_fd     = cache_open_read(odd_path, odd_direct);

        CHECK(odd_fd >= 0, "cannot open %s", odd_path.c_str());

        std::vector<uint8_t> got(odd_size, 0);
        std::string          why;

        CHECK(!cache_read_direct(odd_fd, bounce.data(), bounce.capacity(), got.data(), 0, odd_size, odd_size, why),
              "a direct read of a file's partial last block was accepted");

        const uint64_t whole = odd_size & ~(uint64_t) (cache_pack_store::ALIGN - 1);

        why.clear();

        CHECK(cache_read_direct(odd_fd, bounce.data(), bounce.capacity(), got.data(), 0, (size_t) whole, odd_size, why),
              "the direct part of the file failed: %s", why.c_str());

        {
            std::ifstream f(odd_path, std::ios::binary);

            f.seekg((std::streamoff) whole);
            f.read(reinterpret_cast<char *>(got.data()) + whole, (std::streamsize) (odd_size - whole));
        }

        CHECK(memcmp(got.data(), odd_want.data(), odd_size) == 0,
              "the direct part and the buffered tail do not add up to the file");

        cache_close_read(odd_fd);
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!direct) {
        printf("  (this filesystem will not give O_DIRECT: the page cache is not asked about)\n");
        return;
    }

    // the write left the file in the page cache; the read is direct, so it must not have put it back. The pages
    // are written out and dropped first, and a filesystem that keeps them anyway (tmpfs accepts O_DIRECT and reads
    // through its own pages) is not asked
    {
        const int w = ::open(path.c_str(), O_RDWR);

        if (w >= 0) {
            ::fsync(w);
            ::posix_fadvise(w, 0, 0, POSIX_FADV_DONTNEED);
            ::close(w);
        }

        const long page = sysconf(_SC_PAGESIZE);

        if (page <= 0) {
            printf("  (the page size is unknown: the page cache is not asked about)\n");
            return;
        }

        const size_t n_pages = n_bytes / (size_t) page;

        auto resident_pages = [&]() -> long {
            const int m = ::open(path.c_str(), O_RDONLY);

            if (m < 0) {
                return -1;
            }

            void * map = mmap(nullptr, n_bytes, PROT_READ, MAP_SHARED, m, 0);
            long   res = -1;

            if (map != MAP_FAILED) {
                std::vector<unsigned char> vec(n_pages);

                if (mincore(map, n_bytes, vec.data()) == 0) {
                    res = 0;
                    for (const auto b : vec) {
                        res += b & 1u;
                    }
                }

                munmap(map, n_bytes);
            }

            ::close(m);
            return res;
        };

        bool        check_cache = false;
        const long  before      = resident_pages();

        if (before >= 0 && (size_t) before * 4 < n_pages) {
            check_cache = true;
        } else if (before < 0) {
            printf("  (mincore is unavailable: the page cache is not asked about)\n");
        } else {
            printf("  (this filesystem keeps the file's pages after fsync and DONTNEED: the page cache is not asked about)\n");
        }

        bool        again = false;
        const int   r     = cache_open_read(path, again);
        std::string why;
        std::vector<uint8_t> got(1u << 20, 0);

        CHECK(r >= 0 && again && cache_read_direct(r, bounce.data(), bounce.capacity(), got.data(), 1u << 20,
                1u << 20, size, why), "the second direct read failed: %s", why.c_str());

        cache_close_read(r);

        if (check_cache) {
            const long after = resident_pages();

            CHECK(after >= 0 && (size_t) after * 4 < n_pages,
                  "the direct read left %ld of %zu pages in the page cache", after, n_pages);
        }
    }
#endif

    printf("\n");
}

//
// the streaming read: the caller installs a group while the ones after it are still coming off the disk, so a
// restore holds a ring of groups instead of all of them. What has to hold is the order - a group comes out at the
// same index it was asked for, after every group before it and before every group after it - and that a group the
// store cannot produce stops the stream at its turn, so no caller installs past the hole
//
static void test_read_stream(const std::string & dir_a, const std::string & dir_b) {
    SECTION("the restore's streaming read");

    std::error_code ec;

    std::filesystem::create_directories(dir_b, ec);

    {
        cache_pack_store store({ dir_a, dir_b }, MODEL, WINDOW);

        std::string err;

        if (!store.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        const std::vector<size_t> sizes = { 5120, 4096, 100, 8192, 5120, 4096, 300, 8192 };

        std::vector<cache_group_id>       ids;
        std::vector<std::vector<uint8_t>> expect;

        for (size_t i = 0; i < sizes.size(); ++i) {
            const auto payload = make_payload((llama_pos) i * WINDOW, 7, sizes[i]);

            cache_group_append res;

            if (!store.append(make_key((llama_pos) i * WINDOW), payload.data(), payload.size(), res, err)) {
                CHECK(false, "append %zu: %s", i, err.c_str());
                return;
            }

            ids.push_back(res.id);
            expect.push_back(payload);
        }

        // a ring smaller than the list, drained in order: every group, at its own index, with its own bytes
        for (const size_t ring : { 2u, 3u, 8u }) {
            cache_pack_store::stream s;

            CHECK(s.begin(store, ids, ring), "the stream did not start with a ring of %zu", ring);

            std::vector<char> seen(ids.size(), 0);
            size_t            n_out = 0;

            for (;;) {
                size_t             i = 0;
                cache_group_view   buf;
                std::string        why;

                if (!s.next(i, buf, why)) {
                    CHECK(why.empty(), "the stream failed on a store that holds every group: %s", why.c_str());
                    break;
                }

                CHECK(i < ids.size(), "the stream handed out index %zu of %zu", i, ids.size());
                CHECK(i == n_out, "the stream handed out group %zu when %zu was next", i, n_out);

                if (i < expect.size()) {
                    CHECK(buf.size() == expect[i].size(), "group %zu came back as %zu bytes, expected %zu", i,
                          buf.size(), expect[i].size());
                    CHECK(buf.size() == expect[i].size() &&
                          memcmp(buf.data(), expect[i].data(), expect[i].size()) == 0,
                          "group %zu does not hold the bytes that were written", i);
                    seen[i] = 1;
                }

                n_out++;
            }

            CHECK(n_out == ids.size(), "the stream handed out %zu of %zu groups", n_out, ids.size());
            CHECK(std::count(seen.begin(), seen.end(), 1) == (ptrdiff_t) ids.size(),
                  "the stream skipped a group");
            CHECK(s.n_devices() == 2, "the stream read from %zu device(s), expected the pool's 2", s.n_devices());
        }

        // a group the store cannot produce stops the stream at its turn: the groups before it were handed out, and
        // nothing at or after it is, which is what keeps a caller from installing past the hole
        const auto pack = current_pack_path(store);

        patch_byte(pack, 8192);

        cache_pack_store::stream torn;

        CHECK(torn.begin(store, ids, 4), "the stream did not start over a damaged store");

        size_t    n_before = 0;
        bool      failed   = false;
        std::string why;

        for (;;) {
            size_t            i = 0;
            cache_group_view  buf;

            if (!torn.next(i, buf, why)) {
                failed = true;
                break;
            }

            CHECK(i == n_before, "the damaged stream handed out group %zu when %zu was next", i, n_before);
            n_before++;
        }

        CHECK(failed, "the stream of a damaged store ran to the end");
        CHECK(!why.empty(), "a stream that stopped said nothing about it");
        CHECK(n_before < ids.size(), "the stream handed out all %zu groups of a damaged store", ids.size());
    }

    // and the same stream over one directory, so the failure is at a known turn: everything lands in one pack, at
    // 4 KiB-aligned offsets, and the second group's payload starts at 8192
    {
        cache_pack_store store(dir_a + "-single", MODEL, WINDOW);

        std::string err;

        if (!store.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        std::vector<cache_group_id> ids;

        for (size_t i = 0; i < 4; ++i) {
            const auto payload = make_payload((llama_pos) i * WINDOW, 9, 5120);

            cache_group_append res;

            if (!store.append(make_key((llama_pos) i * WINDOW), payload.data(), payload.size(), res, err)) {
                CHECK(false, "append %zu: %s", i, err.c_str());
                return;
            }

            ids.push_back(res.id);
        }

        patch_byte(current_pack_path(store), 8192); // the second group's own bytes

        cache_pack_store::stream s;

        CHECK(s.begin(store, ids, 4), "the stream did not start");

        size_t            i = 0;
        cache_group_view  buf;
        std::string        why;

        CHECK(s.next(i, buf, why), "the stream dropped the group before the damaged one: %s", why.c_str());
        CHECK(i == 0, "the first group came out at index %zu", i);

        CHECK(!s.next(i, buf, why), "the stream read past a group with a byte changed under it");
        CHECK(!why.empty(), "a refused group said nothing about why");
    }

    printf("\n");
}

//
// the restore's read buffers come from a pool: after the first stream of a record, streaming it again - or
// reading it in one call - takes no fresh allocation, a slot grows only for a group bigger than it holds, and a
// cancelled stream gives every buffer back
//
static bool drain_stream(cache_pack_store & store, const std::vector<cache_group_id> & ids,
                         const std::vector<std::vector<uint8_t>> & expect, size_t ring, const char * what) {
    cache_pack_store::stream s;

    if (!s.begin(store, ids, ring)) {
        CHECK(false, "%s: the stream did not start", what);
        return false;
    }

    size_t n_out = 0;
    bool   ok    = true;

    for (;;) {
        size_t           i = 0;
        cache_group_view buf;
        std::string      why;

        if (!s.next(i, buf, why)) {
            CHECK(why.empty(), "%s: the stream failed: %s", what, why.c_str());
            ok = ok && why.empty();
            break;
        }

        uint64_t hi = 0;
        uint64_t lo = 0;

        cache_pack_store::hash128(buf.data(), buf.size(), hi, lo);

        const bool same = i == n_out && i < expect.size() && buf.size() == expect[i].size() &&
                          memcmp(buf.data(), expect[i].data(), buf.size()) == 0 &&
                          hi == ids[i].hash_hi && lo == ids[i].hash_lo;

        CHECK(same, "%s: group %zu (turn %zu) is not the bytes that were written", what, i, n_out);
        ok = ok && same;
        n_out++;
    }

    CHECK(n_out == ids.size(), "%s: the stream handed out %zu of %zu groups", what, n_out, ids.size());
    CHECK(store.buf_pool()->stats().bytes_out == 0, "%s: a finished stream still holds %zu bytes of the pool", what,
          store.buf_pool()->stats().bytes_out);

    return ok && n_out == ids.size();
}

static void test_buf_pool(const std::string & dir) {
    SECTION("restore buffers come from a pool");

    // the pool's own rules: best fit, nothing more than 1/8 over the request, idle bytes capped
    {
        cache_buf_pool pool(1u << 20);

        size_t    got_big = 0;
        uint8_t * big     = pool.acquire(512u << 10, got_big);

        CHECK(big != nullptr && got_big >= (512u << 10) && (uintptr_t) big % cache_pack_store::ALIGN == 0,
              "an acquire did not give an aligned buffer of the size asked");

        pool.give_back(big, got_big);

        size_t    got_small = 0;
        uint8_t * small     = pool.acquire(64u << 10, got_small);

        CHECK(small != big && pool.stats().n_alloc == 2, "a 64 KiB request took a 512 KiB idle buffer");

        size_t    got_again = 0;
        uint8_t * again     = pool.acquire(480u << 10, got_again);

        CHECK(again == big && pool.stats().n_alloc == 2, "a request within 1/8 of an idle buffer allocated anew");

        pool.give_back(small, got_small);
        pool.give_back(again, got_again);

        uint8_t * p3 = nullptr;
        size_t    g3 = 0;

        p3 = pool.acquire(768u << 10, g3);
        pool.give_back(p3, g3);

        const auto st = pool.stats();

        CHECK(st.bytes_idle <= (1u << 20), "the pool keeps %zu idle bytes over a cap of %u", st.bytes_idle, 1u << 20);
        CHECK(st.n_free >= 1, "a give_back over the cap freed nothing");
        CHECK(st.bytes_out == 0, "the pool counts %zu bytes out with nothing out", st.bytes_out);

        cache_buf_pool none(0);
        size_t         g = 0;
        uint8_t *      q = none.acquire(8192, g);

        none.give_back(q, g);
        q = none.acquire(8192, g);
        none.give_back(q, g);

        CHECK(none.stats().n_alloc == 2 && none.stats().n_free == 2 && none.stats().n_idle == 0,
              "a pool capped at 0 kept a buffer");

        for (size_t n : { (size_t) 1, (size_t) 4096, (size_t) 5000, (size_t) 65536, (size_t) 4270000,
                          (size_t) 8u << 20, (size_t) 9000000 }) {
            const size_t c = cache_buf_pool::size_class(n);
            const size_t a = (size_t) cache_pack_store::align_up(n);

            CHECK(c >= a && c - a <= a / 16 && c % cache_pack_store::ALIGN == 0,
                  "size class %zu of %zu is not within 1/16 of the request", c, n);
        }
    }

    cache_buf_pool pool(64u << 20);

    {
        cache_pack_store store(dir, MODEL, WINDOW);

        store.set_buf_pool(&pool);

        std::string err;

        if (!store.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        // full windows and a short last one, as a record's groups are
        const size_t N = 24;

        std::vector<cache_group_id>       ids;
        std::vector<std::vector<uint8_t>> expect;

        for (size_t i = 0; i < N; ++i) {
            const auto payload = make_payload((llama_pos) i * WINDOW, 21, i + 1 < N ? 70000 : 20000);

            cache_group_append res;

            if (!store.append(make_key((llama_pos) i * WINDOW), payload.data(), payload.size(), res, err)) {
                CHECK(false, "append %zu: %s", i, err.c_str());
                return;
            }

            ids.push_back(res.id);
            expect.push_back(payload);
        }

        const size_t ring = 4;

        drain_stream(store, ids, expect, ring, "first stream");

        const uint64_t warm = pool.stats().n_alloc;

        // a slot per ring place, and one more for the short last group: a slot trades its buffer on a size-class change
        CHECK(warm > 0 && warm <= ring + 2, "the first stream allocated %llu buffers for a ring of %zu",
              (unsigned long long) warm, ring);

        for (int pass = 0; pass < 4; ++pass) {
            drain_stream(store, ids, expect, ring, "warm stream");
        }

        CHECK(pool.stats().n_alloc == warm, "streaming again allocated %llu more buffers",
              (unsigned long long) (pool.stats().n_alloc - warm));

        // the one-call read takes the same pool: the first may allocate, the second may not
        for (int pass = 0; pass < 2; ++pass) {
            const uint64_t before = pool.stats().n_alloc;

            {
                std::vector<cache_group_bytes> out;

                CHECK(store.read_many(ids, out, err) > 0, "read_many: %s", err.c_str());

                for (size_t i = 0; i < N && i < out.size(); ++i) {
                    CHECK(out[i].size() == expect[i].size() &&
                          memcmp(out[i].data(), expect[i].data(), expect[i].size()) == 0,
                          "read_many group %zu does not hold the bytes that were written", i);
                }
            }

            CHECK(pool.stats().bytes_out == 0, "read_many's buffers did not come back to the pool");

            if (pass == 1) {
                CHECK(pool.stats().n_alloc == before, "a warm read_many allocated %llu buffers",
                      (unsigned long long) (pool.stats().n_alloc - before));
            }
        }

        const uint64_t warm2 = pool.stats().n_alloc;

        drain_stream(store, ids, expect, ring, "stream after read_many");

        CHECK(pool.stats().n_alloc == warm2, "a stream after read_many allocated");

        // a group bigger than any slot holds: its slot trades up once, and the next pass takes it from the pool
        {
            const auto big = make_payload((llama_pos) N * WINDOW, 21, 300000);

            cache_group_append res;

            if (!store.append(make_key((llama_pos) N * WINDOW), big.data(), big.size(), res, err)) {
                CHECK(false, "append big: %s", err.c_str());
                return;
            }

            std::vector<cache_group_id>       ids_big    = ids;
            std::vector<std::vector<uint8_t>> expect_big = expect;

            ids_big.push_back(res.id);
            expect_big.push_back(big);

            const uint64_t before = pool.stats().n_alloc;

            drain_stream(store, ids_big, expect_big, ring, "stream with a big group");

            CHECK(pool.stats().n_alloc == before + 1, "a slot that grew allocated %llu buffers, expected 1",
                  (unsigned long long) (pool.stats().n_alloc - before));

            const uint64_t after = pool.stats().n_alloc;

            drain_stream(store, ids_big, expect_big, ring, "warm stream with a big group");

            CHECK(pool.stats().n_alloc == after, "the big group allocated again on a warm pass");
        }

        // a stream stopped part way gives every slot back, the one the caller holds included
        {
            const auto idle_before = pool.stats().bytes_idle;

            cache_pack_store::stream s;

            CHECK(s.begin(store, ids, ring), "the stream did not start");

            for (int k = 0; k < 3; ++k) {
                size_t           i = 0;
                cache_group_view buf;
                std::string      why;

                CHECK(s.next(i, buf, why) && i == (size_t) k, "the stream to cancel stopped early: %s", why.c_str());
            }

            CHECK(pool.stats().bytes_out > 0, "a running stream holds nothing of the pool");

            s.cancel();

            CHECK(pool.stats().bytes_out == 0, "a cancelled stream kept %zu bytes", pool.stats().bytes_out);
            CHECK(pool.stats().bytes_idle == idle_before, "a cancelled stream left the pool with %zu idle bytes, had %zu",
                  pool.stats().bytes_idle, idle_before);

            {
                cache_pack_store::stream d;

                CHECK(d.begin(store, ids, ring), "the stream did not start");

                size_t           i = 0;
                cache_group_view buf;
                std::string      why;

                CHECK(d.next(i, buf, why), "the stream to drop gave nothing: %s", why.c_str());
            }

            CHECK(pool.stats().bytes_out == 0, "a stream dropped part way kept %zu bytes", pool.stats().bytes_out);
            CHECK(pool.stats().n_alloc == warm2 + 1, "cancelling streams allocated");
        }
    }

    printf("\n");
}

//
// [l2-ring] the ring is bounded in bytes, not groups: a stream holds at most its ring's bytes plus the one group the
// caller waits for, a group larger than the ring is read alone, a stream under a full cap gives back what its free
// slots kept instead of waiting on itself, and a one-buffer reserve reads one group at a time and refuses a group
// larger than its buffer
//
static void drain_into(cache_pack_store & store, const std::vector<cache_group_id> & ids,
                       const std::vector<std::vector<uint8_t>> & expect, size_t ring, cache_buf_pool * pool,
                       bool no_wait, size_t ring_bytes, size_t & n_out, std::string & why, bool poll = false) {
    cache_pack_store::stream s;

    n_out = 0;
    why.clear();

    if (!s.begin(store, ids, ring, pool, no_wait, ring_bytes)) {
        why = "the stream did not start";
        return;
    }

    for (;;) {
        size_t           i = 0;
        cache_group_view buf;

        // as a sliced install asks: never next() before the group is ready, with the previous group still held
        if (poll) {
            const int64_t t0 = test_now_us();
            while (!s.wait_ready(200)) {
                if (test_now_us() - t0 > 10 * 1000 * 1000) {
                    why = "the next group never became ready";
                    return;
                }
            }
        }

        if (!s.next(i, buf, why)) {
            break;
        }

        const bool same = i == n_out && i < expect.size() && buf.size() == expect[i].size() &&
                          memcmp(buf.data(), expect[i].data(), buf.size()) == 0;

        CHECK(same, "group %zu (turn %zu) is not the bytes that were written", i, n_out);
        n_out++;
    }
}

static void test_ring_bytes(const std::string & dir) {
    SECTION("the restore ring is bounded in bytes");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const size_t N     = 16;
    const size_t GROUP = 70000;
    const size_t BIG   = 300000;

    std::vector<cache_group_id>       ids;
    std::vector<std::vector<uint8_t>> expect;

    for (size_t i = 0; i < N; ++i) {
        // one group past the ring and past the reserve, as an image window written before rows were capped
        const auto payload = make_payload((llama_pos) i * WINDOW, 31, i == N / 2 ? BIG : GROUP);

        cache_group_append res;

        if (!store.append(make_key((llama_pos) i * WINDOW), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %zu: %s", i, err.c_str());
            return;
        }

        ids.push_back(res.id);
        expect.push_back(payload);
    }

    const size_t c_group = cache_buf_pool::size_class(GROUP);
    const size_t c_big   = cache_buf_pool::size_class(BIG);

    // bytes in flight: a ring of 8 places but the bytes of two groups
    {
        cache_buf_pool pool(64u << 20);
        pool.set_max_out_bytes(0);

        size_t      n_out = 0;
        std::string why;

        drain_into(store, ids, expect, 8, &pool, false, 2 * c_group, n_out, why);

        CHECK(why.empty() && n_out == N, "a byte-bounded stream handed out %zu of %zu: %s", n_out, N, why.c_str());
        CHECK(pool.stats().peak_out <= 2 * c_group + c_big,
              "a stream with a ring of %zu bytes held %zu at once", 2 * c_group, pool.stats().peak_out);
        CHECK(pool.stats().bytes_out == 0, "a finished stream holds %zu bytes", pool.stats().bytes_out);
    }

    // a ring smaller than every group: each is read alone, and none is kept past it
    {
        cache_buf_pool pool(64u << 20);
        pool.set_max_out_bytes(0);

        size_t      n_out = 0;
        std::string why;

        drain_into(store, ids, expect, 8, &pool, false, 1, n_out, why);

        CHECK(why.empty() && n_out == N, "a one-byte ring handed out %zu of %zu: %s", n_out, N, why.c_str());
        CHECK(pool.stats().peak_out <= c_big, "a one-byte ring held %zu bytes at once, one group is %zu",
              pool.stats().peak_out, c_big);

        // and a caller that waits for readiness before taking the next group: asking gives the held group back
        drain_into(store, ids, expect, 8, &pool, false, 1, n_out, why, /*poll =*/ true);

        CHECK(why.empty() && n_out == N, "a polled one-byte ring handed out %zu of %zu: %s", n_out, N, why.c_str());
    }

    // the readers' cap holds two groups and the ring would take eight: the slots' kept buffers go back to the pool
    // when a later group is told not-now, so the stream finishes instead of waiting on its own bytes. The cap bounds
    // fresh allocations; an idle buffer is reused past it, so what the pool holds is at most cap + idle cap
    {
        cache_buf_pool pool(c_group);
        pool.set_max_out_bytes(c_big + c_group);

        size_t      n_out = 0;
        std::string why;

        const int64_t t0 = test_now_us();

        drain_into(store, ids, expect, 8, &pool, false, 64u << 20, n_out, why);

        CHECK(why.empty() && n_out == N, "a stream under a two-group cap handed out %zu of %zu: %s", n_out, N,
              why.c_str());
        CHECK(test_now_us() - t0 < 10 * 1000 * 1000, "a stream under a two-group cap took %lld ms",
              (long long) ((test_now_us() - t0) / 1000));
        CHECK(pool.stats().peak_out <= c_big + 2 * c_group, "the cap of %zu and idle %zu were passed: %zu",
              c_big + c_group, c_group, pool.stats().peak_out);
    }

    // a group larger than the whole cap fails the stream; waiting could never make room for it
    {
        cache_buf_pool pool(64u << 20);
        pool.set_max_out_bytes(c_group);

        size_t      n_out = 0;
        std::string why;

        drain_into(store, ids, expect, 8, &pool, false, 64u << 20, n_out, why);

        CHECK(n_out == N / 2, "a stream stopped at the group past the cap after %zu groups, expected %zu", n_out, N / 2);
        CHECK(why.find("larger than the readers' cap") != std::string::npos, "the failure did not name the cap: %s",
              why.c_str());
        CHECK(pool.stats().bytes_out == 0, "a failed stream holds %zu bytes", pool.stats().bytes_out);
    }

    // [mem-static] a region pool: every group is read through the one mapping made at construction, nothing is
    // allocated after it, asks are exact, a full region is not-now, and a release coalesces
    {
        cache_buf_pool region(cache_buf_pool::region_t{}, c_big + 2 * c_group);

        size_t      n_out = 0;
        std::string why;

        drain_into(store, ids, expect, 8, &region, false, region.max_idle_bytes(), n_out, why);

        const auto st = region.stats();
        CHECK(why.empty() && n_out == N, "a region handed out %zu of %zu: %s", n_out, N, why.c_str());
        CHECK(st.n_alloc == 0 && st.bytes_out == 0 && st.bytes_idle == region.region_bytes(),
              "a region allocated %llu buffers or kept %zu bytes out", (unsigned long long) st.n_alloc, st.bytes_out);
        CHECK(st.peak_out <= region.region_bytes(), "a region handed out %zu of %zu bytes", st.peak_out,
              region.region_bytes());

        const size_t R  = region.region_bytes();
        size_t       g1 = 0, g2 = 0;
        bool         nn = false;
        uint8_t *    a  = region.acquire(R - 5000, g1, &nn);
        CHECK(a != nullptr && g1 == R - 4096 && (uintptr_t) a % cache_pack_store::ALIGN == 0,
              "an ask of %zu took %zu", R - 5000, g1);
        uint8_t * b2 = region.acquire(8192, g2, &nn);
        CHECK(b2 == nullptr && nn, "a full region did not say not-now");
        region.give_back(a, g1);
        uint8_t * c = region.acquire(R, g2, &nn);
        CHECK(c != nullptr && g2 == R, "the whole region did not come back as one run");
        region.give_back(c, g2);
        nn = true;
        CHECK(region.acquire(R + 1, g2, &nn) == nullptr && !nn, "an ask larger than the region was not-now, not a failure");
    }

    // [mem-pool-idle] a region with nothing out of it goes back to the OS once it has sat idle, and the next ask
    // maps it again: the bytes still take a write, nothing is allocated, and a run that is out holds it in place
    {
        cache_buf_pool region(cache_buf_pool::region_t{}, 4u << 20);
        const size_t   R = region.region_bytes();
        CHECK(R == (4u << 20) && region.bytes_idle_now() == R, "a 4 MiB region holds %zu", R);

        size_t    g  = 0;
        bool      nn = false;
        uint8_t * p  = region.acquire(1u << 20, g, &nn);
        CHECK(p != nullptr && g == (1u << 20), "an ask of 1 MiB took %zu", g);
        CHECK(region.release_idle(0) == 0, "a region with a run out was released");
        region.give_back(p, g);

        CHECK(region.release_idle(60000) == 0, "a region that just went quiet was released before its idle time");
        CHECK(region.release_idle(0) == R, "an idle region of %zu bytes released another size", R);
        CHECK(region.bytes_idle_now() == 0, "a released region reports %zu idle bytes", region.bytes_idle_now());
        CHECK(region.release_idle(0) == 0, "a released region was released twice");

        uint8_t * q = region.acquire(1u << 20, g, &nn);
        CHECK(q != nullptr && g == (1u << 20), "an ask after a release took %zu", g);
        memset(q, 0x5a, g);
        CHECK(q[0] == 0x5a && q[g - 1] == 0x5a, "the remapped region did not take a write");
        region.give_back(q, g);
        const auto st = region.stats();
        CHECK(st.n_alloc == 0 && st.bytes_out == 0 && region.bytes_idle_now() == R,
              "a remapped region allocated %llu buffers or kept %zu bytes out", (unsigned long long) st.n_alloc,
              st.bytes_out);
        CHECK(region.release_idle(0) == R, "the remapped region was not released idle");
    }

    // the reserve: one buffer made up front, nothing allocated later, one group at a time
    {
        std::vector<cache_group_id>       small_ids(ids.begin(), ids.begin() + N / 2);
        std::vector<std::vector<uint8_t>> small_expect(expect.begin(), expect.begin() + N / 2);

        cache_buf_pool reserve(1, c_group);

        size_t      n_out = 0;
        std::string why;

        drain_into(store, small_ids, small_expect, 8, &reserve, true, reserve.max_idle_bytes(), n_out, why);

        CHECK(why.empty() && n_out == N / 2, "the reserve handed out %zu of %zu: %s", n_out, N / 2, why.c_str());
        CHECK(reserve.stats().n_alloc == 1, "the reserve allocated %llu buffers, made 1",
              (unsigned long long) reserve.stats().n_alloc);
        CHECK(reserve.stats().n_not_now == 0, "reading one group at a time, the reserve said not-now %llu times",
              (unsigned long long) reserve.stats().n_not_now);

        // and a record with a group larger than its buffer is refused before any read, nothing asked of the pool
        {
            cache_pack_store::stream s;

            CHECK(!s.begin(store, ids, 8, &reserve, true, reserve.max_idle_bytes()) && s.too_big(),
                  "the reserve started a stream with a group larger than its buffer");
        }
        CHECK(reserve.stats().n_not_now == 0, "refusing the oversized record asked the reserve %llu times",
              (unsigned long long) reserve.stats().n_not_now);
        CHECK(reserve.stats().n_alloc == 1 && reserve.stats().bytes_out == 0,
              "the reserve allocated %llu or kept %zu bytes out", (unsigned long long) reserve.stats().n_alloc,
              reserve.stats().bytes_out);
    }

    printf("\n");
}

//
// [read-size] a restore reads contiguous row groups in large aligned reads, at a queue depth the process bounds,
// and out of the arena it was given: the count of device reads and their sizes is what the test holds. Red with
// LLAMA_SERVER_L2_READ_COALESCE_MIB=0 (one read per group), green with the default cap
//
static void test_read_coalescing(const std::string & dir) {
    SECTION("a restore reads contiguous groups in large aligned reads");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    // 64 groups of 64 KiB appended in order: one contiguous 4 MiB stretch of the pack
    const size_t N = 64;
    const size_t G = 65536;

    std::vector<cache_group_id>       ids;
    std::vector<std::vector<uint8_t>> expect;

    for (size_t i = 0; i < N; ++i) {
        const auto payload = make_payload((llama_pos) i * WINDOW, 51, G);

        cache_group_append res;

        if (!store.append(make_key((llama_pos) i * WINDOW), payload.data(), payload.size(), res, err)) {
            CHECK(false, "append %zu: %s", i, err.c_str());
            return;
        }

        ids.push_back(res.id);
        expect.push_back(payload);
    }

    // a fixed arena, as a deferred restore's read-ahead has: nothing is allocated after it, and every read lands
    // in it
    cache_buf_pool arena(cache_buf_pool::region_t{}, 12u << 20);

    cache_pack_store::read_stats_reset();

    {
        cache_pack_store::stream s;

        CHECK(s.begin(store, ids, 8, &arena, false, arena.max_idle_bytes()), "the stream did not start");

        size_t n_out = 0;

        for (;;) {
            size_t           i = 0;
            cache_group_view buf;
            std::string      why;

            if (!s.next(i, buf, why)) {
                CHECK(why.empty(), "the stream failed on a store that holds every group: %s", why.c_str());
                break;
            }

            CHECK(i == n_out, "the stream handed out group %zu when %zu was next", i, n_out);
            if (i < expect.size()) {
                CHECK(buf.size() == expect[i].size() && memcmp(buf.data(), expect[i].data(), expect[i].size()) == 0,
                      "group %zu does not hold the bytes that were written", i);
            }
            n_out++;
        }

        CHECK(n_out == N, "the stream handed out %zu of %zu groups", n_out, N);
    }

    const auto rs = cache_pack_store::read_stats_get();

    // the record is one contiguous run: it must not cost the device a read per group
    CHECK(rs.calls >= 1, "a restore of %zu groups read nothing", N);
    CHECK(rs.max_bytes >= 1u << 20, "the largest read of a contiguous %zu-group record was %llu bytes",
          N, (unsigned long long) rs.max_bytes);
    CHECK(rs.calls * 8 <= N, "a restore of %zu contiguous groups asked the device %llu times", N,
          (unsigned long long) rs.calls);
    CHECK(rs.max_bytes % cache_pack_store::ALIGN == 0, "the largest read was %llu bytes, not aligned",
          (unsigned long long) rs.max_bytes);
    CHECK(rs.peak_in_flight <= rs.queue_depth && rs.queue_depth >= 1 && rs.queue_depth <= 64,
          "the read queue let %llu reads run over a depth of %llu", (unsigned long long) rs.peak_in_flight,
          (unsigned long long) rs.queue_depth);

    // the memory stayed inside the arena that was given: nothing was allocated, nothing is left out
    const auto st = arena.stats();
    CHECK(st.n_alloc == 0 && st.bytes_out == 0 && st.peak_out <= arena.region_bytes(),
          "the arena allocated %llu buffers or held %zu of %zu bytes", (unsigned long long) st.n_alloc,
          st.peak_out, arena.region_bytes());

    // groups that are not next to each other in the pack are not one read: a decoy between every pair of the
    // record's own breaks the run, and the queue still bounds what is in flight
    {
        std::vector<cache_group_id>       apart;
        std::vector<std::vector<uint8_t>> apart_expect;

        for (size_t i = 0; i < 32; ++i) {
            const auto payload = make_payload((llama_pos) (N + i) * WINDOW, 52, G);

            cache_group_append res;

            if (!store.append(make_key((llama_pos) (N + i) * WINDOW), payload.data(), payload.size(), res, err)) {
                CHECK(false, "append apart %zu: %s", i, err.c_str());
                return;
            }
            apart.push_back(res.id);
            apart_expect.push_back(payload);

            const auto decoy = make_payload((llama_pos) (N + 1000 + i) * WINDOW, 53, 4096);

            cache_group_append dres;

            if (!store.append(make_key((llama_pos) (N + 1000 + i) * WINDOW), decoy.data(), decoy.size(), dres, err)) {
                CHECK(false, "append decoy %zu: %s", i, err.c_str());
                return;
            }
        }

        cache_buf_pool arena2(cache_buf_pool::region_t{}, 12u << 20);

        cache_pack_store::read_stats_reset();

        {
            cache_pack_store::stream s;

            CHECK(s.begin(store, apart, 8, &arena2, false, arena2.max_idle_bytes()), "the apart stream did not start");

            size_t n_out = 0;

            for (;;) {
                size_t           i = 0;
                cache_group_view buf;
                std::string      why;

                if (!s.next(i, buf, why)) {
                    CHECK(why.empty(), "the apart stream failed: %s", why.c_str());
                    break;
                }
                CHECK(i == n_out && buf.size() == apart_expect[i].size() &&
                      memcmp(buf.data(), apart_expect[i].data(), buf.size()) == 0,
                      "apart group %zu is not the bytes that were written", i);
                n_out++;
            }
            CHECK(n_out == apart.size(), "the apart stream handed out %zu of %zu groups", n_out, apart.size());
        }

        const auto rs2 = cache_pack_store::read_stats_get();

        CHECK(rs2.calls == apart.size(), "a record whose groups are separated read %llu times, expected %zu",
              (unsigned long long) rs2.calls, apart.size());
        CHECK(rs2.peak_in_flight <= rs2.queue_depth, "the apart read let %llu reads run over a depth of %llu",
              (unsigned long long) rs2.peak_in_flight, (unsigned long long) rs2.queue_depth);
        const auto st2 = arena2.stats();
        CHECK(st2.n_alloc == 0 && st2.bytes_out == 0 && st2.peak_out <= arena2.region_bytes(),
              "the apart arena allocated %llu buffers or held %zu bytes", (unsigned long long) st2.n_alloc,
              st2.peak_out);
    }

    printf("\n");
}

//
// a group a write has promised and not landed yet is not missing. The checkpoint selection asks this before it names
// a state or writes it again, and asking exists() there wrote a state a second time and left one the store was about
// to hold out of the record's list
//
static void test_exists_or_pinned(const std::string & dir) {
    SECTION("a pinned group counts as here");

    cache_pack_store store(dir, MODEL, WINDOW);

    std::string err;

    if (!store.open(err)) {
        CHECK(false, "open: %s", err.c_str());
        return;
    }

    const auto payload = make_payload(0, 11);

    cache_group_id id;

    id.key = make_key(0);
    cache_pack_store::hash128(payload.data(), payload.size(), id.hash_hi, id.hash_lo);

    CHECK(!store.exists(id), "an id the store never saw exists");
    CHECK(!store.exists_or_pinned(id), "an id nobody promised counts as here");

    store.pin({ id });

    CHECK(!store.exists(id), "a pinned id is already indexed");
    CHECK(store.exists_or_pinned(id), "a pinned id does not count as here");

    store.unpin({ id });

    CHECK(!store.exists_or_pinned(id), "an unpinned, unwritten id still counts as here");

    bool deduped = false;

    CHECK(store.append_id(id, payload.data(), payload.size(), deduped, err),
          "append: %s", err.c_str());
    CHECK(!deduped, "the group was already there");
    CHECK(store.exists(id) && store.exists_or_pinned(id), "an indexed group is not reported");

    printf("\n");
}


// a test peer on loopback: routes set by the caller, listening on a port of its own until stop()
struct test_peer {
    httplib::Server srv;
    std::thread     th;
    int             port = -1;

    void start() {
        port = srv.bind_to_any_port("127.0.0.1");
        th   = std::thread([this] { srv.listen_after_bind(); });
        srv.wait_until_ready();
    }
    ~test_peer() {
        srv.stop();
        if (th.joinable()) {
            th.join();
        }
    }
    std::string base() const { return "http://127.0.0.1:" + std::to_string(port); }
};

// [peer-retry] a range the peer cut off halfway is asked again for the rest only: the second request starts at the
// byte the first one stopped at, and the bytes put together are the file's
static void test_vfs_range_resumes() {
    SECTION("a broken peer range resumes at the received byte");

    std::vector<char> data(4u << 20);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (char) (i * 131 + (i >> 12));
    }

    std::mutex                                     mtx;
    std::vector<std::pair<uint64_t, uint64_t>>     asked;
    int                                            calls = 0;

    test_peer peer;
    peer.srv.Get(R"(/cache/v1/file/(\d+)/([^/]+))", [&](const httplib::Request & req, httplib::Response & res) {
        const uint64_t off = std::strtoull(req.get_param_value("off").c_str(), nullptr, 10);
        const uint64_t len = std::strtoull(req.get_param_value("len").c_str(), nullptr, 10);
        bool           cut = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            asked.emplace_back(off, len);
            cut = calls++ == 0;
        }
        res.set_content_provider((size_t) len, "application/octet-stream",
            [&data, off, len, cut](size_t o, size_t l, httplib::DataSink & sink) {
                if (cut && o >= len / 2) {
                    return false;   // the connection drops halfway through the first range
                }
                const size_t n = std::min<size_t>(l, 64u << 10);
                return sink.write(data.data() + off + o, n);
            });
    });
    peer.start();

    const uint64_t    off = 4096;
    const size_t      n   = 2u << 20;
    std::vector<char> out(n, 0);
    std::string       err;

    const bool ok = cache_vfs_pread(peer.base() + "/d0/pkp-test-000000.pack", off, n, out.data(), err);

    CHECK(ok, "the read did not survive one dropped connection: %s", err.c_str());
    CHECK(ok && memcmp(out.data(), data.data() + off, n) == 0, "the bytes put together are not the file's");
    CHECK(asked.size() == 2, "the range took %zu requests, expected 2", asked.size());
    if (asked.size() == 2) {
        CHECK(asked[0].first == off && asked[0].second == n, "the first request was not the whole range");
        CHECK(asked[1].first > off && asked[1].first + asked[1].second == off + n,
              "the second request asked %llu+%llu, not the rest after the received bytes",
              (unsigned long long) asked[1].first, (unsigned long long) asked[1].second);
    }
}

// [peer-refresh] a peer's pack size comes from a listing taken before its journal is read. A record appended in
// between names bytes past that size; the store asks the file again instead of dropping the journal's tail
static void test_peer_listing_behind_its_journal(const std::string & dir) {
    SECTION("a peer listing older than its journal");

    std::string        err;
    cache_group_append a1, a2;
    uint64_t           size_after_first = 0;
    std::string        pack_name;

    {
        cache_pack_store w(dir, MODEL, WINDOW);
        if (!w.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }
        const auto p1 = make_payload(0, 1, 8192);
        const auto p2 = make_payload(WINDOW, 1, 8192);
        CHECK(w.append(make_key(0), p1.data(), p1.size(), a1, err), "append 1: %s", err.c_str());
        for (const auto & e : std::filesystem::directory_iterator(dir)) {
            const std::string name = e.path().filename().string();
            if (name.size() > 5 && name.compare(name.size() - 5, 5, ".pack") == 0) {
                pack_name        = name;
                size_after_first = std::filesystem::file_size(e.path());
            }
        }
        CHECK(w.append(make_key(WINDOW), p2.data(), p2.size(), a2, err), "append 2: %s", err.c_str());
    }

    test_peer peer;
    // the listing: the pack as it was before the second append, everything else as it is
    peer.srv.Get(R"(/cache/v1/list/(\d+))", [&](const httplib::Request &, httplib::Response & res) {
        std::string body;
        for (const auto & e : std::filesystem::directory_iterator(dir)) {
            const std::string name = e.path().filename().string();
            const uint64_t    size = name == pack_name ? size_after_first : std::filesystem::file_size(e.path());
            body += name + "\t" + std::to_string(size) + "\t0\n";
        }
        res.set_content(body, "text/plain");
    });
    peer.srv.Get(R"(/cache/v1/stat/(\d+)/([^/]+))", [&](const httplib::Request & req, httplib::Response & res) {
        const std::string name = req.matches[2];
        std::error_code   ec;
        const uint64_t    size = std::filesystem::file_size(dir + "/" + name, ec);
        if (ec) {
            res.status = 404;
            return;
        }
        res.set_content(name + "\t" + std::to_string(size) + "\t0\n", "text/plain");
    });
    peer.srv.Get(R"(/cache/v1/file/(\d+)/([^/]+))", [&](const httplib::Request & req, httplib::Response & res) {
        const std::string name = req.matches[2];
        std::ifstream     f(dir + "/" + name, std::ios::binary);
        std::string       all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const uint64_t    off = req.has_param("off") ? std::strtoull(req.get_param_value("off").c_str(), nullptr, 10) : 0;
        const uint64_t    len = req.has_param("len") ? std::strtoull(req.get_param_value("len").c_str(), nullptr, 10)
                                                     : all.size() - std::min<uint64_t>(off, all.size());
        if (off + len > all.size()) {
            res.status = 416;
            return;
        }
        res.set_content(all.substr(off, len), "application/octet-stream");
    });
    peer.start();

    cache_pack_store r(std::vector<std::string>{ peer.base() + "/d0" }, MODEL, WINDOW, 1ull << 30, "pkp-", true);
    CHECK(r.open(err), "open over the peer: %s", err.c_str());
    CHECK(r.exists(a1.id), "the group the listing covers is not indexed");
    CHECK(r.exists(a2.id), "the group appended after the listing was dropped with the journal's tail");
}


// [path-cap] a peer path given as ALT@1 never carries more than one request at once while another path is up
static void test_vfs_capped_path() {
    SECTION("a capped peer path carries one request at once");

    std::vector<char> data(1u << 20, 'x');
    std::atomic<int>  now_b{0}, max_b{0}, served_b{0};

    const auto route = [&](test_peer & p, bool capped) {
        p.srv.Get(R"(/cache/v1/file/(\d+)/([^/]+))", [&, capped](const httplib::Request & req, httplib::Response & res) {
            const uint64_t len = std::strtoull(req.get_param_value("len").c_str(), nullptr, 10);
            if (capped) {
                const int n = ++now_b;
                int m = max_b.load();
                while (n > m && !max_b.compare_exchange_weak(m, n)) {
                }
                served_b++;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            if (capped) {
                now_b--;
            }
            res.set_content(std::string(data.data(), (size_t) len), "application/octet-stream");
        });
    };

    test_peer a, b;
    route(a, false);
    route(b, true);
    a.start();
    b.start();

    cache_vfs_add_path(a.base(), b.base() + "@1");

    std::vector<std::thread> th;
    std::atomic<int>         ok{0};
    for (int t = 0; t < 8; ++t) {
        th.emplace_back([&] {
            for (int k = 0; k < 4; ++k) {
                std::vector<char> out(256u << 10);
                std::string       err;
                if (cache_vfs_pread(a.base() + "/d0/pkp-cap-000000.pack", 0, out.size(), out.data(), err)) {
                    ok++;
                }
            }
        });
    }
    for (auto & x : th) {
        x.join();
    }

    CHECK(ok == 32, "%d of 32 reads came back", ok.load());
    CHECK(max_b <= 1, "the capped path carried %d requests at once", max_b.load());
}

// [dir-caps] placement by the room each device has left under its own cap: the most room wins, what this store
// placed since the room was set counts against it, equals go to the least written-to, and a read-only device
// takes nothing
static void test_dir_room(const std::string & dir_a, const std::string & dir_b) {
    SECTION("placement by room under per-device caps");

    std::error_code ec;

    std::filesystem::create_directories(dir_b, ec);

    std::string err;

    const auto files_in = [](const std::string & d) {
        size_t n = 0;
        for (const auto & item : std::filesystem::directory_iterator(d)) {
            (void) item;
            n++;
        }
        return n;
    };

    // a read-only first device: nothing lands there, by either write path
    {
        cache_pack_store store({ dir_a, dir_b }, MODEL, WINDOW, 1u << 20);

        if (!store.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        store.set_dir_room({ cache_pack_store::ROOM_READ_ONLY, 1ll << 30 });

        CHECK(!store.dir_takes_writes(0), "a read-only device says it takes writes");
        CHECK(store.dir_takes_writes(1), "a writable device says it takes none");

        std::vector<cache_group_id> ids;

        for (int i = 0; i < 6; ++i) {
            const auto payload = make_payload(i * WINDOW, 40);

            cache_group_append res;

            CHECK(store.append(make_key(i * WINDOW), payload.data(), payload.size(), res, err), "append: %s", err.c_str());
            ids.push_back(res.id);
        }

        std::vector<std::vector<uint8_t>>          payloads;
        std::vector<cache_pack_store::group_write> batch;

        for (int i = 6; i < 12; ++i) {
            payloads.push_back(make_payload(i * WINDOW, 40));
        }
        for (int i = 6; i < 12; ++i) {
            cache_pack_store::group_write g;
            g.id.key = make_key(i * WINDOW);
            cache_pack_store::hash128(payloads[i - 6].data(), payloads[i - 6].size(), g.id.hash_hi, g.id.hash_lo);
            g.data = payloads[i - 6].data();
            g.n    = payloads[i - 6].size();
            batch.push_back(g);
            ids.push_back(g.id);
        }

        std::vector<char> deduped;
        std::vector<char> written;

        store.append_groups(batch, deduped, written, err);

        CHECK(std::all_of(written.begin(), written.end(), [](char c) { return c != 0; }), "the batch did not land: %s",
              err.c_str());

        for (size_t i = 0; i < ids.size(); ++i) {
            CHECK(!store.any_in_dir({ ids[i] }, 0) && store.any_in_dir({ ids[i] }, 1),
                  "group %zu is not on the writable device", i);
        }

        CHECK(files_in(dir_a) == 0, "the read-only device holds %zu file(s)", files_in(dir_a));

        std::vector<uint64_t> by_dir(2, 0);
        store.add_bytes_by_dir(by_dir);
        CHECK(by_dir[0] == 0 && by_dir[1] == 12 * 5120ull, "bytes by device %llu / %llu",
              (unsigned long long) by_dir[0], (unsigned long long) by_dir[1]);

        // every device read-only: the write fails instead of landing somewhere it may not
        store.set_dir_room({ cache_pack_store::ROOM_READ_ONLY, cache_pack_store::ROOM_READ_ONLY });

        const auto payload = make_payload(99 * WINDOW, 40);
        cache_group_append res;
        std::string        werr;

        CHECK(!store.append(make_key(99 * WINDOW), payload.data(), payload.size(), res, werr),
              "a group landed with every device read-only");
        CHECK(files_in(dir_a) == 0, "the read-only device holds %zu file(s)", files_in(dir_a));
    }

    std::filesystem::remove_all(dir_a, ec);
    std::filesystem::remove_all(dir_b, ec);
    std::filesystem::create_directories(dir_a, ec);
    std::filesystem::create_directories(dir_b, ec);

    // the most room under the cap, less what was placed since: 64 and 40 KiB of room and 8 KiB groups go
    // a a a b a b a b - the tie at 40/40 and every tie after it goes to the device written to less
    {
        cache_pack_store store({ dir_a, dir_b }, MODEL, WINDOW, 1u << 20);

        if (!store.open(err)) {
            CHECK(false, "open: %s", err.c_str());
            return;
        }

        store.set_dir_room({ 64 << 10, 40 << 10 });

        const int want[8] = { 0, 0, 0, 1, 0, 1, 0, 1 };

        for (int i = 0; i < 8; ++i) {
            const auto payload = make_payload(i * WINDOW, 41, 8192);

            cache_group_append res;

            if (!store.append(make_key(i * WINDOW), payload.data(), payload.size(), res, err)) {
                CHECK(false, "append %d: %s", i, err.c_str());
                return;
            }

            CHECK(store.any_in_dir({ res.id }, (size_t) want[i]), "group %d went to device %d, expected %d", i,
                  1 - want[i], want[i]);
        }

        std::vector<uint64_t> by_dir(2, 0);
        store.add_bytes_by_dir(by_dir);
        CHECK(by_dir[0] == 5 * 8192ull && by_dir[1] == 3 * 8192ull, "bytes by device %llu / %llu",
              (unsigned long long) by_dir[0], (unsigned long long) by_dir[1]);

        // a new figure replaces the old one and what was placed since starts over
        store.set_dir_room({ 0, 100 << 10 });

        auto payload = make_payload(20 * WINDOW, 41, 8192);
        cache_group_append res;

        CHECK(store.append(make_key(20 * WINDOW), payload.data(), payload.size(), res, err) &&
              store.any_in_dir({ res.id }, 1), "the device with room did not take the group");

        // every device over its cap: the one least over takes it, and its own trim evicts afterwards
        store.set_dir_room({ -(10 << 10), -(5 << 10) });

        payload = make_payload(21 * WINDOW, 41, 8192);

        CHECK(store.append(make_key(21 * WINDOW), payload.data(), payload.size(), res, err) &&
              store.any_in_dir({ res.id }, 1), "the device least over its cap did not take the group");
    }

    printf("\n");
}

// [mem-static] the direct-write buffers made at load are all there is: a take with none free waits, then answers
// nullptr (the caller writes or reads buffered), and a buffer given back is the next one taken
static void test_direct_bufs_static() {
    SECTION("fixed direct-write buffers");

    uint8_t * held = cache_direct_buf_take();   // made before the pool is fixed: it joins the pool on give
    cache_direct_buf_give(held);
    CHECK(cache_direct_buf_make_static(2), "the direct-write buffers were not made");
    CHECK(!cache_direct_buf_make_static(2), "a second make_static made more");

    uint8_t * a = cache_direct_buf_take();
    uint8_t * b = cache_direct_buf_take();
    CHECK(a != nullptr && b != nullptr && a != b, "two buffers were not handed out");
    const int64_t t0 = test_now_us();
    uint8_t * c = cache_direct_buf_take();
    const int64_t waited = test_now_us() - t0;
    CHECK(c == nullptr && waited >= 1000000, "a third take allocated (%p) or did not wait (%lld us)", (void *) c,
          (long long) waited);
    cache_direct_buf_give(a);
    CHECK(cache_direct_buf_take() == a, "the buffer given back was not the next one taken");
    cache_direct_buf_give(a);
    cache_direct_buf_give(b);

    printf("\n");
}

int main(void) {
    printf("cache-pack: the row-group store\n");

    { test_dir d("dedup");   test_dedup(d.str()); }
    { test_dir d("prefix");  test_shared_prefix(d.str()); }
    { test_dir d("round");   test_roundtrip_and_verify(d.str()); }
    { test_dir d("rebuild"); test_rebuild_and_torn_tail(d.str()); }
    { test_dir d("punch");   test_punch(d.str()); }
    { test_dir d("tail");    test_dead_tail(d.str()); }
    { test_dir d("window");  test_window_is_part_of_the_key(d.str()); }
    { test_dir d("many");    test_dir e("many-b"); test_read_many(d.str(), e.str()); }
    { test_dir d("scale");   test_refresh_scale(d.str()); }
    { test_dir d("into");    test_dir e("into-b"); test_read_many_into(d.str(), e.str()); }
    { test_dir d("stream");  test_dir e("stream-b"); test_read_stream(d.str(), e.str()); }
    { test_dir d("pinned");  test_exists_or_pinned(d.str()); }
    { test_dir d("room");    test_dir e("room-b"); test_dir_room(d.str(), e.str()); }
    { test_dir d("bufpool"); test_buf_pool(d.str()); }
    { test_dir d("ringbytes"); test_ring_bytes(d.str()); }
    { test_dir d("readsize"); test_read_coalescing(d.str()); }
    { test_read_direct_range(); }
    { test_vfs_range_resumes(); }
    { test_dir d("peerlist"); test_peer_listing_behind_its_journal(d.str()); }
    { test_vfs_capped_path(); }
    { test_dir d("holes");   test_holes_reach_a_reader(d.str()); }
    // last: it makes the process's direct-write buffers fixed
    { test_direct_bufs_static(); }

    printf("\n%d checks, %d failed\n", n_checks, n_failed);

    return n_failed == 0 ? 0 : 1;
}
