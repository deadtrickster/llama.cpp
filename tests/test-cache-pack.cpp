//
// the row-group store, with no model dependency: a group is bytes and a key, so dedup, the journal, hole punching
// and what a crash costs are all answerable against a temp directory. Each case below pins one of those.
//

#include "cache-pack.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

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

    printf("\n%d checks, %d failed\n", n_checks, n_failed);

    return n_failed == 0 ? 0 : 1;
}
