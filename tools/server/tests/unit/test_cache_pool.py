import glob
import os
import re
import time

import pytest
from utils import *

# The cache pool: a replica writes several directories, one per device, and reads a restore from all of them.
# Nothing is mirrored - a group lives in exactly one directory - so the pool's capacity is the sum of its
# devices, and a device that dies costs only the conversations whose groups it held.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
# fourteen conversations, each a different rotation of the same words: every window of each differs from the
# others', so their row groups are all new and at a one-MiB pack cap they fill more than one pack - the second
# pack is where the placement shows. (A shared prefix would dedup to a few groups and never rotate.)
_WORDS = FOX.split()
PROMPTS = [" ".join(_WORDS[i % len(_WORDS):] + _WORDS[:i % len(_WORDS)]) + " " + FOX * 2 for i in range(14)]


def pool_server(dirs: list[str], log: str) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = dirs[0]
    sp.cache_dirs = dirs
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "",
              # a pack cap of one MiB: at test scale a GiB pack would never rotate, and the placement is
              # what this test is about
              "LLAMA_SERVER_L2_PACK_MAX_MIB": "1"}
    return sp


def start_pool(server: ServerProcess) -> None:
    try:
        server.start()
    except RuntimeError as err:
        pytest.fail(f"the server does not take --cache-tier-dir: a replica cannot spread its cache over devices at all. {err}")


def files_by_dir(dirs: list[str]) -> dict[str, list[str]]:
    return {d: sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*"))) for d in dirs}


def test_a_pool_spreads_its_records_and_packs_over_its_devices(tmp_path):
    """With --cache-tier-dir given for each device, the records go round-robin and each new pack to the device with
    the least written to it so far; before, everything landed in --slot-save-path and the other directories
    stayed empty."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    server = pool_server(dirs, str(tmp_path / "pool.log"))
    start_pool(server)
    try:
        for prompt in PROMPTS:
            res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
            assert res.status_code == 200, res.body
        time.sleep(1.5)
        text = open(str(tmp_path / "pool.log")).read()
    finally:
        server.stop()

    held = files_by_dir(dirs)
    records = {d: [f for f in fs if f.startswith("l2p-")] for d, fs in held.items()}
    # both stores' packs: rows (pkp-) and checkpoint states (pkc-) are placed the same way. At this model the
    # row groups are a couple of KiB each and never fill a one-MiB pack, so what rotates here is the checkpoint
    # store; the row store's placement is pinned by the stories15M test below, whose rows are 7 KiB per token
    packs = {d: [f for f in fs if f.endswith(".pack")] for d, fs in held.items()}
    ckpt_packs = {d: [f for f in fs if f.startswith("pkc-")] for d, fs in held.items()}

    # records go round-robin by count, so what is guaranteed is that every device was written to - not that
    # every device still holds one, since the snapshots a later one supersedes are dropped where they lie
    written = log_lines(text, "wrote through", ".spill")

    assert written and any(dirs[0] in l for l in written) and any(dirs[1] in l for l in written), \
        f"records went to one device only: {written[-3:]}"
    assert records[dirs[0]] or records[dirs[1]], f"precondition: no record left on disk: {records}"
    assert sum(len(v) for v in records.values()) >= 4, f"precondition: too few records to see a spread: {records}"

    # six conversations at a one-MiB pack cap make the checkpoint store rotate, and rotation is where placement shows
    assert ckpt_packs[dirs[0]] and ckpt_packs[dirs[1]], f"every pack landed on one device: {ckpt_packs}"
    assert packs[dirs[0]] and packs[dirs[1]], f"every pack landed on one device: {packs}"

    new_packs = [l for l in text.splitlines() if "new pack" in l]
    devices = {int(l.split("device ")[1].split(" of")[0]) for l in new_packs if "device " in l}
    assert devices == {1, 2}, f"new packs went to devices {devices}, not to both: {new_packs[-4:]}"


def test_a_pool_restores_from_whichever_device_holds_the_rows(tmp_path):
    """A record on one device names rows on the other: a restart restores the conversation, and the restore
    line says which packs it fetched from, so no device is the only one a restore can read."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    server = pool_server(dirs, str(tmp_path / "pool.log"))
    start_pool(server)
    try:
        for prompt in PROMPTS[:4]:
            server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(1.5)
    finally:
        server.stop()

    server = pool_server(dirs, str(tmp_path / "restart.log"))
    start_pool(server)
    try:
        reused = 0
        for prompt in PROMPTS[:4]:
            timings = server.make_request("POST", "/completion", data={
                "prompt": prompt, "cache_prompt": True}).body["timings"]
            reused += timings["cache_n"]
        text = open(str(tmp_path / "restart.log")).read()
    finally:
        server.stop()

    assert reused > 0, f"nothing came back from a pool of two devices: {log_lines(text, 'L2:')[-6:]}"
    assert "indexed" in text, "the restart indexed nothing"


def test_unlink_own_accepts_any_device_of_the_pool_and_still_refuses_a_peer(tmp_path):
    """Every unlink goes through unlink_own, which refused anything outside the one directory. With a pool it must
    accept any of the replica's own directories - or the second device's dead records would never be reclaimed -
    and a peer's must still be refused."""
    # unlink_own is a server function, so the check is behavioural: a record on the second device is removed by
    # this replica when its budget says so (the peer tests pin the other half, that a peer's file is refused)
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    server = pool_server(dirs, str(tmp_path / "pool.log"))
    start_pool(server)
    try:
        for prompt in PROMPTS:
            server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(1.5)
        before = files_by_dir(dirs)
    finally:
        server.stop()

    # a restart over a budget of one MiB: the records over the budget go, from whichever device holds them
    server = pool_server(dirs, str(tmp_path / "trim.log"))
    server.cache_tier_disk_mib = 1
    start_pool(server)
    try:
        time.sleep(1.0)
        after = files_by_dir(dirs)
        text = open(str(tmp_path / "trim.log")).read()
    finally:
        server.stop()

    removed = {d: len([f for f in before[d] if f.startswith("l2p-")]) - len([f for f in after[d] if f.startswith("l2p-")])
               for d in dirs}
    assert "not removing" not in text, \
        f"a record of this replica's own pool was refused as foreign: {log_lines(text, 'not removing')[-4:]}"
    assert sum(removed.values()) > 0 or sum(len([f for f in before[d] if f.startswith("l2p-")]) for d in dirs) <= 2, \
        f"the budget removed nothing from a pool holding more records than it allows: before {before}, after {after}"


# stories15M_MOE's rows are ~7 KiB per token, so a conversation of 200 tokens is more than a one-MiB pack and its
# groups land on both directories - the only shape where a restore has two files to read, and where reading them
# one at a time costs a device. qwen4exp's rows are ~128 bytes per token, so no conversation at this context
# length fills a pack of its own and the read stays one file however many devices the pool has. (256 tokens is
# all this model trains for, so the prompt stays at that size and the rows it makes are all the pack sees.)
RESTORED_FROM = re.compile(r"restored\s+\d+ tokens as (\d+) row group.*read from (\d+) device")
BATCH = re.compile(r"(\d+) row groups went in through (\d+) device")


def log_lines(text: str, *needles: str) -> list[str]:
    """the lines a verdict rests on, for the assertion message"""
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def stories_pool_server(dirs: list[str], log: str) -> ServerProcess:
    sp = ServerPreset.stories15m_moe()
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = dirs[0]
    sp.cache_dirs = dirs
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_L2_PACK_MAX_MIB": "1"}
    return sp


def test_a_restore_reads_its_groups_from_every_device_that_holds_them(tmp_path):
    """A conversation bigger than one pack has its row groups on both devices. The restore read them one at a
    time out of one file - one device's single-stream speed, however many devices the pool has - and now reads
    every pack on a thread of its own and says how many devices it read from."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    prompt = " ".join(" ".join(_WORDS[i:] + _WORDS[:i]) for i in range(10))

    server = stories_pool_server(dirs, str(tmp_path / "write.log"))
    start_pool(server)
    try:
        first = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
        time.sleep(1.5)
    finally:
        server.stop()

    row_packs = {d: [f for f in fs if f.startswith("pkp-")] for d, fs in files_by_dir(dirs).items()}
    assert row_packs[dirs[0]] and row_packs[dirs[1]], \
        f"precondition: the conversation's row packs are all on one device: {row_packs}"

    server = stories_pool_server(dirs, str(tmp_path / "read.log"))
    start_pool(server)
    try:
        back = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
        time.sleep(0.5)
        text = open(str(tmp_path / "read.log")).read()
    finally:
        server.stop()

    lines = log_lines(text, "restored")
    devices = [int(m.group(2)) for m in (RESTORED_FROM.search(l) for l in lines) if m]

    assert back["timings"]["cache_n"] > 0, f"the conversation was prefilled instead of restored: {lines[-4:]}"
    assert back["content"] == first["content"], \
        f"a restore that reads two devices answers something else: {back['content']!r} != {first['content']!r}"
    assert devices and max(devices) >= 2, \
        f"the restore read its groups from one device only, though the row packs sit on both ({row_packs}): " \
        f"{lines[-4:]}"


def test_a_device_that_refuses_the_bytes_does_not_cost_the_record(tmp_path):
    """Nothing is mirrored, so a device that stops taking writes costs the conversations whose groups it already
    holds - but it must not cost the one being written now. The store takes the device out of placement, the
    bytes go to the device that is left, and the record is written there. Before, the first append that reached
    the read-only device failed the whole snapshot, no record was written anywhere, and the conversation was
    lost despite a device of the pool having room for all of it."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    prompt = " ".join(" ".join(_WORDS[i:] + _WORDS[:i]) for i in range(10))

    # the first device cannot take a pack file. It is the one placement picks first, so the very first group of
    # the conversation is where this goes wrong - not a later chunk, whose record could still describe a prefix
    os.chmod(dirs[0], 0o500)

    try:
        server = stories_pool_server(dirs, str(tmp_path / "write.log"))
        start_pool(server)
        try:
            first = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
            time.sleep(1.5)
            text_w = open(str(tmp_path / "write.log")).read()
        finally:
            server.stop()

        server = stories_pool_server(dirs, str(tmp_path / "read.log"))
        start_pool(server)
        try:
            back = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
            time.sleep(0.5)
            text_r = open(str(tmp_path / "read.log")).read()
        finally:
            server.stop()
    finally:
        os.chmod(dirs[0], 0o700)

    refused = [l for l in text_w.splitlines() if "refused the bytes" in l]
    held = files_by_dir(dirs)
    rows = {d: [f for f in fs if f.startswith("pkp-")] for d, fs in held.items()}
    records = {d: [f for f in fs if f.startswith("l2p-")] for d, fs in held.items()}

    assert refused, f"nothing noticed that a device of the pool could not take the bytes: {log_lines(text_w, 'cache pack:', 'cannot create')[-6:]}"
    assert rows[dirs[0]] == [], f"a pack went to the device that refused it: {rows[dirs[0]]}"
    assert records[dirs[0]] == [], f"a record went to the device that refused it: {records[dirs[0]]}"
    assert records[dirs[1]], f"the record was dropped rather than written to the device that was left: {held}"
    assert back["timings"]["cache_n"] >= 190, \
        f"the pool had room for the whole conversation on one device and only {back['timings']['cache_n']} " \
        f"tokens came back: {log_lines(text_r, 'restored', 'indexed')[-6:]}"
    assert back["content"] == first["content"], \
        f"the conversation written past a refused device answers something else: {back['content']!r} != {first['content']!r}"


def test_a_pass_writes_its_groups_through_every_device_at_once(tmp_path):
    """A pass's groups are placed across the pool under the index lock and then written by one thread per device,
    and the store says how many devices took them. Before, one writer appended them one at a time to one pack, so
    a pass that straddled the rotation of a device paid for both devices in sequence."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    prompt = " ".join(" ".join(_WORDS[i:] + _WORDS[:i]) for i in range(10))

    # one write-through chunk per conversation: every whole window of the prompt is new when the snapshot is
    # taken, so the batch is bigger than one pack and placement necessarily straddles two devices
    server = stories_pool_server(dirs, str(tmp_path / "write.log"))
    server.cache_wt_tokens = 4096
    start_pool(server)
    try:
        first = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
        time.sleep(1.5)
        text = open(str(tmp_path / "write.log")).read()
    finally:
        server.stop()

    batches = [m for m in (BATCH.search(l) for l in text.splitlines()) if m]
    devices = [int(m.group(2)) for m in batches]

    rows = {d: [f for f in fs if f.startswith("pkp-")] for d, fs in files_by_dir(dirs).items()}

    assert batches, \
        f"nothing says the groups went in together, so they went in one at a time: " \
        f"{log_lines(text, 'wrote through', 'row groups new')[-6:]}"
    assert max(devices) >= 2, \
        f"the pass wrote its {batches[0].group(1)} groups through {max(devices)} device(s), though the rows " \
        f"are on both ({rows}): {log_lines(text, 'went in through')[-3:]}"

    # and what went in that way is readable: the store's index names the same ranges the threads wrote
    server = stories_pool_server(dirs, str(tmp_path / "read.log"))
    start_pool(server)
    try:
        back = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
    finally:
        server.stop()

    assert back["timings"]["cache_n"] >= 190, \
        f"only {back['timings']['cache_n']} tokens came back from what the writer threads wrote"
    assert back["content"] == first["content"], \
        f"a conversation written by several threads at once answers something else: {back['content']!r} != " \
        f"{first['content']!r}"


INDEXED = re.compile(r"indexed (\d+) cache entries from disk")

# a log line's stamp, [M.s.ms.us] in the server's log
STAMP = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+)")


def log_time(line: str) -> float:
    m = STAMP.match(line)
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000.0 + int(m.group(4)) / 1e6


def stamped(text: str) -> list[str]:
    """the log's lines that carry a stamp: the first few warnings before the server starts do not"""
    return [line for line in text.splitlines() if STAMP.match(line)]


def test_a_directory_named_by_slot_save_path_and_cache_dir_is_one_device(tmp_path):
    """--slot-save-path is always one of the pool's directories, and --cache-tier-dir may name that same directory: it is
    one device. The parser gives slot_save_path a trailing separator and the pool's list compared the two as
    strings, so the directory was in the list twice - scanned twice at indexing, so every record in it was
    indexed twice, and its bytes charged twice against the budget."""
    dirs = [str(tmp_path / "d0")]
    os.makedirs(dirs[0])

    # pool_server names the one directory both ways: --slot-save-path and the first --cache-tier-dir
    server = pool_server(dirs, str(tmp_path / "write.log"))
    start_pool(server)
    try:
        for prompt in PROMPTS[:3]:
            server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(1.5)
    finally:
        server.stop()

    n_records = len([f for f in files_by_dir(dirs)[dirs[0]] if f.startswith("l2p-")])
    assert n_records >= 2, f"precondition: too few records to see a double count: {n_records}"

    server = pool_server(dirs, str(tmp_path / "read.log"))
    start_pool(server)
    try:
        time.sleep(1.0)
        text = open(str(tmp_path / "read.log")).read()
    finally:
        server.stop()

    m = INDEXED.search(text)

    assert m, f"the restart indexed nothing: {log_lines(text, 'L2:')[-6:]}"
    assert int(m.group(1)) == n_records, \
        f"{m.group(1)} entries indexed for {n_records} records in the one directory: it was scanned once per name"


def test_index_disk_reads_each_record_once_however_many_directories(tmp_path):
    """index_disk collects the records of every directory - the pool's and then the peers' - and processes them.
    The processing used to run inside the per-directory loop, with the collected list living outside it, so the
    first directory's records were indexed once more per directory after it: duplicated entries, references
    taken twice, the budget charged two and three times over, and the header reader appending the same
    checkpoint and group lists to the same entry again. Here: two own directories and a peer's."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    peer = str(tmp_path / "peer")
    for d in dirs + [peer]:
        os.makedirs(d)

    # a peer replica of the same model writes two conversations into its own directory
    other = pool_server([peer], str(tmp_path / "peer.log"))
    start_pool(other)
    try:
        for prompt in PROMPTS[4:6]:
            other.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(1.5)
    finally:
        other.stop()

    server = pool_server(dirs, str(tmp_path / "write.log"))
    start_pool(server)
    try:
        for prompt in PROMPTS[:4]:
            server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(1.5)
    finally:
        server.stop()

    on_disk = {d: [f for f in fs if f.startswith("l2p-")] for d, fs in files_by_dir(dirs + [peer]).items()}
    n_records = sum(len(v) for v in on_disk.values())

    # the precondition is the shape that showed it: records in the pool and in the peer's directory
    assert on_disk[peer] and sum(len(on_disk[d]) for d in dirs) >= 2, \
        f"precondition: records on both sides: {on_disk}"

    server = pool_server(dirs, str(tmp_path / "read.log"))
    server.cache_disk_peer = [peer]
    start_pool(server)
    try:
        time.sleep(1.0)
        text = open(str(tmp_path / "read.log")).read()
    finally:
        server.stop()

    m = INDEXED.search(text)

    assert m, f"the restart indexed nothing: {log_lines(text, 'L2:')[-6:]}"
    assert int(m.group(1)) == n_records, \
        f"{m.group(1)} entries indexed for {n_records} records on disk ({on_disk}): a directory's records were " \
        f"counted once per directory after it"


def test_a_peer_that_names_a_directory_already_scanned_is_read_once(tmp_path):
    """index_disk scans the pool's directories and then the peers'. A peer that named one of them - the replica's
    own directory given back as a peer, or the same peer twice, once with a trailing separator - was scanned
    again, and every record in it indexed a second time per name."""
    dirs = [str(tmp_path / "d0")]
    os.makedirs(dirs[0])

    server = pool_server(dirs, str(tmp_path / "write.log"))
    start_pool(server)
    try:
        for prompt in PROMPTS[:3]:
            server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(1.5)
    finally:
        server.stop()

    n_records = len([f for f in files_by_dir(dirs)[dirs[0]] if f.startswith("l2p-")])
    assert n_records >= 2, f"precondition: too few records to see a double count: {n_records}"

    # the own directory as a peer, twice: once as the parser would name it, once with a trailing separator
    server = pool_server(dirs, str(tmp_path / "read.log"))
    server.cache_disk_peer = [dirs[0] + "/", dirs[0]]
    start_pool(server)
    try:
        # a request, so the store a restore reads through is built: the index and that store are built from one
        # list, or a record is indexed once and its rows are looked for in two stores
        server.make_request("POST", "/completion", data={"prompt": PROMPTS[0], "cache_prompt": True})
        time.sleep(1.0)
        text = open(str(tmp_path / "read.log")).read()
    finally:
        server.stop()

    m = INDEXED.search(text)

    assert m, f"the restart indexed nothing: {log_lines(text, 'L2:')[-6:]}"
    assert int(m.group(1)) == n_records, \
        f"{m.group(1)} entries indexed for {n_records} records in the one directory: a peer that names it had " \
        f"it scanned again"
    assert len(log_lines(text, "read once")) == 2, \
        f"the two peers naming the own directory were not both recognised as it: {log_lines(text, 'peer', 'read once')[-4:]}"



def test_a_peer_that_is_a_pool_is_read_as_a_pool(tmp_path):
    """A peer replica with two devices spreads a record's groups over both of them. The peer's store was opened
    over the record's directory alone, so every group on its other device was "no group" and the whole conversation
    was a miss, and the checkpoint states it names on that device were dropped. One read-only store over all of
    the peer's directories finds them."""
    peer_dirs = [str(tmp_path / "pd0"), str(tmp_path / "pd1")]
    own = [str(tmp_path / "own")]
    for d in peer_dirs + own:
        os.makedirs(d)

    prompt = " ".join(" ".join(_WORDS[i:] + _WORDS[:i]) for i in range(10))

    # the peer writes the conversation into a pool of two devices
    peer = stories_pool_server(peer_dirs, str(tmp_path / "peer.log"))
    start_pool(peer)
    try:
        first = peer.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
        time.sleep(1.5)
    finally:
        peer.stop()

    held = files_by_dir(peer_dirs)
    row_packs = {d: [f for f in fs if f.startswith("pkp-")] for d, fs in held.items()}
    n_records = sum(len([f for f in fs if f.startswith("l2p-")]) for fs in held.values())

    assert row_packs[peer_dirs[0]] and row_packs[peer_dirs[1]], \
        f"precondition: the peer's rows sit on one device: {row_packs}"
    assert n_records >= 1, f"precondition: the peer wrote no record: {held}"

    # this replica has an empty cache of its own and both of the peer's directories as peers
    server = stories_pool_server(own, str(tmp_path / "read.log"))
    server.cache_disk_peer = peer_dirs
    start_pool(server)
    try:
        back = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
        time.sleep(0.5)
        text = open(str(tmp_path / "read.log")).read()
    finally:
        server.stop()

    lines = log_lines(text, "restored", "no group", "not in the")

    assert back["timings"]["cache_n"] >= 190, \
        f"the peer's pooled conversation was a miss: only {back['timings']['cache_n']} tokens came back: {lines[-5:]}"
    assert back["content"] == first["content"], \
        f"a conversation read from a peer's two devices answers something else: {back['content']!r} != {first['content']!r}"
    devices = [int(m.group(2)) for m in (RESTORED_FROM.search(l) for l in lines) if m]
    assert devices and max(devices) >= 2, \
        f"the peer's record was read from {devices or 'no'} device(s), though its rows sit on both: {lines[-4:]}"


def test_a_torn_peer_record_is_salvaged_from_the_peers_packs(tmp_path):
    """A record whose write stopped before its manifest is salvaged to the whole windows the pack store holds.
    A peer's record was checked against this replica's own packs, which never held its rows, so every torn record
    on a peer was a lost conversation where the same tear in our own directory was not."""
    peer = [str(tmp_path / "peer")]
    own = [str(tmp_path / "own")]
    for d in peer + own:
        os.makedirs(d)

    prompt = " ".join(" ".join(_WORDS[i:] + _WORDS[:i]) for i in range(10))

    # a plain transformer: a recurrent model's salvaged prefix is refused on purpose, and that is not this test
    other = stories_pool_server(peer, str(tmp_path / "peer.log"))
    start_pool(other)
    try:
        other.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(1.5)
    finally:
        other.stop()

    records = glob.glob(os.path.join(peer[0], "l2p-*.spill"))
    assert records, f"precondition: the peer wrote no record: {files_by_dir(peer)}"

    # the tear: a write that stopped before the manifest at the end of the file
    for path in records:
        os.truncate(path, os.path.getsize(path) - 128)

    server = stories_pool_server(own, str(tmp_path / "read.log"))
    server.cache_disk_peer = peer
    start_pool(server)
    try:
        back = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True}).body
        time.sleep(0.5)
        text = open(str(tmp_path / "read.log")).read()
    finally:
        server.stop()

    assert back["timings"]["cache_n"] > 0, \
        f"a peer's torn record was prefilled instead of salvaged to the windows its packs hold: " \
        f"{log_lines(text, 'usable manifest', 'salvage', 'restored')[-4:]}"
    assert log_lines(text, "restored"), f"nothing was restored from the peer: {log_lines(text, 'L2:')[-5:]}"


def test_a_device_that_refused_is_tried_again_once_its_wait_runs_out(tmp_path):
    """A device that refused the bytes was out of placement for the rest of the run: a disk that filled and was
    then reclaimed, or a device that went away and came back, was never written to again while the rest of the pool
    filled up. The refusal now takes it out for a second or two, and then it is back in placement."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    os.chmod(dirs[0], 0o500)

    try:
        server = pool_server(dirs, str(tmp_path / "write.log"))
        start_pool(server)
        try:
            # the first device is the one placement picks first, and it refuses
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[0], "cache_prompt": True})
            time.sleep(0.8)
            os.chmod(dirs[0], 0o700)
            time.sleep(2.5) # longer than the longest wait a refusal earns
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[1], "cache_prompt": True})
            time.sleep(1.5)
            text = open(str(tmp_path / "write.log")).read()
        finally:
            server.stop()
    finally:
        os.chmod(dirs[0], 0o700)

    held = files_by_dir(dirs)

    assert log_lines(text, "refused the bytes"), f"precondition: the first device never refused: {log_lines(text, 'cache pack')[-4:]}"
    assert [f for f in held[dirs[0]] if f.startswith("pk")], \
        f"the device refused once and was never tried again, though it took bytes again two seconds later: {held}"


def test_the_only_device_of_a_pool_is_tried_again(tmp_path):
    """A pool of one device that refused a write wrote nothing at all for the rest of the run, where the same server
    before the pool would have failed that one write and written the next. The only device is out for its wait and
    no longer: the job that found it full fails, and the next job after the wait writes."""
    dirs = [str(tmp_path / "d0")]
    os.makedirs(dirs[0])

    os.chmod(dirs[0], 0o500)

    try:
        server = pool_server(dirs, str(tmp_path / "write.log"))
        start_pool(server)
        try:
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[0], "cache_prompt": True})
            time.sleep(0.8)
            os.chmod(dirs[0], 0o700)
            time.sleep(2.5)             # longer than the longest wait a refusal earns
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[1], "cache_prompt": True})
            time.sleep(1.5)
            text = open(str(tmp_path / "write.log")).read()
        finally:
            server.stop()
    finally:
        os.chmod(dirs[0], 0o700)

    held = files_by_dir(dirs)

    assert log_lines(text, "refused the bytes"), f"precondition: the device never refused: {log_lines(text, 'cache pack')[-4:]}"
    assert [f for f in held[dirs[0]] if f.startswith("l2p-")], \
        f"the one device of the pool refused once and nothing was written to it again: {held}"


def test_a_job_on_a_pool_where_every_device_refuses_fails_fast(tmp_path):
    """With every device waiting out a refusal, the writer kept placing the groups on the device that refused
    first and trying again: a round per group, a new pack file per round, the write lock held and a core burned
    for as long as the disk stayed full. The job now fails at once and the next job retries, so a full disk costs
    one failed write per wait and not a pack file per round."""
    dirs = [str(tmp_path / "d0")]
    os.makedirs(dirs[0])

    os.chmod(dirs[0], 0o500)

    try:
        server = pool_server(dirs, str(tmp_path / "write.log"))
        start_pool(server)
        try:
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[0], "cache_prompt": True})
            time.sleep(1.0)
            text = open(str(tmp_path / "write.log")).read()
            os.chmod(dirs[0], 0o700)
            time.sleep(2.5)             # the device's wait runs out
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[1], "cache_prompt": True})
            time.sleep(1.5)
            held = files_by_dir(dirs)
        finally:
            server.stop()
    finally:
        os.chmod(dirs[0], 0o700)

    new_packs = log_lines(text, "new pack")
    refused = log_lines(text, "refused the bytes")

    assert refused, f"precondition: the device never refused: {log_lines(text, 'cache pack', 'L2:')[-4:]}"
    assert len(refused) <= 8, \
        f"the writer tried the one device {len(refused)} times for one conversation, a round per retry: " \
        f"{refused[:3]}"
    assert len(new_packs) <= 2, \
        f"the retries opened {len(new_packs)} packs on a disk that could not take a byte: {new_packs[:3]}"
    assert log_lines(text, "the seat keeps its state"), \
        f"the job did not fail - it is still going round: {log_lines(text, 'L2:')[-4:]}"
    assert [f for f in held[dirs[0]] if f.startswith("l2p-")], \
        f"the next job, after the device came back, wrote nothing: {held}"


def test_the_second_refusal_of_a_device_waits_longer_than_the_first(tmp_path):
    """A device that refuses is out of placement for a second, and for two from the second time on. The count was
    read before it was advanced, so the second refusal waited the first refusal's second."""
    dirs = [str(tmp_path / "d0")]
    os.makedirs(dirs[0])

    os.chmod(dirs[0], 0o500)

    try:
        server = pool_server(dirs, str(tmp_path / "write.log"))
        start_pool(server)
        try:
            # one refusal per job, and the seat stops writing through after a failed chunk: the second refusal
            # needs the wait to run out and another conversation to try the device again
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[0], "cache_prompt": True})
            time.sleep(1.3)             # the first wait, a second, has run out
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[1], "cache_prompt": True})
            time.sleep(0.5)
            text = open(str(tmp_path / "write.log")).read()
        finally:
            server.stop()
    finally:
        os.chmod(dirs[0], 0o700)

    # the row store and the checkpoint store count their refusals separately: compare one store's
    refused = [l for l in log_lines(text, "refused the bytes") if "/pkp-" in l]

    assert len(refused) >= 2, f"precondition: fewer than two refusals of the row store to compare: {refused}"
    assert "for 1 s" in refused[0], f"the first refusal did not wait a second: {refused[0]}"
    assert "for 2 s" in refused[1], f"the second refusal waited what the first did: {refused[1]}"


def test_a_punch_asked_for_during_a_pass_does_not_wait_for_the_pass(tmp_path):
    """reclaim() runs on the request thread whenever the budget asks for a punch, and it took the lock a batch of
    groups holds for its whole length: a request that reached it while a pass was being written to the devices
    waited for every group of the pass. The lock is now only tried - the punch is the next pass's, and the budget
    does not read that as "nothing came back" and evict another conversation for it."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    def rotated(first: int) -> str:
        # ten sentences, each a rotation of the same eighteen words: distinct windows, ~200 tokens
        parts = []
        for i in range(10):
            k = (first + i) % len(_WORDS)
            parts.append(" ".join(_WORDS[k:] + _WORDS[:k]))
        return " ".join(parts)

    server = stories_pool_server(dirs, str(tmp_path / "write.log"))
    server.cache_tier_disk_mib = 0             # no budget: every group no record names is worth a punch
    server.cache_reap_seconds = 2     # X is reaped, and its groups asked for, two seconds after it was last used
    server.cache_wt_tokens = 4096     # one batch of six groups per conversation, three per device
    server.env = {"CUDA_VISIBLE_DEVICES": "",
                  "LLAMA_SERVER_L2_PACK_MAX_MIB": "1",
                  # a slow device, a group at a time: X's pass takes ~4.5 s to write, which is the window
                  "LLAMA_SERVER_L2_GROUP_DELAY_MS": "1500"}
    start_pool(server)
    try:
        server.make_request("POST", "/completion", data={"prompt": rotated(0), "cache_prompt": True})
        time.sleep(1.0)               # X's answer is back at once; X's pass is still being written, and it goes idle from here
        server.make_request("POST", "/completion", data={"prompt": rotated(3), "cache_prompt": True})
        time.sleep(4.3)               # X's pass has landed and aged past the reap age; Z's pass is being written now
        t0 = time.perf_counter()
        server.make_request("POST", "/completion", data={"prompt": rotated(6), "cache_prompt": True})
        waited_ms = (time.perf_counter() - t0) * 1000.0
        time.sleep(8.0)               # the passes finish and the deferred punch runs
    finally:
        server.stop()

    text = open(str(tmp_path / "write.log")).read()
    lines = stamped(text)

    # W's first update() reaps X and asks for the punch of X's groups while X's pass is still being written
    reap_at = next((log_time(l) for l in lines if "reaping spilled entry" in l), None)

    assert reap_at is not None, \
        f"precondition: nothing was reaped, so no punch was asked for: {log_lines(text, 'reap', 'L2:')[-4:]}"

    verdict = next((l for l in lines if log_time(l) >= reap_at
                    and ("punched" in l or "the punch waits for the next pass" in l)), None)

    assert verdict is not None, f"the punch was asked for and never answered: {log_lines(text, 'reap', 'punch')[-4:]}"

    # the request that asked did not wait for the pass: the server thread came back at once
    assert waited_ms < 1200, \
        f"the request that asked for a punch during a pass took {waited_ms:.0f} ms: the punch waited for every group " \
        f"of the pass ({log_lines(text, 'reaping', 'punched', 'went in through')[-5:]})"

    gap = log_time(verdict) - reap_at

    assert "the punch waits for the next pass" in verdict, \
        (f"no pass was being written when the punch was asked for, so this run shows nothing: {verdict}" if gap < 0.3
         else f"the punch waited {gap * 1000:.0f} ms for the pass instead of being deferred: {verdict}")

    # and the punch did run, once the pass was over - on the writer's thread, between its jobs, so no request
    # thread ever took it: a run of passes written back to back would otherwise keep a request waiting
    punched = [l for l in lines if "punched" in l and log_time(l) > log_time(verdict)]

    assert punched, f"the punch was deferred and never ran: {log_lines(text, 'reap', 'punch', 'went in through')[-5:]}"
    assert "the punch the last pass deferred" in punched[0], \
        f"the deferred punch was taken by a request thread ({punched[0].split(' ')[4] if len(punched[0].split(' ')) > 4 else punched[0]}), " \
        f"not run by the writer between its jobs: {punched[0]}"

    # there is no budget here, so there is nothing for a pending punch to cover: the trim says its one line and
    # returns, where it used to weigh a figure it has no business with on every pass
    assert not log_lines(text, "a punch is pending with"), \
        (f"the trim weighed a pending punch against a budget that is not set: "
         f"{log_lines(text, 'punch is pending')[-3:]}")


# the budget's decision about a punch it had to defer: the dead rows, the disk and the limit, in MiB
PENDING = re.compile(r"pending with ([0-9.]+) MiB of dead rows.*?\(([0-9.]+) / ([0-9.]+) MiB\)")


def test_the_budget_waits_for_a_pending_punch_only_while_it_covers_the_overshoot(tmp_path):
    """The budget evicts when the disk is over its figure, and a punch the request thread had to defer leaves the
    bytes it is about to return in that figure until the pass is written - so waiting for the punch is right while
    the punch covers the overshoot. Under a steady run of passes it stops being right: the dead rows are a boundary's
    worth and the overshoot is a conversation's, and a budget that took the deferral itself as the answer never
    evicted at all - the pool grew past its figure and stayed there, while the test counted the evictions it wanted
    to see as none."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    def rotated(first: int) -> str:
        parts = []
        for i in range(10):
            k = (first + i) % len(_WORDS)
            parts.append(" ".join(_WORDS[k:] + _WORDS[:k]))
        return " ".join(parts)

    server = stories_pool_server(dirs, str(tmp_path / "write.log"))
    server.cache_tier_disk_mib = 2             # two conversations of this model are over it, one is not
    server.cache_wt_tokens = 4096
    server.env = {"CUDA_VISIBLE_DEVICES": "",
                  "LLAMA_SERVER_L2_PACK_MAX_MIB": "1",
                  # a slow device: a pass takes ~4.5 s, long enough for the next requests to land inside it
                  "LLAMA_SERVER_L2_GROUP_DELAY_MS": "1500"}
    start_pool(server)
    try:
        # X and X2 land while Y's pass is being written, so X's eviction and its punch fall inside Y's pass;
        # the requests after that are what make the budget look again while the punch is still pending
        for first, pause in ((0, 1.0), (3, 1.0), (6, 3.0), (9, 5.0), (12, 1.0), (15, 14.0)):
            server.make_request("POST", "/completion", data={"prompt": rotated(first), "cache_prompt": True})
            time.sleep(pause)
        text = open(str(tmp_path / "write.log")).read()
    finally:
        server.stop()

    # the budget weighs a pending punch instead of taking it as its answer: that is the line, and the numbers in it
    # are the whole decision
    pending = log_lines(text, "a punch is pending with")
    assert pending, ("the budget never weighed the punch it had deferred, so a deferral was as good as the bytes "
                     f"having come back: {log_lines(text, 'punch', 'removing')[-5:]}")

    for line in pending:
        m = PENDING.search(line)
        assert m, f"the decision line does not carry its numbers: {line}"

        dead, disk, limit = (float(x) for x in m.groups())

        if "waiting for it" in line:
            assert disk <= limit + dead + 0.01, \
                f"the budget waited for a punch that could not cover the overshoot: {line}"
        else:
            assert disk > limit + dead - 0.01, \
                f"the budget evicted for an overshoot a pending punch was about to clear: {line}"

    # and when the pending bytes are short, what they do not cover is evicted: here the numbers never say so, but a
    # decision that says it has to be answered
    short = [l for l in pending if "does not cover the overshoot" in l]
    if short:
        assert log_lines(text, "removing oldest spilled entry"), \
            f"the overshoot a pending punch could not cover evicted nothing: {short[:2]}"


NEW_PACK = re.compile(r"new pack (\S+) \(device (\d+) of (\d+), ([0-9.]+) MiB written there this run\)")


def test_the_bytes_a_device_took_this_run_are_bytes(tmp_path):
    """Placement sends a new pack to the device with the least written to it this run, and the log says how much
    that is when the pack rotates. The counter was advanced by each group's end offset in its pack rather than by
    the group's size, so a pack of five groups read as having taken the sum of five end offsets - two and a half
    MiB written to a one-MiB pack - and the next pack went wherever that figure said."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    # two conversations in one batch each, twelve groups over two devices at a one-MiB pack cap: a device's
    # second pack is opened when its first is full, and the line that says so reports the bytes the first one took
    server = stories_pool_server(dirs, str(tmp_path / "write.log"))
    server.cache_wt_tokens = 4096
    start_pool(server)
    try:
        for prompt in (" ".join(" ".join(_WORDS[i:] + _WORDS[:i]) for i in range(10)),
                       " ".join(" ".join(_WORDS[(3 + i) % len(_WORDS):] + _WORDS[:(3 + i) % len(_WORDS)]) for i in range(10))):
            server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        time.sleep(2.5)
        text = open(str(tmp_path / "write.log")).read()
    finally:
        server.stop()

    rotations = [m for m in (NEW_PACK.search(l) for l in text.splitlines()) if m and float(m.group(4)) > 0.0]

    assert rotations, f"precondition: no pack rotated with bytes already written: {log_lines(text, 'new pack')[-4:]}"

    for m in rotations:
        new_pack, reported = m.group(1), float(m.group(4))
        d = os.path.dirname(new_pack)
        # what the device held before this pack was opened: every pack of that model there except the new one
        held = sum(os.path.getsize(p) for p in glob.glob(os.path.join(d, "pkp-*.pack")) if p != new_pack)
        held /= 1024.0 * 1024.0

        assert abs(reported - held) < 0.01, \
            f"{reported:.3f} MiB said to be written to {d} before {os.path.basename(new_pack)} was opened, " \
            f"where its packs hold {held:.3f} MiB: the count is end offsets, not bytes"


def test_a_device_added_to_a_pool_starts_level_with_the_others(tmp_path):
    """Placement weighs what each device took this run. The packs a restart found were added to that figure, so a
    directory added to an existing pool took every new pack until it had caught up with the old directory's
    lifetime of bytes - the whole run on the new device, though the old one had room in its open packs."""
    dirs = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    for d in dirs:
        os.makedirs(d)

    # the pool as it was: one device, with a past - row packs past what the next run will write, the newest with
    # room left. Two windows a conversation, both different from every other conversation's
    server = pool_server([dirs[0]], str(tmp_path / "one.log"))
    start_pool(server)
    try:
        for i in range(24):
            a = " ".join(_WORDS[i % len(_WORDS):] + _WORDS[:i % len(_WORDS)])
            b = " ".join(_WORDS[(7 * i) % len(_WORDS):] + _WORDS[:(7 * i) % len(_WORDS)])
            server.make_request("POST", "/completion", data={"prompt": a + " " + b + f" Number {i}.", "cache_prompt": True})
        time.sleep(1.5)
    finally:
        server.stop()

    before = files_by_dir(dirs)
    assert [f for f in before[dirs[0]] if f.startswith("pkp-")], f"precondition: the first run wrote no row pack: {before}"
    row_bytes_before = sum(os.path.getsize(os.path.join(dirs[0], f)) for f in before[dirs[0]] if f.startswith("pkp-") and f.endswith(".pack"))
    # more than the next run writes as rows (fourteen groups of this model), so a restart that counts the past
    # against the old device sends the whole next run to the new one
    assert row_bytes_before > 14 * 53248, f"precondition: the old device's row packs hold too little: {row_bytes_before}"

    # the second device is added, and the run writes less than the old device's open packs have room for, in
    # windows nothing on disk names yet
    server = pool_server(dirs, str(tmp_path / "two.log"))
    start_pool(server)
    try:
        for word in ("anchor", "harbour", "seagull", "tide", "mooring", "pebble", "lantern", "skipper", "cargo", "wharf", "buoy", "canvas", "rigger", "keel"):
            server.make_request("POST", "/completion", data={
                "prompt": f"{word} " + "A red boat rocked at its mooring while the tide came in over the flat stones. " * 2,
                "cache_prompt": True})
        time.sleep(1.5)
        text = open(str(tmp_path / "two.log")).read()
    finally:
        server.stop()

    after = files_by_dir(dirs)

    def row_bytes(d: str) -> int:
        return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.startswith("pkp-") and f.endswith(".pack"))

    assert log_lines(text, "wrote through"), f"precondition: the second run wrote nothing through: {log_lines(text, 'L2:')[-4:]}"
    assert row_bytes(dirs[0]) > row_bytes_before, \
        f"the old device's past sent every pack of the run to the new device, though its own had room: d0's rows " \
        f"{row_bytes_before} -> {row_bytes(dirs[0])} bytes, d1's -> {row_bytes(dirs[1])}: {log_lines(text, 'new pack')[-3:]}"


def test_a_pack_whose_first_write_failed_is_not_a_sequence_number(tmp_path):
    """write_at removes the file of a pack whose first group did not land, but the pack stayed in the store and the
    next attempt asked for the next sequence number - so a disk that was full for a while left a pack name, and a
    slice of the placement figure, per attempt. The slot goes with its file: the next attempt opens the same name."""
    dirs = [str(tmp_path / "d0")]
    os.makedirs(dirs[0])

    os.chmod(dirs[0], 0o500)
    try:
        server = pool_server(dirs, str(tmp_path / "write.log"))
        start_pool(server)
        try:
            for prompt in PROMPTS[:3]:
                server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
                time.sleep(0.4)
            time.sleep(1.0)
            os.chmod(dirs[0], 0o700)    # the disk takes bytes again
            time.sleep(2.5)             # the device's wait runs out
            server.make_request("POST", "/completion", data={"prompt": PROMPTS[3], "cache_prompt": True})
            time.sleep(1.0)
            text = open(str(tmp_path / "write.log")).read()
            held = files_by_dir(dirs)[dirs[0]]
        finally:
            server.stop()
    finally:
        os.chmod(dirs[0], 0o700)

    made = [l.split("new pack ")[1].split(" ")[0] for l in log_lines(text, "new pack")]
    assert made, f"precondition: no pack was ever attempted: {log_lines(text, 'L2:')[-5:]}"

    names = sorted({os.path.basename(m).rsplit("-", 1)[-1] for m in made})
    assert len(names) == 1, \
        (f"the attempts minted one pack name each ({len(names)} of them) for a disk that could not take a byte: "
         f"{sorted(set(os.path.basename(m) for m in made))[:4]}. Each of those is a slot the placement weighs and "
         f"the budget counts")

    assert len([f for f in held if f.startswith("pkp-") and f.endswith(".pack")]) <= 1, \
        f"the failed attempts left pack files behind: {held}"


# what a restore asks the pool for, in the ladder's own words

def test_a_restore_needs_the_cells_its_prefill_needed(tmp_path):
    """A cached conversation coming back was priced at two cells per token on a hybrid or recurrent model - the
    rows a record names, plus a "non-row state" believed to hold a cell per position of its own. A prefill of the
    same tokens asks for one, so a conversation that fit the free cells was refused and prefilled: production,
    "107254 tokens do not fit and the pool cannot grow (540672 cells, 347232 held, 193440 free); it will be
    prefilled" - 193440 free against 107254 needed. The non-row half of a hybrid's state is fixed size per
    sequence, not per position, so the restore asks what the prefill asks.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    def serve(log: str) -> ServerProcess:
        sp = pool_server([cache_dir], log)
        sp.kv_unified = True      # the elastic pool only exists with a unified cache
        sp.pool_min_ctx = 4       # a floor far below the conversation: the growth is the ask
        return sp

    prompt = FOX * 9

    log_prefill = str(tmp_path / "prefill.log")
    server = serve(log_prefill)
    start_pool(server)
    try:
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        assert res.status_code == 200, res.body
        prefilled = res.body["timings"]
        time.sleep(1.5)           # a record lands when the conversation is released
        text_prefill = open(log_prefill).read()
    finally:
        server.stop()

    assert prefilled["prompt_n"] > 100, \
        f"the conversation is too short to be worth measuring ({prefilled['prompt_n']} tokens): {prefilled}"

    log_restore = str(tmp_path / "restore.log")
    server = serve(log_restore)
    start_pool(server)
    try:
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        assert res.status_code == 200, res.body
        restored = res.body["timings"]
        text_restore = open(log_restore).read()
    finally:
        server.stop()

    assert restored["cache_n"] > 0, \
        (f"the {prefilled['prompt_n']}-token conversation was prefilled again instead of restored: {restored}. "
         f"{log_lines(text_restore, 'pool', 'restored')[-6:]}")

    assert not log_lines(text_restore, "do not fit"), \
        f"the restore was refused for cells the prefill of the same tokens does without: " \
        f"{log_lines(text_restore, 'do not fit')[-3:]}"

    # the pool it starts with is the pool the prefill used, and the entry fits in it: a restore has no business
    # asking for a cell it does not need, and a grow it triggers resizes every device for it
    assert not log_lines(text_prefill, "more cells than the pool has free"), \
        (f"precondition: the prefill itself asked for more cells than the pool had: "
         f"{log_lines(text_prefill, 'more cells')[-3:]}")
    assert not log_lines(text_restore, "more cells than the pool has free"), \
        (f"restoring the {prefilled['prompt_n']}-token conversation asked for cells its prefill did not: "
         f"{log_lines(text_restore, 'more cells', 'cells (')[-4:]}")
    assert not [line for line in log_lines(text_restore, "cells (") if "coming back" in line], \
        (f"the pool was resized for a restore that fit as it was: "
         f"{log_lines(text_restore, 'coming back')[-3:]}")
