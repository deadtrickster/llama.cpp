import glob
import os
import re
import struct
import time

import pytest
from utils import *

# [cache-pack] Write-through by row groups (phase 4c of docs/cache-tier-plan.md).
#
# Whole-state write-through copies a conversation's entire KV at every boundary, so a conversation that shares
# its first 192 tokens with another one pays for those 192 tokens twice - and pays for them again at every
# boundary it crosses. Phase 1 measured 4.1x the state's own size in writes for a 231-token conversation, and
# phase 4's point is the number that matters: with --cache-group-tokens the rows go into append-only packs
# keyed by (model, window, hash of the bytes), so the second conversation writes only the windows that
# actually differ.
#
# These tests read the cache directory, not the response body: the property is "how many bytes moved", and the
# answer is a file size. The model is the tiny qwen4exp dummy under .test-models (recurrent GDN + QSA + MoE,
# 18 MB), CPU only, so the recurrent half of the state is part of the picture too - a group carries rows, and
# what a span does not carry travels in the record.
#
# Restoring a grouped record is 4d: the record's payload is the state a span cannot carry, its rows are fetched
# from the packs by (position window, hash) and installed as spans, and a conversation's tip record carries the
# rows past the last whole window itself (v6) so a release never writes a whole state over rows the packs hold.
# test_grouped_server_restores_from_row_groups is the end-to-end claim: a second server process, pointed at the
# same directory, answers both conversations from the groups with nothing new written.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32
N_BATCH = 32

# small enough that a conversation's own state is most of the RAM tier, big enough that the entry is not
# refused outright (see test_cache_writethrough.py for the same trade-off)
RAM_MIB = 2

# the prefix two conversations share, and the tails where they part company
FOX_SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
OWL_SENTENCE = "A grey owl watched from the barn roof as the last light went out of the sky. "
BOAT_SENTENCE = "A red boat rocked at its mooring while the tide came in over the flat stones. "

SHARED = FOX_SENTENCE * 8
TAIL_A = OWL_SENTENCE * 2
TAIL_B = BOAT_SENTENCE * 2

PROMPT_A = SHARED + TAIL_A
PROMPT_B = SHARED + TAIL_B

PACK_PREFIX = "pkp-"
GROUPS_NEW = re.compile(r"row groups new")
WROTE = re.compile(r"L2: wrote through\s+(\d+) tokens")
# the submit line, logged on the server thread when the snapshot is handed over - the completion line above is
# the reaper's and can land after the reply, so a test about *when* something was written reads this one
SUBMITTED = re.compile(r"wrote through\s+(\d+) tokens \([0-9.]+ MiB\) to the disk cache")
SPILL_LEN = re.compile(r"l2p-.+-([0-9]+)-[0-9a-f]{16}\.spill")
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")
GROUPED_MISS = re.compile(r"recorded as row groups")
GROUPED_ON_DISK = re.compile(r"name row groups")


def dir_bytes(cache_dir: str, prefix: str) -> int:
    """what the store of this prefix holds, in bytes - the honest measure of a write: the file, not a log
    line about it. packs are sparse only after 4d's reclaim, so an apparent size is the payload here"""
    total = 0
    for path in glob.glob(os.path.join(cache_dir, prefix + "*")):
        total += os.path.getsize(path)
    return total


def make_server(cache_dir: str, log: str, *, group_tokens: int | None,
                wt_tokens: int | None = WT_TOKENS, port: int | None = None,
                reap_seconds: int | None = None, cache_disk: int = 256,
                model: str | None = None, alias: str = "qwen4exp",
                extra_env: dict | None = None) -> ServerProcess:
    model = MODEL if model is None else model
    if not os.path.exists(model):
        pytest.skip(f"test model not available: {model}")

    sp = ServerProcess()
    sp.model_file = model
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = alias
    sp.offline = True
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 512
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_disk = cache_disk
    sp.cache_reap_seconds = reap_seconds
    sp.cache_wt_tokens = wt_tokens
    sp.cache_group_tokens = group_tokens
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if extra_env:
        sp.env.update(extra_env)
    if port is not None:
        sp.server_port = port
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def log_lines(text: str, *needles: str) -> list[str]:
    """the lines a verdict rests on, for the assertion message"""
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def settle_bytes(cache_dir: str, prefix: str, quiet_s: float = 0.6, timeout_s: float = 20.0) -> int:
    """the size of the store once the writer has stopped moving.

    a snapshot is handed to the L2 thread and the reply goes out first, so reading the directory straight after
    the response races the write. Measured: this test passed on its own and failed inside the loaded regression
    run, where A's last snapshot had not landed yet and its pack looked half-written. A quiet window is the
    honest condition - the writes themselves measured 2-9 ms here, so half a second of no change is not a slow
    write, it is a finished one"""
    deadline = time.time() + timeout_s
    prev = dir_bytes(cache_dir, prefix)
    quiet_until = time.time() + quiet_s
    while time.time() < deadline:
        time.sleep(0.05)
        cur = dir_bytes(cache_dir, prefix)
        if cur != prev:
            prev = cur
            quiet_until = time.time() + quiet_s
        elif time.time() >= quiet_until:
            return cur
    return prev


def record_versions(cache_dir: str) -> dict:
    """the format version of every record in the cache directory: magic, version, then the header. A v4 record is
    a whole state, a v5 names its rows in the packs, a v6 names them and carries the rows past the last whole
    window. The file says which it is, which is a better answer than a log line about it"""
    out = {}
    for path in glob.glob(os.path.join(cache_dir, "l2p-*")):
        with open(path, "rb") as f:
            head = f.read(8)
        if len(head) == 8:
            out[os.path.basename(path)] = struct.unpack("<II", head)[1]
    return out


def test_groups_land_in_a_pack_during_prefill(tmp_path):
    """A prefill with --cache-group-tokens set puts the rows in a pack file beside the spill files, and says
    so on the log. Without the flag no pack file exists at all - that is the before-state of this test, and
    the reason it is written as a file check rather than a log check."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
    server.start()
    body = complete(server, PROMPT_A)
    text = read_log(log)
    server.stop()

    timings = body["timings"]
    assert timings["cache_n"] == 0, "precondition: a cold server had to process the whole prompt"

    packs = glob.glob(os.path.join(cache_dir, PACK_PREFIX + "*"))
    assert packs, \
        f"no pack file in {cache_dir} after a {timings['prompt_n']}-token prefill with " \
        f"--cache-group-tokens {GROUP_TOKENS}; the rows went somewhere else"
    assert dir_bytes(cache_dir, PACK_PREFIX) > 0, "the pack file is empty: nothing was written to it"

    lines = log_lines(text, "row groups new")
    assert lines, f"no log line naming the groups the snapshots wrote; log has: {log_lines(text, 'L2:')[-6:]}"

    # the windows are whole: a snapshot names floor(n / group) of them, and the log says how many were new
    n_written = [int(n) for n in WROTE.findall(text)]
    assert n_written, f"no 'wrote through' line at all: {log_lines(text, 'L2:')[-6:]}"
    assert max(n_written) >= GROUP_TOKENS, \
        f"the snapshots covered {n_written} tokens, less than one group of {GROUP_TOKENS}"


def test_shared_prefix_grows_the_pack_by_the_divergent_part_only(tmp_path):
    """The point of the whole phase. Two conversations that share a prefix: with row groups the second one
    writes the windows where they differ and nothing else, because the shared windows hash to what the store
    already holds. With the flag off - what this branch did before phase 4, and what it still does when the
    flag is 0 - the second conversation copies its whole state again at every boundary.

    Both runs happen here so the assertion is a ratio and not a constant: the box, the model and the batch
    size are the same on both sides of it."""
    on_dir = str(tmp_path / "groups-on")
    off_dir = str(tmp_path / "groups-off")
    os.makedirs(on_dir)
    os.makedirs(off_dir)

    # --- groups on
    on_log = str(tmp_path / "on.log")
    server = make_server(on_dir, on_log, group_tokens=GROUP_TOKENS)
    server.start()
    body_a_on = complete(server, PROMPT_A)
    pack_after_a = settle_bytes(on_dir, PACK_PREFIX)
    body_b_on = complete(server, PROMPT_B)
    pack_after_b = settle_bytes(on_dir, PACK_PREFIX)
    on_text = read_log(on_log)
    server.stop()

    assert pack_after_a > 0, f"conversation A wrote no rows to the pack: {log_lines(on_text, 'L2:')[-8:]}"

    growth = pack_after_b - pack_after_a
    assert growth > 0, \
        f"the pack did not grow at all for a conversation with a different tail " \
        f"({pack_after_a} -> {pack_after_b}): the divergent rows were never written"
    assert growth < pack_after_a, \
        f"the second conversation grew the pack by {growth} bytes over A's {pack_after_a}: it rewrote " \
        f"everything rather than the windows where the two differ"

    # --- groups off: the same two conversations, the same server config
    off_log = str(tmp_path / "off.log")
    server = make_server(off_dir, off_log, group_tokens=0)
    server.start()
    body_a_off = complete(server, PROMPT_A)
    settle_bytes(off_dir, "l2p-")
    complete(server, PROMPT_B)
    settle_bytes(off_dir, "l2p-")
    off_text = read_log(off_log)
    server.stop()

    assert dir_bytes(off_dir, PACK_PREFIX) == 0, \
        "--cache-group-tokens 0 wrote a pack file; the flag is not inert"

    # the yardstick is B's whole-state record, not the directory's growth: the whole-state path erases each
    # snapshot as the next one supersedes it (release_superseded), so the directory's delta depends on whether
    # the erase happened before or after the measurement. Measured: the same test read +0.9 MiB on one run and
    # -1.0 MiB on another. The tip record is what B costs in that form, and the intermediate snapshots it wrote
    # on the way only make the comparison kinder to the group path
    whole_tip = max((os.path.getsize(p) for p in glob.glob(os.path.join(off_dir, "l2p-*"))), default=0)
    assert whole_tip > 0, \
        f"the whole-state path wrote nothing for conversation B: {log_lines(off_text, 'L2:')[-8:]}"

    # the number phase 4 exists for. a shared prefix of most of the prompt means the group path should cost a
    # small fraction of what copying the whole state again costs
    assert growth * 3 < whole_tip, \
        f"groups wrote {growth} bytes for the divergent tail where whole-state write-through wrote " \
        f"{whole_tip} for the same conversation: expected the group path to cost less than a third of it"

    # and the answers are the same either way: content-addressing rows must not change what the model says
    assert body_a_on["content"] == body_a_off["content"], \
        f"groups changed the answer: {body_a_on['content']!r} != {body_a_off['content']!r}"


def test_grouped_server_restores_from_row_groups(tmp_path):
    """4d: a second server process, pointed at the same cache directory, answers both conversations from the row
    groups - and writes nothing new doing it.

    This is the claim the phase exists for. A conversation's tip record names its groups and carries the rows past
    the last whole window, so a release does not fall back to a whole-state copy; the shorter records the same
    conversation left behind are superseded and dropped, and their groups stay alive because the tip names them.
    After a restart the only thing left to restore from is a grouped record, so if the groups or the tail are
    wrong, the answer is wrong too - which is what the two bodies below check, at temperature 0.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log1 = str(tmp_path / "server1.log")

    server = make_server(cache_dir, log1, group_tokens=GROUP_TOKENS)
    server.start()
    first_a = complete(server, PROMPT_A)
    first_b = complete(server, PROMPT_B)
    server.stop()

    packs_after_run1 = settle_bytes(cache_dir, PACK_PREFIX)
    assert packs_after_run1 > 0, "the first run wrote no pack at all"

    # what a release leaves behind is the claim: the conversation's tip record names its groups (v5, or v6 when
    # the tip is past the last whole window) and no whole-state copy of rows the packs already hold
    versions1 = record_versions(cache_dir)
    whole1 = {name: v for name, v in versions1.items() if v < 5}
    assert not whole1, \
        f"the first run's releases wrote whole-state records over grouped rows: {whole1}" \
        f" (versions seen: {sorted(set(versions1.values()))})"

    # same directory, new process: the records left behind are grouped, and so is everything that comes back
    log2 = str(tmp_path / "server2.log")
    server = make_server(cache_dir, log2, group_tokens=GROUP_TOKENS)
    server.start()
    second_a = complete(server, PROMPT_A)
    second_b = complete(server, PROMPT_B)
    text = read_log(log2)
    server.stop()

    assert second_a["content"] == first_a["content"], \
        f"A changed after a restart from its groups: {second_a['content']!r} != {first_a['content']!r}"
    assert second_b["content"] == first_b["content"], \
        f"B changed after a restart from its groups: {second_b['content']!r} != {first_b['content']!r}"

    # the restores came from groups: the line names the group count and the bytes of rows it fetched
    row_group_restores = [line for line in log_lines(text, "L2: restored") if "row group" in line]

    assert len(row_group_restores) >= 2, \
        f"neither conversation came back from row groups: {log_lines(text, 'L2:')[-12:]}"

    # and nothing on disk is a whole state any more: a release whose rows are in the packs writes a record that
    # names them, so a v4 file here would mean the tip fell back to copying every row the packs already hold
    versions = record_versions(cache_dir)
    whole_state = {name: v for name, v in versions.items() if v < 5}
    assert not whole_state, \
        f"whole-state records were written where the rows are in the packs: {whole_state}" \
        f" (versions seen: {sorted(set(versions.values()))})"

    # the request really was served from the cached prefix and not recomputed
    assert second_a["timings"]["cache_n"] > 0, f"A prefilled everything after a grouped restore: {second_a['timings']}"
    assert second_b["timings"]["cache_n"] > 0, f"B prefilled everything after a grouped restore: {second_b['timings']}"

    # nothing new to write: the records name groups this run already had, and the cursor says the conversations
    # are on disk in full, so the second server's releases write no rows and no new groups
    assert settle_bytes(cache_dir, PACK_PREFIX) == packs_after_run1, \
        "the second run wrote rows the first one had not"
    new_rows = [line for line in log_lines(text, "row groups new") if not re.search(r"\b0 of \d+ row groups new", line)]
    assert not new_rows, f"the second run wrote row groups that were already in the packs: {new_rows}"


def test_damaged_pack_prefills_instead_of_answering_wrong(tmp_path):
    """A pack whose bytes are gone is a miss, not a wrong answer and not a crash.

    The record's header still names the groups and the journal still indexes them, so the failure surfaces at the
    read - after install_groups() has emptied the seat's sequence. That ordering is the whole test: a restore that
    gives up must tell the caller the seat's prompt is no longer backed by anything, or the next request lands on
    an empty sequence with a seat that believes it holds a conversation (measured as an abort in pre_decode:
    n_past = 134, slot.prompt.tokens.size() = 169, pos_min = -1).

    Two requests, in this order, because the seat has to be holding something for the lie to matter: the first
    fails its restore and prefills, the second fails its restore against a seat that has a prompt.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log1 = str(tmp_path / "server1.log")

    server = make_server(cache_dir, log1, group_tokens=GROUP_TOKENS)
    server.start()
    first_a = complete(server, PROMPT_A)
    first_b = complete(server, PROMPT_B)
    server.stop()

    assert dir_bytes(cache_dir, PACK_PREFIX) > 0, "nothing to damage: the first run wrote no pack"

    # damage the payloads, leaving the journals and the records alone: the groups are still "there" as far as the
    # index knows, and the bytes are not
    for path in glob.glob(os.path.join(cache_dir, PACK_PREFIX + "*.pack")):
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) // 2)

    log2 = str(tmp_path / "server2.log")
    server = make_server(cache_dir, log2, group_tokens=GROUP_TOKENS)
    server.start()
    try:
        second_a = complete(server, PROMPT_A)
        second_b = complete(server, PROMPT_B)
        text = read_log(log2)
    finally:
        server.stop()

    assert second_a["content"] == first_a["content"], \
        f"a damaged pack changed A's answer: {second_a['content']!r} != {first_a['content']!r}"
    assert second_b["content"] == first_b["content"], \
        f"a damaged pack changed B's answer: {second_b['content']!r} != {first_b['content']!r}"

    # and it was a real prefill, not a restore of rows that hashed to something else
    assert second_a["timings"]["cache_n"] == 0, f"A claims it reused a pack it could not read: {second_a['timings']}"
    assert second_b["timings"]["cache_n"] == 0, f"B claims it reused a pack it could not read: {second_b['timings']}"

    failed = log_lines(text, "cannot restore", "the prompt will be processed in full")
    assert failed, f"the damaged pack produced no refusal on the log: {log_lines(text, 'L2:')[-10:]}"


def pack_bytes(cache_dir: str, allocated: bool = False) -> int:
    """what the pack files hold: the size they claim, or - with `allocated` - the blocks the filesystem gives
    them (st_blocks). A punched range keeps the file's apparent size and returns its blocks, so the second
    number is the one that says whether a reclaim landed. Measured here, a pack of 266,240 bytes held 266,240
    blocks-worth before any punch and less after: no pre-existing sparseness to mistake for one"""
    total = 0
    for path in glob.glob(os.path.join(cache_dir, PACK_PREFIX + "*.pack")):
        st = os.stat(path)
        total += st.st_blocks * 512 if allocated else st.st_size
    return total


def test_a_reaped_conversation_gives_its_row_groups_back(tmp_path):
    """A conversation that ages out of the disk tier takes its rows with it: the pack gives the space back.

    Hole punching is the only way a pack returns anything, and the disk budget was the only thing that asked for
    a punch. With the default (`--cache-disk 0`, no budget) an entry that aged out left its windows in the pack
    for the life of the directory: measured on the tree before this change, the log said "0.048 MiB
    reclaimable" and then never said anything about it again, and the file held every byte.

    The reclaim must not mistake a group that is mid-write for a dead one - both sit at zero references - so it
    takes a punch only on a group a record named and then lost. That is what this test pins from the other
    side: a group that a record really did name is punched, its neighbours are not, and the conversations whose
    rows are left still answer as themselves."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    log = str(tmp_path / "server.log")
    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS, reap_seconds=1, cache_disk=0)
    server.start()
    try:
        answer_a = complete(server, PROMPT_A)
        answer_b = complete(server, PROMPT_B)

        settle_bytes(cache_dir, PACK_PREFIX)
        claimed = pack_bytes(cache_dir)
        held    = pack_bytes(cache_dir, allocated=True)
        assert claimed > 0, f"no pack to reclaim from: {log_lines(read_log(log), 'L2:')[-10:]}"
        assert held >= claimed, \
            f"the pack was already sparse before any punch ({held} held of {claimed} claimed): the test would " \
            "pass on a filesystem that does not report allocation"

        # the reap runs in the scheduler's own pass, so the server needs work to do before it looks
        time.sleep(2.0)
        complete(server, SHARED + "Three white goats climbed the rocky path above the village as the bells rang. ")

        deadline = time.time() + 20.0
        while time.time() < deadline and pack_bytes(cache_dir, allocated=True) > held - 4096:
            time.sleep(0.2)

        text = read_log(log)
        now  = pack_bytes(cache_dir, allocated=True)

        assert now <= held - 4096, \
            f"the pack still holds {now} of the {held} bytes it held before the reap: nothing was punched " \
            f"({log_lines(text, 'reap', 'punch', 'reclaimable')[-6:]})"
        assert log_lines(text, "punched"), \
            f"space came back with no line saying so: {log_lines(text, 'L2:')[-10:]}"

        # the file keeps its apparent size - the offsets of the groups that stay are their own, and a reader
        # that looked one up must still find it where the journal says
        assert pack_bytes(cache_dir) >= claimed, \
            f"the punch shrank the file itself ({claimed} -> {pack_bytes(cache_dir)}): the offsets the records " \
            "name are now somebody else's bytes"

        # and what is left still reads as the conversation it belongs to
        assert complete(server, PROMPT_B)["content"] == answer_b["content"], \
            "a conversation whose rows were not punched answered differently after a punch"

        # the conversation whose window was punched is a miss, not a wrong answer: it still says the same thing,
        # because the record's own non-row state and the groups that survived are enough to serve it - and if a
        # punch had clipped a neighbour, this is where it would show
        assert complete(server, PROMPT_A)["content"] == answer_a["content"], \
            "a conversation whose group was punched answered differently: the punch took more than it owned"
    finally:
        server.stop()


# a window small enough that this model's 256-token context holds two of them. the shipped default is 256
# tokens, which is a production-scale choice the dummy cannot exercise: at 256 tokens the whole conversation is
# one window and there is nothing for the boundary to be measured against
TEST_WINDOW = 64
BOUNDARY = re.compile(r"write-through boundary set to (\d+) tokens")


def test_the_default_server_writes_through_at_a_boundary_it_prices(tmp_path):
    """4e: with `--cache-wt-tokens` left at its default (-1, auto), a prefill writes through - in the grouped
    form, at a boundary chosen from what a snapshot costs this model.

    Auto is the measured default and not a number chosen in a header: a snapshot writes its rows once and
    rewrites its non-row state at every boundary, so the distance worth taking is where the rows are twice the
    record's own bytes. Measured on this model at a 32-token window, one snapshot per group costs 3.9x the
    state and one per 128 tokens costs 1.0x - no constant is right for both, and the production shape (a
    112 MiB recurrent state, 24 KiB of rows per token) is a third shape again. The price is computed per model,
    from the bytes the first snapshot is about to write.

    Auto is grouped-only. A model whose state cannot be grouped keeps the old behaviour - which is what keeps
    the default from switching on the whole-state snapshot phase 1 measured at 12.7x.

    Before this change the flag's default was 0 (off) and this test's cache directory stayed empty.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=TEST_WINDOW, wt_tokens=None)
    server.start()
    try:
        answer = complete(server, PROMPT_A)
        settle_bytes(cache_dir, PACK_PREFIX)
        text = read_log(log)

        assert dir_bytes(cache_dir, PACK_PREFIX) > 0, \
            f"a default server wrote no rows to a pack: {log_lines(text, 'L2:')[-10:]}"

        versions = record_versions(cache_dir)
        assert versions, f"a default server wrote no record at all: {log_lines(text, 'L2:')[-10:]}"
        whole = {name: v for name, v in versions.items() if v < 5}
        assert not whole, \
            f"the default wrote whole-state records ({whole}); auto is grouped-only and must not fall back " \
            f"to the 12.7x form"

        priced = BOUNDARY.search(text)
        assert priced, \
            f"the boundary was never priced: {log_lines(text, 'write-through', 'boundary')[-6:]}"
        boundary = int(priced.group(1))
        assert boundary >= TEST_WINDOW and boundary % TEST_WINDOW == 0, \
            f"the priced boundary is {boundary} tokens, not a multiple of the {TEST_WINDOW}-token window it " \
            "writes: a snapshot between windows would name rows the record cannot"

        # and the conversation is served from what it wrote, unchanged: a default that writes is only safe if
        # the write is readable by the same server and by the next one
        assert complete(server, PROMPT_A)["content"] == answer["content"], \
            "a conversation re-asked in the same server answered differently once write-through was on"
    finally:
        server.stop()


def test_a_boundary_shorter_than_the_window_lands_on_the_window(tmp_path):
    """What `--cache-wt-tokens` means once row groups are on: a snapshot names whole groups, so the shortest
    boundary that exists is one group, and a tighter number takes effect at the group.

    This is the interaction the new `--cache-group-tokens 256` default makes load-bearing: a server that asks
    for a snapshot every 32 tokens and leaves the window at its default gets one every 256, not every 32. The
    help text says so; this says so where a build would otherwise quietly disagree. The whole-state form keeps
    the tight boundary (unit/test_cache_writethrough.py, which pins `--cache-group-tokens 0`).

    Documents rather than fails-before: this is what the grouped path has done since 4b.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=TEST_WINDOW, wt_tokens=WT_TOKENS)
    assert WT_TOKENS < TEST_WINDOW, "the point of the test is a boundary inside one window"
    server.start()
    try:
        body = complete(server, PROMPT_A)
        n_prompt = body["timings"]["prompt_n"]
        settle_bytes(cache_dir, "l2p-")
        text = read_log(log)

        # the snapshots the request took, read from the submit line: that one is logged on the server thread as
        # the decision is made, while the completion line is the reaper's and lands whenever the pool is next
        # touched - which can be after the reply, or not at all if the server goes quiet (measured: two submits,
        # one completion, and the record files on disk for both)
        snaps = [int(n) for n in SUBMITTED.findall(text)]
        assert len(snaps) >= 2, f"expected snapshots inside the request, got {snaps} over {n_prompt} tokens"
        off_grid = [n for n in snaps if n % TEST_WINDOW]
        assert not off_grid, \
            f"snapshots at {off_grid} tokens name rows outside a {TEST_WINDOW}-token window: {snaps}"

        # and the tight number still means the request is written as it goes: at the coarsest grid it can be
        # written on, which is one window in
        assert snaps[0] <= 2 * TEST_WINDOW, \
            f"the first snapshot was {snaps[0]} tokens in, more than a window's worth of waiting: {snaps}"

        # what is on disk is a grouped record at the whole windows the prompt holds. the rows past the last
        # window stay in RAM - the release save is what carries them, and that claim is
        # test_grouped_server_restores_from_row_groups' - and nothing here is a whole state, which would copy
        # back every row the packs already hold
        windowed = (n_prompt // TEST_WINDOW) * TEST_WINDOW
        lengths = sorted(int(m.group(1)) for m in (SPILL_LEN.search(p) for p in glob.glob(
            os.path.join(cache_dir, "l2p-*"))) if m)
        assert windowed in lengths, \
            f"no record at the {windowed} whole windows the prompt holds: {lengths} of {n_prompt} tokens"

        versions = record_versions(cache_dir)
        whole = {name: v for name, v in versions.items() if v < 5}
        assert not whole, \
            f"a grouped server wrote a whole-state record ({whole}); a snapshot is supposed to name its rows " \
            f"in the packs, not copy them"
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# The read path on a model whose state is only rows: a dense transformer has no context checkpoints, so its
# records carry no checkpoint states, and a restore that reads short answers differently instead of refusing.

DENSE_REPO_DIR = "models--ggml-org-dev--test-model-stories260K"
DENSE_ALIAS = "tinyllama-2"
DENSE_WINDOW = 32

# measured: 232 prompt tokens, a tip of 235 (three generated), so a record of 32-token windows names 7 of them
# and carries 11 rows of tail
DENSE_PROMPT = FOX_SENTENCE * 3 + OWL_SENTENCE * 2
DENSE_TURN = DENSE_PROMPT + "Three white goats climbed the rocky path above the village as the bells rang. "


def dense_model_file() -> str | None:
    """the suite's cached copy of the dense preset, or None. With --offline an uncached --hf-repo is a server that
    dies at load, which reads as a regression when it is the box"""
    cache = os.environ.get("LLAMA_CACHE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "tmp")
    hits = sorted(glob.glob(os.path.join(cache, DENSE_REPO_DIR, "snapshots", "*", "*.gguf")))
    return hits[0] if hits else None


def record_sections(path: str) -> dict:
    """[cache-index] a record's own shape: its version, the checkpoint states its header names, and the length of
    every payload block. Only the version says whether the tail block is there. The walk must end exactly at the
    end of the file, which is what makes it the writer's layout rather than a plausible one."""
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        assert magic == 0x4C325350, f"{path}: not an L2 record (magic {magic:#x}, expected 0x4C325350 'L2SP')"
        assert version >= 4, f"{path}: version {version} predates the checkpoint block this walk needs"
        (header_bytes,) = struct.unpack("<Q", f.read(8))
        hdr = f.read(header_bytes)
        body = f.read()

    off = 8 + struct.unpack("<Q", hdr[:8])[0]          # the packed tokens
    (n_ckpt,) = struct.unpack("<I", hdr[off:off + 4])
    off += 4
    states = []
    for _ in range(n_ckpt):
        off += 8 + 4 + 4 + 4                          # n_tokens, id_task, pos_min, pos_max
        states.append(struct.unpack("<Q", hdr[off:off + 8])[0])
        off += 8

    if version >= 7:
        # each section carries its own length and checksum, so the payload cannot be walked without the manifest -
        # and the manifest is the last thing written, found from the end of the file by its trailer
        (manifest_len, trailer_magic) = struct.unpack("<QI", body[-12:])
        assert trailer_magic == 0x4C325452, \
            f"{path}: trailer {trailer_magic:#x}, expected 0x4C325452 'L2TR' - the write did not finish"
        man = body[-12 - manifest_len:-12]
        (man_magic, _, n_sec) = struct.unpack("<III", man[:12])
        assert man_magic == 0x4C324D46, f"{path}: manifest magic {man_magic:#x}, expected 0x4C324D46 'L2MF'"
        names = {1: "main", 2: "drft", 3: "ckpt", 4: "tail"}
        blocks, payloads, pos = {}, {}, 0
        for i in range(n_sec):
            sid, offset, blen, _crc = struct.unpack("<IQQQ", man[12 + 28 * i:40 + 28 * i])
            blocks[names[sid]] = blen
            payloads[names[sid]] = offset + 8          # the manifest's offset names the length field
            pos += 8 + blen + 8                        # length, bytes, checksum
        assert pos + manifest_len + 12 == len(body), \
            f"{path}: the section walk ended at {pos} + manifest {manifest_len} + trailer of a " \
            f"{len(body)}-byte payload - the reader and the writer disagree about version {version}"
        return {"version": version, "states": states, "blocks": blocks, "payloads": payloads,
                "manifest": manifest_len}

    names = ["main", "drft", "ckpt"] + (["tail"] if version >= 6 else [])
    blocks, pos = {}, 0
    for name in names:
        (n,) = struct.unpack("<Q", body[pos:pos + 8])
        pos += 8 + n
        blocks[name] = n

    assert pos == len(body), \
        f"{path}: the block walk ended at {pos} of a {len(body)}-byte payload - the reader and the writer " \
        f"disagree about the layout (version {version})"

    return {"version": version, "states": states, "blocks": blocks}


def test_a_grouped_record_with_no_checkpoint_states_still_restores_its_tail(tmp_path):
    """[cache-index] A record with no checkpoint states still has a checkpoint block, and a v6 read back must hand
    over the rows past the last whole window. A dense transformer writes that shape with the shipped defaults, and
    answers a restored turn wrongly (here: HTTP 500) rather than refusing the reuse the way a hybrid does.

    The record is written when the next conversation takes the seat - cache_idle_slots is what saves a tip. The
    shutdown flush does the same, and the harness's 5-second stop() kills that one often enough to test on.
    """
    model = dense_model_file()
    if model is None:
        pytest.skip(f"{DENSE_REPO_DIR} is not in the test cache; run the suite once without LLAMA_TESTS_SKIP_LOAD_ALL")

    cold_dir = str(tmp_path / "cold")
    warm_dir = str(tmp_path / "warm")
    os.makedirs(cold_dir)
    os.makedirs(warm_dir)

    # what the turn answers with nothing cached: a miss has to look like this, and so does a full restore. the
    # first request also measures the conversation, which is what tells the last assertion how far a reuse that
    # got its tail rows back has to reach
    server = make_server(cold_dir, str(tmp_path / "cold.log"), group_tokens=DENSE_WINDOW,
                         model=model, alias=DENSE_ALIAS)
    server.start()
    try:
        shared = complete(server, DENSE_PROMPT)["timings"]["prompt_n"]
        cold = complete(server, DENSE_TURN)
    finally:
        server.stop()

    log1 = str(tmp_path / "warm1.log")
    server = make_server(warm_dir, log1, group_tokens=DENSE_WINDOW, model=model, alias=DENSE_ALIAS)
    server.start()
    try:
        complete(server, DENSE_PROMPT)
        # the conversation that gets the tip record is saved when something else takes the seat, not when its own
        # reply finishes. too short to write a record of its own, so the store holds one conversation's records
        complete(server, BOAT_SENTENCE, n_predict=2)
        settle_bytes(warm_dir, "l2p-")
    finally:
        server.stop()

    recs = {path: record_sections(path) for path in sorted(glob.glob(os.path.join(warm_dir, "l2p-*")))}
    assert recs, f"the conversation left no record in {warm_dir}"

    # the conversation's own record is the longest one in the store: what else is there are its whole-window
    # prefixes and the short conversation that took the seat afterwards. the name carries the token count
    tip = max(recs, key=lambda path: int(os.path.basename(path).split("-")[-2]))
    rec = recs[tip]

    # the preconditions: the bug needs this shape, and a record with checkpoint states would test nothing
    assert rec["version"] >= 6, \
        f"{os.path.basename(tip)} is a v{rec['version']} record, and rows past the last whole window only " \
        f"exist from v6 on: {rec['blocks']}"
    assert rec["blocks"]["tail"] > 0, \
        f"the record has no tail block to lose: {rec['blocks']}"
    assert not any(rec["states"]), \
        f"this record carries checkpoint states ({rec['states']}), which is the shape that hides the bug: {rec}"

    # the whole-window records of the same conversation stay on disk until a reap takes them, and a load took the
    # whole-window one rather than the longer record that has to be cut (measured: 224 of 235) - which answers
    # right without reading a single tail row. the tip record alone is what a conversation looks like once its
    # intermediates are gone, and the only shape where the tail is the difference between a reuse and a prefill
    for path in recs:
        if path != tip:
            os.remove(path)

    log2 = str(tmp_path / "warm2.log")
    server = make_server(warm_dir, log2, group_tokens=DENSE_WINDOW, model=model, alias=DENSE_ALIAS)
    server.start()
    try:
        warm = complete(server, DENSE_TURN)
        text = read_log(log2)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "Invalid")
    assert warm["content"] == cold["content"], \
        f"the turn past a restored tip answers something else than the same turn with an empty cache: " \
        f"{warm['content']!r} != {cold['content']!r}\n" + "\n".join(evidence[-12:])

    # the tail itself, and the reason it is not enough to answer right: the whole windows below the divergence are
    # a shorter entry that restores cleanly, so a reuse that stopped at the last boundary looks like a correct
    # answer with one whole window of the conversation re-processed. past that boundary is the tail
    last_window = (shared // DENSE_WINDOW) * DENSE_WINDOW
    assert warm["timings"]["cache_n"] > last_window, \
        f"the reuse reached {warm['timings']['cache_n']} tokens, no further than the last whole window " \
        f"({last_window} of the {shared} shared tokens) - the record's rows past it did not come back: " \
        f"{warm['timings']}\n" + "\n".join(evidence[-12:])

    assert log_lines(text, "tail rows"), \
        f"nothing says the record's tail block was installed: " + "\n".join(evidence[-12:])


def test_a_v7_record_with_one_wrong_byte_is_a_refusal(tmp_path):
    """[cache-index] A record of exactly the right length with one wrong byte inside it is refused.

    A file that lost its tail is caught by its length, and that case is covered for the whole-state form in
    unit/test_cache_restore.py. What a length cannot see is a section whose bytes are simply not what was
    written: a page the driver handed back different, a write that landed in the wrong place. Such a record is
    complete in every way its header can say - the manifest parses, every section is the length the manifest
    names - and only a checksum over the bytes themselves stands between that and installing a state that
    belongs to no conversation.

    Every record in the directory is damaged, not only the tip's: a conversation leaves whole-window prefixes
    behind as well, and a test that leaves one of them readable proves nothing about the record it broke.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log1 = str(tmp_path / "server1.log")

    server = make_server(cache_dir, log1, group_tokens=GROUP_TOKENS)
    server.start()
    first_a = complete(server, PROMPT_A)
    complete(server, PROMPT_B)          # takes the seat: cache_idle_slots is what writes A's tip record
    server.stop()

    recs = {path: record_sections(path) for path in glob.glob(os.path.join(cache_dir, "l2p-*"))}
    assert recs, "the run left no record to damage"
    not_v7 = {os.path.basename(p): r["version"] for p, r in recs.items() if r["version"] != 7}
    assert not not_v7, f"these grouped records are not v7, so the checksum they are tested by is not there: {not_v7}"

    for path, rec in recs.items():
        # the middle of the section with the most bytes: inside payload, not in a length field, and not in a
        # section this record does not carry at all
        name = max(rec["blocks"], key=lambda k: rec["blocks"][k])
        off = rec["payloads"][name] + rec["blocks"][name] // 2
        before = os.path.getsize(path)
        with open(path, "r+b") as f:
            f.seek(off)
            byte = f.read(1)
            f.seek(off)
            f.write(bytes([byte[0] ^ 0xFF]))
        assert os.path.getsize(path) == before, \
            f"flipping a byte at {off} of {os.path.basename(path)} changed its length: the test is about a " \
            f"record that is the right length and says the wrong thing"

    log2 = str(tmp_path / "server2.log")
    server = make_server(cache_dir, log2, group_tokens=GROUP_TOKENS)
    server.start()
    try:
        second = complete(server, PROMPT_A)
        text = read_log(log2)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:")
    refused = [line for line in evidence if "does not match its checksum" in line]
    assert refused, \
        f"every record in {cache_dir} carries a byte that is not what its checksum says, and nothing refused " \
        f"them:\n" + "\n".join(evidence[-12:])
    assert not RESTORED.search(text), \
        f"a record with one wrong byte was installed anyway:\n" + "\n".join(evidence[-12:])
    assert second["timings"]["cache_n"] == 0, \
        f"the turn reused {second['timings']['cache_n']} tokens of records that do not verify: " \
        f"{second['timings']}\n" + "\n".join(evidence[-12:])

    # a refusal is a prefill, not an error: the same turn against an empty cache is what the answer has to match
    empty_dir = str(tmp_path / "empty")
    os.makedirs(empty_dir)
    server = make_server(empty_dir, str(tmp_path / "server_empty.log"), group_tokens=GROUP_TOKENS)
    server.start()
    try:
        cold = complete(server, PROMPT_A)
    finally:
        server.stop()

    assert second["content"] == cold["content"] == first_a["content"], \
        f"the turn that refused the corrupt records answers something else than the same turn with an empty " \
        f"cache: refused {second['content']!r}, cold {cold['content']!r}, original {first_a['content']!r}"


def test_a_v6_record_still_restores_after_the_format_changed(tmp_path):
    """[cache-index] The reader still reads the envelope this build replaced.

    A cache directory outlives the process that filled it: the records on disk were written by whatever was
    running when those conversations ended, and a format change that cannot read the old shape turns every one of
    them into a re-prefill of the whole conversation. So the claim is both halves - a directory of records from
    before the change (v5 for its whole-window files, v6 for the tip that carries rows past the last boundary)
    restores under a v7 reader, and the same directory goes on taking v7 records beside them.

    The old envelope is written by the build's own hook, because a checked-in fixture cannot work: the model key
    carries the model file's size and mtime (3743fbf46), so a captured record is not recognised on another box.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log1 = str(tmp_path / "server_v6.log")

    server = make_server(cache_dir, log1, group_tokens=GROUP_TOKENS,
                         extra_env={"LLAMA_SERVER_L2_RECORD_VERSION": "6"})
    server.start()
    first_a = complete(server, PROMPT_A)
    complete(server, PROMPT_B)
    server.stop()

    written = record_versions(cache_dir)
    assert written, "the v6 run left no record behind"
    # under that envelope the shape still decides: a whole-window record carries no rows past the last boundary,
    # so it is a v5 and only the tip - which does carry them - is a v6. which of the two are still on disk when
    # this is read depends on whether the reap took the intermediates, so the assertion is about the tip
    assert 6 in written.values(), \
        f"LLAMA_SERVER_L2_RECORD_VERSION=6 did not write the older envelope: {written}"
    assert set(written.values()) <= {5, 6}, \
        f"the hooked run wrote something the old build never wrote: {written}"

    log2 = str(tmp_path / "server_v7.log")
    server = make_server(cache_dir, log2, group_tokens=GROUP_TOKENS)
    server.start()
    try:
        second_a = complete(server, PROMPT_A)
        text = read_log(log2)

        assert RESTORED.search(text), \
            f"a v7 reader restored nothing from a directory of v6 records:\n" \
            f"\n".join(log_lines(text, "L2:")[-12:])
        assert second_a["timings"]["cache_n"] > 0, \
            f"the v6 records were read but nothing was reused: {second_a['timings']}"
        assert second_a["content"] == first_a["content"], \
            f"a conversation restored from a v6 record answers differently: {second_a['content']!r} != " \
            f"{first_a['content']!r}"

        # and the directory takes the new envelope beside the old one - the two formats live together, they do
        # not replace each other in place
        complete(server, PROMPT_A + "A third conversation, never seen here, with rows of its own. " * 3)
        complete(server, BOAT_SENTENCE, n_predict=2)      # takes the seat, so the new tip record lands
        settle_bytes(cache_dir, "l2p-")
    finally:
        server.stop()

    after = record_versions(cache_dir)
    assert 7 in after.values(), \
        f"the new server wrote nothing in the envelope it prefers: {after}"
    # 5 and 6 are the older run's records still there, 4 is a conversation with no whole window to name (the
    # 17-token one that took the seat last): nothing goes in the packs, so the record stays a whole state. v7
    # covers the grouped form with rows to name, and stops there
    assert set(after.values()) <= {4, 5, 6, 7}, \
        f"a record came out in a version none of these builds write: {after}"


def test_a_record_that_lost_its_manifest_still_gives_up_its_whole_windows(tmp_path):
    """[cache-index] A record whose write did not finish is a shorter conversation, not a lost one.

    The sections go down first and the manifest last, so a process that dies mid-write leaves a file whose
    sections are all present and whose manifest is not. Everything needed to use it is in what landed: the header
    names the row groups, the pack journal says which of them this store holds, and each section carries its own
    length and checksum, so the reader can stop at the first one that does not verify and keep what came before.
    What it gives up is the tail - the rows past the last whole window - and the entry's token count is cut to
    the last boundary the record can honour.

    Salvage is the grouped form's, and only a model without recurrent state can have it: those rows are the
    conversation, and no prefix of them means the same thing. The dense model here writes n_ckpt = 0 with the
    shipped defaults, which is the shape where a prefix is exactly what it looks like.

    Fails before the salvage: the scan refused the record for having no manifest and the turn prefilled from
    zero (measured cache_n = 0 against a record whose whole windows were sitting in the packs).
    """
    model = dense_model_file()
    if model is None:
        pytest.skip(f"{DENSE_REPO_DIR} is not in the test cache; run the suite once without LLAMA_TESTS_SKIP_LOAD_ALL")

    cold_dir = str(tmp_path / "cold")
    warm_dir = str(tmp_path / "warm")
    os.makedirs(cold_dir)
    os.makedirs(warm_dir)

    server = make_server(cold_dir, str(tmp_path / "cold.log"), group_tokens=DENSE_WINDOW,
                         model=model, alias=DENSE_ALIAS)
    server.start()
    try:
        shared = complete(server, DENSE_PROMPT)["timings"]["prompt_n"]
        cold = complete(server, DENSE_TURN)
    finally:
        server.stop()

    last_window = (shared // DENSE_WINDOW) * DENSE_WINDOW
    assert last_window < shared, \
        f"the conversation is {shared} tokens and does not cross a {DENSE_WINDOW}-token window, so there is no " \
        "tail for the salvage to give up and no boundary to cut at"

    server = make_server(warm_dir, str(tmp_path / "warm1.log"), group_tokens=DENSE_WINDOW,
                         model=model, alias=DENSE_ALIAS)
    server.start()
    try:
        complete(server, DENSE_PROMPT)
        complete(server, BOAT_SENTENCE, n_predict=2)      # takes the seat, so the tip record lands
        settle_bytes(warm_dir, "l2p-")
    finally:
        server.stop()

    recs = {path: record_sections(path) for path in glob.glob(os.path.join(warm_dir, "l2p-*"))}
    tip = max(recs, key=lambda path: int(os.path.basename(path).split("-")[-2]))
    rec = recs[tip]
    tip_tokens = int(os.path.basename(tip).split("-")[-2])
    assert rec["version"] == 7 and rec["blocks"].get("tail", 0) > 0, \
        f"the tip record is not the shape the salvage reads: {rec}"

    # everything from halfway through the tail section on is gone: the manifest and its trailer with it, which is
    # what a write interrupted mid-section looks like on disk
    cut = rec["payloads"]["tail"] + rec["blocks"]["tail"] // 2
    with open(tip, "r+b") as f:
        f.truncate(cut)
    for path in recs:
        if path != tip:
            os.remove(path)                               # the whole-window prefixes would answer without the salvage

    log2 = str(tmp_path / "warm2.log")
    server = make_server(warm_dir, log2, group_tokens=DENSE_WINDOW, model=model, alias=DENSE_ALIAS)
    server.start()
    try:
        warm = complete(server, DENSE_TURN)
        text = read_log(log2)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:")
    assert log_lines(text, "salvaged"), \
        f"a record truncated to {cut} of its bytes was neither salvaged nor said so:\n" + \
        "\n".join(evidence[-12:])
    assert warm["content"] == cold["content"], \
        f"the turn past the salvaged boundary answers something else than the same turn with an empty cache: " \
        f"{warm['content']!r} != {cold['content']!r}\n" + "\n".join(evidence[-12:])

    # the whole windows came back and the tail did not. one token of slack at the bottom is the convention, not
    # the salvage: the last token of a reused prefix is always re-processed
    assert last_window - 1 <= warm["timings"]["cache_n"] < tip_tokens, \
        f"the salvaged entry reached {warm['timings']['cache_n']} tokens; the last whole window is " \
        f"{last_window} and the record held {tip_tokens}: {warm['timings']}\n" + "\n".join(evidence[-12:])
