import glob
import os
import re
import shutil
import signal
import struct
import subprocess
import time

import pytest
import requests
from utils import *

# Write-through by row groups: with --cache-tier-group-tokens the rows go into append-only packs keyed by (model,
# position window, hash), so a conversation sharing a prefix writes only the windows that differ. A restore
# installs those rows back as spans and the record carries only what a span cannot, plus the rows past the last
# whole window. These tests read the cache directory rather than the response body: the property is a file size.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32

DRAFT_MODEL = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "stories15M-q4_0.gguf"))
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
# the writer's verdict per grouped snapshot: how many of the windows it was handed the store had never seen
GROUPS_NEW_COUNTS = re.compile(r"\+\s*(\d+) of (\d+) row groups new")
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
    line about it. an apparent size is the payload here, because a pack goes sparse only when a reclaim
    punches a hole in it. A file still under a temporary name is not a payload yet, and one renamed away while the
    directory is being polled is not a failure: see payload_bytes()"""
    return payload_bytes(cache_dir, prefix)


def make_server(cache_dir: str, log: str, *, group_tokens: int | None,
                wt_tokens: int | None = WT_TOKENS, port: int | None = None,
                reap_seconds: int | None = None, cache_tier_disk_mib: int = 256,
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
    sp.cache_tier_disk_mib = cache_tier_disk_mib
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


def complete_on_slot(server: ServerProcess, id_slot: int, prompt: str, n_predict: int = 4) -> dict:
    """the same request with a seat asked for by name - which seat holds a conversation is what some of
    these tests are about, and the scheduler picks one on its own when this is not given"""
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
        "id_slot": id_slot,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def groups_new(text: str) -> int:
    """how many row groups this run's snapshots put into the store that were not in it"""
    return sum(int(new) for new, _ in GROUPS_NEW_COUNTS.findall(text))


def log_until_groups_written(path: str, cache_dir: str, timeout_s: float = 30.0) -> str:
    """the log once the writer has had its say. a snapshot is handed to the L2 thread and the reply goes out
    first, so the line that carries the verdict - how many of the windows the store had never seen - can land
    after the response. The pack directory cannot stand in for it: a run that dedups everything changes no
    file, and a quiet directory is indistinguishable from a writer that has not started"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if GROUPS_NEW_COUNTS.search(read_log(path)):
            break
        time.sleep(0.05)
    # whatever landed, let the writer finish the job it is on before the log is read for good
    settle_bytes(cache_dir, PACK_PREFIX)
    return read_log(path)


def tick_writer(server: ServerProcess) -> None:
    """give the server thread two turns. a snapshot's verdict is applied by poll_writes() on the server thread,
    and a server with nothing to do does not spin: the writer's file can be on disk for tens of seconds before
    anyone reports what it held. The prompts here are a couple of tokens - short enough to fall inside no
    window - so these turns apply the pending verdict and add nothing of their own"""
    complete_on_slot(server, 1, "Hi.", n_predict=1)
    time.sleep(0.5)
    complete_on_slot(server, 1, "Hi.", n_predict=1)


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def wait_for_log(path: str, needle: str, timeout_s: float = 15.0) -> str:
    """the log once it holds the line, or what it holds when the wait runs out. A snapshot is handed to the L2
    thread and the reply goes out first, so reading the file straight after the response races both the write
    and the poll on the server thread that reports it - a quiet box is the only reason that race is usually won
    """
    deadline = time.time() + timeout_s
    text = read_log(path)

    while needle not in text and time.time() < deadline:
        time.sleep(0.05)
        text = read_log(path)

    return text


def log_lines(text: str, *needles: str) -> list[str]:
    """the lines a verdict rests on, for the assertion message"""
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def settle_bytes(cache_dir: str, prefix: str, quiet_s: float = 0.6, timeout_s: float = 20.0) -> int:
    """the size of the store once the writer has stopped moving: a snapshot is handed to the L2 thread and the
    reply goes out first, so reading the directory straight after the response races the write, and a quiet
    window is what tells a finished write from a slow one"""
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
    """the format version of every record in the cache directory: magic, version, then the header. A v4 record
    is a whole state, a v5 names its rows in the packs, a v6 names them and also carries the rows past the last
    whole window - the file says which, and no log line can be relied on for that"""
    out = {}
    for path in glob.glob(os.path.join(cache_dir, "l2p-*")):
        with open(path, "rb") as f:
            head = f.read(8)
        if len(head) == 8:
            out[os.path.basename(path)] = struct.unpack("<II", head)[1]
    return out


def test_groups_land_in_a_pack_during_prefill(tmp_path):
    """A prefill with --cache-tier-group-tokens set puts the rows in a pack file beside the spill files and says so
    on the log. The check is on the file and not only the log: bytes on disk are the property under test."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
    server.start()
    body = complete(server, PROMPT_A)
    # the writer's result is applied by the server thread when it next looks at the queue, and an idle server
    # looks only when something asks: a restore of the same prompt waits for the write to land, so this is what
    # puts the lines in the log now rather than at whatever pass comes next
    complete(server, PROMPT_A)
    text = wait_for_log(log, "row groups new")
    server.stop()

    timings = body["timings"]
    assert timings["cache_n"] == 0, "precondition: a cold server had to process the whole prompt"

    packs = glob.glob(os.path.join(cache_dir, PACK_PREFIX + "*"))
    assert packs, \
        f"no pack file in {cache_dir} after a {timings['prompt_n']}-token prefill with " \
        f"--cache-tier-group-tokens {GROUP_TOKENS}; the rows went somewhere else"
    assert dir_bytes(cache_dir, PACK_PREFIX) > 0, "the pack file is empty: nothing was written to it"

    lines = log_lines(text, "row groups new")
    assert lines, f"no log line naming the groups the snapshots wrote; log has: {log_lines(text, 'L2:')[-6:]}"

    # the windows are whole: a snapshot names floor(n / group) of them, and the log says how many were new
    n_written = [int(n) for n in WROTE.findall(text)]
    assert n_written, f"no 'wrote through' line at all: {log_lines(text, 'L2:')[-6:]}"
    assert max(n_written) >= GROUP_TOKENS, \
        f"the snapshots covered {n_written} tokens, less than one group of {GROUP_TOKENS}"


def test_shared_prefix_grows_the_pack_by_the_divergent_part_only(tmp_path):
    """Two conversations that share a prefix: with row groups the second one writes the windows where they
    differ and nothing else, because the shared windows hash to what the store already holds. With the flag
    off the second conversation copies its whole state again at every boundary.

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
    # a restore of the same prompt waits for its writes to land, so the pack is whole before it is measured: on
    # a loaded box the writer stalled between two groups for longer than the quiet window, and A was measured
    # half written - the rest then read as B having rewritten everything
    complete(server, PROMPT_A)
    pack_after_a = settle_bytes(on_dir, PACK_PREFIX)
    body_b_on = complete(server, PROMPT_B)
    complete(server, PROMPT_B)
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
    complete(server, PROMPT_A)
    settle_bytes(off_dir, "l2p-")
    complete(server, PROMPT_B)
    complete(server, PROMPT_B)
    settle_bytes(off_dir, "l2p-")
    off_text = read_log(off_log)
    server.stop()

    assert dir_bytes(off_dir, PACK_PREFIX) == 0, \
        "--cache-tier-group-tokens 0 wrote a pack file; the flag is not inert"

    # the yardstick is B's whole-state record, not the directory's growth: the whole-state path erases each
    # snapshot as the next one supersedes it (release_superseded), so the directory's delta depends on whether
    # the erase happened before or after the measurement
    whole_tip = max((os.path.getsize(p) for p in glob.glob(os.path.join(off_dir, "l2p-*"))), default=0)
    assert whole_tip > 0, \
        f"the whole-state path wrote nothing for conversation B: {log_lines(off_text, 'L2:')[-8:]}"

    # a shared prefix of most of the prompt means the group path should cost a small fraction of what copying
    # the whole state again costs
    assert growth * 3 < whole_tip, \
        f"groups wrote {growth} bytes for the divergent tail where whole-state write-through wrote " \
        f"{whole_tip} for the same conversation: expected the group path to cost less than a third of it"

    # and the answers are the same either way: content-addressing rows must not change what the model says
    assert body_a_on["content"] == body_a_off["content"], \
        f"groups changed the answer: {body_a_on['content']!r} != {body_a_off['content']!r}"


# the restore's own account of where its time went: one line per restore, with the row read (and the disk and
# verify time inside it), the install, and the record's read, so a production log prices a restore without
# sampling the block device
PHASES = re.compile(
    r"phases: rows read ([\d.]+) ms \(disk ([\d.]+), verify ([\d.]+)\), installed ([\d.]+) ms, "
    r"record ([\d.]+) ms, total ([\d.]+) ms")


def test_grouped_server_restores_from_row_groups(tmp_path):
    """A second server process, pointed at the same cache directory, answers both conversations from the row
    groups - and writes nothing new doing it.

    A conversation's tip record names its groups and carries the rows past the last whole window, so a release
    does not fall back to a whole-state copy; the shorter records the same conversation left behind are
    superseded and dropped, and their groups stay alive because the tip names them. After a restart the only
    thing left to restore from is a grouped record, so if the groups or the tail are wrong the answer is wrong
    too - which is what the two bodies below check, at temperature 0.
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

    # the two files a grouped restore reads - the record's payload and the packs it names - are read at the same
    # time: the rows go to another thread while the payload is read on this one, and the install still happens in
    # the record's order
    overlapped = [line for line in row_group_restores if "while the record's payload was" in line]
    assert len(overlapped) >= 2, \
        f"the rows were read after the payload instead of with it: {row_group_restores[:4]}"

    # and each restore prices its phases: the row read with the disk and verify time inside it, the install, and the
    # record's own read. The last of those is the figure a reader cannot get from the record's size
    phases = PHASES.findall(text)
    assert len(phases) >= 2, \
        f"no phase line per grouped restore: {log_lines(text, 'L2:')[-10:]}"

    for rows_read, disk, verify, installed, record, total in phases:
        rows_read, disk, verify, installed, record, total = (float(v) for v in
                                                             (rows_read, disk, verify, installed, record, total))
        assert min(rows_read, disk, verify, installed, record, total) >= 0, \
            f"a phase came out negative: {phases}"
        assert total >= record, \
            f"the total ({total} ms) is less than the record's own read ({record} ms) that it contains: {phases}"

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

    The record's header still names the groups and the journal still indexes them, so the failure surfaces at
    the read - after install_groups() has emptied the seat's sequence. That ordering is the whole test: a
    restore that gives up must tell the caller the seat's prompt is no longer backed by anything, or the next
    request lands on an empty sequence with a seat that believes it holds a conversation.

    Two requests, in this order, because the seat has to be holding something for the lie to matter: the first
    fails its restore and prefills, the second fails it against a seat that has a prompt.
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

    # and it was a real prefill, not a restore of rows that hashed to something else. B may reuse the seat's own
    # prompt - A's rows are in the KV, computed in this run - so what has to be true is that neither request
    # installed anything from the damaged record
    assert second_a["timings"]["cache_n"] == 0, f"A claims it reused a pack it could not read: {second_a['timings']}"

    # the damage was noticed where it belongs - against the store's own count at the index - and no record was
    # installed over it. B may reuse the seat's own prompt: those rows were computed in this run, not read
    assert log_lines(text, "fewer group"), \
        f"the damaged pack was not noticed at all: {log_lines(text, 'L2:', 'cannot restore')[-10:]}"
    assert not RESTORED.search(text), \
        f"a record over a damaged pack was installed anyway: {RESTORED.search(text).group(0) if RESTORED.search(text) else ''}"


def pack_bytes(cache_dir: str, allocated: bool = False) -> int:
    """what the pack files hold: the size they claim, or - with `allocated` - the blocks the filesystem gives
    them (st_blocks). A punched range keeps the file's apparent size and returns its blocks, so the second
    number is the one that says whether a reclaim landed"""
    total = 0
    for path in glob.glob(os.path.join(cache_dir, PACK_PREFIX + "*.pack")):
        st = os.stat(path)
        total += st.st_blocks * 512 if allocated else st.st_size
    return total


def settled_pack_bytes(cache_dir: str, timeout_s: float = 5.0) -> int:
    """the pack files' allocated bytes once two reads a moment apart agree. A hole is cut in the file, not in the
    page cache: a page of that range that was still dirty is written back after the punch and allocates the range
    again, so one sample right after a punch measures the writeback rather than what the pack holds"""
    last = pack_bytes(cache_dir, allocated=True)

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(0.15)
        now = pack_bytes(cache_dir, allocated=True)

        if now == last:
            return now

        last = now

    return last


def test_a_reaped_conversation_gives_its_row_groups_back(tmp_path):
    """A conversation that ages out of the disk tier takes its rows with it: the pack gives the space back.

    Hole punching is the only way a pack returns anything. The reclaim must not mistake a group that is
    mid-write for a dead one - both sit at zero references - so it punches only a group a record named and then
    lost; this pins the other side of that: the groups that stay still answer as the conversations they were,
    and the one that was punched answers as itself rather than wrongly."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    log = str(tmp_path / "server.log")
    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS, reap_seconds=1, cache_tier_disk_mib=0)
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


def test_the_auto_boundary_writes_through_at_a_price_this_model_sets(tmp_path):
    """With `--cache-tier-wt-tokens -1` (auto), a prefill writes through - in the grouped form, at a boundary priced
    from what a snapshot costs this model. It is not the default any more: since write-on-evict landed a server
    starts with write-through off (`0`), and `-1` is the flag that asks for the per-turn cadence.

    Auto is computed per model, not chosen in a header: a snapshot writes its rows once and rewrites its non-row
    state at every boundary, so the distance worth taking is where the rows are twice the record's own bytes,
    and that ratio differs per model. Auto is grouped-only, which keeps the choice off the whole-state snapshot
    for a model whose state cannot be grouped.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=TEST_WINDOW, wt_tokens=-1)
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
    """What `--cache-tier-wt-tokens` means once row groups are on: a snapshot names whole groups, so the shortest
    boundary that exists is one group, and a tighter number takes effect at the group.

    This is the interaction the `--cache-tier-group-tokens` default makes load-bearing: a server asking for a
    snapshot every 32 tokens with the window left at its default gets one per window, not one per 32. The
    whole-state form keeps the tight boundary - unit/test_cache_writethrough.py pins that with
    --cache-tier-group-tokens 0.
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
        # the decision is made, while the completion line is the reaper's and can land after the reply, or not
        # at all if the server goes quiet
        snaps = [int(n) for n in SUBMITTED.findall(text)]
        assert len(snaps) >= 2, f"expected snapshots inside the request, got {snaps} over {n_prompt} tokens"
        off_grid = [n for n in snaps if n % TEST_WINDOW]
        assert not off_grid, \
            f"snapshots at {off_grid} tokens name rows outside a {TEST_WINDOW}-token window: {snaps}"

        # and the tight number still means the request is written as it goes: at the coarsest grid it can be
        # written on, which is one window in
        assert snaps[0] <= 2 * TEST_WINDOW, \
            f"the first snapshot was {snaps[0]} tokens in, more than a window's worth of waiting: {snaps}"

        # what is on disk is a grouped record that reaches the tip the seat had reached. A hybrid model's sequence
        # resumes from ONE position - the last one its memory holds - so its record carries the rows past the last
        # whole window in its own tail instead of stopping at the window boundary below them: cut at the window,
        # the state the record holds has already seen the tokens between and a restore of it re-prefills them all
        lengths = sorted((int(m.group(1)), p) for p in glob.glob(os.path.join(cache_dir, "l2p-*"))
                         for m in [SPILL_LEN.search(p)] if m)
        assert any(n >= n_prompt for n, _ in lengths), \
            f"no record reaches the prompt's {n_prompt} tokens: {[n for n, _ in lengths]}"
        deepest, deepest_path = max(lengths)
        rec = record_sections(deepest_path)
        assert rec["blocks"].get("tail", 0) > 0, \
            f"the record at {deepest} tokens of {n_prompt} carries no tail rows: {rec}"

        versions = record_versions(cache_dir)
        whole = {name: v for name, v in versions.items() if v < 5}
        assert not whole, \
            f"a grouped server wrote a whole-state record ({whole}); a snapshot is supposed to name its rows " \
            f"in the packs, not copy them"
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# A dense transformer has no context checkpoints, so its records carry no checkpoint states - the shape the
# read path has to answer differently instead of refusing.

DENSE_REPO_DIR = "models--ggml-org-dev--test-model-stories260K"
DENSE_ALIAS = "tinyllama-2"
DENSE_WINDOW = 32

# long enough to cross several 32-token windows, so its tip record carries a tail as well as whole windows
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
    """a record's own shape: its version, the checkpoint states its header names, and the length of every
    payload block. Only the version says whether the tail block is there. The walk must end exactly at the end
    of the file, which is what makes it the writer's layout rather than a plausible one."""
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

        # v8: where the state lives, and the store entry's depth and hash when it is named
        if version >= 8:
            off += 1 + (20 if hdr[off] == 1 else 0)

    if version >= 7:
        # each section carries its own length and checksum, so the payload cannot be walked without the manifest -
        # and the manifest is the last thing written, found from the end of the file by its trailer
        (manifest_len, trailer_magic) = struct.unpack("<QI", body[-12:])
        assert trailer_magic == 0x4C325452, \
            f"{path}: trailer {trailer_magic:#x}, expected 0x4C325452 'L2TR' - the write did not finish"
        man = body[-12 - manifest_len:-12]
        (man_magic, _, n_sec) = struct.unpack("<III", man[:12])
        assert man_magic == 0x4C324D46, f"{path}: manifest magic {man_magic:#x}, expected 0x4C324D46 'L2MF'"
        names = {1: "main", 2: "drft", 3: "ckpt", 4: "tail", 5: "drft_tail"}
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
    """A record with no checkpoint states still has a checkpoint block, and a v6 read back must hand over the
    rows past the last whole window. A dense transformer writes that shape with the shipped defaults, and
    answers a restored turn wrongly rather than refusing the reuse the way a hybrid does.

    The record is written when the next conversation takes the seat - cache_idle_slots is what saves a tip, not
    the end of the conversation's own reply.
    """
    model = dense_model_file()
    if model is None:
        pytest.skip(f"{DENSE_REPO_DIR} is not in the test cache; run the suite once without LLAMA_TESTS_SKIP_LOAD_ALL")

    cold_dir = str(tmp_path / "cold")
    warm_dir = str(tmp_path / "warm")
    os.makedirs(cold_dir)
    os.makedirs(warm_dir)

    # what the turn answers with nothing cached: a miss has to look like this, and so does a full restore. the
    # first request also measures the conversation, which is how far the last assertion's reuse has to reach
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

    # the tip record alone is what a conversation looks like once its intermediates are gone, and the only shape
    # where the tail is the difference between a reuse and a prefill: the whole-window prefixes of the same
    # conversation answer right without reading a single tail row, so they would hide what this asks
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

    # the tail itself, and why reaching the last whole window would not be enough; the windows below the
    # divergence are a shorter entry that restores cleanly, so a reuse that stopped at the last boundary looks
    # like a correct answer with one window of the conversation re-processed. past that boundary is the tail
    last_window = (shared // DENSE_WINDOW) * DENSE_WINDOW
    assert warm["timings"]["cache_n"] > last_window, \
        f"the reuse reached {warm['timings']['cache_n']} tokens, no further than the last whole window " \
        f"({last_window} of the {shared} shared tokens) - the record's rows past it did not come back: " \
        f"{warm['timings']}\n" + "\n".join(evidence[-12:])

    assert log_lines(text, "tail rows"), \
        f"nothing says the record's tail block was installed: " + "\n".join(evidence[-12:])


def test_a_v7_record_with_one_wrong_byte_is_a_refusal(tmp_path):
    """A record of exactly the right length with one wrong byte inside it is refused.

    A file that lost its tail is caught by its length, which unit/test_cache_restore.py covers for the
    whole-state form. What a length cannot see is a section whose bytes are not what was written, and such a
    record is complete in every way its header can say - the manifest parses, every section is the length the
    manifest names - so only a checksum over the bytes stands between that and installing a state that belongs
    to no conversation.

    Every record in the directory is damaged, not only the tip's: a conversation leaves whole-window prefixes
    behind as well, and a test that left one of them readable would prove nothing.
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
    before_v7 = {os.path.basename(p): r["version"] for p, r in recs.items() if r["version"] < 7}
    assert not before_v7, f"these grouped records predate v7, so the checksum they are tested by is not there: {before_v7}"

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
    """The reader still reads the envelope this build replaced.

    A cache directory outlives the process that filled it, and a format change that cannot read the old shape
    turns every record in it into a re-prefill of the whole conversation. Both halves are the claim: a
    directory of v5 whole-window files and v6 tips restores under a v7 reader, and goes on taking v7 records
    beside them.

    The old envelope is written by the build's own hook, because a checked-in fixture cannot work: the model
    key carries the model file's size and mtime, so a captured record is not recognised on another box.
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
    assert 9 in after.values(), \
        f"the new server wrote nothing in the envelope it prefers: {after}"
    # 5 and 6 are the older run's records still there; a conversation with no whole window to name (the short
    # one that took the seat last) is a whole state, which this build writes in its own envelope too
    assert set(after.values()) <= {5, 6, 7, 8, 9}, \
        f"a record came out in a version none of these builds write: {after}"


def test_a_record_that_lost_its_manifest_still_gives_up_its_whole_windows(tmp_path):
    """A record whose write did not finish is a shorter conversation, not a lost one.

    The sections go down first and the manifest last, so a process that dies mid-write leaves a file whose
    sections are present and whose manifest is not. Everything needed is in what landed: the header names the
    row groups, the pack journal says which of them this store holds, and each section carries its own length
    and checksum, so the reader stops at the first one that does not verify and keeps what came before. What it
    gives up is the tail, and the entry's token count is cut to the last boundary the record can honour.

    Salvage is the grouped form's, and only a model without recurrent state can have it: those rows are the
    conversation, and no prefix of them means the same thing.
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
    assert rec["version"] >= 7 and rec["blocks"].get("tail", 0) > 0, \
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


def test_the_same_conversation_on_another_seat_does_not_double_the_pack(tmp_path):
    """A row group is the rows, not the seat that happened to hold them.

    A span writes the rows of a sequence in ascending position order, so two seats holding the same
    conversation produce the same bytes - except for two stamps that name the seat: the rows go out in the
    section of the seat's own row stream (state_write_span walks v_cells in stream order, and with --kv-unified
    off each seat has its own), and each row carries the seat's sequence id (state_write_meta). The server hands
    those ids out from the free list (seq_id_free), so a conversation that comes back after a restart lands on
    whatever id is free, not on the one that wrote the groups: production re-wrote 153 groups for a prompt whose
    153 groups were already in the store, under the same model key, in a run that had restored them.

    Two servers, one cache directory, the same conversation prefilled cold on each. The first runs a filler
    first, so its conversation is bound to the higher id; the second takes the conversation first, on the lowest
    free id. The second snapshot must say the store already holds every one of those windows.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    def serve(log: str) -> ServerProcess:
        server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
        server.n_slots = 3          # spare seats, so the conversation can be bound to different ids in each run
        server.n_ctx = 2048
        server.start()
        return server

    # A short prompt before the conversation, in both runs. It holds the lowest id, so the conversation is bound to
    # a different one in each run, and it is shorter than one window, so it writes no groups of its own. It also
    # keeps the conversation from being the first batch of its process: measured on this model, the conversation's
    # first window differs by 256 bytes (the QSA indexer's pool entry, landing in the first cell of the stream that
    # ran the first batch) depending on whether it was that first batch - a row difference that has nothing to do
    # with the seat, and which no amount of seat-independence in the framing can hash away.
    server = serve(str(tmp_path / "run_a.log"))
    try:
        complete_on_slot(server, 1, BOAT_SENTENCE, n_predict=2)   # takes the lowest free id
        complete_on_slot(server, 0, PROMPT_A + " And so the fox slept.")   # bound to id 1
        tick_writer(server)

        text_a = log_until_groups_written(str(tmp_path / "run_a.log"), cache_dir)
        assert groups_new(text_a) > 0, \
            "the first run put no row groups in the pack, so there is nothing for the second to find:\n" + \
            "\n".join(log_lines(text_a, "L2:")[-12:])
    finally:
        server.stop()

    packs_a = settle_bytes(cache_dir, PACK_PREFIX)

    # the records stay: a directory whose records are gone gives its groups back at startup now, so deleting them
    # would leave nothing to dedup. Run B is given a request one token shorter than the record instead, so the
    # record is not a prefix of it and the only way B can learn the store holds these rows is the hash of the bytes
    # it is about to write - which is the question here

    server = serve(str(tmp_path / "run_b.log"))
    try:
        complete_on_slot(server, 1, BOAT_SENTENCE, n_predict=2)   # ids 0 and 1 taken, as in run A ...
        complete_on_slot(server, 2, BOAT_SENTENCE, n_predict=2)
        complete_on_slot(server, 0, PROMPT_A)                     # ... so the conversation is bound to id 2 here
        tick_writer(server)

        text_b = log_until_groups_written(str(tmp_path / "run_b.log"), cache_dir)
    finally:
        server.stop()

    evidence = log_lines(text_b, "L2:")

    assert GROUPS_NEW_COUNTS.findall(text_b), \
        "the second run never took a grouped snapshot, so it proved nothing about dedup:\n" + \
        "\n".join(evidence[-12:])

    packs_b = settle_bytes(cache_dir, PACK_PREFIX)

    assert groups_new(text_b) == 0, \
        f"the same conversation on another seat wrote {groups_new(text_b)} row groups that the store already " \
        f"held ({packs_a} -> {packs_b} bytes):\n" + "\n".join(evidence[-12:])

    assert packs_b == packs_a, \
        f"the pack grew by {packs_b - packs_a} bytes for rows that were already in it: the seat a conversation " \
        "happens to be on is not part of a row's identity"


def test_the_first_window_does_not_depend_on_which_cell_held_position_0(tmp_path):
    """A row group is the rows, not the padding the indexer scattered into the first cell.

    The pooled-indexer write list has a fixed length - the graph shape must not track how many pools a
    batch closed - so a batch that closed fewer than the bound pads the rest. A padded entry re-pools a
    cell whose pooled slot is never read (only a complete pool's rep is read, through pool_cells) and the
    scan that picks the cell starts at 0, skipping reps. Cell 0 is held by whatever ran the first batch
    of the process, and a held row is serialised just the same: the indexer's row is [key | pooled], so
    the padding lands inside window 0, and a group's identity is the hash of those bytes.

    Measured on this model between the two orders below: window 0's span bytes differ in exactly one
    256-byte run, at offset 34652 of a 50788-byte blob - the indexer cache, row 0, the second half of a
    512-byte row - and the order that put position 0 in cell 0 is the one that differs. Nothing reads
    those bytes, so the completion is identical either way; what they cost is a group id the same
    conversation cannot reproduce, which is one duplicated window per conversation.

    Two servers, one cache directory, the same conversation. Run A puts a filler first, so the
    conversation's position 0 is not the first cell. Run B runs the conversation as the first batch of
    its process, so position 0 is cell 0. Run B's snapshot must find every window already in the store.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    def serve(log: str) -> ServerProcess:
        server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
        server.n_slots = 3
        server.n_ctx = 2048
        server.start()
        return server

    server = serve(str(tmp_path / "run_a.log"))
    try:
        complete_on_slot(server, 1, BOAT_SENTENCE, n_predict=2)   # the first batch of the process
        complete_on_slot(server, 0, PROMPT_A)
        tick_writer(server)

        text_a = log_until_groups_written(str(tmp_path / "run_a.log"), cache_dir)
        assert groups_new(text_a) > 0, \
            "the first run put no row groups in the pack, so there is nothing for the second to find:\n" + \
            "\n".join(log_lines(text_a, "L2:")[-12:])
    finally:
        server.stop()

    packs_a = settle_bytes(cache_dir, PACK_PREFIX)

    # as in the seat test above: the records stay (their groups would be punched at the next startup otherwise),
    # and run B's request is shorter than the first run's record, so the hash of the bytes is what answers

    server = serve(str(tmp_path / "run_b.log"))
    try:
        complete_on_slot(server, 0, PROMPT_A + " And so the fox slept.")   # the first batch here: position 0 is cell 0
        tick_writer(server)

        text_b = log_until_groups_written(str(tmp_path / "run_b.log"), cache_dir)
    finally:
        server.stop()

    evidence = log_lines(text_b, "L2:")

    assert GROUPS_NEW_COUNTS.findall(text_b), \
        "the second run never took a grouped snapshot, so it proved nothing about the padding:\n" + \
        "\n".join(evidence[-12:])

    packs_b = settle_bytes(cache_dir, PACK_PREFIX)

    assert groups_new(text_b) == 0, \
        f"the same conversation, run behind a different first batch, added {groups_new(text_b)} row groups the " \
        f"store already held ({packs_a} -> {packs_b} bytes): the indexer's padded write landed in a row the " \
        "conversation serialises:\n" + "\n".join(evidence[-12:])

    assert packs_b == packs_a, \
        f"the pack grew by {packs_b - packs_a} bytes for rows that were already in it"


def test_a_deferred_request_does_not_install_the_conversation_it_will_not_run(tmp_path):
    """The prompt cache is paid for by the task that launches, not by the search for a seat.

    get_available_slot() used to consult the prompt cache inside itself, while its caller makes the
    scheduling decisions after it returns. One of those decisions defers the task: a parent task - a
    request with n > 1, whose children are made in the completion handler for n_cmpl > 1 - is deferred
    when its child completions cannot all be seated. So a request that could not seat its children
    restored the whole conversation into a seat it then handed back, and restored it again on every later
    pass that found a seat for the parent. Production logged "restored 30720 tokens as 120 row groups ...
    in 581 ms" and the same line again 479 ms later for one request, and the reason -
    "not enough free slots for child tasks" - is debug level, so at INFO the two installs have no cause.

    A seat cap of one makes it deterministic: the parent takes the only seat, its child cannot be seated,
    the task is deferred, and no install line may appear. The other half is that the work is not skipped
    for a task that does launch: the same request on a server with two seats must install the conversation
    no more times than the same conversation costs for one completion. The ladder's own restores - an
    unspill of the whole state and then the row groups - belong to the cache, not to the scheduling.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    # both restore paths say "restored <n> tokens" - install_groups adds "as <k> row groups", the spill
    # path adds a size - and either one is the work this commit moved
    INSTALLED = re.compile(r"restored\s+\d+ tokens")

    def serve(log: str, *, n_slots: int, parallel_max: int | None = None) -> ServerProcess:
        server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
        server.n_slots = n_slots
        server.n_ctx = 2048
        server.parallel_max = parallel_max
        server.start()
        return server

    def ask_n2(server: ServerProcess, timeout: float | None):
        return server.make_request("POST", "/completion", data={
            "prompt": PROMPT_A,
            "n_predict": 4,
            "n": 2,
            "cache_prompt": True,
        }, timeout=timeout)

    # the conversation's windows and its record, from a server with room for both seats
    server = serve(str(tmp_path / "publish.log"), n_slots=2)
    try:
        complete(server, PROMPT_A)
        tick_writer(server)

        text = log_until_groups_written(str(tmp_path / "publish.log"), cache_dir)
        assert groups_new(text) > 0, \
            "the publisher put no row groups in the pack, so a restore has nothing to install:\n" + \
            "\n".join(log_lines(text, "L2:")[-12:])
    finally:
        server.stop()

    # one seat, two completions wanted: the parent is seated, the child is not, the task is deferred
    server = serve(str(tmp_path / "deferred.log"), n_slots=1, parallel_max=1)
    body = None
    try:
        try:
            res = ask_n2(server, timeout=6)
            body = res.body if isinstance(res.body, dict) else None
        except requests.exceptions.RequestException:
            pass    # the request waits for a seat that never comes; the client giving up is the point

        tick_writer(server)
        text_def = read_log(str(tmp_path / "deferred.log"))
    finally:
        server.stop()

    # the deferral has a witness the test can see: nothing came back. the reason line is debug level, and
    # the servers here log at info, so it is not the proof - and a request that was served would have
    # answered in milliseconds at this size.
    assert not (body or {}).get("content"), \
        "the n=2 request was served on one seat, so nothing was deferred and the test proves nothing:\n" + \
        "\n".join(log_lines(text_def, "restored")[-6:])

    installed = INSTALLED.findall(text_def)
    assert not installed, \
        f"a task that never launched installed the conversation {len(installed)} time(s): the prompt cache " \
        "is consulted while searching for a seat, before the caller decides whether the task can run:\n" + \
        "\n".join(log_lines(text_def, "restored")[-6:])

    # the other half: a task that does launch still gets its state, and asks for it no more often than
    # the same conversation costs for a single completion
    server = serve(str(tmp_path / "launched.log"), n_slots=2)
    try:
        ask_n2(server, timeout=120)

        tick_writer(server)
        text_run = read_log(str(tmp_path / "launched.log"))
    finally:
        server.stop()

    server = serve(str(tmp_path / "single.log"), n_slots=2)
    try:
        complete(server, PROMPT_A)

        tick_writer(server)
        text_one = read_log(str(tmp_path / "single.log"))
    finally:
        server.stop()

    installed = INSTALLED.findall(text_run)
    once    = INSTALLED.findall(text_one)

    assert installed, \
        "a launched n=2 request never installed the conversation it asked for:\n" + \
        "\n".join(log_lines(text_run, "restored")[-6:])
    assert len(installed) <= len(once), \
        f"two completions installed the conversation {len(installed)} time(s), one completion " \
        f"{len(once)}: the parent / child scheduling asks the cache for the state again:\n" + \
        "\n".join(log_lines(text_run, "restored")[-6:])


def test_a_reloaded_whole_state_leaves_no_cursor_the_groups_cannot_name(tmp_path):
    """The cursor and the group list are one written point; a whole-state record must not break that pair.

    A seat writes through on a cadence measured from its cursor (wt_n_tokens): a snapshot fires once the prompt
    has grown --cache-tier-wt-tokens past it. Under --cache-tier-group-tokens the rows go out as windows and the seat keeps
    the list of them, so what it can name as written is where that list ends. prompt_load() set the cursor to the
    length of whatever it loaded. For a record that names its groups the two agree, because such a record covers
    whole windows plus a tail shorter than one window. A record that names none - the whole-state form, which is
    what the ladder spills on the way out and what a slot file restores - leaves the seat claiming every token of
    the prompt as written while naming no window at all. The snapshot path sees the pair does not add up and drops
    the list ("forgetting the group list"), then compares the new tip against a point the seat cannot name, so it
    writes nothing through until a forced snapshot at the end of a generation re-extracts every window at once.

    One cache directory, two servers. The first runs a conversation, saves the seat to a slot file and stops; the
    second restores that file into a seat and answers the same prompt. After that restore the seat must still be
    able to say where its windows end.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    def serve(log: str) -> ServerProcess:
        server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
        server.debug = True             # the pair is checked at trace level
        server.n_slots = 2
        server.n_ctx = 2048
        server.start()
        return server

    server = serve(str(tmp_path / "run_a.log"))
    try:
        complete_on_slot(server, 1, BOAT_SENTENCE, n_predict=2)   # takes the lowest free id
        complete_on_slot(server, 0, PROMPT_A)
        tick_writer(server)

        text_a = log_until_groups_written(str(tmp_path / "run_a.log"), cache_dir)
        assert groups_new(text_a) > 0, \
            "the first run put no row groups in the pack, so the second has no windows to name:\n" + \
            "\n".join(log_lines(text_a, "L2:")[-12:])

        res = server.make_request("POST", "/slots/0?action=save", data={"filename": "conv.bin"})
        assert res.status_code == 200, f"the conversation could not be saved: {res.body}"
    finally:
        server.stop()

    server = serve(str(tmp_path / "run_b.log"))
    try:
        res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "conv.bin"})
        assert res.status_code == 200, f"the conversation did not come back: {res.body}"

        complete_on_slot(server, 0, PROMPT_A)
        tick_writer(server)

        text_b = log_until_groups_written(str(tmp_path / "run_b.log"), cache_dir)
    finally:
        server.stop()

    evidence = log_lines(text_b, "L2:")

    assert GROUPS_NEW_COUNTS.findall(text_b), \
        "the second run never took a grouped snapshot, so it proved nothing about its cursor:\n" + \
        "\n".join(evidence[-12:])

    drifted = [line for line in text_b.splitlines() if "does not match" in line and "group" in line]
    assert not drifted, \
        "after restoring a slot file, the seat's cursor claimed tokens its group list cannot account for, and " \
        "write-through stalled until a forced snapshot re-extracted every window:\n" + "\n".join(drifted[-4:])


# a hint the tier gave to the kernel, for a descriptor strace resolves to the file behind it: the pack a write or
# a read touched, so the test names the file rather than counting calls
FADV_ON_PACK = re.compile(r"fadvise64\(\d+<([^>]*\.pack)>,[^)]*POSIX_FADV_DONTNEED")

# the other way a pack's pages never reach the page cache: the pack opened direct, so there is nothing to hint at
ODIRECT_PACK = re.compile(r"openat\([^)]*\.pack\"[^)]*O_DIRECT")

# the record's own payload is read the same way: the file opened direct, its blocks landing in a bounce
ODIRECT_SPILL = re.compile(r"openat\([^)]*\.spill\"[^)]*O_DIRECT")


def strace_can_trace(strace: str, trace: str) -> bool:
    probe = os.path.join(os.path.dirname(trace), "probe.trace")
    res = subprocess.run([strace, "-f", "-o", probe, "--", "/bin/true"], capture_output=True)
    return res.returncode == 0


def phase_port(offset: int) -> int:
    """a port of this session's own block, so the two traced runs do not share one - the block starts at
    LLAMA_SERVER_TEST_PORT_BASE, and a session keeps ten of them"""
    return int(os.environ.get("PORT", "8400")) + offset


def traced_server(cache_dir: str, log: str, trace: str) -> ServerProcess:
    strace = shutil.which("strace")
    if strace is None:
        pytest.skip("strace is not available: the hints are syscalls, not lines in a log")
    if not strace_can_trace(strace, trace):
        pytest.skip("strace cannot attach a tracee here (ptrace denied): the hints are not observable")

    binary = os.environ.get("LLAMA_SERVER_BIN_PATH") or os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "build", "bin", "llama-server"))

    wrapper = os.path.join(os.path.dirname(trace), "trace-server.sh")
    with open(wrapper, "w") as f:
        f.write(f"#!/bin/sh\nexec {strace} -f -y -e trace=fadvise64,openat -o {trace} {binary} \"$@\"\n")
    os.chmod(wrapper, 0o755)

    sp = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
    sp.server_path = wrapper
    return sp


def stop_traced(server: ServerProcess) -> None:
    """strace detaches from the program it launched instead of killing it, so a traced server outlives stop().
    It is this test's own server on this test's own port, and nothing else on the box answers to that, so the
    port is what names it"""
    server.stop()

    for entry in glob.glob("/proc/[0-9]*/cmdline"):
        pid = int(entry.split("/")[2])

        if pid == os.getpid():
            continue

        try:
            with open(entry, "rb") as f:
                argv = f.read().split(b"\0")
        except OSError:
            continue

        if b"--port" in argv and str(server.server_port).encode() in argv:
            os.kill(pid, signal.SIGKILL)


def test_the_packs_do_not_stay_in_the_page_cache(tmp_path):
    """A pack is read once and its bytes are copied out: the read is direct, so those bytes never enter the page
    cache, and a filesystem that will not give O_DIRECT gets the fadvise instead. Either way a restore does not
    leave the conversation it installed sitting in the page cache."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    read_trace = str(tmp_path / "read.trace")

    server = make_server(cache_dir, str(tmp_path / "write.log"), group_tokens=GROUP_TOKENS)
    server.start()
    try:
        complete(server, PROMPT_A)
        settle_bytes(cache_dir, "pkp-")
    finally:
        server.stop()

    packs = glob.glob(os.path.join(cache_dir, "pkp-*.pack"))
    assert packs, f"precondition: no rows reached a pack: {sorted(os.listdir(cache_dir))[:6]}"

    server = traced_server(cache_dir, str(tmp_path / "read.log"), read_trace)
    server.server_port = phase_port(2)
    server.start()
    try:
        timings = complete(server, PROMPT_A)["timings"]
    finally:
        stop_traced(server)

    assert timings["cache_n"] > 0, f"precondition: the second run reused nothing: {timings}"

    with open(read_trace) as f:
        read = f.read()

    assert ODIRECT_PACK.search(read) or FADV_ON_PACK.search(read), \
        ("the rows a restore read could have stayed in the page cache: no pack was opened direct and no fadvise "
         f"on one was seen while they were read. Trace: {read.strip().splitlines()[-4:]}")

    # the record's payload is read the same way: the file is opened direct and its blocks land in a bounce, so the
    # pages a buffered read would have left behind are never read at all
    assert ODIRECT_SPILL.search(read), \
        ("the record a restore read went through the page cache: its payload was read buffered, one copy of it "
         f"left behind in the kernel. Trace: {read.strip().splitlines()[-4:]}")

    # and the bytes are out of the page cache, not merely hinted at: fincore asks the kernel how much of the file
    # it still holds. Only a pack big enough to matter is worth asking about: a few hundred KiB is reclaimed on
    # this box with or without the hint, so at that size the answer says nothing about the hint
    fincore = shutil.which("fincore")
    if fincore is not None:
        for path in packs:
            size = os.path.getsize(path)
            if size < 8 << 20:
                continue

            out = subprocess.run([fincore, "--bytes", "--noheadings", "--raw", "--output", "RES", path],
                                 capture_output=True, text=True)
            resident = int(out.stdout.strip() or 0)
            assert resident * 4 < size, \
                (f"the pack kept {resident} of its {size} bytes in the page cache after a restore read them: "
                 f"the rows are copied out, so those pages only charge the model's own")


def test_a_hybrid_restore_installs_its_non_row_state(tmp_path):
    """A hybrid record carries two things: the rows it names in groups, and a non-row state that is one row per
    sequence, not one per position. The rows go in first and the state is read after them - if the ladder left no
    cell for it the read fails with "failed to find N available cells" and the conversation is prefilled instead.

    And the restore must not ask for that second cell per token: at this model's 256-token context it would grow
    the pool past what the conversation needs (test_a_restore_needs_the_cells_its_prefill_needed pins that)."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    def serve(log: str) -> ServerProcess:
        sp = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
        sp.kv_unified = True          # the elastic pool only exists with a unified cache
        sp.pool_min_ctx = 4           # a floor far below what the conversation needs, so the growth is the ask
        sp.n_ctx = 256
        return sp

    prompt = FOX_SENTENCE * 5
    server = serve(str(tmp_path / "first.log"))
    server.start()
    try:
        complete(server, prompt)
        settle_bytes(cache_dir, "pkp-")
    finally:
        server.stop()

    log2 = str(tmp_path / "second.log")
    server = serve(log2)
    server.start()
    try:
        timings = complete(server, prompt)["timings"]
        text = read_log(log2)
    finally:
        server.stop()

    assert "failed to find" not in text, \
        (f"the restore put its rows in and then found no cells for its own state: "
         f"{log_lines(text, 'cells', 'pool', 'restored')[-6:]}")
    assert timings["cache_n"] > 0, f"the conversation was prefilled instead of restored: {timings}"


def test_a_restart_does_not_punch_what_the_last_process_already_punched(tmp_path):
    """A punch leaves the journal record that named the group, so the next process indexes the group again and
    punishes it again - reporting MiB it did not give back (production logged the same figure twice, 126558 MiB of
    row groups). A range that is already a hole counts as nothing and says nothing."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    server = make_server(cache_dir, str(tmp_path / "first.log"), group_tokens=GROUP_TOKENS)
    server.start()
    try:
        complete(server, PROMPT_A)
        settle_bytes(cache_dir, "pkp-")
    finally:
        server.stop()

    for path in glob.glob(os.path.join(cache_dir, "l2p-*")):
        os.remove(path)

    # the first start after the records were removed punches them
    log1 = str(tmp_path / "second.log")
    server = make_server(cache_dir, log1, group_tokens=GROUP_TOKENS)
    server.start()
    time.sleep(1.0)
    server.stop()
    text1 = read_log(log1)
    assert "punched" in text1, f"precondition: nothing was punched at the first start: {log_lines(text1, 'pack')[-4:]}"

    held = settled_pack_bytes(cache_dir)

    # and the next one finds holes where the groups were: it must not report them again
    log2 = str(tmp_path / "third.log")
    server = make_server(cache_dir, log2, group_tokens=GROUP_TOKENS)
    server.start()
    time.sleep(1.0)
    server.stop()
    text2 = read_log(log2)

    assert "punched" not in text2, \
        (f"a restart reported space the last process had already given back: "
         f"{log_lines(text2, 'punched')[-4:]}")
    assert settled_pack_bytes(cache_dir) == held, "the second start changed what the pack holds"


def test_a_grouped_record_restores_its_draft_state(tmp_path):
    """A v9 record carries the draft context's rows as groups and its non-row half as a partial. The partial was
    then installed a second time as a whole state, which a draft context refuses (its cells are not one sequence
    per row): the target's rows came back, the draft's blob did not, and the whole restore was thrown away."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    # the pair the record shape tests draft with: the target and a draft model that shares its vocab, so the
    # draft context really runs and its rows really become groups
    def draft_server(log: str) -> ServerProcess:
        sp = ServerPreset.stories15m_moe()
        sp.model_draft = DRAFT_MODEL
        sp.spec_type = "draft-simple"
        sp.n_gpu_layer = 0
        sp.n_threads = 2
        sp.n_slots = 1
        sp.n_ctx = 256
        sp.n_predict = 4
        sp.temperature = 0.0
        sp.cache_ram = 16
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = 256
        sp.cache_wt_tokens = WT_TOKENS
        sp.cache_group_tokens = GROUP_TOKENS
        sp.log_path = log
        sp.env = {"CUDA_VISIBLE_DEVICES": ""}
        return sp

    if not os.path.exists(DRAFT_MODEL):
        pytest.skip(f"draft test model not available: {DRAFT_MODEL}")

    prompt = FOX_SENTENCE * 4

    server = draft_server(str(tmp_path / "first.log"))
    server.start()
    try:
        complete(server, prompt)
        settle_bytes(cache_dir, "pkp-")
    finally:
        server.stop()

    log2 = str(tmp_path / "second.log")
    server = draft_server(log2)
    server.start()
    try:
        timings = complete(server, prompt)["timings"]
        text = read_log(log2)
    finally:
        server.stop()

    assert "failed to restore state with size" not in text, \
        (f"the restore threw the entry away on one of its parts: "
         f"{log_lines(text, 'restore', 'draft', 'L2:')[-6:]}")
    assert timings["cache_n"] > 0, f"a grouped record with a draft did not restore: {timings}"


def test_orphan_groups_are_punched_at_startup(tmp_path):
    """A directory left holding groups no record names - a crash between a record's write and its removal, or a
    replica that was punched late - used to keep them until some request happened to run the disk trim, which on
    an idle server is never. Seeding the store is the moment the records have spoken, so the punch belongs there."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    # a conversation with rows, then its records removed: the packs hold groups nothing names
    server = make_server(cache_dir, str(tmp_path / "first.log"), group_tokens=GROUP_TOKENS)
    server.start()
    try:
        complete(server, PROMPT_A)
        settle_bytes(cache_dir, "pkp-")
    finally:
        server.stop()

    records = glob.glob(os.path.join(cache_dir, "l2p-*"))
    assert records, f"precondition: the first run wrote no record: {sorted(os.listdir(cache_dir))}"
    for path in records:
        os.remove(path)

    held_before = pack_bytes(cache_dir, allocated=True)
    assert held_before > 0, f"precondition: the pack holds no blocks: {sorted(os.listdir(cache_dir))}"

    # a server that is started and stopped without a single request
    log = str(tmp_path / "second.log")
    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
    server.start()
    time.sleep(1.0)
    server.stop()

    text = read_log(log)
    held_after = pack_bytes(cache_dir, allocated=True)

    assert "punched" in text, \
        (f"nothing was punched at startup, so the groups no record names are still on the disk "
         f"({held_after} of {held_before} bytes held): {log_lines(text, 'pack', 'L2:')[-6:]}")
    assert held_after < held_before, \
        f"the punch was logged but the pack still holds {held_after} of its {held_before} bytes"


def test_dead_groups_are_punched_before_a_live_entry_is_evicted(tmp_path):
    """Over the disk budget the cache evicted the oldest spilled conversation while groups no record named any
    more still held their bytes on the same disk: the punch that would have paid for them ran only when there
    was nothing left to evict. The dead rows here are the ones a superseded record leaves behind, so a build
    that punches first keeps the live conversation and one that evicts first loses it.

    The live conversation is longer than one window: a record is cut from whole windows and a state under one
    window names no group, so no record can hold it (4d441af7ff). The checkpoint states are named from the store
    rather than rewritten (73d79316ad), so the dead bytes here are the row groups and states the superseded
    record held that the newest one does not name."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS, cache_tier_disk_mib=1)
    server.checkpoint_min_step = GROUP_TOKENS   # a checkpoint state at every window, so states go dead too
    server.n_ctx = 256                          # the model's training context, and the server refuses more
    # a MiB of disk: the trail a record carries is not what this measures, and its bytes would pay the overage
    server.cache_carry_ckpt_trail = False
    server.start()
    try:
        complete(server, PROMPT_A)
        # the same conversation, longer: its earlier record is superseded and what it named that the new one does
        # not is nobody's, which is exactly the space a punch gives back
        complete(server, PROMPT_A + "And then the fox went home. ")
        settle_bytes(cache_dir, "pkp-")
        tick_writer(server)     # apply the supersede: from here the old record's groups are reclaimable

        # now spend the budget with a live conversation, on a disk that already holds dead rows
        last = "The last conversation. " + BOAT_SENTENCE * 2
        complete(server, last)
        settle_bytes(cache_dir, "pkp-")

        tick_writer(server)
        text = log_until_groups_written(log, cache_dir)
    finally:
        server.stop()

    # the live conversation is on the disk or it is not: a second process can only answer from what the first
    # left there, and no RAM tier stands in for it
    server = make_server(cache_dir, str(tmp_path / "restart.log"), group_tokens=GROUP_TOKENS, cache_tier_disk_mib=1)
    server.checkpoint_min_step = GROUP_TOKENS
    server.n_ctx = 256
    server.start()
    try:
        back = complete(server, "The last conversation. " + BOAT_SENTENCE * 2)["timings"]
    finally:
        server.stop()

    lines     = text.splitlines()
    punches   = [i for i, line in enumerate(lines) if "punched" in line and ("row groups" in line or "checkpoint states" in line)]
    evictions = [i for i, line in enumerate(lines) if "removing oldest spilled entry" in line]

    assert punches, \
        ("the disk budget was spent on groups no record names and nothing was punched: the cache evicted live "
         f"conversations while dead rows sat on the same disk. {log_lines(text, 'L2:')[-8:]}")

    assert back["cache_n"] > 0, \
        (f"the live conversation did not survive the disk budget ({back['cache_n']} of {back['prompt_n']} tokens "
         f"reused after a restart) while {len(punches)} punch(es) and {len(evictions)} eviction(s) ran: dead groups "
         f"have to be given back before a conversation is. {[lines[i].strip()[19:120] for i in (punches + evictions)[:4]]}")


def test_a_reaped_conversation_writes_its_rows_again_from_the_seat(tmp_path):
    """The disk tier dropped a conversation that aged out while it was still live in a slot, and the punch that
    followed took the rows its write-through cursor still named. Nothing noticed: the seat went on writing records
    that pointed at bytes which were gone, and a record naming gone windows is one the cache can never read back -
    the cursor insists those windows are already on disk, so they are never extracted again. Continuing that
    conversation has to find that the ids the seat holds name nothing, start the list over and write the rows out of
    the seat's own KV, so that a later process can restore the whole of it again.

    A dense model, because the assertion is about the restore: a hybrid record carries checkpoint states as well,
    and a record whose checkpoint sits below the depth its row windows reach is a separate refusal, reported on
    its own.
    """
    model = dense_model_file()
    if model is None:
        pytest.skip(f"{DENSE_REPO_DIR} is not in the test cache; run the suite once without LLAMA_TESTS_SKIP_LOAD_ALL")

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=DENSE_WINDOW, reap_seconds=3, cache_tier_disk_mib=0,
                         model=model, alias=DENSE_ALIAS)
    server.n_slots = 2      # the request that runs the scheduler's pass cannot be the conversation being reaped
    server.start()
    try:
        complete_on_slot(server, 0, DENSE_PROMPT)
        settle_bytes(cache_dir, "pkp-")
        assert pack_bytes(cache_dir, allocated=True) > 0, \
            "the conversation never reached the disk, so there is nothing here to lose"

        time.sleep(3.5)
        # any request runs the pass that reaps. this one shares nothing with the first: a conversation that overlaps
        # another's tokens adopts its entry instead of leaving it to age out
        complete_on_slot(server, 1, BOAT_SENTENCE * 2)
        text = wait_for_log(log, "reaping spilled entry", timeout_s=20)
        assert "reaping spilled entry" in text, \
            f"nothing aged out, so the seat still names rows that are on disk. {log_lines(text, 'L2:')[-6:]}"

        # the rows themselves go with the record: the punch is the reason the ids become worthless
        text = wait_for_log(log, "of row groups no record names", timeout_s=20)
        assert "of row groups no record names" in text, \
            ("the reaped record's groups were not given back, so the ids the seat still holds name real rows and "
             f"there is nothing to fix. {log_lines(text, 'L2:')[-6:]}")

        # the conversation is this slot's still, still growing, and its cursor still names the punched rows. Short:
        # the dense preset's training context is 256 tokens and this prompt is already most of it
        again = complete_on_slot(server, 0, DENSE_PROMPT + "The bells rang. ", n_predict=2)

        server.stop()

        server = make_server(cache_dir, str(tmp_path / "restart.log"), group_tokens=DENSE_WINDOW, cache_tier_disk_mib=0,
                             model=model, alias=DENSE_ALIAS)
        server.n_slots = 2      # the same seat geometry as the process that wrote the rows: a span taken out of a
                                # 256-token slot is not installed into a 512-token one
        server.start()
        back = complete(server, DENSE_PROMPT + "The bells rang. ", n_predict=2)
    finally:
        server.stop()

    assert back["timings"]["cache_n"] >= 2 * DENSE_WINDOW, \
        (f"the continued conversation came back with {back['timings']['cache_n']} of {back['timings']['prompt_n']} "
         f"tokens after a restart: the rows its cursor named were punched with the record that aged out, and "
         f"nothing wrote them again. {log_lines(read_log(log), 'L2:')[-6:]}")
    assert back["content"] == again["content"], \
        f"the conversation answered differently after the restart ({again['content']!r} vs {back['content']!r})"


def test_a_slow_device_does_not_make_a_seat_rewrite_its_conversation(tmp_path):
    """A snapshot is submitted while the seat's previous batch is still with the writer, and the rows of that batch
    are not in the index yet. A check of what the store holds against the list a seat is writing has to count those
    ids as held, or a merely slow device reads as a lost conversation on nearly every boundary and the seat rewrites
    the whole thing from its own KV each time. The store holds a job's ids from the moment it is queued."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # a group's write takes far longer than the seat takes to reach its next boundary, so a snapshot always finds
    # the one before it still running: this model prefills at thousands of tokens a second
    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS, cache_tier_disk_mib=256,
                         extra_env={"LLAMA_SERVER_L2_GROUP_DELAY_MS": "300"})
    server.start()
    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_B)
        complete(server, PROMPT_A + TAIL_B)       # the first conversation, continued
        text = log_until_groups_written(log, cache_dir)
    finally:
        server.stop()

    assert GROUPS_NEW_COUNTS.search(text), \
        f"no batch landed at all, so the seat never had a store to consult ({log_lines(text, 'L2:')[-4:]})"

    reset = log_lines(text, "no longer holds")
    assert not reset, \
        (f"a healthy conversation rewrote itself {len(reset)} time(s) while the device was only slow: the ids of a "
         f"batch that has not finished yet are not gone from anything. {reset[:2]}")


def test_a_geometry_change_is_a_clean_miss_and_removes_nothing(tmp_path):
    """A record and a slot file are laid out for the geometry they were written under - the context per slot, how
    many sequences share it, the speculative draft's window, the draft model - and the key carries all of it. A run
    under another geometry used to find files it could not lay out and fail on them: "mismatched r row size" for
    every snapshot, and a slot restore that reported a failure, which is what deletes a slot file in a restore
    script. Now the other geometry's files are not read, not indexed and not removed, and coming back restores.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    def mk(parallel: int, log: str):
        sp = make_server(cache_dir, log, group_tokens=GROUP_TOKENS, cache_tier_disk_mib=0)
        sp.n_slots = parallel
        # the slot's cells are what the slot file holds: an idle pass would have given them back before the save
        sp.no_cache_idle_slots = True
        return sp

    log_a = str(tmp_path / "a.log")
    server = mk(2, log_a)
    server.start()
    try:
        assert complete_on_slot(server, 0, PROMPT_A)["timings"]["cache_n"] == 0
        settle_bytes(cache_dir, "pkp-")
        res = server.make_request("POST", "/slots/0?action=save", data={"filename": "geom.bin"})
        assert res.status_code == 200, f"the slot file could not be saved: {res.status_code} {res.body}"
    finally:
        server.stop()

    before = sorted(n for n in os.listdir(cache_dir) if n == "geom.bin" or n.startswith(("l2p-", "pkp-")))
    assert "geom.bin" in before, f"precondition: no slot file was written: {sorted(os.listdir(cache_dir))}"
    assert any(n.startswith("l2p-") for n in before), f"precondition: no record was written: {before}"

    # another geometry: the same model, one sequence instead of two
    log_b = str(tmp_path / "b.log")
    server = mk(1, log_b)
    server.start()
    try:
        miss = complete(server, PROMPT_A)["timings"]
        res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "geom.bin"})
    finally:
        server.stop()

    # the server's stdout is block buffered into the log file: a line is in it only once the process exits
    text = read_log(log_b)

    assert miss["cache_n"] == 0, f"the other geometry's record was read and laid out: {miss}"
    assert res.status_code == 200, \
        f"a file of another geometry was reported as a failed restore - which is what a script deletes: " \
        f"{res.status_code} {res.body}"
    assert log_lines(text, "another model or geometry"), \
        f"the skipped records were not said to be of another geometry: {log_lines(text, 'L2:')[-6:]}"
    assert log_lines(text, "written under another geometry"), \
        f"the slot file was not recognised as one of another geometry: {log_lines(text, 'L2:')[-6:]}"

    # the other geometry writes its own files, under its own key: what must not happen is any of the first
    # geometry's files going away
    after = set(n for n in os.listdir(cache_dir) if n == "geom.bin" or n.startswith(("l2p-", "pkp-")))
    assert not (set(before) - after), \
        f"a run under another geometry removed files of the first: {sorted(set(before) - after)}"

    # and back: the geometry that wrote them reads them again
    log_c = str(tmp_path / "c.log")
    server = mk(2, log_c)
    server.start()
    try:
        back = complete(server, PROMPT_A)["timings"]
        res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "geom.bin"})
        # the restore fills slot 0; the request above may have taken slot 1
        res_slot0 = res
    finally:
        server.stop()

    assert back["cache_n"] > 0, f"the geometry that wrote the record no longer restores from it: {back}"
    assert res.status_code == 200 and res.body.get("n_restored", 0) > 0, \
        f"the slot file of this geometry did not restore: {res.status_code} {res.body}"


def test_a_peer_of_another_geometry_is_neither_read_nor_removed(tmp_path):
    """A restore reads through the mover's staging or on the loop, and both are handed entries the index built;
    a record of another geometry is not one of them. A peer directory is where a stranger is most dangerous - a
    peer is read only, and its bytes are not this replica's to punch - so the reader here has an empty own
    directory, a peer holding one record of its own geometry and one of another, and the restore must come back
    from the peer with the stranger untouched: not read, not deleted, not punched.
    """
    own    = str(tmp_path / "own")
    peer   = str(tmp_path / "peer")
    othr   = str(tmp_path / "other")
    for d in (own, peer, othr):
        os.makedirs(d)

    # the peer's own record, written by a server of the reader's geometry
    server = make_server(peer, str(tmp_path / "peer.log"), group_tokens=GROUP_TOKENS)
    server.start()
    try:
        complete(server, PROMPT_B)
        settle_bytes(peer, "pkp-")
    finally:
        server.stop()

    # a record of another geometry, written where the reader cannot write, and copied into the peer's directory
    writer = make_server(othr, str(tmp_path / "other.log"), group_tokens=GROUP_TOKENS)
    writer.n_slots = 2
    writer.start()
    try:
        complete_on_slot(writer, 0, PROMPT_A)
        settle_bytes(othr, "pkp-")
    finally:
        writer.stop()

    strangers = sorted(n for n in os.listdir(othr) if n.startswith(("l2p-", "pkp-")))
    assert strangers, f"precondition: the other geometry wrote nothing: {os.listdir(othr)}"
    for name in strangers:
        shutil.copy2(os.path.join(othr, name), os.path.join(peer, name))

    def peer_files() -> dict:
        return {n: os.path.getsize(os.path.join(peer, n)) for n in sorted(os.listdir(peer))}

    before = peer_files()

    log = str(tmp_path / "reader.log")
    server = make_server(own, log, group_tokens=GROUP_TOKENS)
    server.cache_disk_peer = [peer]
    server.start()
    try:
        hit = complete(server, PROMPT_B)["timings"]
        text = read_log(log)
    finally:
        server.stop()

    assert hit["cache_n"] > 0, \
        (f"the peer's own record did not come back while a stranger sat beside it: {hit}. "
         f"{log_lines(text, 'peer', 'another model or geometry', 'L2:')[-6:]}")
    assert log_lines(text, "another model or geometry"), \
        (f"the peer's record of another geometry was not named as one: "
         f"{log_lines(text, 'L2:')[-6:]}")
    assert not log_lines(text, "not removing"), \
        f"a peer's file was refused as removable: {log_lines(text, 'not removing')[-3:]}"

    after = peer_files()
    assert not (set(before) - set(after)), \
        f"reading the peer removed files of another geometry: {sorted(set(before) - set(after))}"
    assert all(before[n] == after[n] for n in before), \
        (f"a peer's file changed size under a restore: "
         f"{[(n, before[n], after[n]) for n in before if after.get(n) != before[n]]}")
