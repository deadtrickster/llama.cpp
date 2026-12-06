"""--cache-record-shape: the form of the snapshot a conversation's end, an eviction or a shutdown writes.

Grouped (the default) writes its rows into the packs and names them - the form write-through produces - so a
restore after a plain eviction or shutdown reads them through the row-group path. Whole writes one file holding the
whole state, which is what the tier did before the flag existed. A conversation whose rows cannot be read back from
a seat is written whole either way, so one tier holds both forms and a restore of either is correct.
"""

import glob
import os
import re
import shutil
import time

import pytest
from utils import *

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
RAM_MIB = 8
N_CTX = 512

PROMPT_A = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 10
# a second conversation: different text, so the two do not share a record name or a group
PROMPT_B = "A stream of cold water runs under the old stone bridge and the mill wheel turns all day. " * 10
# a third conversation: with the RAM tier this small, the save that follows it is what pushes the first one out of
# RAM, and that eviction is what writes a whole-state record
PROMPT_C = "Nine geese cross the field at dusk and the wind carries the sound of the mill down the valley. " * 10
# a fourth conversation: short enough for the model's 256-token window, and not a prefix of any other
PROMPT_D = "At the end of the lane a lamp burned all night and nobody ever came to turn it off. " * 6

PROMPT_A_EXT = PROMPT_A + " And then the quick brown fox jumps over the lazy dog again."

# a record's completion line, section by section: the main section of a grouped record is the state a span cannot
# carry, of a whole record it is the whole KV
WROTE = re.compile(
    r"L2: (?:wrote through|spilled|mirrored)\s+(\d+) tokens \(([\d.]+) MiB: main ([\d.]+), draft ([\d.]+), "
    r"checkpoints ([\d.]+) in (\d+), tail ([\d.]+)\)")
# the grouped marker: how many of a record's row groups were new, over how many it names
ROWGROUPS_NEW = re.compile(r"\+ (\d+) of (\d+) row groups new")
# the grouped restore, and the phase split it prints
ROWGROUP_RESTORE = re.compile(r"L2: restored\s+(\d+) tokens as (\d+) row group")
PHASES = re.compile(r"phases: rows read ([\d.]+) ms \(disk ([\d.]+), verify ([\d.]+)\), installed ([\d.]+) ms, "
                    r"record ([\d.]+) ms, total ([\d.]+) ms")
# the whole-state restore: one payload, in milliseconds
WHOLE_RESTORE = re.compile(r"L2: restored\s+(\d+) tokens \(([\d.]+) MiB\) in (\d+) ms")
SPILL_NAME = re.compile(r"-(\d+)-[0-9a-f]{16}\.spill$")
# the pack store's own payload total, from the summary it prints beside every batch that landed
PAYLOAD = re.compile(r"([\d.]+) MiB of payloads")


def metrics(server: ServerProcess) -> dict:
    """the tier's counters as /metrics reports them: the log line rounds to a tenth of a MiB, these do not"""
    res = server.make_request("GET", "/metrics")

    assert res.status_code == 200, f"/metrics failed: {res.body}"

    out = {}

    for line in res.body.splitlines():
        if line.startswith("llamacpp:cache_"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)

    return out


def make_server(cache_dir: str, log: str, *, shape: str | None = None, wt_tokens: int | None = 0,
                group_tokens: int = GROUP_TOKENS, n_predict: int = 4,
                attention: bool = False, cache_ram: int | None = None,
                reply_end: str | None = None, mem_log_ms: int | None = None) -> ServerProcess:
    if attention:
        # an attention-only model, already in the test cache: a whole-state record of a recurrent one resumes only
        # past its tip, and a test about the shape of a record wants the request to be served, not refused
        sp = ServerPreset.tinyllama2()
        sp.n_ctx = 256
    else:
        if not os.path.exists(MODEL):
            pytest.skip(f"test model not available: {MODEL}")
        sp = ServerProcess()
        sp.model_file = MODEL
        sp.model_hf_repo = None
        sp.model_hf_file = None
        sp.model_alias = "qwen4exp"
        sp.offline = True
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256 if attention else N_CTX
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = n_predict
    sp.cache_ram = RAM_MIB if cache_ram is None else cache_ram
    sp.slot_save_path = cache_dir
    sp.cache_disk = 256
    sp.kv_unified = True
    sp.cache_wt_tokens = wt_tokens        # None leaves the flag out: the server's own default is what is measured
    sp.cache_group_tokens = group_tokens
    sp.cache_record_shape = shape
    sp.cache_write_at_reply_end = reply_end
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if mem_log_ms is not None:
        sp.env["LLAMA_SERVER_MEM_LOG_MS"] = str(mem_log_ms)
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["timings"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def wait_for_log(path: str, needle: str, timeout_s: float = 15.0) -> str:
    """the log once it holds the line: the server writes it from a worker thread, so a line is in the file some
    time after the event that logged it"""
    deadline = time.time() + timeout_s
    text = read_log(path)

    while needle not in text and time.time() < deadline:
        time.sleep(0.05)
        text = read_log(path)

    return text


def spill_files(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def records(text: str) -> list[tuple[int, float, float, int]]:
    """(tokens, total MiB, main MiB, row groups named) for every record that landed"""
    out = []
    for m in WROTE.finditer(text):
        out.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), 0))
    for m in ROWGROUPS_NEW.finditer(text):
        if out:
            t = out[-1]
            out[-1] = (t[0], t[1], t[2], int(m.group(2)))
    return out


def write_a_conversation(cache_dir: str, log: str, prompt: str = PROMPT_A, shape: str | None = None,
                         attention: bool = False, extra: tuple = (), group_tokens: int = GROUP_TOKENS) -> None:
    """one server lifetime, with write-through off: the record is written when the reply ends. `extra` conversations
    follow in the same lifetime, which is what fills the RAM tier and evicts the first one"""
    server = make_server(cache_dir, log, shape=shape, attention=attention, group_tokens=group_tokens)
    server.start()
    try:
        complete(server, prompt)
        for more in extra:
            complete(server, more)
    finally:
        server.stop()


def wait_for_records(cache_dir: str, timeout_s: float = 10.0) -> list[str]:
    """the record a shutdown flushes lands as the process goes: wait for the file rather than race it"""
    deadline = time.time() + timeout_s
    files = spill_files(cache_dir)
    while not files and time.time() < deadline:
        time.sleep(0.1)
        files = spill_files(cache_dir)
    return files


def test_the_whole_shape_writes_one_file_and_restores_it(tmp_path):
    """--cache-record-shape whole with write-through off: the shutdown writes one file per conversation and the next
    process reads it back as one payload. The shutdown is the only edge this shape has, so it is what the test
    leans on."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "one.log")

    server = make_server(cache_dir, log, shape="whole")
    server.start()
    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_B)
    finally:
        server.stop()

    written = read_log(log)
    evidence_w = log_lines(written, "L2:", "flush:", "spilled", "mirror", "refus")
    assert wait_for_records(cache_dir), \
        (f"the shutdown wrote no record for a conversation still in its seat:\n" + "\n".join(evidence_w[-25:]))
    assert not ROWGROUPS_NEW.search(written), \
        f"the whole shape named row groups anyway:\n" + "\n".join(evidence_w[-25:])

    log2 = str(tmp_path / "two.log")
    server = make_server(cache_dir, log2, shape="whole")
    server.start()
    try:
        timings = complete(server, PROMPT_A_EXT)
        text = read_log(log2)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "row group", "phases")
    assert WHOLE_RESTORE.search(text), \
        f"the whole-state record did not come back as one payload:\n" + "\n".join(evidence[-25:])
    assert not ROWGROUP_RESTORE.search(text), \
        f"the whole shape restored through row groups anyway:\n" + "\n".join(evidence[-25:])
    assert not PHASES.search(text), \
        f"the whole shape printed the row-group phase line:\n" + "\n".join(evidence[-25:])
    assert timings["cache_n"] > 0, f"the conversation was not reused after the restart: {timings}"


ENTRIES = re.compile(r"cache ([\d.]+) \[(\d+) of (\d+) entries resident")
SPILLED = re.compile(r"L2: spilled\s+(\d+) tokens \(([\d.]+) MiB: main")


def test_the_whole_shape_with_a_ram_tier_keeps_the_entry_path(tmp_path):
    """The other half of the seat write: with a RAM tier the whole shape still puts the conversation in an entry and
    lets the spill write it, so nothing is read out of a seat twice and the restart path is the one it was."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "one.log")

    # the tier is sized for what an entry holds now: a record carries the conversation's checkpoint trail
    # (--cache-carry-ckpt-trail, on by default), so one entry is its state plus several states at one position
    server = make_server(cache_dir, log, shape="whole", mem_log_ms=100, cache_ram=64)
    server.start()
    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_B)   # takes the seat, so A goes into the cache
        complete(server, "tick", n_predict=1)
        written = read_log(log)
    finally:
        server.stop()

    # the seat writer never ran, and the shutdown spilled the entry instead: that is the entry path, unchanged
    written = read_log(log)
    evidence_w = log_lines(written, "L2:", "spilled", "wrote through", "refus")
    assert not log_lines(written, "wrote through"), \
        (f"the whole shape wrote from a seat although a RAM tier holds the conversation:\n"
         + "\n".join(evidence_w[-25:]))
    assert log_lines(written, "spilled") and SPILLED.search(written), \
        (f"the shutdown spilled no entry for the whole shape:\n" + "\n".join(evidence_w[-25:]))

    log2 = str(tmp_path / "two.log")
    server = make_server(cache_dir, log2, shape="whole")
    server.start()
    try:
        timings = complete(server, PROMPT_A_EXT)
        text = read_log(log2)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "row group", "phases")
    assert WHOLE_RESTORE.search(text), \
        f"the conversation did not come back after the restart:\n" + "\n".join(evidence[-25:])
    assert timings["cache_n"] > 0, f"nothing was reused after the restart: {timings}"


@pytest.mark.parametrize("wt", [0, -1])
def test_the_whole_shape_without_a_ram_tier_writes_from_the_seat(tmp_path, wt):
    """The production shape of a disk-only replica: --cache-ram 0, the whole record shape, no reply-end write, and
    write-through either off or on auto. Nothing is resident, so the shutdown has to write each conversation from
    its seat - without that a restart loses every one of them."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "one.log")

    server = make_server(cache_dir, log, shape="whole", cache_ram=0, reply_end="off", wt_tokens=wt)
    server.start()
    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_B)
    finally:
        server.stop()

    written = read_log(log)
    evidence_w = log_lines(written, "L2:", "flush:", "wrote through", "spilled", "refus")
    assert wait_for_records(cache_dir), \
        (f"the shutdown wrote nothing for a conversation no RAM tier holds:\n" + "\n".join(evidence_w[-25:]))

    if wt == 0:
        # write-through off: the only writer is the seat save, and the shape it was asked for is the whole state.
        # With -1 (auto) write-through keeps its own form, which is grouped - that is what it is for
        assert not ROWGROUPS_NEW.search(written), \
            f"the whole shape named row groups anyway:\n" + "\n".join(evidence_w[-25:])
        assert not glob.glob(os.path.join(cache_dir, "pkp-*.pack")), \
            f"the whole shape put rows in a pack: {sorted(os.listdir(cache_dir))[:8]}"

    log2 = str(tmp_path / "two.log")
    server = make_server(cache_dir, log2, shape="whole", cache_ram=0, reply_end="off", wt_tokens=wt)
    server.start()
    try:
        timings = complete(server, PROMPT_A_EXT)
        text = read_log(log2)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "row group", "phases")

    if wt == 0:
        assert WHOLE_RESTORE.search(text), \
            f"the whole-state record did not come back as one payload:\n" + "\n".join(evidence[-25:])
        assert not ROWGROUP_RESTORE.search(text), \
            f"the whole shape restored through row groups:\n" + "\n".join(evidence[-25:])
    else:
        # auto prices write-through, so the record the restart reads is the one write-through wrote: either form is
        # correct here, what matters is that a shutdown with no RAM tier left something to read
        assert WHOLE_RESTORE.search(text) or ROWGROUP_RESTORE.search(text), \
            f"the conversation did not come back after the restart:\n" + "\n".join(evidence[-25:])

    assert timings["cache_n"] > 0, f"nothing was reused after the restart: {timings}"


def test_an_eviction_leaves_the_rows_on_disk_not_a_whole_state(tmp_path):
    """With write-through off and the default shape, the snapshot a conversation's end writes is its row groups, so
    the seat it then loses leaves a record that restores through the row-group path."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "one.log")

    # a RAM tier too small to hold two conversations: the second one's save pushes the first out, and its record is
    # what serves the request that comes back
    server = make_server(cache_dir, log, cache_ram=1)
    server.start()
    try:
        complete(server, PROMPT_A)
        # the second conversation takes the seat, which is the edge that drops the first one's entry
        complete(server, PROMPT_B)
        # and back, past the tip of what A wrote, so the record is what serves it either way
        timings = complete(server, PROMPT_A_EXT)
        text = read_log(log)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "row group", "phases")
    recs = records(text)
    assert recs, f"no record landed at all:\n" + "\n".join(evidence[-25:])

    named = [r for r in recs if r[3] > 0]
    assert named, \
        (f"no record named row groups although the shape is the default: a conversation written when it stops is "
         f"written whole: {recs}\n" + "\n".join(evidence[-25:]))

    tokens, total, main, groups = max(named, key=lambda r: r[0])
    assert groups > 0, \
        (f"the {tokens}-token record names no row groups although the shape is the default: {recs}")

    restored = ROWGROUP_RESTORE.search(text)
    assert restored, \
        (f"the evicted conversation did not come back through its row groups: "
         f"{WHOLE_RESTORE.findall(text)}\n" + "\n".join(evidence[-25:]))
    assert PHASES.search(text), \
        f"the grouped restore printed no phase line:\n" + "\n".join(evidence[-25:])
    assert timings["cache_n"] > 0, f"the conversation was not reused after the eviction: {timings}"


def test_the_whole_shape_writes_no_row_groups(tmp_path):
    """--cache-record-shape whole with grouping on: nothing of the row-group machinery runs for a conversation that
    stops, so the tier holds one file per conversation and no packs - the form it had before the flag existed."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "one.log")

    server = make_server(cache_dir, log, shape="whole")
    server.cache_spill_seconds = 1   # the writer runs for a resident entry within a second of it going idle
    server.start()
    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_B)
    finally:
        server.stop()

    written = read_log(log)
    evidence = log_lines(written, "L2:", "row group", "wrote through", "spilled")
    assert not ROWGROUPS_NEW.search(written), \
        f"the whole shape named row groups anyway:\n" + "\n".join(evidence[-25:])
    assert not glob.glob(os.path.join(cache_dir, "pkp-*.pack")), \
        (f"the whole shape put the conversation's rows in a pack: {sorted(os.listdir(cache_dir))[:8]}")
    assert wait_for_records(cache_dir), \
        f"the whole shape wrote no record at all: {sorted(os.listdir(cache_dir))[:6]}"


def test_a_whole_record_and_a_grouped_one_restore_the_same_way(tmp_path):
    """A tier that survived the upgrade holds both forms: an older whole-state file next to a grouped one. Both
    have to restore, and both have to answer what a full prefill answers."""
    # one directory, two lifetimes: the first writes a whole-state record (grouping off, the form the tier had
    # before the flag), the second a grouped one, so the stores number their files one after the other
    tier = str(tmp_path / "tier")
    os.makedirs(tier)

    write_a_conversation(tier, str(tmp_path / "whole.log"), PROMPT_A, shape="whole", group_tokens=0)
    write_a_conversation(tier, str(tmp_path / "grouped.log"), PROMPT_B, shape=None)

    assert len(spill_files(tier)) >= 2, \
        f"the tier does not hold both records: {sorted(os.listdir(tier))[:8]}"

    log = str(tmp_path / "read.log")
    server = make_server(tier, log)
    server.start()
    try:
        timings_a = complete(server, PROMPT_A_EXT)
        timings_b = complete(server, PROMPT_B)
        text = read_log(log)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "row group", "phases")
    assert WHOLE_RESTORE.search(text), \
        f"the whole-state record of the mixed tier did not restore:\n" + "\n".join(evidence[-25:])
    assert ROWGROUP_RESTORE.search(text), \
        f"the grouped record of the mixed tier did not restore:\n" + "\n".join(evidence[-25:])
    assert timings_a["cache_n"] > 0 and timings_b["cache_n"] > 0, \
        f"a conversation of the mixed tier was not reused: A {timings_a} B {timings_b}"

    # and the answers are the answers of a full prefill, not bytes of the wrong form installed at the right place
    empty = str(tmp_path / "empty")
    os.makedirs(empty)
    server = make_server(empty, str(tmp_path / "empty.log"))
    server.start()
    try:
        res_a = server.make_request("POST", "/completion", data={
            "prompt": PROMPT_A_EXT, "n_predict": 4, "cache_prompt": False})
        res_b = server.make_request("POST", "/completion", data={
            "prompt": PROMPT_B, "n_predict": 4, "cache_prompt": False})
    finally:
        server.stop()

    log = str(tmp_path / "read.log")
    server = make_server(tier, log)
    server.start()
    try:
        again_a = server.make_request("POST", "/completion", data={
            "prompt": PROMPT_A_EXT, "n_predict": 4, "cache_prompt": True})
        again_b = server.make_request("POST", "/completion", data={
            "prompt": PROMPT_B, "n_predict": 4, "cache_prompt": True})
    finally:
        server.stop()

    assert again_a.body["content"] == res_a.body["content"], \
        (f"the whole-state record of the mixed tier answered differently from a full prefill:\n"
         f"  restored: {again_a.body['content']!r}\n  empty:    {res_a.body['content']!r}")
    assert again_b.body["content"] == res_b.body["content"], \
        (f"the grouped record of the mixed tier answered differently from a full prefill:\n"
         f"  restored: {again_b.body['content']!r}\n  empty:    {res_b.body['content']!r}")


def test_a_grouped_record_written_when_the_reply_ended_survives_a_restart(tmp_path):
    """The other edge: the record a conversation writes when its reply ends is there for the next process, and it
    is the row groups - so the first request after a restart reads them instead of one whole state."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    write_a_conversation(cache_dir, str(tmp_path / "one.log"), PROMPT_A)

    log = str(tmp_path / "two.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        timings = complete(server, PROMPT_A)
        text = read_log(log)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "row group", "phases")
    assert ROWGROUP_RESTORE.search(text), \
        (f"the record of the last process did not come back through its row groups: "
         f"{WHOLE_RESTORE.findall(text)}\n" + "\n".join(evidence[-25:]))
    assert PHASES.search(text), \
        f"the grouped restore printed no phase line:\n" + "\n".join(evidence[-25:])
    assert timings["cache_n"] > 0, f"nothing was reused after the restart: {timings}"


def test_a_second_turn_rewrites_no_group_the_first_one_wrote(tmp_path):
    """The groups of a conversation are written once: the record a later turn writes names the same windows and
    adds only the ones past them, so a five-turn conversation does not rewrite its history."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "wearturns.log")

    server = make_server(cache_dir, log)
    server.start()
    first = ""
    try:
        reply = server.make_request("POST", "/completion", data={
            "prompt": PROMPT_A, "n_predict": 8, "cache_prompt": True}).body["content"]
        first = PROMPT_A + reply + " Next:"
        server.make_request("POST", "/completion", data={
            "prompt": first, "n_predict": 8, "cache_prompt": True})
        text = read_log(log)
    finally:
        server.stop()

    # the shutdown writes whatever the last turn staged, so read the log again once the process is gone
    text = read_log(log)

    new = [(int(a), int(b)) for a, b in ROWGROUPS_NEW.findall(text)]
    assert new, f"no record named row groups:\n" + "\n".join(log_lines(text, "L2:")[-25:])

    written = [n for n, _ in new]
    total   = [t for _, t in new]

    assert written[0] == total[0], \
        (f"the first record of the conversation claimed {written[0]} of {total[0]} groups as new: it writes the whole "
         f"history once, so every group it names is new {new}")
    assert all(n == 0 for n in written[1:]), \
        (f"a later record rewrote groups an earlier one had already written: {new}. The rows are content addressed, so "
         f"a window this conversation already put on disk is named, not written again")


def wait_for_release(log: str, n: int, timeout_s: float = 15.0) -> None:
    """a slot stops processing a moment after its reply is dispatched, and only then is its conversation evictable;
    the idle valve at the next launch is what releases it, so every request here waits for the one before it"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if read_log(log).count("stop processing") >= n:
            return
        time.sleep(0.01)
    pytest.fail(f"the slot never finished releasing a conversation:\n"
                + "\n".join(log_lines(read_log(log), "slot")[-10:]))


def test_a_finished_conversation_is_released_when_no_writer_will_walk_it(tmp_path):
    """With write-through off and the reply-end write off nothing ever writes a conversation's windows, so counting
    them as a walk still in progress held the idle valve off for good and the conversation's cells stayed resident.
    The release at the next request is what puts it in the tier - and it takes an entry now, so nothing is written."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "release.log")

    server = make_server(cache_dir, log, reply_end="off", cache_ram=64)
    # two seats: a conversation is only released when the launch is not reusing its own seat, so the next request
    # has to land on another one for the release to happen at all
    server.n_slots = 2
    server.start()
    try:
        complete(server, PROMPT_A)
        wait_for_release(log, 1)
        complete(server, PROMPT_B)
        wait_for_release(log, 2)
        complete(server, PROMPT_C)
        text = read_log(log)
        on_disk = spill_files(cache_dir)
    finally:
        server.stop()

    assert not log_lines(text, "keeps its cells"), \
        ("the idle valve was told a walk was pending while no writer would ever walk it:\n"
         + "\n".join(log_lines(text, "cache_idle_s", "walk")[-10:]))
    assert re.search(r"prompt cache: save = \d+, load = \d+, f_keep = [-\d.]+, f_sim = [-\d.]+, [1-9]\d* entries",
                     text), \
        ("nothing was released into the tier: the conversation the second request displaced is still in the pool:\n"
         + "\n".join(log_lines(text, "prompt cache:")[-10:]))
    assert not on_disk, f"a release that the tier can hold wrote to the disk: {on_disk}"


def test_a_grouped_record_from_the_seat_with_a_ram_tier_and_no_reply_end_write(tmp_path):
    """A tier too small to hold the state hands the conversation to the seat, in the configured shape: write-through
    and the reply-end write are off, and the record it still owes is grouped - written from the seat - so the next
    process reads its rows. A tier that can hold it writes nothing, which is the test below."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    # 1 MiB of tier against 0.43 MiB states: the first conversation it takes is the second's refusal, so the release
    # that refuses is the seat write under test. No write-through, no reply-end write: the release is the only writer
    grew_path = str(tmp_path / "grow.log")
    server = make_server(cache_dir, grew_path, cache_ram=1, reply_end="off")
    server.n_slots = 2
    server.start()
    try:
        # three 0.43 MiB states fill a 1 MiB tier, and the release at the fourth launch is the one it refuses
        for i, prompt in enumerate((PROMPT_A, PROMPT_B, PROMPT_C, PROMPT_D)):
            complete(server, prompt)
            wait_for_release(grew_path, i + 1)
        mid = spill_files(cache_dir)
        grew = read_log(grew_path)
    finally:
        server.stop()

    assert mid, \
        f"the release wrote nothing while the server was still up: {sorted(os.listdir(cache_dir))[:6]}"
    assert ROWGROUPS_NEW.search(grew), \
        ("the record was not grouped even though that is the configured shape, so it went out as a whole state:\n"
         + "\n".join(log_lines(grew, "L2:", "row group", "prompt cache:")[-25:]))

    # the third conversation is the one the tier refused, so its record is the one on disk: the rows are read back
    # out of the packs. The reader has the same two seats as the writer - a record's key covers the slot geometry,
    # so a one-seat reader is a different geometry and would not index these at all
    log = str(tmp_path / "read.log")
    server = make_server(cache_dir, log, cache_ram=1, reply_end="off")
    server.n_slots = 2
    server.start()
    try:
        timings = complete(server, PROMPT_C)
        text = read_log(log)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "row group", "phases")
    assert ROWGROUP_RESTORE.search(text), \
        (f"the record did not come back through its row groups: {WHOLE_RESTORE.findall(text)}\n"
         + "\n".join(evidence[-25:]))
    assert timings["cache_n"] > 0, f"nothing was reused after the restart: {timings}"


def test_a_grouped_conversation_the_ram_tier_holds_writes_no_disk(tmp_path):
    """The shape does not outrank the tier: a conversation the RAM tier can hold goes into an entry at its release,
    and the seat writes nothing - the disk sees nothing while the server runs, whatever the shape says."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "held.log")

    server = make_server(cache_dir, log, cache_ram=64, reply_end="off")
    server.n_slots = 2
    server.start()
    try:
        complete(server, PROMPT_A)
        wait_for_release(log, 1)
        complete(server, PROMPT_B)
        wait_for_release(log, 2)
        complete(server, PROMPT_C)
        text = read_log(log)
        on_disk = spill_files(cache_dir)
        packs = glob.glob(os.path.join(cache_dir, "pkp-*.pack"))
    finally:
        server.stop()

    assert re.search(r"prompt cache: save = \d+, load = \d+, f_keep = [-\d.]+, f_sim = [-\d.]+, [1-9]\d* entries",
                     text), \
        ("precondition: nothing was released, so nothing tested the tier:\n"
         + "\n".join(log_lines(text, "prompt cache:")[-10:]))
    assert not on_disk, \
        f"the RAM tier could hold the conversation and a record was written while it ran: {on_disk}"
    assert not packs, f"the RAM tier could hold the rows and they went to the packs: {packs}"
    assert not log_lines(text, "L2: wrote through", "L2: spilled"), \
        ("the RAM tier could hold the conversation and the seat wrote a record anyway:\n"
         + "\n".join(log_lines(text, "L2:")[-25:]))


def test_a_shutdown_with_write_through_off_writes_the_rows(tmp_path):
    """A conversation still in its seat when the server stops - its reply never finished, so no end-of-turn write
    ran - is written by the shutdown in the configured shape, not as a whole state."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "stop.log")

    server = make_server(cache_dir, log, n_predict=512)
    server.start()
    try:
        # long enough that the reply is still running when the server is asked to stop, so the only writer is the
        # shutdown's own flush
        server.make_request("POST", "/completion", data={
            "prompt": PROMPT_A, "n_predict": 512, "cache_prompt": True, "stream": False}, timeout=2)
    except Exception:
        pass  # the request is cut by the stop below, which is the point
    finally:
        server.stop()

    text = read_log(log)
    evidence = log_lines(text, "L2:", "row group", "wrote through", "spilled")

    assert spill_files(cache_dir), \
        f"the shutdown wrote nothing for a conversation still in its seat: {sorted(os.listdir(cache_dir))[:6]}"
    assert ROWGROUPS_NEW.search(text), \
        (f"the shutdown wrote no row groups for the conversation it was holding:\n"
         + "\n".join(evidence[-25:]))


def test_the_default_tier_writes_grouped_records_and_no_write_through(tmp_path):
    """The shipped defaults, pinned: records grouped and write-through off. Grouped is the form the row-group
    restore reads and the one the card-1 A/B measured; write-through off keeps a boundary's worth of non-row
    state off the disk at every turn. Both are the same paths the flags select, so this pins the default.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, shape=None, wt_tokens=None)
    server.start()
    try:
        complete(server, PROMPT_A)
        text = wait_for_log(log, "records grouped")
    finally:
        server.stop()

    assert re.search(r"write-through off, records grouped", text), \
        ("the default tier is not the grouped shape with write-through off:\n"
         + "\n".join(log_lines(text, "L2:")[-10:]))
    # one write for one conversation, at its reply's end: with a write-through boundary there would be one per
    # chunk, which is the cadence this default is not
    writes = log_lines(text, "slot prompt_write")

    assert len(writes) == 1, \
        (f"the default tier wrote {len(writes)} times for one conversation, not the reply-end write alone:\n"
         + "\n".join(writes[:6]))


def test_the_wear_line_counts_the_rows_a_grouped_pass_wrote(tmp_path):
    """[l2-wear] is the figure an operator reads for what the tier cost, so every row byte that reached a pack is in
    it, whether or not the record that meant to name it survived. Measured on card 1 with the old accounting:
    `rows 0.0` while 9115 MiB of row payloads sat in the packs and every restore read them back. The counters are
    read off /metrics because the log line rounds to a tenth of a MiB and this conversation's rows are smaller.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # write-through on, so rows land turn after turn and a record can be superseded before its completion is
    # applied - which is the pass whose bytes the old accounting charged to nobody
    server = make_server(cache_dir, log, wt_tokens=GROUP_TOKENS)
    server.server_metrics = True
    server.start()
    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_B)

        # the writer appends on its own thread: read until two scrapes agree, so the figure is the quiescent one
        was = None
        wear = metrics(server)
        for _ in range(100):
            now = metrics(server)
            if was is not None and now == wear:
                break
            was, wear = wear, now
            time.sleep(0.05)
    finally:
        server.stop()

    rows = sum(v for k, v in wear.items()
               if 'kind="rows"' in k or 'kind="draft_rows"' in k or 'kind="chunk_rows"' in k)

    text = read_log(log)
    # the pack store's own total, off the lines a ROW batch prints: a checkpoint state's line carries its own
    # store's summary, and the two are different files
    payload = [float(PAYLOAD.search(line).group(1)) for line in text.splitlines()
               if "row group" in line and PAYLOAD.search(line)]

    assert payload, "precondition: no row group reached a pack:\n" + "\n".join(log_lines(text, "L2:")[-20:])

    in_packs = max(payload) * 1024.0 * 1024.0

    assert in_packs > 1024.0, f"precondition: the packs hold only {in_packs:.0f} bytes of rows"
    assert rows == pytest.approx(in_packs, abs=1024.0), \
        (f"the tier counts {rows / 1048576.0:.3f} MiB of rows and the packs hold {in_packs / 1048576.0:.3f} MiB:"
         " a pass whose record never landed was charged to nobody")

