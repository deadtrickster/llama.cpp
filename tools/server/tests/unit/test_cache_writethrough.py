import glob
import os
import re
import time

import pytest
from utils import *

# Write-through: the KV rows a request prefills reach the disk tier while the request is still running, not
# only when eviction frees the RAM holding them. Two properties, both read out of the server log: a prefill of
# N chunks produces N disk writes BEFORE the request finishes, and evicting it afterwards writes nothing new -
# the save adopts the file instead of copying the KV out of the pool a second time.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# one chunk of the write-through cursor, and the batch the prefill is cut into
WT_TOKENS = 32
N_BATCH = 32

# the RAM tier has to be small enough that a second conversation pushes the first out, and big enough that
# one entry (state + its prompt-end checkpoints) is not refused outright
RAM_MIB = 2

# whole-state write-through: one file per snapshot, the form the spill header layout reads (see
# test_cache_restore.py). Row groups are on by default, so these tests ask for the whole state explicitly; the
# grouped form has its own file, unit/test_cache_groups.py.
GROUP_OFF = 0

PROMPT_A = (
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 10
)

PROMPT_B = (
    "In a small village by the sea an old fisherman mended his nets every morning and told stories. " * 10
)

# the seat's own line, logged when the chunk is handed to the writer - inside the request, before its release
# line. The writer's completion lines ("L2: wrote through") are applied by the server thread whenever it next
# touches the pool, so some of them land after the release and a count of them is a count of what has been
# polled so far
WROTE = re.compile(r"wrote through\s+(\d+) tokens \([0-9.]+ MiB\) to the disk cache")
SKIPPED = re.compile(r"write-through skipped")
SPILLED = re.compile(r"L2: spilled\s+(\d+) tokens")
ADOPTED = re.compile(r"adopted the write-through file of (\d+) tokens")
STOPPED = re.compile(r"stop processing: n_tokens = (\d+)")
# the tier's own figure for what it may stage at once, logged once the cache is built: the permit is invisible
# otherwise until a pass is refused for it, which is exactly the reading that cost a GPU run
PERMIT = re.compile(r"write permit (\d+) MiB")


def spill_files(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def make_server(cache_dir: str, log: str, *, wt_tokens: int | None = WT_TOKENS,
                group_tokens: int = GROUP_OFF, cache_ram: int = RAM_MIB,
                n_batch: int = N_BATCH) -> ServerProcess:
    # wt_tokens=None leaves --cache-tier-wt-tokens out of the command line entirely, so the server's own default
    # is what the test measures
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
    sp.n_ctx = 512
    sp.n_batch = n_batch
    sp.n_ubatch = n_batch
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = cache_ram
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = wt_tokens
    sp.cache_group_tokens = group_tokens
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["timings"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def wait_for_log(path: str, needle: str, timeout_s: float = 15.0) -> str:
    """the log once it holds the line, or what it holds when the wait runs out. The server writes its log from a
    worker thread, so a line is in the file some time after the event; reading the file straight after the
    response sees a tail that is still on its way, and a loaded box is where that shows"""
    deadline = time.time() + timeout_s
    text = read_log(path)

    while needle not in text and time.time() < deadline:
        time.sleep(0.05)
        text = read_log(path)

    return text


def log_lines(text: str, *needles: str) -> list[str]:
    """the lines a verdict rests on, for the assertion message: a cache decision that did not happen is
    invisible in a count, so the failure has to say which lines the verdict was taken from"""
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def test_write_through_lands_during_prefill(tmp_path):
    """The rows go out chunk by chunk while the request runs. Without write-through the only disk write of
    a live conversation is the one its eviction makes, so the log holds no 'wrote through' line at all."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    server.start()
    timings = complete(server, PROMPT_A)
    # every chunk's line is ahead of the release's in the log, so once the release's is there they all are
    text = wait_for_log(log, "stop processing")
    server.stop()

    assert timings["cache_n"] == 0, "precondition: nothing was cached, the prompt had to be processed"
    n_prompt = timings["prompt_n"]

    writes = [int(n) for n in WROTE.findall(text)]
    assert len(writes) >= 3, \
        f"expected a write per prefill chunk of {WT_TOKENS} tokens over a {n_prompt}-token prompt, got {writes}"

    # increasing prefixes, each one covering everything before it
    assert writes == sorted(set(writes)), f"write-through prefixes out of order: {writes}"

    # chunks, not one write at the end: the first snapshot is well inside the prompt
    assert min(writes) * 2 <= n_prompt, \
        f"nothing was written before the tail of a {n_prompt}-token prompt: {writes}"

    # and the last one is still inside the request. the submit is the line that has to be inside it: the
    # matching completion line is logged by the reaper, which runs whenever the server thread next touches the
    # pool, so it can land after the release line
    assert text.rindex("to the disk cache") < text.index("stop processing"), \
        "the last write-through was submitted after the request finished"

    assert spill_files(cache_dir), f"no write-through file in {cache_dir}: {os.listdir(cache_dir)}"


def test_evicting_a_written_through_conversation_writes_nothing(tmp_path):
    """A conversation whose rows are already on disk leaves RAM without a spill: the save takes the file the
    request wrote instead of copying the state out of the pool again."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    server.start()
    try:
        complete(server, PROMPT_A)
        after_a = len(spill_files(cache_dir))
        assert after_a > 0, "precondition: A did not reach the disk tier during its request"
        assert not SPILLED.search(read_log(log)), "A was spilled, not written through"

        # the seat A held is what B needs, so A's entry is made room for here
        complete(server, PROMPT_B)
        # the line is logged by the server's log worker, which a loaded box can lag behind the response
        text = wait_for_log(log, "adopted the write-through file")
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "purging", "prompt cache", "cache ladder")
    assert ADOPTED.search(text), \
        "evicting A copied its KV again instead of adopting the file write-through had already left on disk:\n" \
        + "\n".join(evidence[-25:])
    assert not SPILLED.search(text), \
        f"a written-through conversation was spilled to disk again: {SPILLED.findall(text)}"


def test_auto_writes_no_whole_state(tmp_path):
    """The default (--cache-tier-wt-tokens -1, auto) never falls back to the whole-state snapshot: with row groups
    turned off there is nothing for auto to price, and a whole state every wt tokens is what the whole-state
    path costs, which is why the default is not simply "on". Passing 0 explicitly is the same path.

    The other half - that auto does write, in the grouped form, at a boundary it prices - is
    unit/test_cache_groups.py::test_the_default_server_writes_through_at_a_boundary_it_prices.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, wt_tokens=None)
    server.start()
    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_B)
        # a repeat of A hits the RAM tier, so the cache is demonstrably running while nothing above it reaches
        # disk: the assertions below say the snapshot is not happening, not that nothing is
        hit = server.make_request("POST", "/completion", data={
            "prompt": PROMPT_A, "n_predict": 4, "cache_prompt": True})
        assert hit.body["timings"]["cache_n"] > 0, \
            f"precondition: even the prompt cache was cold on a repeat, so nothing here proves anything: " \
            f"{hit.body}"
        text = read_log(log)
    finally:
        server.stop()

    assert not WROTE.search(text), \
        f"auto wrote a whole state (it prices a boundary only for row groups): {WROTE.findall(text)}"
    assert not ADOPTED.search(text)


def test_permit_exhausted_skips_and_the_request_completes(tmp_path):
    """A permit smaller than one snapshot cannot hold it, so the chunk is skipped, the writer is never
    waited on, and the reply still comes back."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    # a permit of one MiB: the first snapshot fits, everything staged behind it does not
    server.cache_wt_permit_mib = 1
    server.n_predict = 64
    server.start()
    try:
        timings = complete(server, PROMPT_A, n_predict=64)
        text = read_log(log)
    finally:
        server.stop()

    assert timings["predicted_n"] > 1, f"the reply was cut short: {timings}"
    assert SKIPPED.search(text) or WROTE.search(text), \
        "neither a write-through nor a skip was recorded: the permit did not bind anything"


def test_the_default_write_permit_holds_a_deep_conversation(tmp_path):
    """The permit is what decides whether a deep conversation's grouped record is written at all. At 1024 MiB a
    100k conversation staged 3427.9 MiB, the pass was refused, and a whole-state copy nothing reads was written
    in its place: 19.4 GB found on restart for 350k tokens against 9.9 GB with the permit raised (card-1 A/B). A
    CPU fixture stages a megabyte, so this pins the figure the tier says it uses rather than the refusal.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    server.start()
    try:
        text = wait_for_log(log, "write permit")
    finally:
        server.stop()

    found = PERMIT.search(text)

    assert found, "the tier never said what its write permit is:\n" + "\n".join(log_lines(text, "L2:")[-10:])
    assert int(found.group(1)) == 8192, \
        (f"the default write permit is {found.group(1)} MiB: a conversation past ~35k tokens stages more than "
         "1024 MiB, its grouped record is refused, and the eviction writes a whole-state copy nothing reads")


STAGE_WALK = re.compile(r"write-through walks (\d+) of (\d+) window\(s\)")
GROUPS_NEW = re.compile(r"\+\s*(\d+) of \d+ (?:row groups new|chunk row group)")


def _stage_run(cache_dir: str, stage_bytes: int | None) -> str:
    """one conversation through a grouped write-through, with the stage cap on or off; returns the log"""
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    os.makedirs(cache_dir)
    log = os.path.join(cache_dir, "server.log")

    # n_batch covers every window of this prompt, so one pass has a backlog worth capping
    server = make_server(cache_dir, log, group_tokens=32, n_batch=256)
    if stage_bytes is not None:
        server.env["LLAMA_SERVER_L2_WT_STAGE_BYTES"] = str(stage_bytes)
    server.start()
    try:
        complete(server, PROMPT_A)
        wait_for_log(log, "stop processing")
        # a second request makes the server thread touch the pool again, which is when the writer's completion
        # lines are applied: without it the last passes of a capped run are still in flight when the reply lands
        complete(server, "a", n_predict=1)
        wait_for_log(log, "stop processing")
        text = _settled_groups(log)
    finally:
        server.stop()
    return text


def _settled_groups(log: str, timeout_s: float = 20.0) -> str:
    """the log once its row-group count has stopped moving, so a count of what landed is not a count of what has
    been polled so far"""
    deadline = time.time() + timeout_s
    last, since, text = -1, time.time(), ""
    while time.time() < deadline:
        text = read_log(log)
        n = sum(int(x) for x in GROUPS_NEW.findall(text))
        if n != last:
            last, since = n, time.time()
        elif time.time() - since > 0.5:
            return text
        time.sleep(0.1)
    return text


def test_a_capped_pass_walks_fewer_windows_and_the_rows_still_land(tmp_path):
    """--cache-tier-wt-stage-mib bounds the row bytes one pass walks, so a snapshot of GBs is not one long copy on the
    server thread: the rest of its windows become the next pass's backlog. What must not change is the store's
    content - the same row groups reach it either way, only later."""
    capped = _stage_run(str(tmp_path / "capped"), stage_bytes=8192)   # 2 windows of ~4 KiB
    whole = _stage_run(str(tmp_path / "whole"), stage_bytes=None)

    walks = STAGE_WALK.findall(capped)
    assert walks, f"the cap never bit:\n" + "\n".join(log_lines(capped, "write-through", "wrote through"))
    assert all(int(n) < int(w) for n, w in walks), f"a capped pass walked every window: {walks}"
    assert max(int(w) for _, w in walks) >= 4, f"no backlog to cap, the run proves nothing: {walks}"
    assert not STAGE_WALK.search(whole), "the pass was capped without --cache-tier-wt-stage-mib"

    new_capped = sum(int(n) for n in GROUPS_NEW.findall(capped))
    new_whole = sum(int(n) for n in GROUPS_NEW.findall(whole))
    assert new_capped == new_whole > 0, \
        f"capping changed what reached the store: {new_capped} group(s) capped, {new_whole} whole"
