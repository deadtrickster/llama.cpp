import glob
import os
import re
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
# Restoring a grouped record is 4d: a record that names groups is refused by the read paths and the
# conversation is saved the old way as well, so these tests assert what 4c promises (writes) and that nothing
# that worked before stopped working (test_grouped_server_still_serves_and_restores).

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32
N_BATCH = 32

# small enough that a conversation's own state is most of the RAM tier, big enough that the entry is not
# refused outright (see test_cache_writethrough.py for the same trade-off)
RAM_MIB = 2

# the prefix two conversations share, and the tails where they part company
SHARED = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 8
TAIL_A = "A grey owl watched from the barn roof as the last light went out of the sky. " * 2
TAIL_B = "A red boat rocked at its mooring while the tide came in over the flat stones. " * 2

PROMPT_A = SHARED + TAIL_A
PROMPT_B = SHARED + TAIL_B

PACK_PREFIX = "pkp-"
GROUPS_NEW = re.compile(r"row groups new")
WROTE = re.compile(r"L2: wrote through\s+(\d+) tokens")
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
                wt_tokens: int = WT_TOKENS, port: int | None = None) -> ServerProcess:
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
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_disk = 256
    sp.cache_wt_tokens = wt_tokens
    sp.cache_group_tokens = group_tokens
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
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
    off_after_a = settle_bytes(off_dir, "l2p-")
    complete(server, PROMPT_B)
    off_after_b = settle_bytes(off_dir, "l2p-")
    off_text = read_log(off_log)
    server.stop()

    assert dir_bytes(off_dir, PACK_PREFIX) == 0, \
        "--cache-group-tokens 0 wrote a pack file; the flag is not inert"
    off_growth = off_after_b - off_after_a
    assert off_growth > 0, f"the whole-state path wrote nothing for conversation B: {log_lines(off_text, 'L2:')[-8:]}"

    # the number phase 4 exists for. a shared prefix of most of the prompt means the group path should cost a
    # small fraction of what copying the whole state again costs
    assert growth * 3 < off_growth, \
        f"groups wrote {growth} bytes where whole-state write-through wrote {off_growth}: " \
        f"expected the group path to cost less than a third of it"

    # and the answers are the same either way: content-addressing rows must not change what the model says
    assert body_a_on["content"] == body_a_off["content"], \
        f"groups changed the answer: {body_a_on['content']!r} != {body_a_off['content']!r}"


def test_grouped_server_still_serves_and_restores(tmp_path):
    """4c writes groups and 4d reads them, so a grouped record is refused by the restore paths - and the
    conversation is still saved the whole-state way when its seat is released. That has to hold: a server with
    the flag on must restart and pick its conversations up, and must never answer from half a state.

    The line that says a record was refused by name appears only if something tried to restore one; a record
    the indexer skipped is logged at startup instead. Either way the outcome under test is the response."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, group_tokens=GROUP_TOKENS)
    server.start()
    first = complete(server, PROMPT_A)
    server.stop()

    # same directory, new process: whatever the run left behind is what a successor has to work with
    log2 = str(tmp_path / "server2.log")
    server = make_server(cache_dir, log2, group_tokens=GROUP_TOKENS)
    server.start()
    second = complete(server, PROMPT_A)
    text = read_log(log2)
    server.stop()

    assert second["content"] == first["content"], \
        f"after a restart the answer changed: {second['content']!r} != {first['content']!r}"

    # the grouped records are visible on the log and are not trusted: either the indexer skipped them at
    # startup, or a load refused one - both say so
    said = log_lines(text, GROUPED_ON_DISK.pattern, GROUPED_MISS.pattern)
    restored = log_lines(text, "L2: restored")

    assert said or restored, \
        f"after a restart the log says nothing about the records on disk: {log_lines(text, 'L2:')[-8:]}"

    if restored:
        # a whole-state restore happened (the seat's save wrote one): then it has to be a real restore, with
        # the second run reusing the prefix rather than recomputing it
        assert second["timings"]["cache_n"] > 0, \
            f"a state was restored but the request processed everything: {second['timings']}"
