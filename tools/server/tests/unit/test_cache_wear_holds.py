import os
import re
import time

import pytest
from utils import *

# [wear] a write the tier makes for nothing, and the reference it gave back too early.
#
# A save of a longer prompt drops every entry its prompt contains - including one whose write has not landed yet.
# The entry was the only thing that would ever read that file, so the file goes as an orphan and the bytes the
# writer thread just copied - the record and the row groups it appended - were written for nothing. The other
# pickers of a victim (lru_find_inactive_first, release_superseded, trim_disk) all skip an entry that is writing;
# alloc() was the one that did not.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 8

# a write that landed after its entry went: the file is unlinked and everything it wrote is dead
ORPHAN = re.compile(r"dropping the orphaned file")
# the grouped pass refused by --cache-wt-permit-mib, which is what routes a save to alloc() with the write in flight
PERMIT_FULL = re.compile(r"permit full")
# a record's rows: how many of the list the store had never seen, the MiB behind them, and the store's own count of
# what it is keeping next to what is still named by something
ROWS_NEW = re.compile(r"\+\s+(\d+) of (\d+) row groups? new, ([0-9.]+) MiB written "
                      r"\((\d+) pack\(s\), (\d+) group\(s\) \((\d+) referenced\)")
# the punch that takes rows no record names any more
PUNCHED_ROWS = re.compile(r"punched ([0-9.]+) MiB of row groups no record names")
SUPERSEDED = re.compile(r"releasing a superseded snapshot of (\d+) tokens")
RECORD = re.compile(r"L2: (?:wrote through|spilled|mirrored)\s+(\d+) tokens")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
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
    sp.n_ctx = 1024
    # the dummy is trained at 256 tokens and the server caps a seat at that, which is too short for a conversation
    # to chain several records over its own earlier ones - the shape these tests are about
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 16
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    # no disk budget: with one, a punch waits for the dead part to reach a slice of the limit, and these tests are
    # about what a write costs, not about whether the budget asked for it in time
    sp.cache_disk = -1
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int | None = None) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": server.n_predict if n_predict is None else n_predict,
        "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def read(log: str) -> str:
    with open(log) as f:
        return f.read()


def turn_grow(server: ServerProcess, prompt: str, turn: int) -> str:
    body = complete(server, prompt)
    return prompt + body["content"] + f" Filler for turn {turn}, the river went on and a boat passed by."


def rows(text: str) -> dict:
    """what the row store was asked for and what a punch took back, over one run"""
    new = [(int(m[0]), int(m[1]), float(m[2]), int(m[4]), int(m[5])) for m in ROWS_NEW.findall(text)]
    last = new[-1] if new else (0, 0, 0.0, 0, 0)
    return {
        "passes":     len(new),
        "new":        sum(n for n, _, _, _, _ in new),
        "mib":        round(sum(b for _, _, b, _, _ in new), 3),
        # the store as the tier itself counts it at the last row-group landing: kept, and named by something
        "groups":     last[3],
        "referenced": last[4],
        "dead":       last[3] - last[4],
        "recs":       len(RECORD.findall(text)),
        "superseded": len(SUPERSEDED.findall(text)),
        "punched":    len(PUNCHED_ROWS.findall(text)),
        "punched_mib": round(sum(float(m) for m in PUNCHED_ROWS.findall(text)), 3),
        "orphaned":   len(ORPHAN.findall(text)),
    }


def drive(cache_dir: str, log: str, prompt: str, turns: int, idle_on: int = 0, **kw) -> str:
    """one process, one conversation, `turns` turns, starting from `prompt`: the conversation grows over its own
    records, which is the shape both defects come from. `idle_on` keeps the loop turning on an unrelated
    conversation for that many passes afterwards, which is what lets the idle safety net see the conversation go
    quiet (the loop only passes when there is work). Returns the prompt it ended on."""
    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        for turn in range(turns):
            prompt = turn_grow(server, prompt, turn)
        for _ in range(idle_on):
            time.sleep(0.5)
            complete(server, "Fish and ships and sealing wax, cabbages and kings.", n_predict=2)
        time.sleep(1.0)   # the write lands on its own thread and the loop applies it
    finally:
        server.stop()
    return prompt


# a permit small enough that a pass whose write is still being copied is refused, which is the production case
# --cache-wt-permit-mib's own help text describes: "a permit under that refuses its grouped record, so the
# eviction writes a whole-state copy nothing reads instead"
STALL_MS = 2500
STALL = {"LLAMA_SERVER_L2_WRITE_STALL_MS": str(STALL_MS)}


def test_a_save_of_a_longer_prompt_keeps_an_entry_whose_write_is_in_flight(tmp_path):
    """alloc() drops the entries the prompt it is saving contains. One of them can be a write-through entry whose
    file has not landed yet: dropping it orphans the write, so the record and the rows its writer thread appended
    are bytes nobody will ever read. Every other victim-picker skips a writing entry; this is alloc()'s loop."""
    cache = str(tmp_path / "orphan")
    os.makedirs(cache)

    log = str(tmp_path / "orphan.log")
    drive(cache, log, PROMPT, turns=8, cache_wt_permit_mib=1, env=dict(STALL))

    got = rows(read(log))

    # precondition: a write really was in flight while a later save ran - without the refusal the two never meet
    assert PERMIT_FULL.search(read(log)), f"the permit never refused a pass, so nothing was in flight: {got}"
    # the defect: the in-flight entry went with its write still running
    assert got["orphaned"] == 0, (
        f"a write-through entry was dropped while its write was in flight, so {got['orphaned']} file(s) and "
        f"everything they wrote were thrown away: {got}")
