import os
import re
import time

import pytest
from utils import *

# --cache-ram is a budget on what the RAM tier maps, not on what its entries say they use. Two ways it was not
# honoured: the limit compared the bytes an entry uses while its buffers mapped whole slabs, and a slow writer kept
# every spilled entry resident until its file landed, so the tier grew with the disk's backlog. Both are read off
# the [mem] line, which carries its figures in MiB for a tier this size.

MEM_LOG_MS = "100"

# rss, state bufs in use, cache, pooled - MiB
MEM = re.compile(r"MiB: rss (\d+), live (\d+), cache (\d+), pooled (\d+)")

SENT = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. ",
    "In a small village by the sea an old fisherman mended his nets every morning and told stories. ",
    "A white rocket left the pad at dawn and climbed through three layers of cloud toward the station. ",
    "Deep in the forest a quiet cabin stood between two pines and a stream that never froze. ",
    "The old library kept its clocks a minute slow so nobody would ever leave in a hurry. ",
    "On the harbor wall a cat watched the fishing boats come home one by one at dusk. ",
    "A baker rose at four each day to shape the loaves his grandfather had taught him to make. ",
    "The mountain road switched back eleven times before it reached the small stone chapel. ",
]


def tier_server(cache_dir: str, log: str, *, cache_ram: int, env: dict | None = None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 8192       # a pool that holds several conversations, so a refused save never becomes a forced one
    sp.kv_unified = True
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.cache_ram = cache_ram
    sp.cache_disk = 512
    # write-through off (the window too: it is on by default): every conversation lands in the RAM tier at its
    # release, which is the tier under test
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.slot_save_path = cache_dir
    sp.log_path = log
    # the slab pool keeps freed slabs mapped for reuse; a test that measures what the tier maps wants none kept
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS, "LLAMA_STATE_BUF_POOL_MIB": "0"}
    if env:
        sp.env.update(env)
    return sp


def conversation(i: int, passes: int) -> str:
    rot = SENT[i % len(SENT):] + SENT[:i % len(SENT)]
    return f"#{i}# " + "".join(rot) * passes


def run_conversations(server: ServerProcess, n: int, passes: int) -> None:
    for i in range(n):
        res = server.make_request("POST", "/completion", data={
            "prompt": conversation(i, passes), "n_predict": 16, "cache_prompt": True})
        assert res.status_code == 200, f"request {i} failed: {res.body}"


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def mem_lines(text: str) -> list[tuple[int, int, int, int]]:
    return [(int(m[0]), int(m[1]), int(m[2]), int(m[3])) for m in MEM.findall(text)]


def check_bound(lines: list[tuple[int, int, int, int]], cache_ram: int, what: str) -> None:
    assert len(lines) >= 4, f"the [mem] line never printed during the run: {lines}"

    # one entry as the tier maps it: the smallest non-empty reading is the first entry alone, and that is the unit
    # of slack the bound allows
    one_entry = min((c for _, _, c, _ in lines if c > 0), default=1)
    bound = cache_ram + cache_ram // 2 + 2 * one_entry
    worst_cache = max(c for _, _, c, _ in lines)
    worst_live = max(l for _, l, _, _ in lines)

    assert worst_cache <= bound, (
        f"{what}: the tier mapped {worst_cache} MiB under a {cache_ram} MiB limit (one entry maps {one_entry} MiB, "
        f"bound {bound}). [mem] lines: {[l for l in lines if l[2] == worst_cache]}")

    assert worst_live <= bound + one_entry, (
        f"{what}: {worst_live} MiB of state buffers were live under a {cache_ram} MiB limit, more than the tier and "
        f"one seat's worth (one entry maps {one_entry} MiB). [mem] lines: {[l for l in lines if l[1] == worst_live]}")

    pooled = max(p for _, _, _, p in lines)
    assert pooled == 0, f"{pooled} MiB of slabs pooled with the pool told to keep nothing"


def test_the_ram_tier_is_bounded_by_what_it_maps(tmp_path):
    """Many short, distinct conversations past a small --cache-ram. A short entry uses a fraction of the 2 MiB slab
    its one buffer maps, so a limit on bytes used let the tier map many times the limit."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "tier.log")
    server = tier_server(cache_dir, log, cache_ram=8)
    server.start(timeout_seconds=120)

    try:
        run_conversations(server, 48, passes=1)
        server.make_request("POST", "/completion", data={"prompt": conversation(999, 1), "n_predict": 8,
                                                          "cache_prompt": True})
        text = read_log(log)
    finally:
        server.stop()

    check_bound(mem_lines(text), 8, "48 short conversations")


def keep_busy(server: ServerProcess, seconds: float) -> None:
    """passes for the writer to land in: the server only polls its results while a request runs"""
    deadline = time.time() + seconds
    i = 0
    while time.time() < deadline:
        res = server.make_request("POST", "/completion", data={
            "prompt": conversation(900 + i, 1), "n_predict": 4000, "cache_prompt": True})
        assert res.status_code == 200, f"request {i} failed: {res.body}"
        i += 1


def test_a_slow_writer_does_not_grow_the_ram_tier(tmp_path):
    """A spill keeps its entry resident until the file lands. With the writer seconds behind, every new save used
    to queue one more spill and the tier grew with the backlog; now the entries waiting for the disk are bounded,
    and past the bound a save is refused - the conversation keeps its cells in the pool - instead of admitted."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "slow.log")
    server = tier_server(cache_dir, log, cache_ram=4, env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "2000"})
    server.start(timeout_seconds=120)

    try:
        run_conversations(server, 12, passes=4)
        # the writer lands one spill every two seconds: give it time to land a few while [mem] lines are printed
        keep_busy(server, 7.0)
        text = read_log(log)
    finally:
        server.stop()

    spilled = len(log_lines(text, "L2: spilled"))
    assert spilled >= 2, f"precondition: the slow writer never had a spill to fall behind on: {spilled}"

    check_bound(mem_lines(text), 4, "a writer seconds behind")
