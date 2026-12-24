"""
Tests for the bound on the pooled state-buffer slabs.

A read from the disk tier takes a slab from the pool, and a slab handed back stays
mapped for the next one: that reuse is what keeps a resumed prompt off a fresh mmap,
and by default nothing bounds it. `--state-buf-pool-idle-seconds` and
`--state-buf-pool-max-mib` bound it, and with neither set the behaviour is what it was.

The evidence is the server's own `[mem]` accounting (`pooled`) and the line the trim
pass logs. `[mem]` is once a minute in production, so these runs shorten that cadence.
"""
import os
import re
import time

from utils import *

MEM = re.compile(r"MiB: rss (\d+), live (\d+), cache (\d+), pooled (\d+)")
TRIM = re.compile(
    r"pool trim: released ([0-9.]+) MiB in (\d+) slab\(s\)"
    r" \| pooled ([0-9.]+) -> ([0-9.]+) MiB \(cap (-?\d+) MiB, idle (-?\d+) s\)")

IDLE_S = 3        # short enough for a test, long enough to outlive one read
CAP_MIB = 1       # under the ~2 MiB a read takes, so any kept slab is over budget
HUGE_MIB = 1 << 20  # 1 TiB of cap: a number no workload reaches, so it must change nothing
SLACK_S = 8       # how long the pool is watched once the work stops
MEM_LOG_MS = "200"    # the [mem] cadence, once a minute in production
POOL_MIB = "4096"     # the env cap, pinned well above a slab so only the flags bite


def trim_server(cache_dir: str, log: str, *, idle_seconds = None, max_mib = None) -> ServerProcess:
    """A RAM tier too small for the workload over a disk tier: every read goes through
    a pooled slab, which is what the two knobs bound."""
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 8192
    sp.kv_unified = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.cache_ram = 8
    sp.cache_tier_disk_mib = 512
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.cache_write_at_reply_end = "off"
    sp.slot_save_path = cache_dir
    sp.state_buf_pool_idle_seconds = idle_seconds
    sp.state_buf_pool_max_mib = max_mib
    sp.log_path = log
    sp.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS,
        "LLAMA_STATE_BUF_POOL_MIB": POOL_MIB,
    }
    return sp


def conversation(i: int) -> str:
    # Three prompt sizes a third apart, so the pool holds slabs of different sizes and
    # the rule that drops the smallest first has something to choose between.
    words = " ".join(f"story{i}_{w}" for w in range(60 * (1 + i % 3)))
    return f"{words}\nOnce upon a time, there was a little girl named Lily. "


def run_conversations(server: ServerProcess, n: int) -> None:
    for i in range(n):
        res = server.make_request("POST", "/completion",
                                  data = {"prompt": conversation(i), "n_predict": 16, "cache_prompt": True})
        assert res.status_code == 200, f"conversation {i} failed: {res.body}"


def keep_busy(server: ServerProcess, seconds: float) -> None:
    """The server attends to the pool only while it has work to attend to, so the idle
    age is measured on a server kept answering cheap requests.

    Always the same prompt: a distinct one would be a new conversation, and the tier
    work it caused would leave the pool genuinely busy, with no slab ever reaching the
    idle age. `/health` does not serve here - it is not work the server attends to."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        server.make_request("POST", "/completion", data = {"prompt": "ping", "n_predict": 1})
        time.sleep(0.2)


def pooled_and_trims(log: str):
    """The `pooled` column of every `[mem]` line, and every line the trim pass logged."""
    with open(log, errors = "replace") as f:
        text = f.read()
    return [int(m[3]) for m in MEM.findall(text)], TRIM.findall(text)


def stamp(line: str):
    """The line's own timestamp in seconds: llama.cpp writes `MM.SS.mmm.uuu` first."""
    m = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", line)
    if not m:
        return None
    mm, ss, ms, us = (int(g) for g in m.groups())
    return mm * 60 + ss + ms / 1000.0 + us / 1e6


def read_from(path: str, offset: int) -> str:
    with open(path, errors = "replace") as f:
        f.seek(offset)
        return f.read()


def tier_run(tmp_path, log_name, **flags):
    """The workload every arm shares, and what the server said about the pool after it."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / log_name)
    server = trim_server(cache_dir, log, **flags)
    server.start(timeout_seconds = 120)
    try:
        run_conversations(server, 24)
        keep_busy(server, IDLE_S + SLACK_S)
        pooled, trims = pooled_and_trims(log)
    finally:
        server.stop()
    assert len(pooled) >= 4, f"the [mem] line never printed during the run: {pooled}"
    return pooled, trims


def test_a_pooled_slab_goes_back_once_it_has_been_idle(tmp_path):
    """Past the idle age the pool hands the slab to the OS: the trim pass says so, and
    `pooled` falls to nothing and stays there while the server keeps answering."""
    pooled, trims = tier_run(tmp_path, "idle.log", idle_seconds = IDLE_S)

    assert max(pooled) >= 2, f"nothing was ever pooled, so the idle age proved nothing: {pooled}"
    assert trims, f"the idle age passed and no trim pass logged anything: {pooled}"
    assert all(int(t[5]) == IDLE_S for t in trims), f"a trim ran with the wrong idle age: {trims}"
    assert max(pooled[-5:]) == 0, f"the pool still holds a slab past the idle age: {pooled}"


def test_the_pool_keeps_nothing_above_the_cap(tmp_path):
    """A byte cap below what one read takes leaves `pooled` at nothing for the whole
    run. The cap bites where a slab is handed back, so no trim line is expected."""
    pooled, _ = tier_run(tmp_path, "cap.log", max_mib = CAP_MIB)

    assert max(pooled) <= CAP_MIB, f"the pool kept more than the cap allows: {pooled}"


def test_a_cap_no_workload_can_reach_changes_nothing(tmp_path):
    """A cap far above what the pool holds is the same as no cap: a slab stays pooled
    and nothing is ever handed back. The flag must not cost anything when it is set
    but irrelevant - production sets it once and forgets it."""
    pooled, trims = tier_run(tmp_path, "huge-cap.log", max_mib = HUGE_MIB)

    assert not trims, f"a trim ran against a cap nothing reaches: {trims}"
    assert max(pooled[-5:]) >= 2, f"a 1 TiB cap left the pool holding nothing: {pooled}"


def test_an_idle_server_gives_the_pooled_slab_back(tmp_path):
    """Traffic stops, and that is exactly when the pool is full and nobody is asking
    for its bytes. The trim must not need a request to wake it: with no request sent
    at all, the slab reaches the idle age and goes back to the OS."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "quiet.log")
    server = trim_server(cache_dir, log, idle_seconds = IDLE_S)
    server.start(timeout_seconds = 120)
    try:
        run_conversations(server, 24)
        # end with a read of its own: at the pause no slab can be old enough to trim, so a
        # trim found later in the log can only have come from a pass with no work in flight
        res = server.make_request("POST", "/completion",
                                  data = {"prompt": conversation(100), "n_predict": 16, "cache_prompt": True})
        assert res.status_code == 200, f"the last read failed: {res.body}"
        time.sleep(1.0)  # let the log writer catch up before the line is drawn
        pooled, _ = pooled_and_trims(log)
        with open(log, errors = "replace") as f:
            f.seek(0, os.SEEK_END)
            offset = f.tell()
            f.seek(0)
            t_stopped = max((t for t in (stamp(l) for l in f) if t is not None), default = 0.0)
        time.sleep(IDLE_S + 3.0)  # nothing sent: the server is on its own
        tail = read_from(log, offset)
        # the line's own stamp is what makes this proof: the log is written by one worker in
        # order, so a line stamped at or after the last one seen at the pause was produced
        # after it, with nothing sent - and only the idle pass can have logged a trim
        trims = [(t, m) for t, m in (
            (stamp(l), TRIM.search(l)) for l in tail.splitlines()
        ) if m is not None and t is not None and t >= t_stopped]
        tail_pooled = [int(m[3]) for m in MEM.findall(tail)]
    finally:
        server.stop()

    assert max(pooled) >= 2, f"nothing was pooled, so there was nothing to give back: {pooled}"
    assert trims, (
        f"nothing was trimmed in {IDLE_S + 3} s of silence: the last line before the pause was at "
        f"{t_stopped:.1f} s and nothing after it logged a trim")
    _, m = trims[0]
    assert int(m.group(6)) == IDLE_S, f"a trim ran with the wrong idle age: {m.group(0)}"
    assert float(m.group(4)) == 0.0, f"the idle trim left bytes in the pool: {m.group(0)}"
    # the trim is the proof; the [mem] readings only have to agree that the pool was
    # emptied at some point in the window. An idle server is not silent inside: the
    # idle-write pass saves a conversation that has been sitting, and that takes a slab
    # back, so what follows a trim is a small oscillation and not a flat line
    assert 0 in tail_pooled, f"no [mem] reading in the silence saw the pool empty: {tail_pooled}"


def test_with_neither_flag_the_pool_keeps_the_slab(tmp_path):
    """The default is what it was: after the same workload a slab stays pooled, ready
    for the next read. This is the control the two tests above are measured against."""
    pooled, trims = tier_run(tmp_path, "off.log")

    assert not trims, f"a trim ran with no bound set: {trims}"
    assert max(pooled[-5:]) >= 2, f"the pool gave a slab back with nothing asking it to: {pooled}"
