"""
--cache-ram is a ceiling on everything the RAM tier maps: an entry's own state AND the checkpoint states
it keeps alive. The tier counts both (size_mapped, the `cache` column of [mem]), but the eviction ladder
only gives back a checkpoint whose bytes the record carried inline - a depth the record *names* and the
checkpoint store holds is treated as "the entry's buffer is the only copy" and is never shed. The tier
then sits on bytes the disk already has, and refuses every conversation that follows.

darwin@0 on rel-38.1: 31.6 GiB held under a 16384 MiB --cache-ram, 23.4 GiB of it checkpoint states.
At test scale, one conversation is 58 MiB mapped (14 MiB state + 44 MiB checkpoints) and its record names
3 checkpoint depths with 0 bytes inline, while the pkc- store behind it holds 85 MiB of the same states.
"""
import os
import re

from utils import *

MEM_LOG_MS = "100"

# the MiB tail of the [mem] line, at the resolution a tier this size is read at
MEM = re.compile(
    r"MiB: rss (\d+), live (\d+), cache (\d+), pooled (\d+), staging (\d+),"
    r" cache data (\d+), cache ckpt (\d+), cache entries (\d+), cache resident (\d+),"
    r" cache held (\d+), cache held entries (\d+), cache budget (\d+)")

# what the tier says when it will not take an entry: bytes it holds, the budget, and what it refused
FULL = re.compile(r"prompt cache is full: ([0-9.]+) MiB mapped under a ([0-9.]+) MiB limit")

# the ladder naming the resume points it dropped, which only --cache-shed-unwritten-ckpt may take
SHED = re.compile(r"cache ladder: dropping .*no record carries")


def shed_unwritten(log: str) -> list[str]:
    with open(log, errors = "replace") as f:
        return [l for l in f.read().splitlines() if SHED.search(l)]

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

CACHE_RAM = 64    # one entry maps 58 MiB (measured: 14 MiB state + 44 MiB checkpoints), so one fits and two do not
N_CONV = 8        # distinct conversations, each long enough to carry checkpoint states
PASSES = 6        # ~880 tokens per conversation


def budget_server(cache_dir: str, log: str, *, cache_ram: int, **flags) -> ServerProcess:
    """tinygemma3's sliding window is what makes the server take context checkpoints, and a checkpoint is a
    whole sequence state held in RAM rather than a slice of KV. write-through off is the eviction path: the
    conversation enters the tier as one entry that keeps its checkpoints, which is the class the budget has
    no release for."""
    sp = ServerPreset.tinygemma3()
    sp.n_gpu_layer = 0
    sp.no_mmproj = True
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_ctx = 4096
    sp.kv_unified = True
    sp.temperature = 0.0
    sp.cache_ram = cache_ram
    sp.cache_disk = 512
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.checkpoint_grid = 64
    sp.checkpoint_min_step = 0
    sp.n_ctx_checkpoints = 8
    sp.slot_save_path = cache_dir
    sp.cache_dirs = [cache_dir + "-d1"]
    sp.log_path = log
    for k, v in flags.items():
        setattr(sp, k, v)
    # the slab pool keeps freed slabs mapped for reuse; a test that measures what the tier maps wants none kept
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS, "LLAMA_STATE_BUF_POOL_MIB": "0"}
    return sp


def conversation(i: int, passes: int) -> str:
    rot = SENT[i % len(SENT):] + SENT[:i % len(SENT)]
    return f"#{i}# " + "".join(rot) * passes


def send(server: ServerProcess, prompt: str, n_predict: int = 16) -> dict:
    res = server.make_request("POST", "/completion", data = {
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def readings(log: str) -> list[tuple]:
    with open(log, errors = "replace") as f:
        return [tuple(int(g) for g in r) for r in MEM.findall(f.read())]


def refused(log: str) -> list[tuple]:
    with open(log, errors = "replace") as f:
        return [tuple(float(g) for g in r) for r in FULL.findall(f.read())]


def test_the_tier_makes_room_from_what_the_disk_already_holds(tmp_path):
    """Several distinct conversations past a small --cache-ram. Every one of them is written to the disk tier
    as it leaves its seat, so the tier's bytes are copies of files: the budget must be able to take them back
    and admit the next conversation, not report itself full against a limit it is under."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "budget.log")
    server = budget_server(cache_dir, log, cache_ram = CACHE_RAM, cache_shed_unwritten_ckpt = True)
    server.start(timeout_seconds = 120)

    try:
        for i in range(N_CONV):
            send(server, conversation(i, PASSES))
        send(server, conversation(999, PASSES), 8)   # one more pass after the last entry landed
        lines = readings(log)
        full = refused(log)
    finally:
        server.stop()

    assert len(lines) >= 4, f"the [mem] line never printed during the run: {lines}"

    # the tier did enter the budget at some point, or this proves nothing about holding it
    assert max(l[7] for l in lines) >= 2, f"the tier never held more than one entry: {[l[7] for l in lines]}"

    rises = [b[2] - a[2] for a, b in zip(lines, lines[1:]) if b[2] > a[2]]
    one_entry = max(rises, default = 1)
    worst = max(l[2] for l in lines)
    split = max(((l[5], l[6]) for l in lines), key = lambda s: s[0] + s[1])
    shed = shed_unwritten(log)

    assert worst <= CACHE_RAM + one_entry, (
        f"the tier mapped {worst} MiB under a {CACHE_RAM} MiB budget (one entry added at most {one_entry} MiB, "
        f"bound {CACHE_RAM + one_entry}); made of {split[0]} MiB state + {split[1]} MiB checkpoints. "
        f"Worst readings: {[l for l in lines if l[2] == worst][:3]}")

    # and it must not have bought that by refusing the work: every one of these conversations has a record on
    # disk, so its RAM is a copy and the next entry is admissible
    assert not full, (
        f"the tier refused {len(full)} of {N_CONV + 1} conversations while holding copies of files: "
        f"{full[:4]} (budget {CACHE_RAM} MiB, peak checkpoint bytes {max(l[6] for l in lines)} MiB)")

    # the rung that made the room named what it took: a shed nobody can read is a latency regression nobody can
    # explain, and the depths it dropped are the ones no record could give back
    assert shed, (
        f"the tier made room without saying which resume points it dropped, and the record carries only some of "
        f"them: {[l for l in lines][-3:]}")


def test_a_shed_resident_entry_still_comes_back_from_its_record(tmp_path):
    """What the budget is allowed to cost: the entry's RAM, never the conversation. After the tier has taken
    a conversation's bytes, re-sending it must still report a cache hit - it reads its record back rather
    than re-prefilling."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "readback.log")
    server = budget_server(cache_dir, log, cache_ram = CACHE_RAM, cache_shed_unwritten_ckpt = True)
    server.start(timeout_seconds = 120)

    try:
        first = conversation(0, PASSES)
        send(server, first)
        for i in range(1, N_CONV):
            send(server, conversation(i, PASSES))
        body = send(server, first, 8)
        cached = body.get("timings", {}).get("cache_n", 0)
        lines = readings(log)
    finally:
        server.stop()

    assert cached > 0, (
        f"the conversation came back with cache_n {cached}: the budget took bytes the read-back path cannot "
        f"replace. [mem] peak: {max((l[2] for l in lines), default = -1)} MiB")


def test_with_the_flag_off_the_tier_keeps_its_resume_points_and_refuses(tmp_path):
    """The default path does not move. Without --cache-shed-unwritten-ckpt a checkpoint state no record carries
    stays where it is, so the tier keeps the resume point and refuses the conversation that would follow - the
    behaviour the base binary has, kept deliberately: a resume point is a promise and only the operator trades it."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "flag-off.log")
    server = budget_server(cache_dir, log, cache_ram = CACHE_RAM, cache_shed_unwritten_ckpt = False)
    server.start(timeout_seconds = 120)

    try:
        for i in range(N_CONV):
            send(server, conversation(i, PASSES))
        send(server, conversation(999, PASSES), 8)
        lines = readings(log)
        full = refused(log)
        shed = shed_unwritten(log)
    finally:
        server.stop()

    assert len(lines) >= 4, f"the [mem] line never printed during the run: {lines}"

    assert full, (
        "the tier admitted every conversation with the flag off: either it shed a resume point it was told to "
        f"keep, or the workload stopped filling it. [mem]: {lines[-3:]}")

    assert not shed, f"a resume point was dropped with the flag off: {shed}"

    # and the ceiling still holds on this path: the flag changes what the tier will spend, not what it counts
    rises = [b[2] - a[2] for a, b in zip(lines, lines[1:]) if b[2] > a[2]]
    one_entry = max(rises, default = 1)
    assert max(l[2] for l in lines) <= CACHE_RAM + one_entry, (
        f"the tier mapped {max(l[2] for l in lines)} MiB under a {CACHE_RAM} MiB budget with the flag off")
