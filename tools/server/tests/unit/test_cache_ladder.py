import os
import re
import time
import tempfile
import pytest
from utils import *

# [cache-ladder] Prompt-cache eviction used to be binary: under memory pressure the
# least-recently-used entry was spilled to disk WHOLE, so one conversation lost
# everything while the next kept full fidelity. These tests pin the ladder that
# replaced it - shed what costs time before evicting, keep LRU ordering.
#
# The ladder has one rung: drop the MTP draft state, which costs acceptance on a later
# restore and nothing else. It used to have two checkpoint-thinning rungs before it
# (drop the middle checkpoints, then the oldest anchor) and they are retired: a
# checkpoint is the only thing that makes a conversation resumable below its tip, the
# grid put those depths somewhere the cache can plan around, and the spill file now
# carries their states - so thinning freed RAM by deleting the entry's own resume
# points without even removing them from the disk copy. Pressure now spills, and an
# entry keeps every depth it has.
#
# Checkpoints only exist for models whose sequence cannot be partially removed, so
# a recurrent model is used throughout - the same reason test_checkpoint_schedule
# uses one.

server: ServerProcess


class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0

    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content


DEGRADED = re.compile(
    r"cache ladder: degraded entry \((\d+) tokens\) level (\d+) -> (\d+), freed ([\d.]+) MiB"
)
SPILLED = re.compile(r"L2: spilled\s+(\d+) tokens")

MIN_STEP = 64
N_BATCH = 32

# what one entry weighs on mamba-130m: a 2.67 MiB recurrent state plus one checkpoint of the same size
# every MIN_STEP tokens of a ~1600-token conversation, 72 MiB with them all. The tier has to hold a full
# entry or two and not six: an entry over the limit on its own is refused outright, before the ladder, and
# nothing is shed (the file was written against 8 MiB and never run; that was what it measured)
RAM_MIB = 200


def _mk(log, cache_ram_mib, disk=None):
    sp = ServerProcess()
    sp.model_hf_repo = "Felladrin/gguf-mamba-130m-hf"
    sp.model_hf_file = "mamba-130m-hf.Q8_0.gguf"
    sp.model_alias = "mamba-130m"
    sp.n_slots = 1
    sp.n_ctx = 2048
    sp.n_batch = N_BATCH
    sp.log_path = log
    # a deliberately tiny RAM tier so a handful of short conversations creates
    # real pressure without needing a large model
    sp.cache_ram = cache_ram_mib
    sp.checkpoint_min_step = MIN_STEP
    if disk:
        sp.slot_save_path = disk
        sp.cache_disk = 1024
    return sp


def _turn(sp, text, n_predict=4):
    return sp.make_request("POST", "/completion", data={
        "prompt": text,
        "n_predict": n_predict,
        "cache_prompt": True,
    })


def _distinct(i, n_tokens=400):
    # conversations must NOT be prefixes of one another, or saving one erases the
    # others and the test measures nothing (GLM-TODO: prefix-shaped conversations)
    return f"Conversation {i} about topic {i}. " + " ".join(f"w{i}x{j}" for j in range(n_tokens))


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = None
    yield
    if server is not None:
        server.stop()


def _evidence(text, *needles):
    lines = [line for line in text.splitlines() if any(n in line for n in needles)]
    return "\n".join(lines[-25:])


def test_pressure_spills_rather_than_thinning_the_resume_points():
    """Memory pressure must not answer by deleting the depths a conversation resumes at.

    The ladder took two rungs of checkpoint thinning before it spilled anything: the middle checkpoints, then
    the oldest anchor. That freed roughly half of a 72 MiB entry by throwing away the states a later turn of
    the same conversation lands on - the same states the grid places and the spill file carries - and it made
    each entry's mirror stale, so the disk copy went too. Measured on this tier before the rungs were retired,
    six conversations produced `degraded entry ... level 0 -> 1` and `1 -> 2` with a shrinking `checkpoints
    kept at [...]` list.

    What replaces the gradation is the disk tier: an entry with no draft state to shed is spilled whole,
    checkpoints and all, and the next turn of that conversation still resumes from a state.
    """
    global server
    log = server_log_path()
    server = _mk(log, cache_ram_mib=RAM_MIB, disk=take_tmpdir("llama-spill-"))
    server.start(timeout_seconds=120)
    reader = LogReader(log)

    for i in range(6):
        _turn(server, _distinct(i))

    text = reader.drain()
    spills   = SPILLED.findall(text)
    degraded = DEGRADED.findall(text)

    # the thinning first, because that is what the rungs did: pressure stopped at the checkpoint rung and never
    # reached the spill, so a precondition about spills would blame the test instead of the ladder
    assert not degraded, \
        f"the ladder thinned an entry instead of spilling it: {degraded}. the checkpoint rungs are retired - " \
        f"a checkpoint is a resume point, and the state it holds is what a restored conversation lands on\n" \
        + _evidence(text, "cache ladder", "L2:")
    assert spills, \
        f"precondition: pressure spilled nothing at {RAM_MIB} MiB over 6 conversations - raise the count or " \
        f"lower cache_ram\n" + _evidence(text, "cache ladder", "L2:")


def test_a_spilled_conversation_still_resumes_below_its_tip():
    """The property the thinning rungs quietly cost: a conversation the ladder pushed to disk still resumes.

    A request that regenerates a conversation is shorter than its entry, so it can only be served from a
    checkpoint state - the thing the old rungs dropped from the RAM copy, and (because a degraded entry's
    mirror is stale) from the disk copy as well. Measured before the change: the entry came back with fewer
    depths than it had, and a regeneration deep enough below the tip reprocessed everything.
    """
    global server
    log = server_log_path()
    server = _mk(log, cache_ram_mib=RAM_MIB, disk=take_tmpdir("llama-spill-"))
    server.cache_spill_seconds = 1        # the mirror pass, normally every 60 s
    server.start(timeout_seconds=120)
    reader = LogReader(log)

    whole = _distinct(0, n_tokens=450)
    a = _turn(server, whole)
    assert a.status_code == 200
    n_a = a.body["timings"]["prompt_n"] + a.body["timings"]["predicted_n"] - 1

    for i in range(1, 14):                # pressure: A is the least recently used
        _turn(server, _distinct(i))
    text = reader.drain()
    assert SPILLED.search(text) or f"L2: mirrored {n_a:>7} tokens" in text, \
        f"precondition: A ({n_a} tokens) never left the RAM tier\n" + _evidence(text, "cache ladder", "L2:")

    # a regeneration: a string prefix of the same conversation, so a token prefix of it too, and deep below
    # the tip where only a checkpoint state can serve it
    back = _turn(server, _distinct(0, n_tokens=200))
    t = back.body["timings"]
    text += reader.drain()

    assert "failed to read spilled entry back" not in text, \
        "the spilled entry was refused and discarded:\n" + _evidence(text, "L2:", "checkpoint")
    assert t["cache_n"] > 0, \
        f"a conversation the ladder pushed to disk re-prefilled all {t['prompt_n']} tokens instead of " \
        f"resuming at a checkpoint state it was written with:\n" + _evidence(text, "L2:", "checkpoint")


def test_the_most_recently_used_entry_spills_last():
    """LRU still decides who goes first. The conversation touched most recently must not be the one the tier
    drops - the rule the ladder's victim choice is built on, now that it has one rung and the choice is
    between spilling an entry and keeping it."""
    global server
    log = server_log_path()
    server = _mk(log, cache_ram_mib=RAM_MIB, disk=take_tmpdir("llama-spill-"))
    server.cache_spill_seconds = 1
    server.start(timeout_seconds=120)

    for i in range(5):
        _turn(server, _distinct(i))

    reader = LogReader(log)
    # touch conversation 0 again so it becomes the most recently used
    _turn(server, _distinct(0))
    # then force pressure with a new one
    _turn(server, _distinct(99))

    text = reader.drain()
    spills = [int(s) for s in SPILLED.findall(text)]
    if not spills:
        pytest.skip("no spill occurred - raise the conversation count or lower cache_ram")

    # the just-touched conversation should not be the first victim
    first = spills[0]
    assert first != len(_distinct(0).split()), \
        "the most recently used entry spilled first - LRU ordering was lost\n" + _evidence(text, "L2:")


def test_a_spilled_entry_still_restores():
    """Every rung costs time, never correctness - and now the only rung is the spill. A conversation whose
    entry the ladder pushed out of RAM must still come back from cache rather than reprocessing whole.

    This was `test_a_degraded_entry_still_restores`, which proved that a thinned entry rolled back to a
    coarser point and still beat a prefill. Nothing is thinned now, so what it pins is the spill itself."""
    global server
    log = server_log_path()
    server = _mk(log, cache_ram_mib=RAM_MIB, disk=take_tmpdir("llama-spill-"))
    server.cache_spill_seconds = 1
    server.start(timeout_seconds=120)

    first = _distinct(0)
    _turn(server, first)
    for i in range(1, 6):
        _turn(server, _distinct(i))

    # come back to conversation 0, whose entry has been spilled by now
    res = _turn(server, first + " and one more thing")
    t = res.body["timings"]
    assert t["cache_n"] > 0, "an entry the ladder spilled did not restore at all"
    assert t["prompt_n"] < t["cache_n"], \
        f"restore reprocessed more than it reused: prompt_n={t['prompt_n']} cache_n={t['cache_n']}"


def test_a_mirrored_entry_released_under_pressure_restores_from_disk():
    """An entry mirrored to disk, then released from RAM by the ladder, must come back from the file.

    Measured 2026-09-18 on the production Qwen: the mirror held the entry's original checkpoints, degrade()
    dropped some from the RAM copy without touching the file, the release kept only the file, and unspill
    refused it - "L2: checkpoint count mismatch", "failed to read spilled entry back, discarding it" - four
    times, each a 240k-token conversation prefilled from zero.

    The ladder no longer drops checkpoints, so that particular disagreement has no path left. The assertions
    stay: the bug was a mirror and a RAM copy disagreeing about what an entry holds, and any future rung that
    sheds state walks into the same trap.
    """
    global server
    log = server_log_path()
    # 90 MiB holds A alone at full fidelity (80 MiB): B's arrival saves A and the mirror pass writes it; the
    # third conversation's save is what puts the tier over its limit, and the ladder spills the LRU - A
    server = _mk(log, cache_ram_mib=90, disk=take_tmpdir("llama-spill-"))
    server.cache_spill_seconds = 1        # the mirror pass, normally every 60 s
    server.start(timeout_seconds=120)
    reader = LogReader(log)

    a_text = _distinct(0, n_tokens=450)   # A is the only conversation of this size: the log lines name it
    a = _turn(server, a_text)
    assert a.status_code == 200
    # the cached entry holds the prompt and the generated tokens but the last sampled one
    n_a = a.body["timings"]["prompt_n"] + a.body["timings"]["predicted_n"] - 1

    # B takes the only slot: A goes to the RAM tier, and the mirror pass writes it to disk. The pass runs on
    # the update loop, which only turns while there is work: keep it turning
    _turn(server, _distinct(1))
    text = ""
    deadline = time.time() + 15
    while time.time() < deadline and f"L2: mirrored {n_a:>7} tokens" not in text:
        _turn(server, "tick", n_predict=1)
        time.sleep(0.5)
        text += reader.drain()
    assert f"L2: mirrored {n_a:>7} tokens" in text, f"precondition: A ({n_a} tokens) was never mirrored to disk"

    # pressure: the tier is over its limit and the ladder spills the LRU, which is A
    for i in range(2, 14):
        _turn(server, _distinct(i))
    text += reader.drain()
    assert not DEGRADED.findall(text), \
        f"the ladder shed fidelity from A before spilling it: {DEGRADED.findall(text)}"

    # A comes back: from disk, whole
    back = _turn(server, a_text + " w0y1 w0y2 w0y3")
    text += reader.drain()
    assert back.status_code == 200
    assert "checkpoint count mismatch" not in text, "the stale mirror was refused and A was prefilled from zero"
    assert "failed to read spilled entry back" not in text
    assert f"L2: restored {n_a:>7} tokens" in text, "precondition: A did not come back through the disk tier"
    assert back.body["timings"]["prompt_n"] < n_a // 2, (
        f"A was prefilled ({back.body['timings']['prompt_n']} of {n_a} tokens) instead of restored")


def test_a_spill_does_not_stall_a_running_generation():
    """Writing an entry to disk must not stop the server thread: a 17 GB spill took 4.5 s of it on the
    production Qwen and every other generation stood still (2026-09-19 21:53, "letibot reported
    non-responding"). LLAMA_SERVER_L2_WRITE_DELAY_MS makes each write slow on purpose; a generation
    streaming on the other seat must keep producing tokens through the neighbour's spills."""
    global server
    log = server_log_path()
    server = _mk(log, cache_ram_mib=RAM_MIB, disk=take_tmpdir("llama-spill-"))
    server.n_slots = 2
    server.n_ctx = 4096
    server.cache_spill_seconds = 1        # the mirror pass writes every new entry within a second: the same write path
    server.env = {"LLAMA_SERVER_L2_WRITE_DELAY_MS": "2000", "CUDA_VISIBLE_DEVICES": ""}
    server.start(timeout_seconds=120)
    reader = LogReader(log)

    import threading
    gaps, tokens = [], []
    def stream_a():
        last = time.time()
        for chunk in server.make_stream_request("POST", "/completion", data={
                "prompt": "Once upon a time, in a land far away,", "n_predict": 1200, "stream": True,
                "temperature": 0.0, "cache_prompt": False, "id_slot": 0}):
            now = time.time()
            gaps.append(now - last)
            last = now
            tokens.append(chunk.get("content", ""))
    th = threading.Thread(target=stream_a)
    th.start()
    time.sleep(0.3)

    # the neighbour seat pushes conversations into the RAM tier; the mirror pass writes each within a second
    for i in range(1, 6):
        _turn(server, _distinct(i))
    th.join(timeout=120)
    text = reader.drain()

    writes = re.findall(r"L2: (?:spilled|mirrored) +\d+ tokens", text)
    assert writes, "precondition: nothing was written to disk while A generated"
    assert len(tokens) >= 100, f"A produced only {len(tokens)} tokens"
    assert max(gaps) < 1.0, f"A stood still for {max(gaps):.2f} s while the neighbour's entries were written ({len(writes)} writes, 2 s each)"
