import os
import time

import pytest
from utils import *

# The three configurations of the cache tiers, expressed with the size and threshold knobs alone, and what each
# one puts on the disk for the same agent session. The assertion is not a wall-clock number - a CI box may serve
# this session at any speed - but which edges fire: a per-turn write only happens when write-through is on, a
# disk write without write-through comes from an eviction, and the disk stays untouched when neither the RAM
# tier nor write-through is in the path.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 256
N_BATCH = 32
GROUP_TOKENS = 32

PROMPT = (
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 6
)
PROMPT_LONGER = PROMPT + "Then it slept, and the river went on without it."

# a two-seat server gives each seat half the context, so the idle test's conversation has to be shorter
PROMPT_IDLE = "A sentence about a lake, a boat, and a very patient fisherman."


def make_server(cache_dir: str, log: str, *, cache_ram: int, wt_tokens: int,
                wt_delay: int = 0, chunk_tokens: int | None = None, slots: int = 1,
                write_at_reply_end: str = "off") -> ServerProcess:
    """the eviction edges these tests price need the tier to write when a conversation leaves its seat and not at
    every reply end: --cache-tier-write-at-reply-end off is the timing they were written against"""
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
    sp.n_slots = slots
    sp.n_ctx = CTX
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = cache_ram
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = wt_tokens
    sp.cache_wt_delay = wt_delay
    sp.cache_chunk_tokens = chunk_tokens
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_write_at_reply_end = write_at_reply_end
    sp.server_metrics = True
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


def metrics(server: ServerProcess) -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, f"/metrics failed: {res.body}"

    out = {}
    for line in res.body.splitlines():
        if line.startswith("llamacpp:cache_"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def by_trigger(m: dict, name: str) -> float:
    return m.get(f'llamacpp:cache_write_trigger_bytes_total{{trigger="{name}"}}', 0.0)


def by_kind(m: dict, name: str) -> float:
    return m.get(f'llamacpp:cache_write_bytes_total{{kind="{name}"}}', 0.0)


def written(m: dict) -> float:
    return sum(v for k, v in m.items() if k.startswith("llamacpp:cache_write_bytes_total"))


def run_session(tmp_path, label: str, **kw) -> dict:
    """one agent session - two turns of one conversation and one of another - and the tier's figures after it"""
    cache_dir = str(tmp_path / label)
    os.makedirs(cache_dir)
    log = str(tmp_path / f"{label}.log")

    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        complete(server, PROMPT)
        complete(server, PROMPT_LONGER)
        # the writes land on the writer thread and are applied by a later pass: a third request makes one happen,
        # and the scrape after it sees everything the session wrote
        complete(server, "A different conversation entirely, so that this one writes too.", n_predict=8)
        # and the landing is asynchronous even then: wait for the figure to move before reading it
        # a row is counted when it reaches a pack and its record only when it lands later, so the figure has moved
        # before the records have: wait until neither moves between two passes
        deadline = time.time() + 10.0
        m = metrics(server)
        prev = None
        while time.time() < deadline:
            cur = (written(m), m.get("llamacpp:cache_records_total", 0.0))
            if cur[0] > 0 and cur == prev:
                break
            prev = cur
            time.sleep(0.1)
            complete(server, "A third conversation, so the loop passes again.", n_predict=1)
            m = metrics(server)
    finally:
        server.stop()

    return {
        "label": label,
        "written": written(m),
        "per_turn": by_trigger(m, "per_turn"),
        "evict": by_trigger(m, "evict"),
        "shutdown": by_trigger(m, "shutdown"),
        "chunk": by_trigger(m, "chunk"),
        "main": by_kind(m, "main"),
        "checkpoints": by_kind(m, "checkpoints"),
        "records": m.get("llamacpp:cache_records_total", 0.0),
        "never_read": m.get("llamacpp:cache_records_never_read_total", 0.0),
    }


def test_config1_write_through_is_the_edge_that_writes(tmp_path):
    """Default behaviour: the RAM tier and write-through are both on, so every turn writes and the eviction
    writes nothing new - the entry it drops already has its record."""
    r = run_session(tmp_path, "config1", cache_ram=64, wt_tokens=32)

    assert r["per_turn"] > 0, f"no per-turn write at all: {r}"
    assert r["records"] > 0, r
    assert r["per_turn"] > r["evict"], f"an eviction wrote more than the turns did: {r}"


def test_config2_disk_is_touched_only_on_eviction(tmp_path):
    """No RAM tier and no write-through: nothing is written while a conversation is resident, and the eviction
    that takes its seat back writes it down - the edge the whole configuration exists for."""
    r = run_session(tmp_path, "config2", cache_ram=0, wt_tokens=0)

    assert r["per_turn"] == 0, f"write-through is off, yet a turn wrote: {r}"
    assert r["evict"] > 0, f"the conversation left its seat and nothing was written: {r}"
    assert r["records"] > 0, r


def test_an_evicted_conversation_comes_back_without_a_prefill(tmp_path):
    """The property the policy has to keep: a conversation written by an eviction and read back resumes where it
    was, so being evicted normally costs no prefill at all."""
    cache_dir = str(tmp_path / "evict")
    os.makedirs(cache_dir)
    log = str(tmp_path / "evict.log")

    server = make_server(cache_dir, log, cache_ram=0, wt_tokens=0)
    server.start()
    try:
        first = complete(server, PROMPT)
        # the eviction's write lands on the writer thread and is applied by a later pass; keep the loop turning
        # until it has, or the second turn is a miss for the wrong reason
        deadline = time.time() + 10.0
        m = metrics(server)
        while by_trigger(m, "evict") == 0 and time.time() < deadline:
            time.sleep(0.05)
            complete(server, "A second conversation, so the loop passes again.", n_predict=1)
            m = metrics(server)

        second = complete(server, PROMPT_LONGER)
    finally:
        server.stop()

    assert by_trigger(m, "evict") > 0, "the eviction wrote nothing, so there is nothing to come back to"
    assert first["cache_n"] == 0, f"the first turn cannot come from a cache: {first}"
    # the second turn shares all but a few tokens with the first, so a restore leaves only the new ones to prefill
    assert second["cache_n"] > second["prompt_n"], \
        f"the conversation prefliled again instead of being restored: {second}"


def test_idle_write_is_the_safety_net(tmp_path):
    """A conversation nobody is using and nobody is waiting for, with no record of its whole length, is written
    down once it has been idle long enough - that is what makes write-on-evict safe for a conversation that is
    never pushed out and never comes back. Two seats are needed for the premise: with one, the next conversation
    takes the seat and the first is evicted, which is the other edge."""
    cache_dir = str(tmp_path / "idle")
    os.makedirs(cache_dir)
    log = str(tmp_path / "idle.log")

    server = make_server(cache_dir, log, cache_ram=64, wt_tokens=0, slots=2)
    server.idle_write_seconds = 1
    server.start()
    try:
        complete(server, PROMPT_IDLE)
        # the loop only passes when there is work: keep it turning, on the other seat, for longer than the idle
        # window - and the second prompt shares nothing, so the first conversation is neither reused nor evicted
        for _ in range(6):
            time.sleep(0.4)
            complete(server, "Fish and ships and sealing wax, cabbages and kings.", n_predict=2)
        m = metrics(server)
    finally:
        server.stop()

    assert by_trigger(m, "idle") > 0, f"nothing was written by the idle safety net: {m}"


def test_config2_writes_fewer_records_than_config1(tmp_path):
    """The point of the tiers, in the figure that does not depend on how big one write is: write-through writes a
    record at every boundary of every turn, while write-on-evict writes one per conversation."""
    c1 = run_session(tmp_path, "cmp1", cache_ram=64, wt_tokens=32)
    c2 = run_session(tmp_path, "cmp2", cache_ram=0, wt_tokens=0)

    assert c2["records"] <= c1["records"], \
        f"config 2 wrote {c2['records']} records against config 1's {c1['records']}"


def test_config3_ram_tier_absorbs_the_eviction(tmp_path):
    """RAM on, write-through off: nothing is written per turn, and the second turn resumes from RAM rather than from
    a prefill. The disk does get the conversation's record, taken while the seat still holds the rows: an entry left
    to the idle clock or an eviction is a serialized state and can only be written whole, and that whole write per
    turn is what this tier used to pay for a prefix its own record already held."""
    cache_dir = str(tmp_path / "config3")
    os.makedirs(cache_dir)
    log = str(tmp_path / "config3.log")

    server = make_server(cache_dir, log, cache_ram=64, wt_tokens=0)
    server.start()
    try:
        complete(server, PROMPT)
        timings = complete(server, PROMPT_LONGER)
        time.sleep(0.5)   # the record lands on the writer thread, and what it named is the assertion below
        m = metrics(server)
    finally:
        server.stop()

    per_turn = by_trigger(m, "per_turn")
    assert per_turn == 0, f"write-through is off, yet a turn wrote {per_turn} bytes"
    # the RAM tier is the one holding it: the second turn resumed from the prompt cache instead of prefilling
    assert timings["cache_n"] > 0, f"the conversation was not kept anywhere: {timings}"
    # and the disk's copy carries no row twice: the second turn's record names the groups the first one wrote, and
    # adds only what is past them. What the whole write cost this tier was a state per turn for a prefix it held
    with open(log, errors="replace") as f:
        text = f.read()
    assert "+ 0 of " in text and "row groups new" in text, (
        "the second turn wrote rows the store already held:\n"
        + "\n".join([l for l in text.splitlines() if "row groups new" in l][-4:]))
    assert "104 tokens of this conversation are already on disk" in text, (
        "the idle clock or the eviction wrote a state the record already held:\n"
        + "\n".join([l for l in text.splitlines() if "spilled" in l or "on disk" in l][-4:]))


def test_wt_delay_coalesces_a_turning_conversation(tmp_path):
    """--cache-tier-wt-delay holds a record for N seconds and a newer record replaces it and restarts the clock, so a
    conversation that turns faster than N writes nothing per turn while it keeps growing - including the snapshot
    each reply forces at its end. What the release then writes is the eviction's own business."""
    eager = run_session(tmp_path, "delay0", cache_ram=64, wt_tokens=32, wt_delay=0)
    held = run_session(tmp_path, "delay60", cache_ram=64, wt_tokens=32, wt_delay=60)

    assert eager["per_turn"] > 0, f"the eager run wrote nothing per turn to compare against: {eager}"
    assert held["per_turn"] < eager["per_turn"], \
        f"a 60 s delay did not coalesce the per-turn writes: {held} against {eager}"


def test_ckpt_tokens_zero_keeps_states_off_the_write_through_records(tmp_path):
    """--cache-tier-ckpt-tokens 0 keeps the interval's trail of checkpoint states off the write-through records: no
    record carries more than the one resume point every tip record keeps below its tip (74a238046a: a request that
    ends at the tip resumes there instead of prefilling from zero). The trace run showed a continuing conversation
    resuming from the newest checkpoint only, so a state per turn is state nothing reads - and a state the store
    already holds is named rather than rewritten.

    What it does not do is stop the eviction writing one: 0 means "no record carries a trail of states", not "the
    conversation goes to the disk without a resume point". --no-cache-tier-tip-resume is the switch that leaves
    every record with no state at all, and the second half asserts that."""
    import re

    def run(label: str, extra_args: list[str]) -> tuple[list[int], str]:
        cache_dir = str(tmp_path / label)
        os.makedirs(cache_dir)
        log = str(tmp_path / f"{label}.log")

        server = make_server(cache_dir, log, cache_ram=64, wt_tokens=32)
        server.cache_ckpt_tokens = 0
        # the release record still carries the trail (that is what makes a restored conversation resume below its
        # tip), so this measures the knob's own records with the trail off
        server.cache_carry_ckpt_trail = False
        server.extra_args = list(extra_args)
        server.start()
        try:
            prompt = PROMPT
            for turn in ["Then it slept.", "The river went on.", "A boat passed by.", "The sun came up."]:
                prompt = prompt + " " + turn
                complete(server, prompt)
            time.sleep(0.5)  # the landing lines are written by the worker thread
        finally:
            server.stop()

        with open(log, errors="replace") as f:
            text = f.read()

        packed = [int(n) for n in re.findall(r"wrote through .*? checkpoints [0-9.]+ in (\d+),", text)]
        assert packed, f"no write-through record landed, so nothing was measured:\n{text[-3000:]}"
        return packed, text

    packed, text = run("ckpt0", [])
    # every record carries at most the one state a tip record keeps below its tip, never the interval's trail
    assert all(n <= 1 for n in packed), \
        f"a write-through record carried more than its one tip resume point: {packed}"
    assert any(n == 1 for n in packed), \
        f"no record kept the resume point below its tip: {packed}"
    # the states are the store's: named from it, not written again per turn
    assert re.search(r"\d+ checkpoint state\(s\) named, 0 new", text), (
        "a tip state was written again instead of named from the store:\n"
        + "\n".join([l for l in text.splitlines() if "checkpoint state" in l][-4:]))

    # --no-cache-tier-tip-resume: the knob alone leaves no record with a state at all
    off, _ = run("ckpt0-notip", ["--no-cache-tier-tip-resume"])
    assert all(n == 0 for n in off), \
        f"records carried states with the tip resume point off: {off}"


def test_ckpt_tokens_default_still_writes_them(tmp_path):
    """And the pair of the above: at the default (-1) the same session writes checkpoint states, which is what the
    knob is turning off."""
    r = run_session(tmp_path, "ckptdef", cache_ram=64, wt_tokens=32)

    assert r["checkpoints"] > 0, f"the default wrote no checkpoint state, so the knob has nothing to turn off: {r}"


def test_chunk_tokens_zero_writes_rows_only_with_a_record(tmp_path):
    """--cache-tier-chunk-tokens 0 turns the prefill chunk off: the rows still reach the disk, but in the record that
    names them, so the chunk trigger stays at zero."""
    r = run_session(tmp_path, "nochunk", cache_ram=64, wt_tokens=32, chunk_tokens=0)

    assert r["chunk"] == 0, f"chunking was turned off and still fired: {r}"
    assert r["written"] > 0, f"nothing reached the disk at all: {r}"
