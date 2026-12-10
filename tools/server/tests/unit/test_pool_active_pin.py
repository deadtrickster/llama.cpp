import os
import re
import threading
import time

import pytest
from utils import *

# [pool-active] A live turn chain's prefix is not the pool's to take to seat a sibling.
#
# An agent session is a chain of turns with a gap of tens of seconds between them, and its context is 100-240k
# tokens. Measured on darwin (@0 and @1, 29 h of the rel-39/rel-40 line, /build/tmp/live-prefix-pin/STATE.md):
# 226 evictions of a finished conversation, 152 of them (67%) taking one whose last request had finished inside
# 60 s, and 99 of those with that same conversation back within 60 s - 190 GiB of restore reads for cells that
# were about to be wanted again. The picker was never wrong about the pool; it was blind to the turn gap.
#
# --pool-active-turn-gap-ms T makes a conversation whose last request finished within T a live chain: it goes
# last among the evictable, and past --pool-active-pin-tokens it gives a tail back rather than its whole context.
# Every other choice keeps the order it had, so an unhinted server without the flag is unchanged.
#
# The shape here is the production one in miniature: A is deep and went quiet (not active), B is shallow and just
# answered (active). Cells being short, the order by size takes B - that is the measured mistake. The flag takes A.
#
# NOTE: run this file with PORT set to something free, e.g.
#   PORT=8340 pytest unit/test_pool_active_pin.py

POOL = 1024
DEEP_PROMPT = 600      # A: 614 cells, then quiet for longer than the turn gap
SHALLOW_PROMPT = 250   # B: 257 cells, answered a moment ago - the live chain
NEWCOMER_PROMPT = 200  # C: 207 cells, which the pool cannot hold beside both

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

TURN_GAP_MS = 1500
RUNNER_TOKENS = 60


def _mk(log_path: str, turn_gap_ms: int | None = None) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = 3
    sp.n_ctx = POOL
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    # a finished conversation must KEEP its cells, or the next launch frees them for free and the pool never
    # reaches a wall for anything to be evicted from
    sp.no_cache_idle_slots = True
    sp.cache_ram = 100
    sp.n_predict = 0
    sp.temperature = 0.0
    if turn_gap_ms is not None:
        sp.pool_active_turn_gap_ms = turn_gap_ms
    sp.log_path = log_path
    return sp


def _wait_ready(sp: ServerProcess, timeout_s: int = 180):
    """start() returns once the HTTP server binds, but the model may still be loading - requests then get 503."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _prompt_of(sp: ServerProcess, n_tokens: int, tag: str = "") -> str:
    """A prompt of about n_tokens whose FIRST tokens are unique to `tag`.

    Distinct from the first token on purpose: `SENTENCE * k` makes the shorter prompt a strict prefix of the
    longer one, the launch path then reuses the other seat's cells (measured: "new conversation shares 253 of
    254 tokens with seat 0"), and the pool never sees two conversations to choose between.
    """
    lead = f"Session {tag.upper()} reporting. " if tag else ""

    def ntok(text: str) -> int:
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
        assert r.body["tokens"], "the tokenizer returned nothing"
        return len(r.body["tokens"])

    per     = ntok(SENTENCE)
    lead_n  = ntok(lead) if lead else 0
    reps    = max(1, (n_tokens - lead_n) // per + 1)
    return lead + SENTENCE * reps


def _complete(sp: ServerProcess, prompt: str, id_slot: int, n_predict: int) -> dict:
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": True,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def _log(log_path: str) -> str:
    with open(log_path, "r", errors="replace") as f:
        return f.read()


def _pool_lines(log: str) -> str:
    return "\n".join(ln[:200] for ln in log.splitlines()
                     if any(k in ln for k in ("pool", "evict", "purging", "suspend", "park")))


def _evicted_tokens(log: str) -> list[int]:
    """the token counts of the conversations the pool took, from the eviction line's own figures"""
    return [int(m) for m in re.findall(r"evicting sequence \d+ \[[a-z-]+\]: (\d+) tokens", log)]


def _run(turn_gap_ms: int | None):
    log = server_log_path()
    sp = _mk(log, turn_gap_ms)
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)

        deep     = _prompt_of(sp, DEEP_PROMPT, "alpha")
        shallow  = _prompt_of(sp, SHALLOW_PROMPT, "beta")
        newcomer = _prompt_of(sp, NEWCOMER_PROMPT, "gamma")

        a = _complete(sp, deep, 0, 8)
        # A goes quiet for longer than the turn gap: it is no longer a live chain, whatever the flag says
        time.sleep(TURN_GAP_MS / 1000.0 + 0.6)
        b = _complete(sp, shallow, 1, 8)
        # B answered a moment ago. C cannot fit beside A and B, so one of them goes - and it is B that the order by
        # size takes, unless the flag is on
        c = _complete(sp, newcomer, 2, 4)

        log_text = _log(log)
        assert ("KV pool full" in log_text or "does not fit" in log_text or
                "more cells than the pool has free" in log_text or _evicted_tokens(log_text)), (
            "the pool never reached its wall: this run proves nothing:\n" + _pool_lines(log_text))
        return a, b, c, log_text
    finally:
        sp.stop()


def test_the_pool_evicts_the_live_chain_for_a_sibling():
    """The behaviour before the flag: cells are short, so the shallowest finished conversation goes first - which is
    the one that answered half a second ago and will ask again."""
    _, _, _, log = _run(turn_gap_ms=None)
    taken = _evicted_tokens(log)
    assert taken, "nothing was evicted: the pool was not at its wall:\n" + _pool_lines(log)
    shallow = [t for t in taken if SHALLOW_PROMPT <= t < DEEP_PROMPT]
    assert shallow, (
        f"the shallow, just-answered conversation was not the victim (evicted: {taken}): this run does not "
        f"reproduce the measured mistake:\n" + _pool_lines(log))
    assert "[pool-active]" not in log, "a flag that was not given changed the choice"


def test_a_live_chain_keeps_its_cells_and_the_quiet_one_goes():
    """--pool-active-turn-gap-ms: the conversation that answered a moment ago is a live chain and is kept; the deep
    one that has been quiet for longer than the gap is the victim, and the pool says who it kept."""
    _, _, c, log = _run(turn_gap_ms=TURN_GAP_MS)
    taken = _evicted_tokens(log)
    assert taken, "nothing was evicted: the pool was not at its wall:\n" + _pool_lines(log)

    shallow = [t for t in taken if SHALLOW_PROMPT <= t < DEEP_PROMPT]
    assert not shallow, (
        f"the live chain was still evicted (evicted: {taken}):\n" + _pool_lines(log))
    deep = [t for t in taken if t >= DEEP_PROMPT]
    assert deep, (
        f"the quiet conversation was not the victim either (evicted: {taken}): the flag did not choose, "
        f"it only refused:\n" + _pool_lines(log))
    assert "[pool-active] took sequence" in log, "the pool did not say who it took and what it kept"
    assert re.search(r"\[pool-active\] took sequence \d+ \(\d+ tokens, quiet [\d.]+ s\) and kept \d+ live chain", log), (
        "the [pool-active] line is not in the shape the report reads:\n" + _pool_lines(log))
    # the newcomer was served: its own prompt, and the tokens the model produced (the text itself is the model's)
    assert c["timings"]["prompt_n"] > 0 and c["timings"]["predicted_n"] > 0, c["timings"]


def test_a_live_chain_past_the_budget_gives_its_tail_back():
    """--pool-active-pin-tokens is the fairness valve: a live chain that would take the protected set past the budget
    is not dropped, it gives its TAIL back and keeps its pinned prefix, so its next turn pays only what it lost."""
    log = server_log_path()
    sp = _mk(log, TURN_GAP_MS)
    sp.pool_active_pin_tokens = 700       # room for one live chain, not for two
    sp.pool_active_prefix_tokens = 64
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        deep     = _prompt_of(sp, DEEP_PROMPT, "alpha")
        shallow  = _prompt_of(sp, SHALLOW_PROMPT, "beta")
        newcomer = _prompt_of(sp, NEWCOMER_PROMPT, "gamma")

        # both turns now: both conversations are live chains when the newcomer asks
        a = _complete(sp, deep, 0, 8)
        b = _complete(sp, shallow, 1, 8)
        c = _complete(sp, newcomer, 2, 4)

        text = _log(log)
        trimmed = re.findall(r"\[pool-active\] trimmed sequence (\d+) to its pinned prefix: "
                             r"(\d+) -> (\d+) tokens", text)
        assert trimmed, "no live chain was trimmed past the budget:\n" + _pool_lines(text)
        before, after = int(trimmed[0][1]), int(trimmed[0][2])
        assert before > after >= 64, f"the trim kept {after} of {before} tokens, not its prefix: {trimmed}"
        assert not [t for t in _evicted_tokens(text) if DEEP_PROMPT <= t], (
            "the chain was evicted whole instead of trimmed:\n" + _pool_lines(text))

        # what it kept is what its next turn does not pay for again
        a2 = _complete(sp, deep, 0, 4)
        assert a2["timings"]["cache_n"] >= after - 1, (
            f"the next turn reused {a2['timings']['cache_n']} tokens, not the {after} the trim kept: {a2['timings']}")
        assert c["timings"]["prompt_n"] > 0, "the newcomer was not served"
    finally:
        sp.stop()


def test_with_the_admission_policy_the_runner_is_still_never_suspended():
    """--pool-admit quantum takes a RUNNING generation for another job's cells. Under the flag it must not: the two
    rungs that move a computing slot are off, so the newcomer waits for the runner's turn to end."""
    log = server_log_path()
    sp = _mk(log, TURN_GAP_MS)
    sp.n_slots = 2
    sp.pool_admit = "quantum"
    sp.pool_turn_tokens = 0
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)

        runner_prompt = _prompt_of(sp, 600, "alpha")
        newcomer_prompt = _prompt_of(sp, 500, "beta")

        # 60 tokens is enough for the newcomer to arrive *while* the runner generates, and short enough that the
        # test does not sit through a contended CPU generation (measured 1.9 t/s under the contention it creates)
        alone = _complete(sp, runner_prompt, 0, RUNNER_TOKENS)
        out = []
        err = []

        def go():
            try:
                out.append(_complete(sp, newcomer_prompt, 1, 8))
            except Exception as e:   # noqa: BLE001 - the assertion below is the report
                err.append(e)

        th = threading.Thread(target=go)
        th.start()
        time.sleep(0.1)
        contended = _complete(sp, runner_prompt, 0, RUNNER_TOKENS)
        th.join(timeout=300)
        assert not th.is_alive(), "the newcomer never came back"
        assert not err, err
        assert out and out[0]["timings"]["prompt_n"] > 0, "the newcomer was not served"

        text = _log(log)
        assert "KV pool full" in text, "the pool was never full: this run proves nothing:\n" + _pool_lines(text)
        assert "running generation with a copy" not in text, (
            "the runner was suspended for a sibling under the flag:\n" + _pool_lines(text))
        assert "resumed at" not in text, "the runner paid a copy under the flag"
        assert contended["content"] == alone["content"], (
            "the runner's continuation changed: it was moved out and back")
        assert contended["timings"]["predicted_n"] == alone["timings"]["predicted_n"], (
            "the runner lost tokens to the newcomer")
    finally:
        sp.stop()
