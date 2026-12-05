import os
import threading
import time

import pytest
from utils import *

# --pool-admit decides who pays when another job needs a running generation's cells.
#
# wait (the default): the job that asked waits for the runner to finish. Its prefill is parked (a copy of what it
# has so far, resumed later) and the runner is never copied out, so its token stream is not interrupted.
# quantum: the runner is suspended with a copy, and --pool-turn-tokens is what makes that copy worth taking - a
# resumed generation may run that many tokens before the pool may take it again. 0 is the behaviour before the
# flag, where a pool at the wall can suspend the same generation over and over.
#
# The pool is pinned (--pool-static) because on CPU the elastic pool simply grows: a test of the wall has to be a
# wall. n_batch is small so a waiting prefill is refused by the pool rather than by the batch size, and n_predict
# is uncapped so a request's own n_predict is what runs. The shapes are worked from tinygemma3 at ~7.8k t/s
# prefill and ~1.3k t/s generation: A holds 614 cells of a 1024-cell pool (a 600-token prompt), so B's 500-token
# prompt cannot join it, and A's 380 tokens fit the rest exactly.
#
# NOTE: run this file with PORT set to something free, e.g.
#   PORT=8340 pytest unit/test_pool_admission.py

POOL = 1024
RUNNER_PROMPT = 600
RUNNER_TOKENS = 380
NEWCOMER_PROMPT = 500
SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def _mk(log_path: str, admit: str | None, turn_tokens: int | None = None) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = 2
    sp.n_ctx = POOL
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 100
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.pool_admit = admit
    if turn_tokens is not None:
        sp.pool_turn_tokens = turn_tokens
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


def _join_guarded(threads, sp: ServerProcess, log_path: str, timeout: float):
    """join the request threads, failing early if the server log explodes (a waiting slot that spins)"""
    deadline = time.time() + timeout
    while any(th.is_alive() for th in threads) and time.time() < deadline:
        for th in threads:
            th.join(timeout=1)
        try:
            size = os.path.getsize(log_path)
        except OSError:
            size = 0
        if size > SERVER_LOG_CAP:
            sp.stop()
            raise AssertionError(f"server log passed {SERVER_LOG_CAP >> 20} MiB while requests ran: the server is spinning")


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _complete(sp: ServerProcess, prompt: str, id_slot: int, n_predict: int) -> dict:
    # seed and top_k fixed: a resumed generation must reproduce its text byte for byte
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def _log(log_path: str) -> str:
    with open(log_path, "r", errors="replace") as f:
        return f.read()


def _pool_lines(log: str) -> str:
    """the admission lines of a run, so a failed assertion says what the server actually did"""
    return "\n".join(ln[:200] for ln in log.splitlines()
                     if any(k in ln for k in ("pool", "suspend", "park", "resumed")))


def _contend(sp: ServerProcess, log_path: str):
    """A holds most of the pool and generates; B arrives 100 ms later with a prompt that cannot join it."""
    a, b, t_done = [], [], {}

    def go(tag, prompt, slot, n, out):
        out.append(_complete(sp, prompt, slot, n))
        t_done[tag] = time.time()

    a_prompt = _prompt_of(sp, RUNNER_PROMPT)
    b_prompt = _prompt_of(sp, NEWCOMER_PROMPT)

    ta = threading.Thread(target=go, args=("A", a_prompt, 0, RUNNER_TOKENS, a))
    ta.start()
    time.sleep(0.1)
    assert not a, "A finished before B was even sent: no contention possible"
    tb = threading.Thread(target=go, args=("B", b_prompt, 1, 8, b))
    tb.start()

    _join_guarded([ta, tb], sp, log_path, timeout=300)
    assert a and a[0]["content"], "the holding request failed"
    assert b and b[0]["content"], "the contending request failed"
    assert a[0]["timings"]["predicted_n"] > 300, (
        f"the holding request generated too little to create contention (predicted_n={a[0]['timings']['predicted_n']})")
    return a_prompt, a[0], b[0], t_done["B"] < t_done["A"]


def _run(admit, turn_tokens=None):
    log = server_log_path()
    sp = _mk(log, admit, turn_tokens)
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        alone = _complete(sp, _prompt_of(sp, RUNNER_PROMPT), 0, RUNNER_TOKENS)
        a_prompt, a, b, b_first = _contend(sp, log)
        assert alone["content"] == a["content"], "the reference run and the contended one were not the same generation"
        return alone, a, b, b_first, _log(log)
    finally:
        sp.stop()


def test_the_newcomer_waits_and_the_runner_keeps_generating():
    """The default policy, with no flag at all. The pool refuses B's prefill, B is parked (a copy of its own partial
    prefill, resumed later), and A is never copied out: its continuation is the text it produced on its own."""
    alone, a, b, b_first, log = _run(admit=None)
    assert "KV pool full" in log, "the pool was never full: this run proves nothing about admission:\n" + _pool_lines(log)
    assert "suspending the largest running generation" not in log, "a runner was suspended under --pool-admit wait"
    assert "suspending this running generation" not in log, "a restore suspended a runner under --pool-admit wait"
    assert "parking the largest prefill" in log, "the newcomer's prefill was never refused and parked"
    assert "resumed prefill at" in log, "the parked prefill never came back"
    assert a["content"] == alone["content"], "the runner's continuation changed"
    assert a["timings"]["predicted_n"] == alone["timings"]["predicted_n"], "the newcomer cost the runner tokens"
    assert not b_first, "the newcomer was served before the runner finished: it did not wait"


def test_the_quantum_rule_suspends_the_runner_and_resumes_it_identically():
    """--pool-admit quantum: the runner is taken with a copy and resumed, and --pool-turn-tokens holds the pool off
    it afterwards - so it is taken exactly once, and the continuation it resumes on is byte-identical."""
    alone, a, b, b_first, log = _run(admit="quantum", turn_tokens=RUNNER_TOKENS * 4)
    assert "running generation with a copy" in log, (
        "no runner was suspended under --pool-admit quantum:\n" + _pool_lines(log))
    assert "resumed at" in log, "the suspended runner never came back"
    assert a["content"] == alone["content"], "the resumed generation diverged"
    assert not b_first, "the floor did not hold: the runner was taken again before its turn was paid for"

    taken = [ln for ln in log.splitlines() if "running generation with a copy" in ln]
    assert len(taken) == 1, f"the runner was suspended {len(taken)} times with a turn floor of {RUNNER_TOKENS * 4}"


def test_quantum_without_a_turn_floor_is_the_behaviour_before_the_flag():
    """--pool-turn-tokens 0: the behaviour before the flag, reachable. The newcomer is served first because the
    runner is suspended for it, and the runner still finishes on identical output."""
    alone, a, b, b_first, log = _run(admit="quantum", turn_tokens=0)
    assert "running generation with a copy" in log, "no runner was suspended: the arm proved nothing"
    assert b_first, "B waited for A: the quantum arm is not the pre-flag behaviour"
    assert a["content"] == alone["content"], "the resumed generation diverged"


def test_a_refused_grow_is_not_priced_on_every_tick():
    """--pool-grow-refuse-ms (default 250) remembers the wall. Without it a slot waiting at the wall re-prices the
    same question every tick and logs it again - measured on this shape: 631 refusals against 2. The wall is a fake
    device (LLAMA_SERVER_POOL_SELFTEST): on CPU the real one never says no."""
    def run(refuse_ms):
        log = server_log_path()
        sp = ServerPreset.tinygemma3()
        sp.n_slots = 2
        sp.n_ctx = 2048
        sp.n_batch = 64
        sp.kv_unified = True
        sp.n_predict = 0
        sp.temperature = 0.0
        sp.pool_grow_refuse_ms = refuse_ms
        sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": "18.0:0"}
        sp.log_path = log
        sp.start(timeout_seconds=120)
        try:
            _wait_ready(sp)
            _contend(sp, log)
        finally:
            sp.stop()
        return sum(1 for ln in _log(log).splitlines() if "[pool] stays at" in ln)

    cached = run(250)
    every = run(0)
    assert every > 50, f"the pool was never at its wall (every={every}): this run proves nothing"
    assert cached * 10 < every, (
        f"caching the refusal did not reduce the pricing passes ({cached} with the cache, {every} without)")
