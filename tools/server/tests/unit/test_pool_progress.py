import os
import re
import threading
import time

from utils import *

# Gate on PROGRESS, not on quiet logs.
#
# Production (lab1x3, 2x R9700) livelocked for minutes logging these two lines every ~85 ms:
#
#   [pool] stays at 654336 cells: 3176 more do not fit (resuming a suspended generation): ... ROCm0
#   [pool] stays at 654336 cells: a crumb under --pool-min-grow 10224 with 2 sequences holding cells is not worth a resize
#
# A generation suspended for another job's cells makes no progress while it cannot come back, and a pool that
# takes the generation it just resumed pays a copy each way for a handful of tokens. --pool-turn-tokens is the
# turn a resumed generation is owed before the pool may take it again; --pool-admit quantum is the policy that
# takes a running generation at all. What is asserted here is what a client sees: the suspended conversation
# FINISHES THE TOKENS IT ASKED FOR. The refusal lines are a PRECONDITION - they prove the run reached the wall
# and so proves something - never the verdict.
#
# The wall is a fake device (LLAMA_SERVER_POOL_SELFTEST=<budget_mib>:<id_mib>): on CPU the real buffer type
# never says no, and on a CUDA build the cells would sit on a card. 2048 cells of tinygemma3 cost 32 MiB at the
# pool's own per-cell price (16 KiB), so 21 MiB admits a little over one conversation: three conversations of
# 700 prompt tokens cannot be resident together, and the room for one is a copy of another. n_batch 512 is the
# derived --pool-min-grow here, so a batch's own grow is under the floor and is refused as a crumb while more
# than one conversation holds cells.
#
# POOL_TURN_TOKENS overrides the arm without editing the file; 0 is the behaviour before the flag. Measured
# on this fixture (CPU, 2x R9700 box, 2026-12-07): both arms finish all 300 tokens, 5.8 s against 10.5 s, and
# both refuse 16-18 resume grows at the wall - so what the floor buys here is wall clock, not completion.
#
# NOTE: the port comes from LLAMA_SERVER_TEST_PORT_BASE (conftest sets PORT), e.g.
#   LLAMA_SERVER_TEST_PORT_BASE=8610 pytest unit/test_pool_progress.py

POOL        = 2048      # -c: where the pool starts
BUDGET_MIB  = "21.0"    # fake device: a little over one conversation's cells, so the pool is at a wall
GEN         = 300       # tokens each conversation asks for (--n-predict 0: the request's n_predict runs)
CONVS       = [("A", 700), ("B", 700), ("C", 700)]
TURN_TOKENS = int(os.environ.get("POOL_TURN_TOKENS", "512"))
DEADLINE_S  = 240       # a request still unanswered after this much wall clock made no progress

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def _mk(log_path: str, turn_tokens: int) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = len(CONVS)
    sp.n_ctx = POOL
    sp.n_batch = 512
    sp.kv_unified = True
    sp.cache_ram = 100
    sp.n_predict = 0           # the preset's 4 would cap every request at 4 tokens
    sp.n_threads = 1           # slow enough on one core that the conversations overlap
    sp.n_gpu_layer = 0
    sp.debug = True
    sp.temperature = 0.0
    sp.pool_admit = "quantum"  # the policy that may take a running generation for room
    sp.pool_turn_tokens = turn_tokens
    # the fake device prices buffer types WITHOUT a device: a CUDA build would put the cells on a real card
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": BUDGET_MIB + ":0"}
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _pool_lines(log: str) -> str:
    """the admission lines of a run, so a failed assertion says what the server actually did"""
    return "\n".join(ln[:200] for ln in log.splitlines()
                     if any(k in ln for k in ("[pool]", "suspend", "offload", "park", "resum")))


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _gen(sp: ServerProcess, prompt: str, n_predict: int):
    # seed and top_k fixed: two runs of the same shape produce the same tokens
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": False, "ignore_eos": True}, timeout=DEADLINE_S)


def _wait_generating(log: str, n_convs: int, timeout_s: float) -> None:
    """wait until `n_convs` conversations have decoded a token: starting them in one instant leaves the
    admission decisions to whichever request the scheduler happened to see first"""
    deadline = time.time() + timeout_s
    seen = 0
    while time.time() < deadline:
        seen = len(re.findall(r"n_gen = \d+, n_remaining", _log(log)))
        if seen >= n_convs:
            return
        time.sleep(0.05)
    raise AssertionError(f"only {seen} of {n_convs} conversations ever started generating")


def _run(turn_tokens: int):
    log = server_log_path()
    sp = _mk(log, turn_tokens)
    sp.start(timeout_seconds=120)
    res, done = {}, {}
    t0 = time.time()

    def go(k, prompt):
        try:
            res[k] = _gen(sp, prompt, GEN)
        except Exception as e:      # a died or a wedged server shows up here
            res[k] = e
        done[k] = round(time.time() - t0, 1)

    try:
        threads = []
        for i, (k, n_tokens) in enumerate(CONVS):
            t = threading.Thread(target=go, args=(k, f"{k}. " + _prompt_of(sp, n_tokens)))
            t.start()
            threads.append(t)
            if i + 1 < len(CONVS):
                _wait_generating(log, i + 1, 120)
        for t in threads:
            t.join(timeout=DEADLINE_S)
        alive = [k for (k, _), t in zip(CONVS, threads) if t.is_alive()]
        text = _log(log)
    finally:
        sp.stop()

    return res, alive, done, text


def test_a_suspended_generation_finishes_its_tokens_at_the_crumb_refusal():
    """The pool is driven to a wall it cannot grow past, one conversation is suspended mid-flight for another and
    refused room several times, and then it has to come back and finish every token it asked for."""
    res, alive, done, text = _run(TURN_TOKENS)

    # PRECONDITION: the run reached the wall, and the grow that failed there was refused as a crumb with more
    # than one conversation holding cells - production's own two lines
    crumb = re.search(r"\[pool\] stays at \d+ cells: a crumb under --pool-min-grow \d+ with (\d+) sequences", text)
    assert crumb, "the pool never refused a crumb at its wall: this run proves nothing:\n" + _pool_lines(text)
    assert int(crumb.group(1)) >= 2, f"only {crumb.group(1)} sequence(s) held cells at the crumb refusal"
    assert re.search(r"\[pool\] stays at \d+ cells: \d+ more do not fit", text), \
        "no grow was refused outright: the fake device never reached its wall:\n" + _pool_lines(text)

    # PRECONDITION: a generation really was suspended mid-flight, and one really was refused room to come back
    offloads = [m.start() for m in re.finditer(r"offloaded sequence \d+ mid-flight", text)]
    resumes = [m.start() for m in re.finditer(r"resumed at \d+ generated tokens", text)]
    assert offloads, "nothing was suspended: the pool never had to take a running generation:\n" + _pool_lines(text)
    assert resumes and resumes[-1] > offloads[0], \
        "the suspended generation never came back:\n" + _pool_lines(text)
    assert re.search(r"more do not fit \(resuming a suspended generation\)|failed to resume a suspended generation",
                     text), \
        "no resume was ever refused room: the wall was not tight enough to matter:\n" + _pool_lines(text)

    # THE GATE: every conversation - the suspended one included - answers with the tokens it asked for
    for k, _ in CONVS:
        assert k in res, f"{k}: no response, still running after {DEADLINE_S} s"
        assert not isinstance(res[k], Exception), f"{k}: the request failed after {done.get(k)} s: {res[k]!r}"
        r = res[k]
        assert r.status_code == 200, f"{k}: HTTP {r.status_code} after {done.get(k)} s: {r.body}"
        assert r.body["content"], f"{k}: empty content after {done.get(k)} s"
        assert r.body["timings"]["predicted_n"] == GEN, (
            f"{k} was cut short: {r.body['timings']['predicted_n']} of {GEN} tokens after {done.get(k)} s; "
            f"all done at {done}: {_pool_lines(text)}")
    assert not alive, f"the server never answered {alive} within {DEADLINE_S} s: {done}"

    # and nothing was lost on the way: a dropped suspended state or an aborted server would show up here
    for bad in ("giving up", "failed to restore target KV state", "invalid logits id", "GGML_ASSERT"):
        assert bad not in text, f"a suspended generation was lost: {bad!r} in the log:\n" + _pool_lines(text)
