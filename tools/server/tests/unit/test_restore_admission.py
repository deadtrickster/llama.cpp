import os
import tempfile
import threading
import time

from utils import *

# [pool-restore-wait] A cached conversation can be refused its OWN restore by a fraction of its size and
# then have the whole prompt prefilled: production task 7292 was refused 98069 tokens for 975 cells of a
# 533760-cell pool (0.18%), and the 98325-token prefill that replaced it took the same cells through the
# batch ladder minutes later. Restore and prefill use different admission rules: the launch-time ladder
# (pool_room_for_restore) prices the record at its full length, all or nothing, and under --pool-admit
# wait the suspend rung refuses, so the entry is dropped and the prompt is computed from 0.
#
# --pool-restore-wait-ms gives the restore the wait the prefill gets: the launch is deferred while the
# pool is short and retried when the bound passes, bounded by the prefill this refusal replaces (the
# number the "restore refused" line already prints). The cells come free the way they did in production:
# the blocker finishes its turn and its conversation becomes an evictable resident.
#
# The wall is the self-test device (LLAMA_SERVER_POOL_SELFTEST=<budget_mib>:<id_mib>): the CPU buffer
# type priced as a fixed-size device, so a grow says no on CPU the way a full card says no in production.
# Sized from a measured probe (this model: ~683 B/cell, so a 1.0 MiB budget caps the pool at 1536
# cells): A is resident; B's arrival evicts A (its record goes to disk); A's next turn (the record plus
# a short new turn) arrives while B is still generating, and the pool is 171 cells short of it.

SENT_A = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
SENT_B = (
    "The factory ran through the night while engineers monitored the "
    "pressure valves and logged every reading into the maintenance "
    "ledger beside the control desk near the loading bay doors. "
)

POOL_R   = 3072          # -c: the seat cap is the model's train ctx (2048) anyway
SELFTEST = "1.0:0"       # the fake device caps the pool at 1536 cells for this model (measured)
N_A      = 1270          # prompt tokens of conversation A; A + reply + suffix must exceed the free cells
N_B      = 450           # the blocker's prompt: big enough that its arrival evicts A
A_REPLY  = 16
B_REPLY  = 32            # short: the blocker ends well inside A's wait bound (~50 ms at the measured t/s)


def _mk(log_path: str, restore_wait_ms: int | None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2
    sp.n_ctx = POOL_R
    sp.n_batch = 256
    sp.kv_unified = True
    sp.n_predict = 64            # the server's -n caps every request; it must not cap these ones
    sp.temperature = 0.0
    sp.cache_ram = 0             # the disk tier alone: what the eviction writes lands on disk
    sp.slot_save_path = None     # set by the caller (a tmp dir per test)
    sp.spec_type = "none"
    sp.server_slots = True       # the scenario polls /slots to time B's turn
    sp.pool_admit = "wait"       # production's policy: a running generation is not suspended for room
    if restore_wait_ms is not None:
        sp.pool_restore_wait_ms = restore_wait_ms
    sp.n_gpu_layer = 0
    sp.n_threads = 1
    sp.debug = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": SELFTEST}
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess, sentence: str, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": sentence})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    text = sentence * (n_tokens // per + 1)
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    while len(r.body["tokens"]) > n_tokens:
        text = text[:-(len(text) // 20 + 1)]
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
    return text


def _gen(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
        "cache_prompt": True, "ignore_eos": True}, timeout=120)
    assert r.status_code == 200, r.body
    return r.body


def _wait_until_b_arrives(sp: ServerProcess) -> None:
    # A's second turn must arrive while B holds its cells and is still running: that is the production
    # instant, where the launch ladder cannot touch the blocker and the restore is refused. Matching on
    # the prompt length, not on a decoded token: the refusal holds for B's whole turn, prefill included
    deadline = time.time() + 30
    while time.time() < deadline:
        r = sp.make_request("GET", "/slots", timeout=10)
        if r.status_code == 200:
            slots = r.body["slots"] if isinstance(r.body, dict) else r.body
            for slot in slots:
                if slot.get("is_processing") and slot.get("n_prompt_tokens", 0) >= N_B - 30:
                    return
        time.sleep(0.002)
    raise AssertionError("the blocker never arrived")


def _scenario(sp: ServerProcess) -> tuple:
    """A is served and stays resident; B arrives and the pool evicts A to seat it (A's record goes to
    disk); A's next turn (the record plus a short new turn) arrives while B is still generating: the
    pool is short of the restore. Returns (A's conversation length, A's second-turn timings)."""
    prompt_a = _prompt_of(sp, SENT_A, N_A)
    r1 = _gen(sp, prompt_a, A_REPLY)
    n_a = r1["tokens_evaluated"] + r1["tokens_predicted"]
    reply_a = r1["content"]

    prompt_b = _prompt_of(sp, SENT_B, N_B)
    res: dict = {}

    def b_turn():
        res["b"] = _gen(sp, prompt_b, B_REPLY)

    tb = threading.Thread(target=b_turn)
    tb.start()
    _wait_until_b_arrives(sp)

    r2 = _gen(sp, prompt_a + reply_a + " And what happened next? ", 8)
    tb.join()
    assert res["b"].get("tokens_predicted", 0) > 0, "B never finished: the cells never came free"
    return n_a, r2["timings"]


def _assert_wall(sp: ServerProcess) -> None:
    # the precondition every case drives: the returning conversation was priced short of the pool
    text = _log(sp.log_path)
    assert "more cells than the pool has free" in text, \
        "the pool wall was never reached: the restore was never refused, nothing is proven"
    assert "no running generation is suspended under --pool-admit wait" in text, \
        "the blocker was not protected by --pool-admit wait: the refusal is not the production one"


def test_a_restore_refused_at_the_pool_wall_without_the_flag_is_prefilled():
    # today's behaviour, and the flag-off behaviour: the refusal stands and the prompt is computed
    with tempfile.TemporaryDirectory() as cache_dir:
        sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=None)
        sp.slot_save_path = cache_dir
        sp.start()
        try:
            n_a, timings = _scenario(sp)
            _assert_wall(sp)
            text = _log(sp.log_path)
            assert "restore refused" in text, "the refusal line never printed"
            assert timings.get("cache_n", 0) < 0.25 * n_a, (
                f"expected a full prefill without the flag, cache_n={timings.get('cache_n')} of {n_a}")
        finally:
            sp.stop()


def test_a_restore_refused_at_the_pool_wall_restores_when_the_cells_come_free():
    # the bug and the fix: the launch waits for the cells the prefill would have taken anyway, and the
    # conversation comes back from its record instead of being computed from 0
    with tempfile.TemporaryDirectory() as cache_dir:
        sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=30000)
        sp.slot_save_path = cache_dir
        sp.start()
        try:
            n_a, timings = _scenario(sp)
            _assert_wall(sp)
            assert "__TEST_TAG_POOL_RESTORE_WAIT__" in _log(sp.log_path), \
                "the refused restore never waited for the cells"
            assert timings.get("cache_n", 0) >= 0.8 * n_a, (
                f"the seat prefilled from 0 instead of restoring: cache_n={timings.get('cache_n')} "
                f"of a {n_a}-token conversation, prompt_n={timings.get('prompt_n')}")
        finally:
            sp.stop()


def test_a_restore_wait_that_never_gets_its_cells_falls_back_to_the_prefill():
    # the bound: a wait longer than the prefill it replaces is pointless. The bound (1 ms) passes while
    # the blocker still holds the cells, the retry still finds the pool short, and the prompt is
    # prefilled exactly as it was without the flag
    with tempfile.TemporaryDirectory() as cache_dir:
        sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=1)
        sp.slot_save_path = cache_dir
        sp.start()
        try:
            n_a, timings = _scenario(sp)
            _assert_wall(sp)
            text = _log(sp.log_path)
            assert "__TEST_TAG_POOL_RESTORE_WAIT__" in text, "the restore never entered its wait"
            assert "restore refused" in text, "the bound passed but the refusal line never printed"
            assert timings.get("cache_n", 0) < 0.25 * n_a, (
                f"expected a prefill after the bound, cache_n={timings.get('cache_n')} of {n_a}")
        finally:
            sp.stop()
