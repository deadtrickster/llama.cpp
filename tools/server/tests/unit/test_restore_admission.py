import os
import re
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
SENT_C = (
    "The lighthouse keeper climbed the spiral stairs each dusk and "
    "polished the great lens until its beam swept clear across the "
    "black water, and the ships found their way home along the coast. "
)

POOL_R   = 3072          # -c: the seat cap is the model's train ctx (2048) anyway
SELFTEST = "1.0:0"       # the fake device caps the pool at 1536 cells for this model (measured)
N_A      = 1270          # prompt tokens of conversation A; A + reply + suffix must exceed the free cells
N_B      = 450           # the blocker's prompt: big enough that its arrival evicts A
N_P      = 1100          # the mid-prefill holder: bigger than the free cells A's return finds
P_REPLY  = 32            # short: the holder ends well inside the scenario
A_REPLY  = 16
B_REPLY  = 96            # the blocker's generation window must stay visibly open longer than the watcher's
                         # poll latency; the cells still come free well inside A's wait bound (~50 ms/tok)


def _mk(log_path: str, restore_wait_ms: int | None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2
    sp.n_ctx = POOL_R
    sp.n_batch = 256
    sp.kv_unified = True
    sp.n_predict = 64            # the server's -n caps every request; it must not cap these ones
    sp.temperature = 0.0
    sp.cache_ram = 0             # the disk tier alone: what the eviction writes lands on disk
    sp.no_cache_idle_slots = True  # the scenario keeps a finished conversation seated; the idle valve would save and clear it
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


def _gen(sp: ServerProcess, prompt: str, n_predict: int, cache: bool = True) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
        "cache_prompt": cache, "ignore_eos": True}, timeout=120)
    assert r.status_code == 200, r.body
    return r.body


def _watch(sp: ServerProcess, match, describe: str):
    """A watcher thread started BEFORE the request it watches: a generation's window (its prefill passes,
    its few decoded tokens) can be shorter than a poll loop's first sample, and a poll that starts after
    the request can simply miss the instant the scenario is about. Records the last slot state seen, so a
    timeout says what the pool looked like."""
    caught = threading.Event()
    state: dict = {}

    def loop():
        deadline = time.time() + 30
        while time.time() < deadline and not caught.is_set():
            try:
                r = sp.make_request("GET", "/slots", timeout=10)
            except Exception:
                time.sleep(0.002)
                continue
            if r.status_code == 200:
                slots = r.body["slots"] if isinstance(r.body, dict) else r.body
                state["seen"] = [(s.get("id"), s.get("is_processing"), s.get("n_prompt_tokens"),
                                  s.get("n_prompt_tokens_processed"),
                                  (s.get("next_token") or [{}])[0].get("n_decoded")) for s in slots]
                if any(match(s) for s in slots):
                    caught.set()
                    return
            time.sleep(0.002)
        if not caught.is_set():
            state["missed"] = describe

    t = threading.Thread(target=loop)
    t.start()
    return t, caught, state


def _b_is_generating(slot: dict) -> bool:
    # the blocker holds its cells and is GENERATING: that is the production instant, where the launch
    # ladder cannot touch it and the restore is refused. The prompt is fully in and at least one token
    # is out ("n_decoded" counts them live); "n_prompt_tokens" alone is the task total from the moment
    # B attaches and says nothing about progress, and "n_prompt_tokens_processed" lags a chunk and
    # never commits its last one mid-turn. Catching B before its prefill is over lands the refusal on
    # the reachability gate instead of the suspend rung, and the wall line this scenario asserts prints
    # only once the suspend rung is reached
    if not slot.get("is_processing"):
        return False
    next_token = slot.get("next_token") or [{}]
    return (slot.get("n_prompt_tokens", 0) >= N_B - 30
            and next_token[0].get("n_decoded", 0) >= 1)


def _p_is_mid_prefill(slot: dict) -> bool:
    # the holder caught between its chunks: a few hundred tokens of its prompt in the KV, its prefill
    # far from over (the remaining ~600 tokens are several passes, A's request is one) - so A's ladder
    # meets it in PROCESSING_PROMPT: the state the batch path parks and the restore ladder cannot
    # reach. (Catching it late - prefill over, decoding - is the wait-policy shape the other cases
    # drive, not this one.)
    done = slot.get("n_prompt_tokens_processed", 0)
    return bool(slot.get("is_processing")) and 350 <= done <= 550


def _scenario(sp: ServerProcess, before_return=None, out: dict | None = None) -> tuple:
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

    tw, caught, state = _watch(sp, _b_is_generating, "the blocker never arrived")
    tb = threading.Thread(target=b_turn)
    tb.start()
    if not caught.wait(30):
        tw.join()
        raise AssertionError(
            f"{state.get('missed', 'the blocker never arrived')}, "
            f"last slots (id, proc, prompt, processed, decoded): {state.get('seen')}")

    if before_return is not None:
        before_return()
    turn2 = prompt_a + reply_a + " And what happened next? "
    r2 = _gen(sp, turn2, 8)
    tb.join()
    assert res["b"].get("tokens_predicted", 0) > 0, "B never finished: the cells never came free"
    if out is not None:
        out["turn2"] = turn2
        out["content"] = r2["content"]
    return n_a, r2["timings"]


def _assert_wall(sp: ServerProcess) -> None:
    # the precondition every case drives: the returning conversation was priced short of the pool
    text = _log(sp.log_path)
    assert "more cells than the pool has free" in text, \
        "the pool wall was never reached: the restore was never refused, nothing is proven"
    assert "no running generation is suspended under --pool-admit wait" in text, \
        "the blocker was not protected by --pool-admit wait: the refusal is not the production one"


def test_a_restore_refused_at_the_pool_wall_without_the_flag_is_prefilled(tmp_path):
    # the flag-off behaviour: the refusal stands and the prompt is computed. Off is 0 - the default waits
    # since c9c85c9e39
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=0)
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


def test_a_restore_refused_at_the_pool_wall_restores_when_the_cells_come_free(tmp_path):
    # the bug and the fix: the launch waits for the cells the prefill would have taken anyway, and the
    # conversation comes back from its record instead of being computed from 0
    cache_dir = str(tmp_path)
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


def test_a_restore_wait_past_its_bound_keeps_the_state_and_pauses_for_its_cells(tmp_path):
    # [zero-reprefill] the bound (1 ms) passes while the blocker still holds the cells. The saved state is not
    # given up for a prefill: the head turns overdue, takes the priced pause of the blocker, and the record is
    # restored. The answer is the one a cold prefill of the same prompt gives
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=1)
    sp.slot_save_path = cache_dir
    sp.extra_args = (sp.extra_args or []) + ["--sched-priced-pause"]
    sp.env.update({"LLAMA_SERVER_PRICED_PAUSE_MIN_GEN": "1", "LLAMA_SERVER_PRICED_PAUSE_MIN_SEATED_MS": "0",
                   "LLAMA_SERVER_RESTORE_OVERDUE_RECHECK_MS": "50",
                   # B's turn lasts seconds, as a real generation does: the cells come through the pause, not B's end
                   "LLAMA_SERVER_TEST_STEP_DELAY_US": "40000"})
    sp.start()
    try:
        out: dict = {}
        n_a, timings = _scenario(sp, out=out)
        _assert_wall(sp)
        text = _log(sp.log_path)
        assert "__TEST_TAG_POOL_RESTORE_WAIT__" in text, "the restore never entered its wait"
        assert "__TEST_TAG_POOL_RESTORE_OVERDUE__" in text, "the bound passed but the wait was not kept"
        assert "__TEST_TAG_POOL_RESTORE_WAIT_TIMEOUT__" not in text, "a timer prefilled the saved state"
        assert "is overdue" in text and "paused task" in text, "the overdue head did not take the pause"
        assert timings.get("cache_n", 0) >= 0.8 * n_a, (
            f"the saved state was prefilled, cache_n={timings.get('cache_n')} of {n_a}")
        cold = _gen(sp, out["turn2"], 8, cache=False)
        assert out["content"] == cold["content"], "the restored answer differs from the cold prefill's"
    finally:
        sp.stop()


def test_a_record_that_is_gone_is_prefilled(tmp_path):
    # the one case a prefill is right: the record is not waiting for cells, it is not there (deleted under the
    # index). The turn is served by a prefill, with the cold path's answer
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=1)
    sp.slot_save_path = cache_dir
    sp.start()
    try:
        def delete_records():
            for f in os.listdir(cache_dir):
                if f.startswith("l2p-") or f.startswith("pkp-"):
                    os.remove(os.path.join(cache_dir, f))

        out: dict = {}
        n_a, timings = _scenario(sp, before_return=delete_records, out=out)
        assert timings.get("cache_n", 0) < 0.25 * n_a, (
            f"a record that is gone was restored? cache_n={timings.get('cache_n')} of {n_a}")
        cold = _gen(sp, out["turn2"], 8, cache=False)
        assert out["content"] == cold["content"], "the prefilled answer differs from the cold path's"
    finally:
        sp.stop()


# [pool-restore-evict] The wait is not the ladder. The rule this case drives: if the prefill fallback of
# the SAME request could get N cells through the batch ladder (pool_admit -> pool_make_room), the restore
# must get them too - a restore never loses to the prefill it replaces. The ladders once differed in exactly
# one rung: the batch path PARKS the largest prefill in progress - and it does that even under --pool-admit
# wait, which protects a GENERATING runner from suspension, not a prefill from parking - while the restore
# ladder had evict (finished residents), offload (yielded ones) and a policy-gated suspend but no park, so
# beside a holder caught mid-prefill the restore was refused and the prompt prefilled, while the very same
# prompt's chunks a moment later went over that parked copy. The restore ladder now has the rung (and the
# hatch below it stays the last resort for the states the rung may not park), so the case asserts the
# ladder's OWN park answers, named for the restore's query.
#
# The shape: A is served and stays resident (its record lands on disk when P's arrival evicts it). P, a
# 1100-token prompt, arrives and is caught between its chunks - it holds most of the pool, mid-prefill.
# A's turn comes back: the ladder parks P exactly as the batch path would, reads the record whole, and P
# resumes when A's turn ends.

def _scenario_vs_batch_ladder(sp: ServerProcess) -> tuple:
    prompt_a = _prompt_of(sp, SENT_A, N_A)
    r1 = _gen(sp, prompt_a, A_REPLY)
    n_a = r1["tokens_evaluated"] + r1["tokens_predicted"]
    reply_a = r1["content"]

    # P evicts A on the way in (rung 1, A's record goes to disk) and is then caught mid-prefill
    prompt_p = _prompt_of(sp, SENT_B, N_P)
    res: dict = {}

    def p_turn():
        res["p"] = _gen(sp, prompt_p, P_REPLY)

    tw, caught, state = _watch(sp, _p_is_mid_prefill, "the holder was never caught mid-prefill")
    tp = threading.Thread(target=p_turn)
    tp.start()
    if not caught.wait(30):
        tw.join()
        raise AssertionError(
            f"{state.get('missed', 'the holder was never caught mid-prefill')}, "
            f"last slots (id, proc, prompt, processed, decoded): {state.get('seen')}")

    r2 = _gen(sp, prompt_a + reply_a + " And what happened next? ", 8)
    tp.join(timeout=180)
    assert res["p"].get("tokens_predicted", 0) > 0, "P never finished: the pool never gave its cells back"
    return n_a, r2["timings"]


def test_a_restore_takes_the_cells_its_own_prefill_would_take(tmp_path):
    # the rule: the restore must not lose to the prefill of the same request. A comes back from its
    # record (cache_n ~ the record, prompt_n ~ the new tail), not computed from 0. The log lives under
    # pytest's basetemp, not a tmpdir the test deletes: the refusal lines are the evidence
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=None)
    sp.slot_save_path = cache_dir
    sp.pool_restore_evict = True   # the missing rung: drive the batch path's routine for the restore
    sp.start()
    try:
        n_a, timings = _scenario_vs_batch_ladder(sp)
        text = _log(sp.log_path)
        assert "a cached conversation coming back" in text, (
            "the restore ladder never asked on the restore's own account, nothing is proven")
        assert "parking the largest prefill with a copy" in text and \
               "more cells needed) - a cached conversation coming back" in text, (
            "the routine never parked the mid-prefill holder for the restore: the cells came from "
            "somewhere else")
        assert "restore refused" not in text, (
            "the restore was refused and prefilled despite the rung")
        assert timings.get("cache_n", 0) >= 0.8 * n_a, (
            f"the seat prefilled from 0 while its own prefill could take (and did take) the cells: "
            f"cache_n={timings.get('cache_n')} prompt_n={timings.get('prompt_n')} "
            f"of a {n_a}-token conversation")
    finally:
        sp.stop()


# [restore-priced-exit] The wait is priced, not capped. --pool-restore-wait-ms is an absolute bound (30 min by
# default), and a restore refused for cells sat on its seat for the whole of it: the prefill the wait exists to
# replace had gone by many times over. LLAMA_SERVER_RESTORE_PRICED_EXIT=1 gives the wait the price of that
# prefill instead - the measured cost of the same tokens - and the flat cap stays only as a ceiling above it.
#
# The exit fires only when that prefill can run: its cells free without parking or moving a generation. The
# shape: A's record is on disk, B generates in a fixed pool, and A comes back. The pool holds A's prompt but not
# the restore's decode margin on top of it, so the restore waits and the prefill would fit. B's turn is paced and
# long, so the cells do not come free inside the priced bound: the wait ends on the price, not on the cap. The two
# lines the server writes carry their own stamps, which is what the assertion reads.

PRICED_CAP_MS  = 600000    # the flat bound this case never waits for
PRICED_B_REPLY = 4000      # B's turn outlasts the priced bound (a prefill of A's own tokens, seconds at most)
PRICED_POOL    = 1536      # A's prompt fits beside B; A's restore with its margin (pool / 8) does not
PRICED_N_B     = 100
WAIT_RE        = re.compile(
    r"deferring the launch for up to (\d+) ms - the priced bound, the prefill it replaces at "
    r"([\d.]+) t/s")
STAMP          = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")


def _stamp_of(line: str) -> float | None:
    m = STAMP.match(line)
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1e3 + int(m.group(4)) / 1e6


def _mk_priced(log_path: str, cache_dir: str, paced: bool) -> ServerProcess:
    sp = _mk(log_path, restore_wait_ms=PRICED_CAP_MS)
    sp.n_ctx = PRICED_POOL
    sp.pool_static = True
    sp.n_predict = None            # the preset's -n 64 caps every request, B's long turn included
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = 32
    sp.cache_record_shape = "grouped"
    sp.extra_args = ["--cache-tier-tip-records"]
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1",
              "LLAMA_SERVER_RESTORE_RATE_MIN_TOKENS": "0"}
    if paced:
        sp.env["LLAMA_SERVER_TEST_STEP_DELAY_US"] = "20000"
    return sp


def test_a_restore_wait_is_priced_at_the_prefill_it_replaces_not_at_the_cap(tmp_path):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir, exist_ok=True)

    # A's record, written by one server and left on disk
    sp = _mk_priced(str(tmp_path / "write.log"), cache_dir, paced=False)
    sp.start()
    try:
        prompt_a = _prompt_of(sp, SENT_A, N_A)
        r1 = _gen(sp, prompt_a, A_REPLY)
        n_a = r1["tokens_evaluated"] + r1["tokens_predicted"]
        reply_a = r1["content"]
        time.sleep(1.0)
    finally:
        sp.stop()

    sp = _mk_priced(str(tmp_path / "server.log"), cache_dir, paced=True)
    sp.start()
    try:
        prompt_b = _prompt_of(sp, SENT_B, PRICED_N_B)

        def b_turn():
            try:
                _gen(sp, prompt_b, PRICED_B_REPLY)
            except Exception:
                pass    # the server is stopped out from under it at the end of the case

        def b_generating(slot: dict) -> bool:
            next_token = slot.get("next_token") or [{}]
            return bool(slot.get("is_processing")) and next_token[0].get("n_decoded", 0) >= 1

        tw, caught, state = _watch(sp, b_generating, "the blocker never arrived")
        tb = threading.Thread(target=b_turn, daemon=True)
        tb.start()
        assert caught.wait(30), (
            f"{state.get('missed', 'the blocker never arrived')}, "
            f"last slots (id, proc, prompt, processed, decoded): {state.get('seen')}")

        # A's turn comes back while B holds the pool: the launch waits for the cells it needs
        def a_turn():
            try:
                _gen(sp, prompt_a + reply_a + " And what happened next? ", 8)
            except Exception:
                pass

        ta = threading.Thread(target=a_turn, daemon=True)
        ta.start()
        deadline = time.time() + 120
        while time.time() < deadline and "__TEST_TAG_POOL_RESTORE_OVERDUE__" not in _log(sp.log_path):
            time.sleep(0.05)
        _assert_wall(sp)
        text = _log(sp.log_path)

        assert "__TEST_TAG_POOL_RESTORE_WAIT__" in text, "the restore never entered its wait"
        assert "__TEST_TAG_POOL_RESTORE_PRICED__" in text, (
            "the wait was armed at the flat cap, not at the price of the prefill it replaces:\n"
            + "\n".join(l for l in text.splitlines() if "[pool] restore waiting" in l))
        m = WAIT_RE.search(text)
        assert m is not None, "the priced bound line never printed"
        bound_ms = int(m.group(1))
        assert bound_ms < PRICED_CAP_MS, f"the bound was the cap: {bound_ms} ms"
        assert bound_ms <= 60_000, f"the priced bound is not a prefill of {n_a} tokens: {bound_ms} ms"
        assert "__TEST_TAG_POOL_RESTORE_PRICED_HELD__" not in text, (
            "the wait was held past its price: the precondition that A's prefill fits beside B failed")

        # the wait's bound passed on the price, not on the clock's own cap; [zero-reprefill] there the state
        # stays and the head turns overdue instead of prefilling
        assert "__TEST_TAG_POOL_RESTORE_WAIT_TIMEOUT__" not in text, "a timer prefilled the saved state"
        lines = text.splitlines()
        i_wait = next(i for i, l in enumerate(lines) if "__TEST_TAG_POOL_RESTORE_WAIT__" in l)
        i_over = next((i for i in range(i_wait, len(lines))
                       if "__TEST_TAG_POOL_RESTORE_OVERDUE__" in lines[i]), None)
        assert i_over is not None, (
            f"the wait did not end at its priced bound ({bound_ms} ms) while B held the cells")
        t_wait, t_over = _stamp_of(lines[i_wait]), _stamp_of(lines[i_over])
        assert t_wait is not None and t_over is not None, "the two wait lines carry no stamp"
        waited_ms = (t_over - t_wait) * 1000.0
        assert waited_ms <= 3 * bound_ms + 2000, (
            f"the wait ran {waited_ms:.0f} ms for a {bound_ms} ms price")
        assert waited_ms < 0.1 * PRICED_CAP_MS, (
            f"the wait ran {waited_ms:.0f} ms, which is the flat cap talking, not the price")
    finally:
        sp.stop()
