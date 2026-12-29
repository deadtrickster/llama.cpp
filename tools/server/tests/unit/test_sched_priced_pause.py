import os
import re
import threading
import time

from utils import *

# [priced-pause] The lu2 shape of 12-29 00:51: the pool is held by long running generations, a returning conversation
# is short of their cells, and under --pool-admit wait it waits until one of them finishes - minutes in production.
# --sched-priced-pause lets the head of the cell queue pause one running generation once it has waited the priced
# bound B (the cheapest victim's tail write, restore and lost decode time) and the reservation, when the running
# work frees its cells on its own, is still further away than that. Waiting is the first move, always.
#
# The pool is pinned (--pool-static) so the wall is a wall on CPU. A (and C) are resident first and evicted to the
# disk tier as G1 and G2 grow; the return arrives while G1 and G2 still have most of their budget ahead of them.

SENT_A = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
SENT_C = (
    "The lighthouse keeper climbed the spiral stairs each dusk and "
    "polished the great lens until its beam swept clear across the "
    "black water, and the ships found their way home along the coast. "
)
SENT_G1 = (
    "The factory ran through the night while engineers monitored the "
    "pressure valves and logged every reading into the maintenance "
    "ledger beside the control desk near the loading bay doors. "
)
SENT_G2 = (
    "In the quiet village by the river the baker woke before dawn to "
    "light the ovens, and the smell of fresh bread drifted down the "
    "narrow streets where the children were still asleep in their beds. "
)

POOL = 1536
N_A = 700        # A's first turn; resident until G1 and G2 grow into its cells
N_G = 300        # each generation's prompt
G_TOKENS = 400   # each generation's budget: peak 700 cells, both fit the pool beside A's return
A_REPLY = 8
TRIGGER = 160    # A returns once both generations made this many tokens: A was evicted, the rest is ahead


def _mk(log_path: str, cache_dir: str, priced: bool, env: dict | None = None, n_slots: int = 3,
        pool: int = POOL) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = n_slots
    sp.n_ctx = pool
    sp.n_batch = 256
    sp.kv_unified = True
    sp.pool_static = True
    sp.n_predict = 0              # the requests' own budgets run
    sp.temperature = 0.0
    sp.cache_ram = 0              # the disk tier alone: what an eviction writes lands on disk
    sp.slot_save_path = cache_dir
    sp.spec_type = "none"
    sp.server_slots = True
    sp.pool_admit = "wait"        # production's policy
    sp.pool_restore_wait_ms = 120000
    sp.n_gpu_layer = 0
    sp.n_threads = 1
    sp.debug = True
    e = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_PRICED_PAUSE_MIN_GEN": "32",
        "LLAMA_SERVER_PRICED_PAUSE_MIN_SEATED_MS": "1000",
        # a decode step of a deep model: ~25 tokens/s per stream, so the generations hold the pool for seconds
        "LLAMA_SERVER_TEST_STEP_DELAY_US": "40000",
    }
    if env:
        e.update(env)
    sp.env = e
    sp.extra_args = ["--sched-explain", "256"] + (["--sched-priced-pause"] if priced else [])
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _lines(path: str, *keys: str) -> str:
    return "\n".join(ln[:400] for ln in _log(path).splitlines() if any(k in ln for k in keys))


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


def _gen(sp: ServerProcess, prompt: str, n_predict: int, cache: bool) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": cache, "ignore_eos": True}, timeout=300)
    assert r.status_code == 200, r.body
    return r.body


def _decoded(sp: ServerProcess) -> list:
    r = sp.make_request("GET", "/slots", timeout=10)
    if r.status_code != 200:
        return []
    slots = r.body["slots"] if isinstance(r.body, dict) else r.body
    return [(s.get("next_token") or [{}])[0].get("n_decoded", 0) for s in slots if s.get("is_processing")]


def _wait_decoded(sp: ServerProcess, n_running: int, at_least: int, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    seen: list = []
    while time.time() < deadline:
        try:
            seen = _decoded(sp)
        except Exception:
            seen = []
        if len([d for d in seen if d >= at_least]) >= n_running:
            return
        time.sleep(0.02)
    raise AssertionError(f"the generations never reached {at_least} tokens: {seen}")


class Run:
    def __init__(self):
        self.done: dict = {}
        self.out: dict = {}
        self.sent: dict = {}


def _scenario(sp: ServerProcess, returns: list, a_reply: int = A_REPLY) -> tuple:
    """The references first (each generation alone), then the shape: the returning conversations are served and
    stay resident, G1 and G2 start and grow until the returns were evicted, and the returns arrive while both
    generations still have most of their budget ahead. Returns (references, run)."""
    pg1 = _prompt_of(sp, SENT_G1, N_G)
    pg2 = _prompt_of(sp, SENT_G2, N_G)
    ref: dict = {}

    def alone(tag, prompt):
        ref[tag] = _gen(sp, prompt, G_TOKENS, cache=False)["content"]

    refs = [threading.Thread(target=alone, args=("g1", pg1)), threading.Thread(target=alone, args=("g2", pg2))]
    for t in refs:
        t.start()
    for t in refs:
        t.join(timeout=300)
    assert "g1" in ref and "g2" in ref, "the reference runs did not finish"

    follow = {}
    for tag, sentence in returns:
        p = _prompt_of(sp, sentence, N_A)
        first = _gen(sp, p, A_REPLY, cache=True)
        follow[tag] = p + first["content"] + " And what happened next? "

    run = Run()

    def go(tag, prompt, n, cache):
        run.sent[tag] = time.time()
        run.out[tag] = _gen(sp, prompt, n, cache)
        run.done[tag] = time.time()

    threads = [threading.Thread(target=go, args=("g1", pg1, G_TOKENS, False)),
               threading.Thread(target=go, args=("g2", pg2, G_TOKENS, False))]
    for t in threads:
        t.start()
        time.sleep(0.05)
    _wait_decoded(sp, 2, TRIGGER)
    for tag, _ in returns:
        t = threading.Thread(target=go, args=(tag, follow[tag], a_reply, True))
        t.start()
        threads.append(t)
        time.sleep(0.05)
    for t in threads:
        t.join(timeout=600)
    for tag in ["g1", "g2"] + [t for t, _ in returns]:
        assert tag in run.out, f"{tag} never finished"
    return ref, run


def _assert_wall(log_path: str) -> None:
    text = _log(log_path)
    assert "more cells than the pool has free" in text, \
        "the pool wall was never reached: the return was never short, nothing is proven"


def _paused(log_path: str) -> list:
    return re.findall(r"\[priced-pause\] paused task (\d+)", _log(log_path))


def test_without_the_flag_the_return_waits_for_a_generation_to_finish(tmp_path):
    # the lu2 behaviour, and what the base build does: the restore is refused under --pool-admit wait and the
    # return waits until G1 or G2 finishes its budget
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=False)
    sp.start()
    try:
        ref, run = _scenario(sp, [("a", SENT_A)])
        _assert_wall(log)
        assert "no running generation is suspended under --pool-admit wait" in _log(log)
        first_gen = min(run.done["g1"], run.done["g2"])
        waited = run.done["a"] - run.sent["a"]
        print(f"return latency {waited:.2f} s, first generation done {first_gen - run.sent['a']:.2f} s after it")
        assert run.done["a"] >= first_gen, "the return was served before any generation finished without the flag"
        assert "[priced-pause]" not in _log(log)
        assert run.out["g1"]["content"] == ref["g1"] and run.out["g2"]["content"] == ref["g2"]
    finally:
        sp.stop()


def _priced_run(tmp_path, env=None):
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True, env=env)
    sp.start()
    try:
        ref, run = _scenario(sp, [("a", SENT_A)])
        _assert_wall(log)
        r = sp.make_request("GET", "/sched/explain?type=pause&n=50")
        explain = r.body if r.status_code == 200 else {}
        return log, ref, run, explain
    finally:
        sp.stop()


def _check_priced(log, ref, run, explain):
    text = _log(log)
    pauses = _paused(log)
    decisions = _lines(log, "[priced-pause]")
    assert len(pauses) == 1, f"expected exactly one pause, got {pauses}:\n{decisions}"
    # waiting was the first move: a wait decision with its bound came before the pause
    first = re.search(r"\[priced-pause\] task \d+, \d+ cells short, waited ([0-9.]+) s: (\S+)", text)
    assert first and first.group(2) == "wait" and float(first.group(1)) == 0.0, \
        f"the first decision was not a wait:\n{decisions}"
    take = re.search(r"waited ([0-9.]+) s: pause - reservation (\S+ s|unknown), bound ([0-9.]+) s", text)
    assert take, f"no pause decision line:\n{decisions}"
    assert float(take.group(1)) >= float(take.group(3)), f"paused before its bound:\n{decisions}"
    assert "__TEST_TAG_PRICED_PAUSE_RESUMED__" in text, f"the victim never resumed:\n{decisions}"
    first_gen = min(run.done["g1"], run.done["g2"])
    waited = run.done["a"] - run.sent["a"]
    print(f"return latency {waited:.2f} s, first generation done {first_gen - run.sent['a']:.2f} s after it")
    assert run.done["a"] < first_gen, f"the return still waited for a generation to finish:\n{decisions}"
    # the victim resumed on the same text an unpaused run makes
    assert run.out["g1"]["content"] == ref["g1"], "g1 diverged"
    assert run.out["g2"]["content"] == ref["g2"], "g2 diverged"
    assert run.out["a"]["timings"].get("cache_n", 0) >= 0.8 * N_A, \
        f"the return was prefilled, not restored: {run.out['a']['timings']}"
    recs = explain.get("records", []) if isinstance(explain, dict) else []
    acts = [rc.get("action") for rc in recs]
    assert "wait" in acts and "pause" in acts, f"EXPLAIN did not record the decisions: {acts}"


def test_priced_pause_admits_the_return_after_its_bound(tmp_path):
    _check_priced(*_priced_run(tmp_path))


def test_priced_pause_under_anti_churn(tmp_path):
    # production runs LLAMA_SERVER_ANTI_CHURN=1: one victim per pass, the damper, resumes only on a pool change
    _check_priced(*_priced_run(tmp_path, env={"LLAMA_SERVER_ANTI_CHURN": "1"}))


def test_no_pause_when_the_reservation_is_nearer_than_the_heads_turn(tmp_path):
    # the return asks for a long turn of its own: a generation ends before that turn would, so pausing it makes the
    # victim wait longer than the head saves - the verdict is "near" and the return waits
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True)
    sp.start()
    try:
        ref, run = _scenario(sp, [("a", SENT_A)], a_reply=G_TOKENS)
        _assert_wall(log)
        decisions = _lines(log, "[priced-pause]")
        assert not _paused(log), f"paused with the reservation near:\n{decisions}"
        assert "no pause, reservation near" in decisions, f"the near verdict never printed:\n{decisions}"
        assert run.done["a"] >= min(run.done["g1"], run.done["g2"])
        assert run.out["g1"]["content"] == ref["g1"] and run.out["g2"]["content"] == ref["g2"]
    finally:
        sp.stop()


def test_no_pause_of_a_fresh_generation(tmp_path):
    # every generation was seated within the anti-churn window: none is a victim, the return waits
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True, env={"LLAMA_SERVER_PRICED_PAUSE_MIN_SEATED_MS": "600000"})
    sp.start()
    try:
        ref, run = _scenario(sp, [("a", SENT_A)])
        _assert_wall(log)
        decisions = _lines(log, "[priced-pause]")
        assert not _paused(log), f"paused a fresh generation:\n{decisions}"
        assert "no pause, no victim" in decisions and re.search(r"fresh [1-9]", decisions), \
            f"the fresh rule never pruned:\n{decisions}"
        assert run.done["a"] >= min(run.done["g1"], run.done["g2"])
    finally:
        sp.stop()


def test_no_pause_inside_the_first_tokens(tmp_path):
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True, env={"LLAMA_SERVER_PRICED_PAUSE_MIN_GEN": "100000"})
    sp.start()
    try:
        ref, run = _scenario(sp, [("a", SENT_A)])
        _assert_wall(log)
        decisions = _lines(log, "[priced-pause]")
        assert not _paused(log), f"paused inside the first tokens:\n{decisions}"
        assert re.search(r"first tokens [1-9]", decisions), f"the first-tokens rule never pruned:\n{decisions}"
    finally:
        sp.stop()


def test_two_waiters_two_victims_do_not_ping_pong(tmp_path):
    # A and C both return short of cells. One pause is outstanding at a time and its victim resumes first; a victim
    # just resumed is fresh and cannot be taken again. So each generation is paused at most once and all four finish
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True, n_slots=4, pool=2048,
             env={"LLAMA_SERVER_PRICED_PAUSE_MIN_SEATED_MS": "3000"})
    global N_A, N_G, G_TOKENS, TRIGGER
    saved = (N_A, N_G, G_TOKENS, TRIGGER)
    N_A, N_G, G_TOKENS, TRIGGER = 600, 450, 400, 300   # both returns evicted and both short when they arrive
    sp.start()
    try:
        ref, run = _scenario(sp, [("a", SENT_A), ("c", SENT_C)])
        _assert_wall(log)
        decisions = _lines(log, "[priced-pause]")
        pauses = _paused(log)
        asked = set(re.findall(r"\[priced-pause\] task (\d+)(?:, \d+ cells short| waits)", decisions))
        assert len(asked) == 2, f"both returns did not wait for cells: {asked}\n{decisions}"
        # the victim's reservation held: the second return did not get in before the victim resumed
        text = _log(log)
        resumed_at = text.find("__TEST_TAG_PRICED_PAUSE_RESUMED__")
        assert resumed_at > 0, f"the victim never resumed:\n{decisions}"
        landed = [m.start() for m in re.finditer(r"\[pool\] restore after waiting", text)]
        assert len(landed) == 2 and landed[1] > resumed_at, \
            f"the second return was let in ahead of the paused victim:\n{decisions}"
        assert 1 <= len(pauses) <= 2, f"pauses {pauses}:\n{decisions}"
        assert len(set(pauses)) == len(pauses), f"a generation was paused twice:\n{decisions}"
        assert run.out["g1"]["content"] == ref["g1"] and run.out["g2"]["content"] == ref["g2"]
        for tag in ("a", "c"):
            assert run.out[tag]["timings"].get("predicted_n", 0) == A_REPLY
    finally:
        N_A, N_G, G_TOKENS, TRIGGER = saved
        sp.stop()



# [priced-pause] lu2 12-29 09:53-10:03: the only victim big enough was a 242k-token generation whose move was refused
# (no disk move for it, and its copy did not fit the state arena). It was chosen again after every pool change and
# kept its seat each time, so the pause never helped the head. Here there is no disk tier and the strict arena of one
# granule holds the evicted return's RAM entry, so the generation's copy cannot be placed: it is not a victim, the head
# waits with the reason on its decision line, and it is admitted once the generation ends.
U_POOL = 2400
U_N_A = 700       # the returning conversation: evicted into the RAM cache as G grows
U_N_G = 1100      # G's prompt; G peaks at 2000 cells, under the model's 2048
U_G_TOKENS = 900
U_TRIGGER = 640   # A returns here: A was evicted at ~590, G still has 260 tokens ahead


def test_a_victim_that_cannot_move_is_not_chosen(tmp_path):
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True, n_slots=3, pool=U_POOL, env={
        "LLAMA_SERVER_ANTI_CHURN": "1",
        "LLAMA_STATE_BUF_ARENA_MIB": "2",
        "LLAMA_STATE_BUF_ARENA_STRICT": "1",
    })
    sp.slot_save_path = None   # no disk route: a move is a host copy into the arena
    sp.cache_ram = 16
    sp.start()
    try:
        pa = _prompt_of(sp, SENT_A, U_N_A)
        pg = _prompt_of(sp, SENT_G1, U_N_G)
        follow = pa + _gen(sp, pa, A_REPLY, cache=True)["content"] + " And what happened next? "

        run = Run()
        stop = threading.Event()
        n_churn = [0]

        def go(tag, prompt, n, cache):
            run.sent[tag] = time.time()
            run.out[tag] = _gen(sp, prompt, n, cache)
            run.done[tag] = time.time()

        # short requests that finish while the head waits: each release is a pool change
        def churn():
            while not stop.is_set():
                _gen(sp, "Hello there, little fox.", 4, cache=False)
                n_churn[0] += 1
                time.sleep(0.3)

        tg = threading.Thread(target=go, args=("g", pg, U_G_TOKENS, False))
        tg.start()
        _wait_decoded(sp, 1, U_TRIGGER)
        ta = threading.Thread(target=go, args=("a", follow, A_REPLY, True))
        ta.start()
        tc = threading.Thread(target=churn)
        tc.start()
        ta.join(timeout=600)
        stop.set()
        tc.join(timeout=60)
        tg.join(timeout=600)
        assert "a" in run.out and "g" in run.out, "a request never finished"
        _assert_wall(log)

        text = _log(log)
        decisions = _lines(log, "[priced-pause]", "cannot leave the pool now", "no room to copy")
        print(f"churn requests {n_churn[0]}\n{decisions[-4000:]}")
        kept = re.findall(r"\[priced-pause\] task (\d+) could not leave the pool now", text)
        # at most one attempt on a victim that cannot move, never the same one again
        assert len(kept) <= 1, f"a victim that cannot move was chosen {len(kept)} times:\n{decisions}"
        assert re.search(r"no pause, no victim .*cannot move 1 \(task \d+: no disk route, and its copy does not fit "
                         r"the arena\)", decisions), f"the no-victim reason never printed:\n{decisions}"
        assert not _paused(log), f"paused a victim that cannot move:\n{decisions}"
        assert run.done["a"] >= run.done["g"] - 1.0, "the head got in without a pause or the generation ending"
        assert run.out["a"]["timings"].get("predicted_n", 0) == A_REPLY
    finally:
        sp.stop()


def test_a_paused_victim_never_waits_on_nothing(tmp_path):
    # [cells-source] lu3 17:34: the head a victim was paused for finished, no seat was running, and the victim's
    # first try to come back found no sequence id (a save told "not now"). It then waited for a pool change that
    # nothing running could make, holding its reservation, and the work behind it waited on it: /health 503,
    # "no decode", 40 s+. With no seat running the victim asks again on its own, and if it still cannot come back
    # its reservation is released so the work behind it runs
    log = os.path.join(str(tmp_path), "server.log")
    # one generation in a pool that cannot hold it beside A's return: it is the victim, and once A's short turn
    # ends nothing runs
    sp = _mk(log, str(tmp_path), priced=True, pool=1152,
             env={"LLAMA_SERVER_TEST_RESUME_ID_FAIL_IDLE": "1", "LLAMA_SERVER_ANTI_CHURN": "1"})
    sp.start()
    try:
        pg1 = _prompt_of(sp, SENT_G1, N_G)
        pg2 = _prompt_of(sp, SENT_G2, N_G)
        pa = _prompt_of(sp, SENT_A, N_A)
        first = _gen(sp, pa, A_REPLY, cache=True)
        follow = pa + first["content"] + " And what happened next? "
        run = Run()

        def go(tag, prompt, n, cache):
            run.sent[tag] = time.time()
            run.out[tag] = _gen(sp, prompt, n, cache)
            run.done[tag] = time.time()

        threads = [threading.Thread(target=go, args=("g1", pg1, G_TOKENS, False))]
        for t in threads:
            t.start()
        _wait_decoded(sp, 1, TRIGGER)
        ta = threading.Thread(target=go, args=("a", follow, A_REPLY, True))
        ta.start()
        threads.append(ta)
        for t in threads:
            t.join(timeout=180)
        text = _log(log)
    finally:
        sp.stop()
    assert _paused(log), "precondition: nothing was paused:\n" + _lines(log, "[priced-pause]")
    for tag in ("g1", "a"):
        assert tag in run.out, f"{tag} never finished: the victim or the work behind it waited on nothing\n" + \
            _lines(log, "[priced-pause]", "resum")
    assert "__TEST_TAG_PRICED_PAUSE_RESUMED__" in text or "__TEST_TAG_PRICED_PAUSE_RELEASED_STUCK__" in text


def test_idle_residents_give_their_cells_to_a_waiting_restore(tmp_path):
    # [cells-source] nothing runs, the pool is held by finished conversations, and a saved one comes back short of
    # cells: the finished residents are what frees them. They are evicted (their state is saved first) and the
    # return is restored, not left waiting for a seat to free cells that no seat holds
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True, pool=1152, env={"LLAMA_SERVER_ANTI_CHURN": "1"})
    sp.start()
    try:
        pa = _prompt_of(sp, SENT_A, N_A)
        first = _gen(sp, pa, A_REPLY, cache=True)
        follow = pa + first["content"] + " And what happened next? "
        # finished conversations fill the pool: A's state goes to disk under them
        fills = [_prompt_of(sp, sent, 300) for sent in (SENT_G1, SENT_G2, SENT_C)]
        ts = [threading.Thread(target=_gen, args=(sp, p, 16, True)) for p in fills]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=120)
        t0 = time.time()
        out = _gen(sp, follow, 8, cache=True)
        took = time.time() - t0
        text = _log(log)
    finally:
        sp.stop()
    assert "purging slot" in text or "evicting sequence" in text, \
        "precondition: A's state never left the pool, nothing is proven"
    assert out["timings"].get("cache_n", 0) >= 0.8 * N_A, f"the return was not restored: {out['timings']}"
    assert took < 30, f"the return waited {took:.1f} s with nothing running"
    assert "idle with" not in text or "NONE" not in text, "a waiter had no wake source"


def test_nothing_running_and_nothing_launching_is_forced_whatever_the_waiters_claim(tmp_path):
    # [idle-progress] lu2 19:47: nothing ran, nine waited, the idle watch named a wake source for every one of them each
    # second, and nothing launched for 40 s+. The shape: a paused victim holds the next reservation and cannot come back
    # (here by a test knob), and the work behind it waits on it. With no launch and no resume for the stuck bound, the
    # release path is forced: idle residents evicted, the reservation released, the line asked again
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path), priced=True, pool=1152,
             env={"LLAMA_SERVER_ANTI_CHURN": "1", "LLAMA_SERVER_TEST_RESERVED_VICTIM_STALLS": "1",
                  "LLAMA_SERVER_IDLE_STUCK_MS": "2000"})
    sp.start()
    try:
        pg1 = _prompt_of(sp, SENT_G1, N_G)
        pa = _prompt_of(sp, SENT_A, N_A)
        first = _gen(sp, pa, A_REPLY, cache=True)
        follow = pa + first["content"] + " And what happened next? "
        behind = [_prompt_of(sp, SENT_C + f" Part {i}. ", 400) for i in range(2)]
        run = Run()

        def go(tag, prompt, n, cache):
            run.sent[tag] = time.time()
            run.out[tag] = _gen(sp, prompt, n, cache)
            run.done[tag] = time.time()

        threads = [threading.Thread(target=go, args=("g1", pg1, G_TOKENS, False))]
        threads[0].start()
        _wait_decoded(sp, 1, TRIGGER)
        ta = threading.Thread(target=go, args=("a", follow, A_REPLY, True))
        ta.start()
        threads.append(ta)
        ta.join(timeout=120)
        # the work that arrives behind the paused victim's reservation
        for i, p in enumerate(behind):
            t = threading.Thread(target=go, args=(f"b{i}", p, 8, True))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=120)
        text = _log(log)
    finally:
        sp.stop()
    assert _paused(log), "precondition: nothing was paused:\n" + _lines(log, "[priced-pause]")
    for tag in ("a", "b0", "b1", "g1"):
        assert tag in run.out, f"{tag} never finished: nothing ran and nothing launched\n" + _lines(log, "[sched]")
    assert "__TEST_TAG_IDLE_FORCED__" in text, "the release path was never forced"


def test_an_older_suspended_sequence_does_not_keep_the_paused_victim_off_a_seat(tmp_path):
    # [idle-progress] lu3 19:52: a paused victim held the next reservation, the head it was paused for finished, and
    # nothing ran. An older suspended sequence came first in the resume order; it could not take a seat while new
    # work was deferred, and its "the younger ones cannot either" ended the pass before the victim was asked. The work
    # behind the victim waited on the victim. Here a parked prefill is the older one: A's return parks P and is still
    # short, so G1 is paused for it. The watchdog is off
    log = os.path.join(str(tmp_path), "server.log")
    # three seats and no more, as production's six: a seat for a new one is only an idle one
    sp = _mk(log, str(tmp_path), priced=True, pool=1152, n_slots=3,
             env={"LLAMA_SERVER_ANTI_CHURN": "1", "LLAMA_SERVER_IDLE_STUCK_MS": "600000"})
    sp.parallel_max = 3
    sp.start()
    try:
        pg1 = _prompt_of(sp, SENT_G1, N_G)
        pp_ = _prompt_of(sp, SENT_G2, 600)
        pa = _prompt_of(sp, SENT_A, 900)
        first = _gen(sp, pa, A_REPLY, cache=True)
        follow = pa + first["content"] + " And what happened next? "
        # too big to backfill beside A: deferred for cells, they are the new work that holds P off an idle seat
        behind = [_prompt_of(sp, SENT_C + f" Part {i}. ", 700) for i in range(2)]
        run = Run()

        def go(tag, prompt, n, cache):
            run.sent[tag] = time.time()
            run.out[tag] = _gen(sp, prompt, n, cache)
            run.done[tag] = time.time()

        threads = [threading.Thread(target=go, args=("g1", pg1, G_TOKENS, False))]
        threads[0].start()
        _wait_decoded(sp, 1, TRIGGER)
        for tag, prompt, n, cache in (("p", pp_, 8, False), ("a", follow, 64, True)):
            t = threading.Thread(target=go, args=(tag, prompt, n, cache))
            t.start()
            threads.append(t)
            time.sleep(0.1)
        deadline = time.time() + 60
        while not _paused(log) and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)
        for i, p in enumerate(behind):
            t = threading.Thread(target=go, args=(f"b{i}", p, 8, True))
            t.start()
            threads.append(t)
        deadline = time.time() + 90
        for t in threads:
            t.join(timeout=max(0.1, deadline - time.time()))
        text = _log(log)
    finally:
        sp.stop()
    assert _paused(log), "precondition: nothing was paused:\n" + _lines(log, "[priced-pause]")
    assert "parking the largest prefill" in text, \
        "precondition: no older sequence was suspended:\n" + _lines(log, "[pool]", "park")
    for tag in ("g1", "p", "a", "b0", "b1"):
        assert tag in run.out, f"{tag} never finished: the victim was never asked\n" + _lines(log, "[sched]", "[priced-pause]")
