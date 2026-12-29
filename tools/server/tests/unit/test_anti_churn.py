"""
LLAMA_SERVER_ANTI_CHURN=1: the scheduler stops moving conversations out and back for nothing.

Production evidence (lu3): 55% of the parks were the same conversation moving out and coming back on the
--slot-resume-after timer (up to 76 parks an hour), and one conversation was restored (a 9 s read) and parked
again in the same second. The engine ports behind this file:

  tensorrt-llm scheduler_v2.py:1721-1738  one victim per scheduling pass, and a successful preemption ends the pass
                                          so the freed cells are the payer's on the next pass
  upstream llama.cpp server-slot-sched.cpp:1236-1268  a paused request resumes only after a release since its pause
                                          and only if its whole need fits beside the running ones
  sglang new_token_ratio_tracker.py:13-49 a global damper raised after a retraction and decayed a step at a time

With the flag on:
  - one victim per scheduling pass, and the pass ends after a successful preemption (the payer waits one pass);
  - a moved (parked or suspended) sequence resumes only after a release or cells freed since it moved, and only
    into room its whole need (state plus the prompt still ahead of it) fits in;
  - --slot-resume-after is accepted and is a no-op: the pool changing is what resumes a moved sequence;
  - a global damper is raised by every suspend and decays over 60 s of wall time, charging new work a batch of
    growth for every other processing seat; a decoding seat's next step never pays it;
  - the cached prefixes of queued requests are touched newest-first, so the head's entry is the last LRU victim
    while it waits.

Each test arms the flag through the environment and asserts a property that fails without the change.
"""
import re
import threading
import time

from utils import *

SENTS = [
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. ",
    "In a small village by the sea an old fisherman mended his nets every morning "
    "and told stories to the children who gathered on the harbor wall at dusk. ",
    "The mountain road switched back eleven times before it reached the small stone "
    "chapel whose bell had rung through every winter the valley had ever known. ",
    "Deep in the forest a quiet cabin stood between two pines and a stream that "
    "never froze, and a cat watched the fishing boats come home one by one. ",
    "A white rocket left the pad at dawn and climbed through three layers of cloud "
    "toward the station while the tracking dishes turned to follow its flame. ",
    "The old library kept its clocks a minute slow so nobody would ever leave in a "
    "hurry, and the baker rose at four each day to shape the loaves. ",
]

PROMPTS = [
    "Once upon a time in a land far away there lived a brave knight who",
    "In a small village by the sea an old fisherman mended his nets every morning",
    "The mountain pass was closed by snow and the travellers waited in the inn",
]

ANTI_CHURN = "LLAMA_SERVER_ANTI_CHURN"


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _wait_ready(sp: ServerProcess, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _prompt_of(sp: ServerProcess, which: int, n_tokens: int, tail: str = "") -> str:
    sent = SENTS[which % len(SENTS)]
    r = sp.make_request("POST", "/tokenize", data={"content": sent})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return sent * (n_tokens // per + 1) + tail


def _exact_prompt(sp: ServerProcess, which: int, n_tokens: int) -> str:
    sent = SENTS[which % len(SENTS)]
    text = sent * (n_tokens // max(1, len(sent.split())) + 2)
    for _ in range(64):
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
        if len(r.body["tokens"]) <= n_tokens:
            return text
        text = text[: -(max(1, len(text) // 20))]
    return text


def _gen(sp: ServerProcess, prompt, n_predict: int, **extra) -> dict:
    data = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
            "seed": 42, "cache_prompt": True, "return_tokens": True, "ignore_eos": True}
    data.update(extra)
    r = sp.make_request("POST", "/completion", data=data, timeout=300)
    assert r.status_code == 200, r.body
    return r.body


# ---------------------------------------------------------------------------------------------------------------
# Test 1 and 3: the --slot-resume-after churn. One seat, one id: A generates, B arrives, A leaves the pool, and
# RULE 1 used to resume A on the timer into the pool B still holds, preempting B (and B resuming on its own timer,
# and so on every 200 ms). With the flag the timer is retired: A comes back after B's release, when its whole
# need fits, and nobody is moved out twice.
# ---------------------------------------------------------------------------------------------------------------

BOUND_MS = 200


def _mk_deadline(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.seq_max = 1
    sp.n_ctx = 4096
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 0
    sp.no_cache_idle_slots = True
    sp.spec_type = "none"
    sp.slot_quantum = 8
    sp.slot_resume_after = BOUND_MS
    sp.slot_deadline_preempt = True
    sp.n_threads = 1
    sp.n_gpu_layer = 0
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", ANTI_CHURN: "1"}
    return sp


def _run_deadline() -> dict:
    log = server_log_path()
    sp = _mk_deadline(log)
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        alone = sp.make_request("POST", "/completion", data={
            "prompt": PROMPTS[0], "n_predict": 2000, "temperature": 0.0, "top_k": 1,
            "seed": 42, "cache_prompt": False, "ignore_eos": True}, timeout=600)
        assert alone.status_code == 200, alone.body
        t_alone = alone.body["timings"]["predicted_ms"]

        out = {}

        def run(tag, prompt, stagger):
            time.sleep(stagger)
            out[tag] = _gen(sp, prompt, 2000, cache_prompt=False)

        ts = [threading.Thread(target=run, args=("r0", PROMPTS[0], 0.0)),
              threading.Thread(target=run, args=("r1", PROMPTS[1], 0.05))]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=600)
        assert len(out) == 2, f"{2 - len(out)} requests never returned"
    finally:
        sp.stop()
    return {"log": _log(log), "t_alone": t_alone, "alone": alone.body["content"], "out": out}


def test_a_moved_sequence_does_not_resume_without_a_change():
    """The flag retires the --slot-resume-after timer. A left its seat and its id for B; no release happened yet,
    so A must not come back (it used to resume on the 200 ms timer and preempt B with --slot-deadline-preempt).
    It resumes after B finishes and produces B-identical output."""
    r = _run_deadline()
    log = r["log"]
    assert r["t_alone"] > 4 * BOUND_MS, (
        f"precondition: the long generation takes only {r['t_alone']:.0f} ms against a {BOUND_MS} ms bound")
    assert "offloaded sequence" in log, "precondition: A never left the pool"
    waits = [int(m) for m in re.findall(r"resumed at \d+ generated tokens after (\d+) ms suspended", log)]
    assert waits, "the moved generation never resumed: the requests did not both finish"
    assert "resumed on the deadline" not in log, (
        "the --slot-resume-after deadline resumed a moved sequence although the flag retires it")
    assert min(waits) > 0.4 * r["t_alone"], (
        f"a moved sequence resumed after {min(waits)} ms while the blocker alone runs {r['t_alone']:.0f} ms: "
        f"it came back before any release or cells were freed (all waits: {waits})")
    assert r["out"]["r0"]["content"] == r["alone"], "A's continuation diverged across the suspend/resume"


def test_a_restored_sequence_is_not_moved_out_again_in_the_same_second():
    """lu3: a conversation restored (9 s) then parked again in the same second. The sequence is the timer-driven
    ping-pong: every 200 ms one of the two generations is resumed and the other suspended in its place. With the
    flag a moved sequence is not moved out again until the pool changes, so the run moves out once (A's yield)
    instead of oscillating."""
    r = _run_deadline()
    log = r["log"]
    assert "offloaded sequence" in log, "precondition: nothing ever left the pool"
    assert "resumed at" in log, "precondition: nothing ever resumed"
    moves = re.findall(
        r"(?:offloaded sequence \d+ mid-flight"
        r"|suspended after \d+ generated tokens \(sequence \d+ left the pool\)"
        r"|parked at \d+ of \d+ prompt tokens \(sequence \d+ left the pool\))", log)
    # A yields its seat once (offloaded for B) and B is never suspended in its place; without the flag the
    # deadline-preempt ping-pong moves a generation out on every 200 ms bound
    assert len(moves) <= 2, (
        f"{len(moves)} move-outs of the pool in one run: a moved sequence was restored and moved out again "
        f"without a change in between (the 30 s park/resume cycle)")


# ---------------------------------------------------------------------------------------------------------------
# Test 2: one victim per scheduling pass.
# ---------------------------------------------------------------------------------------------------------------

POOL2 = 1024
A_TOKENS = 160      # small enough that suspending either of A or B alone is not enough room for C
B_TOKENS = 160
C_TOKENS = 800      # C's cached record, restored when A and B hold cells


def _mk_pass(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_gpu_layer = 0
    sp.no_mmproj = True
    sp.n_threads = 2
    sp.n_slots = 3
    sp.parallel_max = 3
    sp.n_ctx = POOL2
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 100
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.pool_admit = "quantum"
    sp.pool_restore_wait_ms = 30000
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", ANTI_CHURN: "1"}
    return sp


def test_one_victim_per_scheduling_pass():
    """C's return needs room from two victims: A and B each hold less than C's shortfall. Without the flag the
    restore ladder suspends A and then B in the same pass. With it the first suspend ends the pass, the restore
    waits, and the retry on the next pass takes the second victim: two moves, two distinct pass ids."""
    log = server_log_path()
    sp = _mk_pass(log)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt_c = _prompt_of(sp, 2, C_TOKENS)
        # C's conversation first: its record is what the return restores
        c1 = _gen(sp, prompt_c, 4)
        assert c1["timings"]["prompt_n"] >= C_TOKENS - 40, c1["timings"]
        prompt_a = _prompt_of(sp, 0, A_TOKENS)
        prompt_b = _prompt_of(sp, 1, B_TOKENS)

        out = {}

        def gen(tag, prompt, slot):
            try:
                out[tag] = _gen(sp, prompt, 300, id_slot=slot, cache_prompt=False)
            except Exception as e:   # noqa: BLE001
                out[tag] = {"error": str(e)}

        # A launches on slot 0, B on slot 1; C's resident conversation is evicted by their prefill admission
        ta = threading.Thread(target=gen, args=("a", prompt_a, 0))
        ta.start()
        time.sleep(0.15)
        tb = threading.Thread(target=gen, args=("b", prompt_b, 1))
        tb.start()
        time.sleep(0.6)
        # C's second turn: the cached 800-token record plus a short new turn, while A and B generate
        c2 = _gen(sp, prompt_c + " And then? ", 4)
        ta.join(timeout=120)
        tb.join(timeout=120)
    finally:
        sp.stop()

    text = _log(log)
    moves = re.findall(r"\[anti-churn\] pass (\d+): .* moved a sequence out of the pool", text)
    assert len(moves) >= 2, (
        f"the scenario needed two victims and the log has {len(moves)} anti-churn move(s): {moves}\n"
        + "\n".join(ln for ln in text.splitlines() if "pool" in ln or "suspend" in ln)[-4000:])
    assert len(set(moves)) == len(moves), (
        f"two victims were moved in one pass: passes {moves}, a pass must end after a successful preemption")
    assert c2["timings"]["prompt_n"] > 0


# ---------------------------------------------------------------------------------------------------------------
# Test 4: a waiting head's cached prefix survives the later arrivals' evictions (the queue touch).
# ---------------------------------------------------------------------------------------------------------------

POOL4 = 2048      # cells: H's whole need and the blocker's generation do not both fit
H_TOKENS = 1100   # the head: its conversation is the cached prefix that must survive
B_TOKENS = 950    # the blocker's prompt; it holds the pool while H returns
P_TOKENS = 600    # a later arrival that fits beside the blocker; its eviction makes the second entry
M_TOKENS = 300    # the arrival whose launch makes the third entry and forces the LRU choice
N_TOKENS = 350    # a third arrival, the one whose launch evicts
CACHE_RAM_MIB = 4          # MiB: two entries' 2 MiB slabs fit, a third does not


def _mk_head(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.n_ctx = POOL4
    sp.n_batch = 256
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = CACHE_RAM_MIB
    sp.cache_wt_tokens = 0     # entries are made by a launch or an eviction, not write-through
    sp.pool_admit = "wait"
    sp.pool_restore_wait_ms = 30000
    sp.n_threads = 2
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", ANTI_CHURN: "1", "LLAMA_SERVER_TEST_STEP_DELAY_US": "2000"}
    return sp


def test_a_waiting_heads_entry_survives_later_arrivals_evictions():
    """H's conversation is saved into the RAM tier when the blocker takes its seat, and H's return waits for pool
    cells the blocker holds. Later arrivals run, finish, and their launches save the conversation they displace:
    the tier is over its budget and evicts the LRU entry. Without the touch that is H's entry (its last use
    predates the later ones); with it the queued head's entry is the most recent one, another goes instead, and
    H restores from RAM instead of being prefilled."""
    log = server_log_path()
    sp = _mk_head(log)
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        prompt_h = _prompt_of(sp, 0, H_TOKENS)
        h1 = _gen(sp, prompt_h, 8)
        n_h = h1["timings"]["prompt_n"] + h1["timings"]["predicted_n"]

        # the blocker: pinned to H's seat, its launch saves H's conversation into the RAM tier and it holds the
        # pool while H returns
        prompt_b = _prompt_of(sp, 1, B_TOKENS)
        res_b = {}

        def blocker():
            res_b["b"] = _gen(sp, prompt_b, 600, id_slot=0, cache_prompt=False)

        tb = threading.Thread(target=blocker)
        tb.start()
        # B launches on H's seat: cache_idle_slots saves H's conversation into the RAM tier and clears its cells
        time.sleep(0.4)

        # H's return is refused pool cells and waits: the head of the line
        res_h = {}

        def head():
            res_h["h"] = _gen(sp, prompt_h + h1["content"] + " Say more. ", 8, cache_prompt=True)

        th = threading.Thread(target=head)
        th.start()
        time.sleep(0.4)

        # later arrivals: each finishes as a resident, and the next one's launch saves it as a fresh entry
        _gen(sp, _prompt_of(sp, 2, P_TOKENS), 8, cache_prompt=True)
        time.sleep(0.35)
        _gen(sp, _prompt_of(sp, 3, M_TOKENS), 8, cache_prompt=True)
        time.sleep(0.35)
        _gen(sp, _prompt_of(sp, 4, N_TOKENS), 8, cache_prompt=True)

        tb.join(timeout=300)
        th.join(timeout=300)
    finally:
        sp.stop()

    text = _log(log)
    assert "more cells than the pool has free" in text or "restore refused" in text, (
        "precondition: H's return never waited for the pool")
    assert "h" in res_h, "H's return never completed"
    t = res_h["h"]["timings"]
    assert t.get("cache_n", 0) >= 0.8 * n_h, (
        f"H's cached entry did not survive the later arrivals' evictions: cache_n={t.get('cache_n')} of {n_h}"
        f"\nentries: " + "\n".join(ln for ln in text.splitlines() if "cache" in ln or "entries" in ln)[-3000:])


# ---------------------------------------------------------------------------------------------------------------
# Test 5: the global damper raised by a suspend.
# ---------------------------------------------------------------------------------------------------------------

POOL5 = 1024
A5_TOKENS = 600      # A holds 600 + its generation; B's arrival suspends it and raises the damper
B5_TOKENS = 900      # B's prefill fills the pool and leaves ~120 cells free while it generates
C5_TOKENS = 200      # C's 64-cell chunk fits those cells, but not the damper's charge on top


def _mk_damper(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_gpu_layer = 0
    sp.no_mmproj = True
    sp.n_threads = 2
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.n_ctx = POOL5
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 0
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.pool_admit = "quantum"
    sp.log_path = log_path
    # a decay of 5 s keeps a held prefill from waiting out the default 60 s in a test
    sp.env = {"CUDA_VISIBLE_DEVICES": "", ANTI_CHURN: "1", "LLAMA_SERVER_TEST_STEP_DELAY_US": "2000",
              "LLAMA_SERVER_ANTI_CHURN_DECAY_MS": "5000"}
    return sp


def _run_damper(env: dict | None = None, after=None):
    log = server_log_path()
    sp = _mk_damper(log)
    sp.env.update(env or {})
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt_a = _prompt_of(sp, 0, A5_TOKENS)
        prompt_b = _prompt_of(sp, 1, B5_TOKENS)
        prompt_c = _prompt_of(sp, 2, C5_TOKENS)

        out = {}

        def gen(tag, prompt, n, slot=None):
            kw = {"id_slot": slot} if slot is not None else {}
            try:
                out[tag] = _gen(sp, prompt, n, cache_prompt=False, **kw)
            except Exception as e:   # noqa: BLE001
                out[tag] = {"error": str(e)}

        ta = threading.Thread(target=gen, args=("a", prompt_a, 400, 0))
        ta.start()
        time.sleep(0.15)
        # B's prefill meets the wall and suspends A, which raises the damper
        tb = threading.Thread(target=gen, args=("b", prompt_b, 100, 1))
        tb.start()
        deadline = time.time() + 30
        while time.time() < deadline and "[anti-churn]" not in _log(log):
            time.sleep(0.01)
        # B's generation has started: wait for its prompt eval to finish
        while time.time() < deadline and "prompt eval time" not in _log(log):
            time.sleep(0.01)
        time.sleep(0.15)   # B is generating, a few dozen cells in, its headroom still ~120
        gen("c", prompt_c, 4)
        tb.join(timeout=120)
        ta.join(timeout=120)
        if after is not None:
            after(sp, log)
    finally:
        sp.stop()
    return _log(log), out


def test_the_damper_holds_new_work_back_after_a_suspend():
    """SGLang's new_token_ratio: a global damper raised by each suspend. A's generation is suspended so B's
    prefill can land; B then generates with ~120 cells free. C's first prefill chunk fits those cells, but not
    the damper's charge on top of them (a batch of B's growth), so C waits for the damper instead of taking B's
    headroom. Without the flag there is no charge and no wait."""
    text, out = _run_damper()
    assert "[anti-churn] pass" in text and "damper 1.00" in text, (
        "precondition: no suspend raised the damper\n"
        + "\n".join(l for l in text.splitlines() if "suspend" in l)[-2000:])
    assert "waits for the damper" in text, (
        "C took the running generation's headroom right after a suspend: the damper charged nothing\n"
        + "\n".join(l for l in text.splitlines() if "anti-churn" in l or "waits" in l)[-2000:])
    assert "error" not in out.get("c", {}), out


def test_the_damper_never_holds_a_decoding_seats_step():
    """The damper charges new work, not a decoding seat. A is suspended for B's growth, which raises the damper;
    D then starts beside B. B and D decode with each step charged the other's batch of growth, so once the
    free cells fell under a batch both steps waited for the damper, the batch went empty and the stuck-pool
    check failed one of them. A decoding seat's step takes cells already free and moves nobody: it is never
    held, and the pool fills to its real wall."""
    log = server_log_path()
    sp = _mk_damper(log)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt_a = _prompt_of(sp, 0, A5_TOKENS)
        prompt_b = _prompt_of(sp, 1, 300)
        prompt_d = _prompt_of(sp, 3, 150)
        out = {}

        def gen(tag, prompt, n, slot=None):
            kw = {"id_slot": slot} if slot is not None else {}
            try:
                out[tag] = _gen(sp, prompt, n, cache_prompt=False, **kw)
            except Exception as e:   # noqa: BLE001
                out[tag] = {"error": str(e)}

        ta = threading.Thread(target=gen, args=("a", prompt_a, 400, 0))
        ta.start()
        time.sleep(0.15)
        tb = threading.Thread(target=gen, args=("b", prompt_b, 500, 1))
        tb.start()
        deadline = time.time() + 60
        while time.time() < deadline and "[anti-churn] pass" not in _log(log):
            time.sleep(0.01)
        gen("d", prompt_d, 300)
        tb.join(timeout=180)
        ta.join(timeout=180)
    finally:
        sp.stop()
    text = _log(log)
    assert "[anti-churn] pass" in text, "precondition: no suspend raised the damper"
    held = [l for l in text.splitlines() if "a generation's next step waits for the damper" in l]
    assert not held, "a decoding seat's step waited for the damper:\n" + "\n".join(held[:5])
    stuck = [l for l in text.splitlines() if "nothing runs: the wait cannot end" in l]
    assert not stuck, "\n".join(stuck[:3])
    assert all("error" not in v for v in out.values()), {k: v.get("error") for k, v in out.items()}


def test_two_damper_waits_never_empty_the_batch():
    """C's prefill arrives while B is still prefilling. Each was charged the other's growth, both waited, the
    batch went empty and the stuck-pool check failed one of them with "Context size has been exceeded". A seat
    that is itself waiting grows nothing and is not charged: one of the two always runs."""
    text, out = _run_damper()
    stuck = [l for l in text.splitlines() if "nothing runs: the wait cannot end" in l]
    assert not stuck, "two damper waits emptied the batch:\n" + "\n".join(stuck[:3])
    assert all("error" not in v for v in out.values()), {k: v.get("error") for k, v in out.items()}


DECAY5_MS = 8000


def _log_s(line: str) -> float:
    # the log prefix is M.ss.mmm.uuu since start
    m, sec, ms, us = line.split(" ", 1)[0].split(".")
    return int(m) * 60 + int(sec) + int(ms) / 1e3 + int(us) / 1e6


def test_the_damper_decays_by_wall_time_not_passes():
    """A pass is a 100 ms decode at 64k or a 1 ms empty loop, so a damper that decays per pass lived 1 s or a
    minute depending on what the loop did. After the run above a 700-token decode runs 700 short passes, then
    the server waits until the decay time is over: the damper reaches 0 no earlier than its decay time after
    the suspend raised it."""
    def after(sp, log):
        _gen(sp, _prompt_of(sp, 3, 20), 700, cache_prompt=False)
        time.sleep(DECAY5_MS / 1000.0 + 0.5)
        _gen(sp, _prompt_of(sp, 4, 20), 4, cache_prompt=False)

    text, out = _run_damper({"LLAMA_SERVER_ANTI_CHURN_DECAY_MS": str(DECAY5_MS)}, after)
    lines = text.splitlines()
    raised = [_log_s(l) for l in lines if "damper 1.00" in l]
    zero = [_log_s(l) for l in lines if "the damper has decayed to 0" in l]
    assert raised and zero, "precondition: the damper was never raised or never decayed"
    gap = zero[0] - raised[0]
    assert gap >= DECAY5_MS / 1000.0 * 0.95, (
        f"the damper decayed {gap:.2f} s after the suspend, its decay time is {DECAY5_MS / 1000.0:.1f} s: "
        "it is counted in passes")
    assert all("error" not in v for v in out.values()), out


# ---------------------------------------------------------------------------------------------------------------
# Test 6 (a pure bug fix, no flag): new work is not held behind an aged moved generation that cannot resume.
# lu1 12:09: a cached restore offloaded a waiting generation (70624 tokens); 30 s later it was aged past
# --slot-resume-after, and seq_offloaded_aged() held every new completion while the pool kept 419-458k of 528k
# cells in idle resident conversations and the aged generation never resumed. The gate holds only while the
# aged sequence can actually resume (its cells and its id reachable, not backed off); then new work runs.
# ---------------------------------------------------------------------------------------------------------------

POOL6 = 2048
A6_TOKENS = 1250     # A's generation is suspended (offloaded with a copy) for B's prefill
B6_TOKENS = 1200     # B's prefill + 700 generated leaves 148 cells free: A's 1250 never fits beside it
C6_TOKENS = 100      # C arrives once A is aged; it must run in the free cells, not wait behind A
BOUND6_MS = 200


def _mk_aged(log_path: str) -> ServerProcess:
    # no ANTI_CHURN: the aged-hold gate is a bug fix in the default path
    sp = ServerPreset.tinygemma3()
    sp.n_gpu_layer = 0
    sp.no_mmproj = True
    sp.n_threads = 2
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.n_ctx = POOL6
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 0
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.pool_admit = "quantum"
    sp.slot_resume_after = BOUND6_MS
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "2000"}
    return sp


def test_new_work_is_not_held_behind_an_aged_generation_it_cannot_resume():
    """A leaves the pool for B and ages past --slot-resume-after while B holds the pool: A cannot fit back (its
    1200 cells against 148 free, B running under --pool-admit wait). A new request C arrives: the aged gate must
    not hold it, because A cannot resume. Without the fix C is deferred behind A until B finishes."""
    log = server_log_path()
    sp = _mk_aged(log)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt_a = _exact_prompt(sp, 0, A6_TOKENS)
        prompt_b = _exact_prompt(sp, 1, B6_TOKENS)
        prompt_c = _exact_prompt(sp, 2, C6_TOKENS)

        out = {}

        def gen(tag, prompt, n, slot):
            try:
                out[tag] = _gen(sp, prompt, n, id_slot=slot, cache_prompt=False)
            except Exception as e:   # noqa: BLE001
                out[tag] = {"error": str(e)}

        ta = threading.Thread(target=gen, args=("a", prompt_a, 100, 0))
        ta.start()
        time.sleep(0.25)
        # B's prefill meets the wall and suspends A (offloaded with a copy, its id released)
        tb = threading.Thread(target=gen, args=("b", prompt_b, 700, 1))
        tb.start()
        deadline = time.time() + 30
        while time.time() < deadline and "offloaded sequence" not in _log(log):
            time.sleep(0.01)
        assert "offloaded sequence" in _log(log), "precondition: A was never suspended for B"
        # past --slot-resume-after, and A's one attempt has already failed for room beside B
        while time.time() < deadline and "failed to resume a suspended generation" not in _log(log):
            time.sleep(0.01)
        time.sleep(0.15)
        assert "failed to resume a suspended generation" in _log(log), (
            "precondition: the aged generation could resume, the scenario proves nothing")

        t0 = time.time()
        r = sp.make_request("POST", "/completion", data={
            "prompt": prompt_c, "n_predict": 4, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": False, "ignore_eos": True}, timeout=1.0)
        c_wait = time.time() - t0
        assert r.status_code == 200, r.body
        assert r.body["timings"]["predicted_n"] == 4, r.body["timings"]
        tb.join(timeout=120)
        ta.join(timeout=120)
    finally:
        sp.stop()

    assert c_wait < 1.0, f"C took {c_wait:.2f} s (deferred behind the aged generation)"
    assert "error" not in out.get("b", {}), out
