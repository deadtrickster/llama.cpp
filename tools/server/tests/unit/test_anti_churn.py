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
  - a global damper is raised by every suspend and decays over 600 passes, charging new work a batch of growth
    for every other processing seat;
  - the cached prefixes of queued requests are touched newest-first, so the head's entry is the last LRU victim
    while it waits.

Each test arms the flag through the environment and asserts a property that fails without the change.
"""
import re
import threading
import time

from utils import *

SENT = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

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


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENT})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENT * (n_tokens // per + 1)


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


def _mk_deadline(log_path: str, flag: str | None = ANTI_CHURN) -> ServerProcess:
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
    env = {"CUDA_VISIBLE_DEVICES": ""}
    if flag is not None:
        env[flag] = "1"
    sp.env = env
    return sp


def _run_deadline(flag: str | None = ANTI_CHURN) -> dict:
    log = server_log_path()
    sp = _mk_deadline(log, flag)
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
            rec = _gen(sp, prompt, 2000, cache_prompt=False)
            out[tag] = rec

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
    moves = re.findall(r"(?:offloaded sequence \d+ mid-flight|suspended after \d+ generated tokens \(sequence \d+ left the pool\)|parked at \d+ of \d+ prompt tokens \(sequence \d+ left the pool\))", log)
    # A yields its seat once (the quantum yield) and B is never suspended in its place; without the flag the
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
        prompt_c = _prompt_of(sp, C_TOKENS)
        # C's conversation first: its record is what the return restores
        c1 = _gen(sp, prompt_c, 4)
        assert c1["timings"]["prompt_n"] >= C_TOKENS - 40, c1["timings"]
        prompt_a = _prompt_of(sp, A_TOKENS)
        prompt_b = _prompt_of(sp, B_TOKENS)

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

POOL4 = 1400      # cells: H's conversation and the blocker's generation do not both fit
H_TOKENS = 900    # the head: its conversation is the cached prefix that must survive
B_TOKENS = 450    # the blocker's prompt; its growth evicts H into the RAM tier
P_TOKENS = 250    # a later arrival that fits beside the blocker; its eviction makes an entry
M_TOKENS = 350    # the arrival whose eviction of P forces the LRU choice under test
N_TOKENS = 400    # a third arrival, the one needing room after P's entry exists
CACHE_RAM_MIB = 3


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
    sp.cache_wt_tokens = 0     # entries are made by eviction, not write-through
    sp.pool_admit = "wait"
    sp.pool_restore_wait_ms = 30000
    sp.n_threads = 2
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", ANTI_CHURN: "1", "LLAMA_SERVER_TEST_STEP_DELAY_US": "2000"}
    return sp


def test_a_waiting_heads_entry_survives_later_arrivals_evictions():
    """H's conversation is in the RAM tier and its return waits for pool cells (the blocker B holds them). A later
    arrival P runs and finishes, the next two arrivals evict the finished residents, and each eviction makes a
    fresh entry: the tier is over its budget and evicts the LRU one. Without the touch that is H's entry (its last
    use predates P's); with it the queued head's entry is the most recent one, an older entry goes instead, and H
    restores from RAM instead of being prefilled."""
    log = server_log_path()
    sp = _mk_head(log)
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        prompt_h = _prompt_of(sp, H_TOKENS)
        h1 = _gen(sp, prompt_h, 8)
        n_h = h1["timings"]["prompt_n"] + h1["timings"]["predicted_n"]

        # the blocker: its growth evicts H's resident conversation into the RAM tier while H returns
        prompt_b = _prompt_of(sp, B_TOKENS)
        res_b = {}

        def blocker():
            res_b["b"] = _gen(sp, prompt_b, 900, cache_prompt=False)

        tb = threading.Thread(target=blocker)
        tb.start()
        # wait for the eviction that puts H in the RAM tier
        deadline = time.time() + 30
        while time.time() < deadline and "saved to the prompt cache" not in _log(log):
            time.sleep(0.01)
        assert "saved to the prompt cache" in _log(log), "precondition: H was never evicted into the RAM tier"

        # H's return is refused pool cells and waits: the head of the line
        res_h = {}

        def head():
            res_h["h"] = _gen(sp, prompt_h + h1["content"] + " Say more. ", 8, cache_prompt=True)

        th = threading.Thread(target=head)
        th.start()
        time.sleep(0.4)

        # later arrivals: each finishes (a resident), the next one's admission evicts it and makes a fresh entry
        for i, n in enumerate((P_TOKENS, M_TOKENS, N_TOKENS)):
            prompt_l = _prompt_of(sp, n) + f" Then {i}: "
            _gen(sp, prompt_l, 8, cache_prompt=True)
            time.sleep(0.15)

        tb.join(timeout=300)
        th.join(timeout=300)
    finally:
        sp.stop()

    text = _log(log)
    assert "more cells than the pool has free" in text or "restore refused" in text or "waits" in text, (
        "precondition: H's return never waited for the pool")
    assert "h" in res_h, "H's return never completed"
    t = res_h["h"]["timings"]
    assert t.get("cache_n", 0) >= 0.8 * n_h, (
        f"H's cached entry did not survive the later arrivals' evictions: cache_n={t.get('cache_n')} of {n_h}"
        f"\nentries: " + "\n".join(ln for ln in text.splitlines() if "cache" in ln or "evict" in ln)[-3000:])
