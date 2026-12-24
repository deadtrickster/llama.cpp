import os
import threading
import time

from utils import *

# [pool-restore-wait] The wait's budget is per TASK, and a resend is a new task: every attempt at the same
# conversation arms a fresh wait at the same full pool, so the fallback prefill never runs. The budget
# belongs to the conversation (the cache entry): one wait, then prefill now.
#
# The shape: B generates, so the pool is genuinely full and nothing may move; R comes back and waits; the
# client cancels inside the wait and resends the same prompt three times.

SENT_R = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
SENT_B = (
    "The factory ran through the night while engineers monitored the "
    "pressure valves and logged every reading into the maintenance "
    "ledger beside the control desk near the loading bay doors. "
)

POOL_R   = 3072          # -c: the pool ceiling; the self-test budget is what actually caps it
SELFTEST = "2.0:0"       # the fake device caps the pool at 3072 cells for this model (measured ~683 B/cell)
N_R      = 1950          # R's prompt: bigger than what the pool has free beside the blocker
R_REPLY  = 16
N_B      = 1150          # the blocker: its arrival evicts R, and its generation is what keeps the pool full
B_REPLY  = 1800          # long enough that every attempt lands while the pool is still full
WAIT_MS  = 60000         # the number production ran with
CLIENT_TIMEOUT_S = 0.2   # the client gives up well inside the wait's bound
N_UBATCH = 1             # one token per micro-batch: slow enough that the wait's bound outlives the
                         # client's timeout
N_THREADS = 1

SENT_A_TAIL = " And what happened next? "


def _mk(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2               # the blocker's seat and the returning conversation's
    sp.n_ctx = POOL_R
    sp.n_batch = 256
    sp.n_ubatch = N_UBATCH
    sp.kv_unified = True
    sp.n_predict = None          # the preset's -n 64 is a cap on every request's n_predict, not a default:
                                 # the blocker's generation is what holds the pool full
    sp.temperature = 0.0
    sp.cache_ram = 0             # the disk tier alone: what an eviction writes lands on disk
    sp.slot_save_path = None     # set by the caller (a tmp dir per test)
    sp.spec_type = "none"
    sp.server_slots = True       # the scenario polls /slots to time the blocker's turn
    sp.pool_admit = "wait"       # production's policy: a running generation is not suspended for room
    sp.pool_restore_evict = True
    sp.pool_free_idle_first = True
    sp.pool_restore_wait_ms = WAIT_MS
    sp.cache_tier_disk_mib = 256          # records must survive: the disk tier's default token limit is n_ctx, and R's
                                 # record is bigger than that once the blocker's conversation is saved beside it
    # the record tier only: they shape what a record holds, not the ladder
    sp.cache_hold_tip = True
    sp.cache_respell = True
    sp.cache_record_at_tip = True
    sp.n_gpu_layer = 0
    sp.n_threads = N_THREADS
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


def _body(prompt: str) -> dict:
    return {"prompt": prompt, "n_predict": 16, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True}


def _gen(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    data = _body(prompt)
    data["n_predict"] = n_predict
    r = sp.make_request("POST", "/completion", data=data, timeout=240)
    assert r.status_code == 200, r.body
    return r.body


def _cancel_after(sp: ServerProcess, prompt: str, timeout_s: float) -> str:
    """A request with the client's own timeout: the connection closing is what a client giving up looks
    like to the server."""
    try:
        sp.make_request("POST", "/completion", data=_body(prompt), timeout=timeout_s)
        return "completed"
    except Exception:
        return "cancelled"


def _watch_slots(sp: ServerProcess, match, describe: str):
    caught = threading.Event()
    state: dict = {}

    def loop():
        deadline = time.time() + 60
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
    # the blocker holds its cells and is GENERATING: the pool is genuinely full and nothing the ladder may
    # move is left. The prompt is fully in and at least one token is out
    if not slot.get("is_processing"):
        return False
    next_token = slot.get("next_token") or [{}]
    return (slot.get("n_prompt_tokens", 0) >= N_B - 30
            and next_token[0].get("n_decoded", 0) >= 1)


def _wait_arm(sp: ServerProcess, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if "restore waiting for pool cells" in _log(sp.log_path):
            return
        time.sleep(0.01)
    raise AssertionError(
        "the restore never waited: the pool was not full enough to refuse it at the launch, nothing is "
        "proven about the wait's budget")


def _scenario_resend(sp: ServerProcess) -> str:
    """R is served and evicted by B's arrival; B generates, so the pool is genuinely full; R comes back
    and is refused its cells. The client cancels inside the wait and resends the same prompt three times,
    the last one allowed to finish. Returns that last reply's content-length marker (unused but keeps the
    request's completion exercised)."""
    prompt_r = _prompt_of(sp, SENT_R, N_R)
    r1 = _gen(sp, prompt_r, R_REPLY)
    reply_r = r1["content"]

    prompt_b = _prompt_of(sp, SENT_B, N_B)
    res: dict = {}

    def b_turn():
        res["b"] = _gen(sp, prompt_b, B_REPLY)

    tw, caught, state = _watch_slots(sp, _b_is_generating, "the blocker never arrived")
    tb = threading.Thread(target=b_turn)
    tb.start()
    if not caught.wait(60):
        tw.join()
        raise AssertionError(
            f"{state.get('missed', 'the blocker never arrived')}, "
            f"last slots (id, proc, prompt, processed, decoded): {state.get('seen')}")

    # the returning conversation: the client cancels inside the wait (a connection closed at its own
    # timeout) and resends the same prompt
    return_prompt = prompt_r + reply_r + SENT_A_TAIL
    a1: dict = {}
    t1 = threading.Thread(target=lambda: a1.setdefault("r", _cancel_after(sp, return_prompt, CLIENT_TIMEOUT_S)))
    t1.start()
    _wait_arm(sp)   # the refusal and the wait happen at the launch, well inside the client's timeout
    t1.join(timeout=30)
    assert a1.get("r") == "cancelled", "the first attempt outlived the client's timeout: no cancel to drive"

    assert _cancel_after(sp, return_prompt, CLIENT_TIMEOUT_S) == "cancelled"   # the first resend
    _cancel_after(sp, return_prompt, CLIENT_TIMEOUT_S)                       # the second: its ending is the
                                                                            # pool's to decide, not this case's

    r4 = _gen(sp, return_prompt, R_REPLY)   # the third resend: allowed to finish
    tb.join(timeout=240)
    assert res["b"].get("tokens_predicted", 0) > 0, "the blocker never finished: its cells never came free"
    return r4.get("content", "")


def test_a_restore_wait_budget_survives_cancel_and_resend(tmp_path):
    # the livelock: per-task budgets mean every resend starts a fresh wait at the same full pool. The budget
    # belongs to the conversation: the first attempt may wait, the resends refuse and prefill now, and the
    # last one completes once the blocker's turn ends
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"))
    sp.slot_save_path = cache_dir
    sp.start(timeout_seconds=300)
    try:
        _scenario_resend(sp)
        text = _log(sp.log_path)
        # the wall itself: every refused attempt says how short the pool was, armed or not
        assert "more cells than the pool has free" in text, (
            "the pool was never short of the restore: the scenario drove no wall, nothing is proven")
        assert "no running generation is suspended under --pool-admit wait" in text, (
            "the refusal did not come from the wait policy: the pool was not genuinely full, nothing is "
            "proven about the wait")
        # the load-bearing count: one budget for the conversation, so one wait across four attempts
        arms = text.count("restore waiting for pool cells")
        assert arms == 1, (
            f"the wait's budget was spent {arms} times: every resend of the same conversation armed a "
            f"fresh wait (per-task budget), and the fallback prefill is deferred behind a client that has "
            f"already given up - the production livelock")
        assert "restore wait budget already spent" in text, (
            "the resends did not say why they prefilled instead of waiting: the spent budget is invisible")
    finally:
        sp.stop()
