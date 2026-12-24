import os
import threading
import time

from utils import *

# [pool-restore-park] A restore is refused beside a prefill in progress - eviction cannot move a seated
# prefill and --pool-admit wait will not suspend one - while the batch path parks that holder for its own
# prefills. The hatch is off, so only the restore ladder's own rung can answer.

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

POOL_R   = 3072          # -c: the pool ceiling; the self-test budget is what actually caps it
SELFTEST = "1.5:0"       # the fake device caps the pool at 2304 cells (1536 cells per MiB, measured)
N_A      = 2000          # A's prompt: its record plus the new tail is what the wall is asked for, and it
                         # is what P's arrival cannot fit beside
A_REPLY  = 16
N_P      = 2000          # the holder: arriving, it evicts A; caught between its chunks it holds more cells
                         # than the free ones A's record would need
P_REPLY  = 32
CATCH_LO, CATCH_HI = 1450, 1600   # P's processed tokens at the catch: two chunks of prefill still to run,
                                  # so it is mid-prefill when the return lands
N_UBATCH = 1             # one token per micro-batch: a 256-token chunk lands whole in milliseconds otherwise,
                         # and no instant is catchable


def _mk(log_path: str, restore_wait_ms: int | None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2               # A's seat and P's
    sp.n_ctx = POOL_R
    sp.n_batch = 256
    sp.n_ubatch = N_UBATCH
    sp.kv_unified = True
    sp.n_predict = None          # the preset's -n 64 is a cap on every request's n_predict, not a default
    sp.temperature = 0.0
    sp.cache_ram = 0             # the disk tier alone: what an eviction writes lands on disk
    sp.slot_save_path = None     # set by the caller (a tmp dir per test)
    sp.spec_type = "none"
    sp.server_slots = True       # the scenario polls /slots to time the catch
    sp.pool_admit = "wait"       # production's policy: a running generation is not suspended for room
    sp.pool_restore_evict = False        # off: with the hatch on, a passing case could be its round
    sp.pool_free_idle_first = True
    sp.cache_tier_disk_mib = 256          # records must survive: the disk tier's default token limit is n_ctx
    # the record tier only: they shape what a record holds, not the ladder
    sp.cache_hold_tip = True
    sp.cache_respell = True
    sp.cache_record_at_tip = True
    if restore_wait_ms is not None:
        sp.pool_restore_wait_ms = restore_wait_ms
    sp.n_gpu_layer = 0
    sp.n_threads = 4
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
        "cache_prompt": True, "ignore_eos": True}, timeout=240)
    assert r.status_code == 200, r.body
    return r.body


def _watch_slots(sp: ServerProcess, match, describe: str):
    """A watcher thread started BEFORE the request it watches: the instant the scenario is about can be
    shorter than a poll loop's first sample. Records the last slot state seen, so a timeout says what the
    pool looked like instead of just that it did not."""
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


def _p_is_mid_prefill(slot: dict) -> bool:
    # P between its chunks, with two still to run: the return lands while it holds the cells
    done = slot.get("n_prompt_tokens_processed", 0)
    return bool(slot.get("is_processing")) and CATCH_LO <= done <= CATCH_HI


def _scenario_wall(sp: ServerProcess) -> tuple:
    """A is served; P arrives and its seat evicts A (record -> disk); P is caught between its chunks and A's
    turn comes back."""
    prompt_a = _prompt_of(sp, SENT_A, N_A)
    r1 = _gen(sp, prompt_a, A_REPLY)
    reply_a = r1["content"]

    prompt_p = _prompt_of(sp, SENT_B, N_P)
    res: dict = {}

    def p_turn():
        res["p"] = _gen(sp, prompt_p, P_REPLY)

    tw, caught, state = _watch_slots(sp, _p_is_mid_prefill, "P was never caught mid-prefill")
    tp = threading.Thread(target=p_turn)
    tp.start()
    if not caught.wait(60):
        tw.join()
        raise AssertionError(
            f"{state.get('missed', 'P was never caught mid-prefill')}, "
            f"last slots (id, proc, prompt, processed, decoded): {state.get('seen')}")

    r2 = _gen(sp, prompt_a + reply_a + " And what happened next? ", A_REPLY)
    n_a2 = r2["tokens_evaluated"] + r2["tokens_predicted"]

    tp.join(timeout=240)
    assert res["p"].get("tokens_predicted", 0) > 0, "P never finished: the pool never gave its copy back"
    return n_a2, r2["timings"]


def test_a_restore_parks_the_prefill_that_blocks_it(tmp_path):
    # the holder is a prefill in progress; the hatch is off, so the ladder's own park rung is what answers
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=None)
    sp.slot_save_path = cache_dir
    sp.start(timeout_seconds=300)
    try:
        n_a2, timings = _scenario_wall(sp)
        text = _log(sp.log_path)
        assert "more cells than the pool has free" in text, (
            "the pool wall was never reached: the restore was never short, nothing is proven")
        assert "parking the largest prefill with a copy" in text, (
            "no prefill was parked at all: the cells A's record went over came from somewhere else")
        assert "restore refused" not in text, (
            "the restore was refused beside a prefill in progress: the batch path parks this holder for "
            "its own prefills, the restore ladder has no rung that can")
        assert timings.get("cache_n", 0) >= 0.8 * n_a2, (
            f"the seat prefilled from 0 instead of reading its record: cache_n={timings.get('cache_n')} "
            f"of a {n_a2}-token conversation, prompt_n={timings.get('prompt_n')}")
    finally:
        sp.stop()


def test_the_park_rung_and_the_wait_compose(tmp_path):
    # the wait is a separate rung: the park still comes first and still frees the cells now
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), restore_wait_ms=60000)
    sp.slot_save_path = cache_dir
    sp.start(timeout_seconds=300)
    try:
        n_a2, timings = _scenario_wall(sp)
        text = _log(sp.log_path)
        assert "parking the largest prefill with a copy" in text, (
            "no prefill was parked: the cells A's record went over came from somewhere else")
        assert "restore refused" not in text, (
            "the restore was refused with the park rung and the wait both available")
        assert timings.get("cache_n", 0) >= 0.8 * n_a2, (
            f"the seat prefilled from 0 instead of reading its record: cache_n={timings.get('cache_n')} "
            f"of a {n_a2}-token conversation, prompt_n={timings.get('prompt_n')}")
    finally:
        sp.stop()
