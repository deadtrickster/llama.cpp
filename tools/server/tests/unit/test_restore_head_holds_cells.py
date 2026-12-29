import os
import re
import threading
import time

from utils import *

# [cell-head] [zero-reprefill] lu3 14:44 of 12-29: a 215797-token conversation came back with its record on disk,
# 24458 cells short. Its read was "an I/O wait", so it held no reservation and every later arrival launched past
# it: the shortfall grew to 39285, the wait timed out after 390 s and the saved state was prefilled from scratch,
# still short. A restore refused for cells is the cell head whatever tier its bytes are on, and a wait that passes
# its bound keeps the state and takes the priced pause instead of prefilling.
#
# CPU shape: a pinned pool, two long generations G1 and G2, a conversation A evicted to the disk tier, A's return
# short of cells, and a stream of small new conversations arriving behind it. Production's flags: --pool-admit wait,
# --sched-priced-pause, LLAMA_SERVER_IO_WAIT_SKIP=1, LLAMA_SERVER_RESTORE_PRICED_EXIT=1. The restore wait cap is
# short, so a timeout falls inside the generations' run.

SENT_A = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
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
SENT_S = "A small question number {i} about the weather and the sea today. "

POOL = 1536
N_A = 700
N_G = 300
G_TOKENS = 500
TRIGGER = 160
N_SMALL = 24
SMALL_TOKENS = 24


def _mk(log_path: str, cache_dir: str) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 4
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.kv_unified = True
    sp.pool_static = True
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.slot_save_path = cache_dir
    sp.spec_type = "none"
    sp.server_slots = True
    sp.pool_admit = "wait"
    sp.pool_restore_wait_ms = 3000
    sp.n_gpu_layer = 0
    sp.n_threads = 1
    sp.debug = True
    sp.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_IO_WAIT_SKIP": "1",
        "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1",
        # no generation is a victim: the pause is refused every time, as "reservation near" refused it on lu3
        "LLAMA_SERVER_PRICED_PAUSE_MIN_GEN": "100000",
        "LLAMA_SERVER_PRICED_PAUSE_MIN_SEATED_MS": "1000",
        "LLAMA_SERVER_RESTORE_OVERDUE_RECHECK_MS": "300",
        "LLAMA_SERVER_TEST_STEP_DELAY_US": "40000",
    }
    sp.extra_args = ["--sched-priced-pause"]
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess, sentence: str, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": sentence})
    per = len(r.body["tokens"])
    text = sentence * (n_tokens // per + 1)
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    while len(r.body["tokens"]) > n_tokens:
        text = text[:-(len(text) // 20 + 1)]
        r = sp.make_request("POST", "/tokenize", data={"content": text})
    return text


def _gen(sp: ServerProcess, prompt: str, n_predict: int, cache: bool) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": cache, "ignore_eos": True}, timeout=600)
    assert r.status_code == 200, r.body
    return r.body


def _wait_decoded(sp: ServerProcess, n_running: int, at_least: int, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = sp.make_request("GET", "/slots", timeout=10)
        slots = r.body["slots"] if isinstance(r.body, dict) else r.body
        seen = [(s.get("next_token") or [{}])[0].get("n_decoded", 0) for s in slots if s.get("is_processing")]
        if len([d for d in seen if d >= at_least]) >= n_running:
            return
        time.sleep(0.02)
    raise AssertionError("the generations never got going")


def test_a_restore_short_of_cells_holds_the_line_and_never_reprefills(tmp_path):
    log = os.path.join(str(tmp_path), "server.log")
    sp = _mk(log, str(tmp_path))
    sp.start()
    try:
        pa = _prompt_of(sp, SENT_A, N_A)
        first = _gen(sp, pa, 8, cache=True)
        follow = pa + first["content"] + " And what happened next? "
        pg1 = _prompt_of(sp, SENT_G1, N_G)
        pg2 = _prompt_of(sp, SENT_G2, N_G)

        out: dict = {}
        sent: dict = {}
        done: dict = {}

        def go(tag, prompt, n, cache):
            sent[tag] = time.time()
            out[tag] = _gen(sp, prompt, n, cache)
            done[tag] = time.time()

        threads = [threading.Thread(target=go, args=("g1", pg1, G_TOKENS, False)),
                   threading.Thread(target=go, args=("g2", pg2, G_TOKENS, False))]
        for t in threads:
            t.start()
            time.sleep(0.05)
        _wait_decoded(sp, 2, TRIGGER)
        ta = threading.Thread(target=go, args=("a", follow, 8, True))
        ta.start()
        threads.append(ta)
        # the small arrivals behind it
        for i in range(N_SMALL):
            time.sleep(0.25)
            t = threading.Thread(target=go, args=(f"s{i}", SENT_S.format(i=i) * 3, SMALL_TOKENS, False))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=600)
    finally:
        sp.stop()

    text = _log(log)
    assert "a" in out, "the return never finished"
    assert "more cells than the pool has free" in text or "do not fit" in text, \
        "the pool wall was never reached: the return was never short, nothing is proven"
    # zero re-prefill: the saved state came back
    assert out["a"]["timings"].get("cache_n", 0) >= 0.8 * N_A, \
        f"the saved state was prefilled again: {out['a']['timings']}"
    assert not re.search(r"restore wait timed out after \d+ ms: prefilling", text), "a timer prefilled the saved state"
    # the return held the line: it was the cell head every later arrival was checked against
    head = re.search(r"\[priced-pause\] task (\d+), \d+ cells short", text)
    assert head, "the return never asked for its cells"
    assert re.search(rf"\[backfill\] task \d+ behind task {head.group(1)}:", text), \
        f"no later arrival was checked against the return (task {head.group(1)}): it held no reservation"
    # EASY: no later arrival delayed it past the reservation it waited for, the first generation's end
    first_g = min(done["g1"], done["g2"])
    assert done["a"] <= first_g + 5.0, f"the return was served {done['a'] - first_g:.1f} s after the first generation ended"
    spare = re.findall(r"\[backfill\] task \d+ behind task \d+: spare cells .*?reservation ([0-9.]+) s", text)
    pauses = re.findall(r"\[priced-pause\] task \d+, \d+ cells short, waited [0-9.]+ s: [^-]+- reservation ([0-9.]+) s", text)
    print(f"spare backfills {len(spare)}, pause reservations {pauses[:3]}")
    waited = done["a"] - sent["a"]
    print(f"return served in {waited:.2f} s; first generation done {min(done['g1'], done['g2']) - sent['a']:.2f} s "
          f"after it arrived")
