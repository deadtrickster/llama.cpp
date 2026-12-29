import os
import re
import threading
import time

import pytest
from utils import *

# [wait-event] A restore deferred on a wait is launched again only when the thing it waits for changed: a seat
# released, cells freed, a write landed, its read landed, a peer moving, or its own bound. A pass of the decode loop
# with no such event must not relaunch it, whatever number of them is waiting: the loop's cost cannot grow with the
# waiters. Here four restores wait for state arena room, held by a write in flight, while another seat decodes a
# long answer and yields its seat on every token (--slot-quantum 1). A seat release is not an event an arena wait is
# on, so on 299149bbb8 every yield launched every waiter again - a seat hunt, an LCP walk, a save attempt and a
# refused restore read each - while after the fix none is launched again until the write lands or its bound passes.

SENT = (
    "The lighthouse keeper climbed the spiral stairs each dusk and polished the great lens until its beam "
    "swept clear across the black water, and the ships found their way home along the coast. "
)
TOPICS = [
    "The factory ran through the night while engineers monitored the pressure valves and logged every "
    "reading into the maintenance ledger beside the control desk near the loading bay doors. ",
    "The harbour pilot watched the grey swell break over the eastern mole and counted the fishing boats "
    "home one by one as the lamp above the customs house turned in the wet air. ",
    "A quiet library at the edge of town kept its tall windows open all summer and the readers turned the "
    "pages of the old ledgers while the swallows nested under the stone eaves outside. ",
    "The night train slowed at the junction where the old signal box still stood, and the guard waved his "
    "lamp while snow gathered along the fence post beside the empty platform and the freight yard beyond. ",
    "The baker dusted flour across the long wooden board before dawn and set the first loaves into the warm "
    "stone oven while the street lamps outside still burned against the blue morning air over the square. ",
]

POOL = 4096
N_WAIT = 4
N_DEC = 900        # the record the decoding seat restores, then generates from
N_DEC_GEN = 800
N_OTHER = 300      # the conversation whose reply-end write is in flight, holding the state arena
N_WAIT_REC = 300   # each waiter's record: small enough for cells, refused only for state arena room
WRITE_DELAY_MS = 9000
WAIT_MS = 20000
WINDOW_S = 2.0
ARENA_REFUSED = "- L2: no room in the state arena for this restore now"


def _mk(log_path: str, flags: bool = True):
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1 + N_WAIT
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.kv_unified = True
    sp.kv_unified_per_slot = 2048
    sp.n_predict = None
    sp.temperature = 0.0
    sp.seed = 42
    sp.cache_ram = 0
    sp.cache_tier_disk_mib = 512
    sp.cache_group_tokens = 32
    sp.cache_record_shape = "grouped"
    sp.pool_admit = "wait"
    sp.pool_static = True
    sp.pool_restore_wait_ms = WAIT_MS
    sp.spec_type = "none"
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.slot_quantum = 1
    sp.debug = True
    sp.extra_args = ["--cache-tier-tip-records"]
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_TEST_STEP_DELAY_US": "20000",
        "LLAMA_SERVER_SPILL_COST": "1" if flags else "0",
        "LLAMA_SERVER_IO_WAIT_SKIP": "1",
        # priced exit off: the price of these small records is a few ms on this CPU model, and the wait has to
        # outlast the window the decode loop is measured over
        "LLAMA_SERVER_RESTORE_PRICED_EXIT": "0",
        # anti-churn off: it parks a yielded generation until the pool changes, which --slot-quantum 1 would make
        # permanent; the seat yields are what this case needs
        "LLAMA_SERVER_ANTI_CHURN": "0",
        "LLAMA_SERVER_TEST_PASS_PROFILE": "1",
    }
    if flags:
        env["LLAMA_SERVER_L2_READ_ARENA_HELD"] = "1"
        env["LLAMA_SERVER_L2_WRITE_DELAY_MS"] = str(WRITE_DELAY_MS)
    sp.env = env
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


def _gen(sp: ServerProcess, prompt: str, n_predict: int, cache_prompt: bool = True):
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42, "top_k": 1,
        "cache_prompt": cache_prompt, "ignore_eos": True}, timeout=600)


def _wait_decoding(log_path: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _log(log_path).count("slot decode token") >= 20:
            return
        time.sleep(0.02)
    raise AssertionError("precondition: the decoding seat never started generating")


def test_decode_does_not_relaunch_a_waiting_restore_without_its_event(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    # the records: one per conversation the reader restores
    sp = _mk(str(tmp_path / "write.log"), flags=False)
    sp.slot_save_path = cache
    sp.start()
    try:
        dec_text = _prompt_of(sp, SENT, N_DEC)
        other_text = _prompt_of(sp, TOPICS[0], N_OTHER)
        wait_texts = [_prompt_of(sp, TOPICS[1 + i], N_WAIT_REC) for i in range(N_WAIT)]
        for p in [dec_text, other_text] + wait_texts:
            r = _gen(sp, p, 4)
            assert r.status_code == 200, r.body
        time.sleep(2.0)
    finally:
        sp.stop()

    log_r = str(tmp_path / "read.log")
    sp = _mk(log_r)
    sp.slot_save_path = cache
    sp.start()
    try:
        # D: the decoding seat, restored from its record while no write is in flight, then generating a long answer
        dec_done = threading.Event()
        dec_res = {}

        def run_dec():
            try:
                dec_res["r"] = _gen(sp, dec_text + " Continue the story. ", N_DEC_GEN)
            finally:
                dec_done.set()

        td = threading.Thread(target=run_dec, daemon=True)
        td.start()
        _wait_decoding(log_r)
        assert not dec_done.is_set(), "precondition: the decoding seat finished before the window"

        # R: a restored conversation that ends, so its reply-end record write is in flight (delayed) and holds the
        # state arena for the whole window below
        r = _gen(sp, other_text + " And then? ", 4)
        assert r.status_code == 200, r.body
        assert r.body["timings"]["cache_n"] > 0, f"precondition: the conversation was prefilled: {r.body['timings']}"
        time.sleep(0.3)
        mark = len(_log(log_r))

        # the waiters: each restores a record while the arena is held by R's write in flight
        tb = [threading.Thread(target=lambda t=t: _gen(sp, t + " Tell more. ", 4), daemon=True) for t in wait_texts]
        for t in tb:
            t.start()
        assert not dec_done.is_set(), "precondition: the decoding seat finished before the waiters arrived"
        time.sleep(WINDOW_S)
        window = _log(log_r)[mark:]
        assert not dec_done.is_set(), "precondition: the decoding seat finished before the window closed"
        for t in tb:
            t.join(timeout=WAIT_MS / 1000.0 + 60.0)
        td.join(timeout=120.0)
    finally:
        sp.stop()

    refused = window.count(ARENA_REFUSED)
    assert refused >= N_WAIT, (
        f"precondition: the waiters never met a held state arena ({refused} refusals of {N_WAIT} waiters):\n"
        + "\n".join(l for l in window.splitlines() if "arena" in l)[-3000:])

    # every waiter is launched once when it arrives; an event of its own (the write landing, its bound) is the only
    # other time it may be launched. A seat release from the decoding seat's quantum yield is not one of them
    passes = [re.search(r"pass (\d+) deferred (\d+) relaunched (\d+) relaunch_us (\d+)", l)
              for l in window.splitlines() if "__TEST_TAG_WAIT_PASS__" in l]
    passes = [p for p in passes if p is not None]
    if passes:
        # the hook of the fix: no pass of the decode loop may relaunch a waiting restore with no event
        bad = [p.group(0) for p in passes if int(p.group(3)) > 0]
        assert not bad, f"a waiting restore was relaunched on a pass with no event ({len(bad)} passes):\n" + \
            "\n".join(bad[:5])
        us = sum(int(p.group(4)) for p in passes)
        assert us < 5000, f"the decode loop spent {us} us relaunching waiting restores with no event"
        assert len(passes) >= 5, f"precondition: only {len(passes)} passes of the decode loop in the window"
        return

    # 299149bbb8 (no pass hook): every yield of the decoding seat relaunched every arena waiter, so the refusals
    # are one per waiter per pass of the window, not one per waiter
    assert refused <= N_WAIT + 1, (
        f"the waiting restores were launched again with nothing they wait on changed: {refused} arena refusals "
        f"for {N_WAIT} waiters in a {WINDOW_S:.1f} s window")
