import os
import re
import threading
import time

import pytest
from utils import *

# [rewrite-loop] A restore that waits for pool cells used to be launched again on every pass. Each launch took a
# seat for it, re-seated the resident conversation that shared its prefix (zero copy), saved that conversation
# before asking for room, and was then refused for room again. The save wrote the same record, at the same depth,
# with every row group already in the packs, every ~200 ms. On lu3 that was 489 writes of one 110k-token record in
# 100 s. Two things are fixed. A save whose identical record is on disk writes nothing. And a waiting restore is
# not launched again until the pool has changed: a seat released, or cells freed.

SENT = (
    "The lighthouse keeper climbed the spiral stairs each dusk and polished the great lens until its beam "
    "swept clear across the black water, and the ships found their way home along the coast. "
)
OTHER = (
    "The factory ran through the night while engineers monitored the pressure valves and logged every "
    "reading into the maintenance ledger beside the control desk near the loading bay doors. "
)

POOL = 3072
N_A = 900           # the conversation left resident without a seat
N_B = 1900          # its longer continuation, on disk: restoring it needs more cells than the pool can free
N_D = 1200          # a generation that holds the cells
WAIT_MS = 20000

WROTE = re.compile(r"wrote through +(\d+) tokens .* to (\S+\.spill)")


def _mk(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.kv_unified = True
    sp.kv_unified_per_slot = 2048   # the model's trained context: a seat may hold any one conversation
    sp.n_predict = None
    sp.temperature = 0.0
    sp.seed = 42
    sp.cache_ram = 0
    sp.cache_tier_disk_mib = 512
    sp.cache_group_tokens = 32
    sp.cache_record_shape = "grouped"
    sp.pool_admit = "wait"
    sp.pool_static = True           # darwin runs a fixed pool: a restore cannot grow it
    sp.pool_restore_wait_ms = WAIT_MS
    sp.spec_type = "none"
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.debug = True
    sp.extra_args = ["--cache-tier-tip-records"]
    # a pause per pass while D generates, so D holds its cells for the whole window
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"}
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


def _gen(sp: ServerProcess, prompt: str, n_predict: int, cache_prompt: bool = True) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42, "top_k": 1,
        "cache_prompt": cache_prompt, "ignore_eos": True}, timeout=600)
    assert r.status_code == 200, r.body
    return r.body


def test_a_waiting_restore_does_not_rewrite_the_resident_record(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    # the record a later request restores from: written by one server and left on disk
    sp = _mk(str(tmp_path / "write.log"))
    sp.slot_save_path = cache
    sp.start()
    try:
        long_text = _prompt_of(sp, SENT, N_B)
        _gen(sp, long_text, 4)
        time.sleep(1.0)
    finally:
        sp.stop()

    log_r = str(tmp_path / "read.log")
    sp = _mk(log_r)
    sp.slot_save_path = cache
    sp.start()
    try:
        # A: a shorter conversation with the same opening, served and left resident without a seat
        short_text = _prompt_of(sp, SENT, N_A)
        _gen(sp, short_text, 4)
        time.sleep(1.0)

        # D: a long generation that holds the cells the restore below needs
        d_text = _prompt_of(sp, OTHER, N_D)
        d_done = threading.Event()

        def run_d():
            try:
                _gen(sp, d_text, 800, cache_prompt=False)
            finally:
                d_done.set()

        td = threading.Thread(target=run_d, daemon=True)
        td.start()
        time.sleep(5.0)
        mark = len(_log(log_r))

        # B: the long conversation comes back while D runs; its record does not fit and the restore waits
        tb = threading.Thread(target=lambda: _gen(sp, long_text + " And then? ", 4), daemon=True)
        tb.start()
        time.sleep(10.0)
        window = _log(log_r)[mark:]
        td.join(timeout=600)
        tb.join(timeout=600)
    finally:
        sp.stop()

    assert "the restore waits" in window, "precondition: the restore never waited for cells:\n" + window[-3000:]

    per_file: dict[str, int] = {}
    for m in WROTE.finditer(window):
        per_file[m.group(2)] = per_file.get(m.group(2), 0) + 1
    worst = max(per_file.values(), default=0)
    launches = window.count("the restore waits")
    assert worst <= 1, f"one record was written {worst} times while the restore waited ({per_file}):\n" + \
        "\n".join(l for l in window.splitlines() if "wrote through" in l or "restore waits" in l)[-3000:]
    assert launches <= 3, f"the waiting restore was launched {launches} times with nothing in the pool changed"
