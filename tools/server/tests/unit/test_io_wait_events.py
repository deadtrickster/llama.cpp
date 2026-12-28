import os
import re
import threading
import time

import pytest
from utils import *

# [io-wait] LLAMA_SERVER_IO_WAIT_SKIP looks up the record a task would restore when the task is seen, so a read can
# start before the task holds a seat. That lookup walks every cache entry over the prompt's common prefix. Asked on
# every launch of a waiting task, a wait woken by a seat release, a write landing or a freed cell paid it again for a
# record it had already looked up, and the cost of one event grew with the waiters. Here waiters are refused for pool
# cells while a seat decodes, then the seat is released and every waiter is launched again. The lookup is asked once
# per task, on first sight, and no pass of the decode loop makes one while the waiters only wait.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

POOL = 8192
N_WAIT = 4
N_REC = 1200       # each waiter's record, kept in the RAM tier
N_GEN = 6600       # the decoding seat's prompt: what it leaves free is short of any waiter's restore
N_GEN_PREDICT = 1200
WINDOW_S = 1.5
UNIT = "The harbour pilot watched the grey swell break over the eastern mole and counted the boats home. "

IO_PASS = re.compile(r"__TEST_TAG_IO_PASS__ pass (\d+) deferred (\d+) io_lookups (\d+) io_lookup_us (\d+) probes (\d+)")


def _mk(log_path: str) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.parallel_max = 2
    sp.n_ctx = POOL
    sp.override_kv = f"qwen4exp.context_length=int:{POOL}"
    sp.kv_unified = True
    sp.kv_unified_per_slot = POOL
    sp.pool_static = True
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.n_predict = None
    sp.temperature = 0.0
    sp.seed = 42
    sp.cache_ram = 256
    sp.pool_restore_wait_ms = 120000
    sp.debug = True
    sp.log_path = log_path
    sp.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_IO_WAIT_SKIP": "1",
        "LLAMA_SERVER_TEST_PASS_PROFILE": "1",
    }
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _tokens(sp: ServerProcess, text: str, n: int) -> list:
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    toks = r.body["tokens"]
    assert len(toks) >= n, f"precondition: {len(toks)} tokens, wanted {n}"
    return toks[:n]


def _gen(sp: ServerProcess, prompt, n_predict: int):
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42, "top_k": 1,
        "cache_prompt": True, "ignore_eos": True}, timeout=600)


def test_io_wait_looks_a_record_up_once_per_task(tmp_path):
    log = str(tmp_path / "server.log")
    sp = _mk(log)
    sp.slot_save_path = str(tmp_path / "cache")
    os.makedirs(sp.slot_save_path, exist_ok=True)
    sp.start()
    try:
        recs = []
        for i in range(N_WAIT):
            recs.append(_tokens(sp, f"Conversation {i}. " + UNIT * 120, N_REC))
            r = _gen(sp, recs[-1], 1)
            assert r.status_code == 200, r.body
        gen_prompt = _tokens(sp, "A long one. " + UNIT * 600, N_GEN)
        tail = _tokens(sp, " Tell me more about the boats.", 4)

        dec = {}
        td = threading.Thread(target=lambda: dec.update(r=_gen(sp, gen_prompt, N_GEN_PREDICT)), daemon=True)
        td.start()
        deadline = time.time() + 120
        while _log(log).count("n_gen = ") < 20 and time.time() < deadline:
            time.sleep(0.02)
        assert td.is_alive(), "precondition: the decoding seat finished before the waiters arrived"

        mark_arrive = len(_log(log))
        outs = {}
        tw = [threading.Thread(target=lambda i=i: outs.update({i: _gen(sp, recs[i] + tail, 4)}),
                               daemon=True) for i in range(N_WAIT)]
        for t in tw:
            t.start()
        deadline = time.time() + 60
        while _log(log)[mark_arrive:].count("__TEST_TAG_POOL_RESTORE_WAIT__") < N_WAIT and time.time() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)
        mark_window = len(_log(log))
        time.sleep(WINDOW_S)
        window = _log(log)[mark_window:]
        assert td.is_alive(), "precondition: the decoding seat finished before the window closed"
        td.join(timeout=300)
        for t in tw:
            t.join(timeout=300)
        time.sleep(0.5)
    finally:
        sp.stop()

    text = _log(log)
    after = text[mark_arrive:]
    assert after.count("__TEST_TAG_POOL_RESTORE_WAIT__") >= N_WAIT, (
        "precondition: the waiters were not refused for cells:\n" + after[-3000:])
    assert dec.get("r") is not None and dec["r"].status_code == 200, "the decoding seat failed"
    for i in range(N_WAIT):
        assert i in outs and outs[i].status_code == 200, f"waiter {i} did not finish"
        assert outs[i].body["timings"]["cache_n"] > 0, (
            f"precondition: waiter {i} was prefilled, not restored: {outs[i].body['timings']}")

    # every waiter was launched again after the release: a wait that never relaunched proves nothing about the cost
    # of a relaunch
    relaunch = after.count("__TEST_TAG_POOL_RESTORE_WAIT_LANDED__") + after.count("will be prefilled")
    assert relaunch >= 1, "precondition: no waiter was launched again after its wait\n" + after[-3000:]

    # no pass of the decode loop looks a record up while the waiters only wait, whatever their number
    passes = [tuple(map(int, m.groups())) for m in IO_PASS.finditer(window)]
    assert len(passes) >= 10, f"precondition: only {len(passes)} passes in the window"
    assert all(p[1] >= N_WAIT for p in passes), "precondition: the waiters were not deferred through the window"
    bad = [p for p in passes if p[2] > 0]
    assert not bad, f"{len(bad)} passes of the decode loop looked a record up with no event: {bad[:5]}"

    # the read a record needs is looked up once per task, when the task is seen; a relaunch does not repeat it
    before = [int(m.group(5)) for m in IO_PASS.finditer(text[:mark_arrive])]
    probes = [int(m.group(5)) for m in IO_PASS.finditer(after)]
    assert probes, "no pass profile after the waiters arrived"
    n_probes = probes[-1] - (before[-1] if before else 0)
    assert n_probes <= N_WAIT, (
        f"{n_probes} record lookups for {N_WAIT} waiters: a relaunch looked the record up again")
