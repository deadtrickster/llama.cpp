import os
import re
import threading
import time

import pytest
from utils import *

# [wait-event] A sliced install that finishes while every other seat is idle must be claimed by its task. Its landing
# pops the task into line, the deferred list is then empty, and the quiet-moment seat shrink released the install's
# seat before the task got to it: the task gave the restore up, its key was cleared, and it stayed armed on a read
# that no landing would ever name. Every later pop by count went to it (aged, it outranks everything) and it went
# straight back, so no other deferred task was launched again either: all seats idle, work waiting, /health 503
# (darwin lu3, rel-1228f, 19:10). The case: one seat floor, a second seat grown for the restore while the first one
# decodes a short answer, and the install outlasting that answer.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 4096
N_BATCH = 64
GROUP_TOKENS = 32
INSTALL_DELAY_US = 40000    # ~37 groups at 40 ms: the install lasts ~1.5 s, past the short answer on seat 0
STEP_DELAY_US = 20000       # 20 ms per decode step: the short answer is ~0.4 s
SHORT_N = 20
SLICE_MS = 5
CLAIM_TIMEOUT_S = 30

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
HEAD = FOX * 70
END = " The boat passed the old mill before the light failed."
TAIL = " And in the morning the river was still running."
GEN_UNIT = "The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "

RESCAN_TAG = "__TEST_TAG_WAIT_RESCAN__"


def make_server(cache_dir: str, log: str, slice_ms: int, extra_env: dict | None = None) -> ServerProcess:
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
    sp.n_slots = 1              # the seat floor: seat 1 exists only while it is needed
    sp.parallel_max = 2
    sp.n_ctx = 2 * CTX
    sp.override_kv = f"qwen4exp.context_length=int:{2 * CTX}"
    sp.kv_unified = True
    sp.kv_unified_per_slot = CTX
    sp.pool_static = True
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 256
    sp.cache_ram = 64
    sp.cache_tier_disk_mib = -1
    sp.slot_save_path = cache_dir
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.debug = True
    sp.log_path = log
    sp.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_DELAY_US),
        "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": str(slice_ms),
        "LLAMA_SERVER_HEALTH_STALL_MS": "5000",
    }
    if extra_env:
        sp.env.update(extra_env)
    return sp


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def tok(server: ServerProcess, text: str, add_special: bool = False) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def complete(server: ServerProcess, prompt: list, n_predict: int, timeout: float = 600) -> dict:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "return_tokens": True, "cache_prompt": True}, timeout=timeout)
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def write_record(tmp_path, cache: str) -> list:
    server = make_server(cache, str(tmp_path / "write.log"), slice_ms=0)
    server.start()
    try:
        rec = tok(server, HEAD, add_special=True) + tok(server, END)
        rec = rec + complete(server, rec, 8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()
    return probe


def run_install_beside_a_short_answer(tmp_path, extra_env: dict | None = None):
    """seat 0 decodes a short answer, the probe's record installs on a grown seat 1 and outlasts it"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    probe = write_record(tmp_path, cache)

    log_r = str(tmp_path / "read.log")
    server = make_server(cache, log_r, slice_ms=SLICE_MS, extra_env=extra_env)
    server.start()
    out = {}
    health = []
    try:
        gen = tok(server, GEN_UNIT * 8)

        def short():
            out["short"] = complete(server, gen, SHORT_N)

        def restore():
            out["probe"] = complete(server, probe, 8, timeout=CLAIM_TIMEOUT_S + 30)

        ts = threading.Thread(target=short, daemon=True)
        ts.start()
        deadline = time.time() + 30
        while "slot decode token" not in read(log_r) and "n_gen =" not in read(log_r) and time.time() < deadline:
            time.sleep(0.005)
        tr = threading.Thread(target=restore, daemon=True)
        tr.start()

        ts.join(timeout=60)
        tr.join(timeout=CLAIM_TIMEOUT_S)
        if tr.is_alive():
            r = server.make_request("GET", "/health")
            health.append((r.status_code, r.body))
    finally:
        server.stop()
    return probe, out, health, read(log_r)


def l2_lines(text: str, tail: int = 4000) -> str:
    keep = ("L2", "seats:", "install", "giving the restore up", "defer", RESCAN_TAG, "launch")
    return "\n".join(l for l in text.splitlines() if any(k in l for k in keep))[-tail:]


def test_an_install_that_lands_with_every_seat_idle_is_claimed(tmp_path):
    probe, out, health, text = run_install_beside_a_short_answer(tmp_path)

    assert "short" in out, "precondition: the short answer on seat 0 never returned"
    assert "seats: 2 (grew" in text, (
        "precondition: the restore did not get a seat of its own (seat 0 was idle when it arrived):\n"
        + l2_lines(text))
    assert re.search(r"L2: restored +\d+ tokens as \d+ row group", text), (
        "precondition: the record never installed as row groups:\n" + l2_lines(text))

    assert "probe" in out, (
        f"the restoring request never returned: its install landed with every seat idle and nothing launched it "
        f"again (health {health}):\n" + l2_lines(text))
    assert "giving the restore up" not in text, (
        "the seat holding a finished install was taken from its task:\n" + l2_lines(text))
    assert out["probe"]["timings"]["cache_n"] >= len(probe) - 64, (
        f"the restoring request kept {out['probe']['timings']['cache_n']} of {len(probe)} tokens: the install "
        "was thrown away and the conversation prefilled:\n" + l2_lines(text))


def test_a_wake_that_is_never_posted_is_recovered_by_the_idle_rescan(tmp_path):
    # the install's landing posts no wake at all: only the idle rescan can launch its task again
    probe, out, health, text = run_install_beside_a_short_answer(
        tmp_path, extra_env={"LLAMA_SERVER_TEST_DROP_INSTALL_WAKE": "1"})

    assert "short" in out, "precondition: the short answer on seat 0 never returned"
    assert "probe" in out, (
        f"the restoring request never returned with its wake dropped (health {health}):\n" + l2_lines(text))
    assert RESCAN_TAG in text, "the request returned, but not through the idle rescan:\n" + l2_lines(text)
    assert out["probe"]["timings"]["cache_n"] >= len(probe) - 64, (
        f"the restoring request kept {out['probe']['timings']['cache_n']} of {len(probe)} tokens:\n"
        + l2_lines(text))
