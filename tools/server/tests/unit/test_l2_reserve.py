import os
import re
import time

import pytest
from utils import *

# [l2-reserve] A restore read every row group of a record into the shared L2 read pool before installing the first
# one, so a burst of returning conversations held whole records in host buffers (1.7 GiB in 227 buffers on a halo,
# 2.9 GiB per 100k-token record). Restores now read through a ring and the pool caps what readers hold: past the cap
# a reader is told "not now". The two installs that block the loop (install_groups(): a restore when slicing is off
# or install_begin() declined, and the resume of a written-down generation) cannot wait on buffers other installs
# hold, so they read through a reserve made at startup, outside the cap: one buffer, one group at a time.
#
# Here the shared pool's cap is one byte (LLAMA_SERVER_L2_BUF_OUT_BYTES=1): every fresh shared allocation is refused,
# as when parked restores hold the whole cap. A blocking install must still complete, through the reserve, and the
# shared pool must never hold anything. A group larger than the reserve is read through the reserve in pieces and
# still installs, instead of rolling the blocking install back to a full prefill. The yielding path reads groups
# larger than its ring one at a time.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 4096
GROUP_TOKENS = 32
FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
HEAD = FOX * 40
TAIL = " And in the morning the river was still running."

RESTORED = re.compile(r"L2: restored +(\d+) tokens as (\d+) row group")
RESERVE = re.compile(r"\[mem\] l2 reserve: (\d+) MiB, (\d+) MiB in use, (\d+) blocking installs, (\d+) not now, "
                     r"(\d+) groups past it")
PAST_RESERVE = re.compile(r"L2: cannot restore \d+ tokens on the blocking path: a row group of \d+ MiB is larger")
SHARED = re.compile(r"\[mem\] l2 read bufs: .*in use (\d+) MiB \(peak (\d+) of a (\d+) MiB cap, (\d+) not now\)")


def make_server(cache_dir: str, log: str, env: dict | None = None) -> ServerProcess:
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
    sp.n_slots = 2
    sp.n_ctx = 2 * CTX
    sp.override_kv = "qwen4exp.context_length=int:8192"
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 64
    sp.cache_ram = 64
    sp.cache_tier_disk_mib = -1
    sp.slot_save_path = cache_dir
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.log_path = log
    # slicing off: every grouped restore is install_groups(), the call that blocks the loop
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": "0",
              "LLAMA_SERVER_L2_BUF_OUT_BYTES": "1", "LLAMA_SERVER_MEM_LOG_MS": "200",
              "LLAMA_SERVER_L2_RESERVE_MIB": "1"}
    if env:
        sp.env.update(env)
    return sp


def complete(server: ServerProcess, prompt: str) -> dict:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 4, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True,
        "logprobs": True, "top_logprobs": 5})
    assert r.status_code == 200, r.body
    return r.body


def top_k(body: dict) -> list:
    return [[(t["id"], round(t["logprob"], 4)) for t in p["top_logprobs"]]
            for p in body.get("completion_probabilities") or []]


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def write_then_restore(tmp_path, env: dict | None = None) -> tuple[dict, float, str]:
    kv = str(tmp_path / "kv")
    os.makedirs(kv, exist_ok=True)

    # the record: written at the end of the reply and kept across the restart (disk tier without a limit)
    log1 = str(tmp_path / "write.log")
    sp = make_server(kv, log1)
    sp.start()
    try:
        complete(sp, HEAD)
    finally:
        sp.stop()

    log2 = str(tmp_path / "restore.log")
    sp = make_server(kv, log2, env)
    sp.start()
    try:
        t0 = time.time()
        body = complete(sp, HEAD + TAIL)
        took = time.time() - t0
        # the [mem] line is written from the loop while it has work: a short unrelated request after the install
        time.sleep(0.3)
        sp.make_request("POST", "/completion", data={"prompt": "Once upon a time", "n_predict": 48,
                                                     "temperature": 0.0, "cache_prompt": False})
    finally:
        sp.stop()

    return body, took, read(log2)


def cold(tmp_path) -> dict:
    kv = str(tmp_path / "kv-cold")
    os.makedirs(kv, exist_ok=True)
    sp = make_server(kv, str(tmp_path / "cold.log"))
    sp.start()
    try:
        return complete(sp, HEAD + TAIL)
    finally:
        sp.stop()


def test_a_blocking_restore_completes_through_the_reserve_with_the_shared_pool_full(tmp_path):
    body, took, text = write_then_restore(tmp_path)

    restored = RESTORED.findall(text)
    assert restored, "no grouped restore ran: nothing was tested\n" + "\n".join(
        l for l in text.splitlines() if "L2" in l)[-3000:]
    assert body["timings"]["cache_n"] > 0, body["timings"]
    assert took < 60, f"the restore took {took:.1f} s"

    reserve = RESERVE.findall(text)
    assert reserve, "no reserve ring line: the blocking install did not read through the reserve ring"
    assert int(reserve[-1][2]) >= 1, reserve[-1]

    # nothing was allocated in the shared pool past its one-byte cap
    for in_use, peak, cap, not_now in SHARED.findall(text):
        assert int(peak) == 0, (in_use, peak, cap, not_now)


def test_a_group_past_the_reserve_restores_on_the_blocking_path(tmp_path):
    # a reserve of 4 KiB: every row group of the test model is larger, as an image window of the old format is
    # larger than the 8 MiB reserve. The blocking install must read each group through the reserve in pieces and
    # restore the record, not roll it back to a full prefill
    blocking = tmp_path / "blocking"
    blocking.mkdir()
    body, took, text = write_then_restore(blocking, {"LLAMA_SERVER_L2_RESERVE_BYTES": "4096"})

    restored = RESTORED.findall(text)
    assert restored, "a group past the reserve was not restored\n" + "\n".join(
        l for l in text.splitlines() if "L2" in l)[-3000:]
    assert int(restored[-1][1]) > 1, restored
    assert body["timings"]["cache_n"] > 0, body["timings"]
    assert took < 60, f"the restore took {took:.1f} s"
    assert not PAST_RESERVE.search(text), "the blocking install still rolled back"

    reserve = RESERVE.findall(text)
    assert reserve and int(reserve[-1][4]) >= 1, reserve[-1:]   # the record had a group past the reserve
    assert int(reserve[-1][3]) == 0, reserve[-1]                # read through the reserve, not by a not-now
    for in_use, peak, cap, not_now in SHARED.findall(text):
        assert int(peak) == 0, (in_use, peak, cap, not_now)     # nothing taken from the shared pool

    # the same tokens and probabilities a non-blocking (sliced) restore of the same record gives, and the cold answer
    sliced = tmp_path / "sliced"
    sliced.mkdir()
    ref, _, ref_text = write_then_restore(sliced, {
        "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": "5", "LLAMA_SERVER_L2_RING_BYTES": "1",
        "LLAMA_SERVER_L2_BUF_OUT_BYTES": "0"})
    assert RESTORED.findall(ref_text), "the non-blocking reference did not restore"
    assert ref["tokens"] == body["tokens"], (ref["tokens"], body["tokens"])
    assert top_k(ref) == top_k(body), (top_k(ref), top_k(body))
    assert body["content"] == cold(blocking)["content"]


def test_the_yielding_restore_reads_groups_larger_than_its_ring_one_at_a_time(tmp_path):
    # slicing on: the install yields the loop. A one-byte ring makes every group larger than the ring, as the old
    # format's image windows are larger than a 64 MiB ring; the shared pool has no cap here
    body, took, text = write_then_restore(tmp_path, {
        "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": "5", "LLAMA_SERVER_L2_RING_BYTES": "1",
        "LLAMA_SERVER_L2_BUF_OUT_BYTES": "0"})

    restored = RESTORED.findall(text)
    assert restored, "no grouped restore ran: nothing was tested\n" + "\n".join(
        l for l in text.splitlines() if "L2" in l)[-3000:]
    assert int(restored[-1][1]) > 1, restored   # more than one group, so the ring had to turn
    assert body["timings"]["cache_n"] > 0, body["timings"]
    assert took < 60, f"the restore took {took:.1f} s"
    reserve = RESERVE.findall(text)
    assert not reserve or int(reserve[-1][2]) == 0, reserve[-1]   # the yielding path, not the reserve

    assert body["content"] == cold(tmp_path)["content"]
