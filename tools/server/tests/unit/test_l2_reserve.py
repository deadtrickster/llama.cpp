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
# hold, so they read through a reserve ring made at startup, outside the cap.
#
# Here the shared pool's cap is one byte (LLAMA_SERVER_L2_BUF_OUT_BYTES=1): every fresh shared allocation is refused,
# as when parked restores hold the whole cap. A blocking install must still complete, through the reserve ring, and
# the shared pool must never hold anything.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 4096
GROUP_TOKENS = 32
FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
HEAD = FOX * 40
TAIL = " And in the morning the river was still running."

RESTORED = re.compile(r"L2: restored +(\d+) tokens as (\d+) row group")
RESERVE = re.compile(r"\[mem\] l2 reserve ring: (\d+) MiB, (\d+) MiB in use, (\d+) blocking installs, (\d+) not now")
SHARED = re.compile(r"\[mem\] l2 read bufs: .*in use (\d+) MiB \(peak (\d+) of a (\d+) MiB cap, (\d+) not now\)")


def make_server(cache_dir: str, log: str) -> ServerProcess:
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
              "LLAMA_SERVER_L2_RESERVE_SLOT_MIB": "1"}
    return sp


def complete(server: ServerProcess, prompt: str) -> dict:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 4, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True})
    assert r.status_code == 200, r.body
    return r.body


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_a_blocking_restore_completes_through_the_reserve_ring_with_the_shared_pool_full(tmp_path):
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
    sp = make_server(kv, log2)
    sp.start()
    try:
        t0 = time.time()
        body = complete(sp, HEAD + TAIL)
        took = time.time() - t0
        time.sleep(0.6)   # one more [mem] line after the install
    finally:
        sp.stop()

    text = read(log2)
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
