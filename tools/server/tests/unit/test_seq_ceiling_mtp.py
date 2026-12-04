import os
import threading

import pytest
from utils import *

# [seq-max] The fork grows the sequence ceiling at runtime, past the --parallel it started with, as an elastic
# pool adds seats. Everything sized from the ceiling at construction has to grow with it, and the MTP hidden-row
# buffer is a graph tensor addressed as n_batch + seq_id: if its buffer is grown AFTER the scheduler reserved the
# graph, the plan is made against the smaller tensor and the graph writes row n_batch + seq_id past it. On card 1
# (asan-20, 2026-12-04) the first turn of the sixth sequence died 615 ms later with
# "CUDA error: an illegal memory access" in ggml_backend_cuda_synchronize.
#
# What this proves on a small hybrid model with an MTP head: the ceiling really does pass n_parallel + 1 under
# concurrent load, and the turns after it still decode and still draft. The buffer invariant itself is asserted at
# graph build (llama-graph.cpp, build_h_nextn_dev), so a regression aborts here rather than corrupting the device.
#
# NOTE: run with PORT set to something free below 32768, e.g.
#   PORT=51930 pytest unit/test_seq_ceiling_mtp.py


def _mk(log_path: str) -> ServerProcess:
    sp = ServerPreset.small_test()   # ~95M Qwen3.5 hybrid (ssm + attention) with an MTP head
    sp.n_slots = 4
    sp.n_ctx = 32768
    sp.n_batch = 2048
    sp.kv_unified = True
    sp.n_predict = 8
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.log_path = log_path
    return sp


def _ids(sp: ServerProcess, i: int, n_words: int = 700) -> list:
    # one distinct conversation per id, never a prefix of another
    text = f"Conversation {i}. " + " ".join(f"w{i}x{j}" for j in range(n_words))
    r = sp.make_request("POST", "/tokenize", data={"content": text, "add_special": True})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_ceiling_grows_past_the_start_with_mtp(tmp_path):
    log_path = server_log_path()
    server = _mk(log_path)
    server.start(timeout_seconds=180)
    held = []
    results = []

    def run(ids):
        r = server.make_request("POST", "/completion",
                                data={"prompt": ids, "n_predict": 24, "temperature": 0.0, "cache_prompt": True},
                                timeout=600)
        results.append(r)

    try:
        ids = [_ids(server, i) for i in range(6)]

        # the ceiling only grows when a new sequence id is needed while every seat is busy, so the first four run
        # at once, and the two after them arrive while those are still in flight
        threads = [threading.Thread(target=run, args=(ids[i],)) for i in range(4)]
        for t in threads:
            t.start()
        for i in range(4, 6):
            run(ids[i])
        for t in threads:
            t.join()
    finally:
        server.stop()

    text = _log(log_path)

    assert all(r.status_code == 200 for r in results), [r.body for r in results if r.status_code != 200]

    raised = re.findall(r"raised the sequence ceiling to (\d+)", text)
    assert raised, "precondition: the ceiling never grew, this test proved nothing: " + text[-3000:]
    assert max(int(n) for n in raised) >= 5, f"the ceiling only reached {raised}, not past n_parallel + 1"

    # THE ORDERING. set_n_seq_max() grows the MTP hidden-row buffer (n_batch + seq_id rows) and then calls
    # graph_reserve(); nothing may be resized after that reserve, or the plan is made against the smaller tensor.
    # Both paths log, so the segment that ends with "n_seq_max A -> B" must hold the buffer grow BEFORE its first
    # "reserve took": with the grow behind the reserve, this is the assertion that fails.
    lines = text.splitlines()
    ends = [i for i, l in enumerate(lines) if re.search(r"n_seq_max \d+ -> \d+", l)]
    checked = 0
    prev = 0
    for end in ends:
        seg = lines[prev:end]
        prev = end
        grow = next((i for i, l in enumerate(seg) if "h_nextn buffer size" in l), None)
        if grow is None:
            continue
        reserve = next((i for i, l in enumerate(seg) if "reserve took" in l), None)
        assert reserve is not None, "a ceiling raise grew h_nextn_dev with no reserve to follow it"
        assert grow < reserve, (
            "h_nextn_dev was grown AFTER the scheduler reserved the graph: the plan is made against the smaller "
            "tensor and the graph then writes row n_batch + seq_id past it")
        checked += 1

    if checked == 0:
        # the device rows are only allocated when the MTP draft is neither memory-shared nor chained
        # (common/speculative.cpp: dev_rows), and an MTP head with more than one nextn layer is chained. The ceiling
        # part above still ran; the ordering part needs a single-head MTP draft model.
        pytest.skip("this draft keeps the h rows on the host (dev_rows off), the ordering was not exercised")

    # graph build asserts h_nextn_dev covers n_batch + n_seq_max; reaching here means it held for every raise
    assert "GGML_ASSERT" not in text and "illegal memory access" not in text, "the raised ceiling broke a graph"
