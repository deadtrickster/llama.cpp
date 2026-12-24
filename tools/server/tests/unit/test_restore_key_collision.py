import glob
import os
import re
import shutil
import time

import pytest
from utils import *

# [restore-slice-key] A staged read's key is an FNV-1a hash of the record's path and token count, and a sliced
# install's key is the same 64-bit space with the top bit set (server_prompt_cache::install_key_bit). A read whose
# hash lands in the top bit reads back as an install: the launch holds the seat "installing" for a job that does
# not exist, the read lands, and the task can neither take the seat (it is marked busy) nor wait (its key names
# nothing) - the request hangs with the loop idle. The hash is over the path, so this is a coin flip on the
# record's directory. The case picks a peer directory whose full record path hashes INTO the top bit, which makes
# the shape a construction rather than a sample, and fails the same fixture the peer-restore case passes.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 2048
N_BATCH = 64
OVERRIDE_KV = "qwen4exp.context_length=int:4096"

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
HEAD = FOX * 80
END_A = " The boat passed the old mill before the light failed."
TAIL = " And in the morning the river was still running. "

RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")

# the request that hangs gets cut off here, so the red is a failed case and not a stalled suite
HANG_TIMEOUT_S = 60.0


def fnv1a(path: str, n_tokens: int) -> int:
    """the server's fetch_key(): FNV-1a over the spill path, then over the record's token count"""
    h = 0xcbf29ce484222325
    for c in path.encode():
        h ^= c
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    h ^= n_tokens
    h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def make_server(cache_dir: str | None, log: str, **kw) -> ServerProcess:
    """the equivalence gate's cache shape: records whole, so the restore is a staged read on the mover thread -
    the only path that turns a fetch key into a task's wait"""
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
    sp.n_ctx = CTX
    sp.override_kv = OVERRIDE_KV
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 12
    sp.cache_ram = 64
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.cache_record_shape = "whole"
    sp.n_ctx_checkpoints = 8
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.cache_spill_checkpoint_mib = 8
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        if not hasattr(sp, k):
            raise KeyError(f"no such server knob: {k}")
        setattr(sp, k, v)
    return sp


def tok(server: ServerProcess, text: str, add_special: bool = False) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def l2_lines(text: str, tail: int = 3000) -> str:
    return "\n".join(l for l in text.splitlines() if "L2" in l or "checkpoint" in l)[-tail:]


def test_a_peer_restore_whose_read_key_lands_in_the_install_bit_answers(tmp_path):
    own = str(tmp_path / "bit-own")
    os.makedirs(own)
    probe = str(tmp_path / "bit-probe")
    os.makedirs(probe)
    log_w = str(tmp_path / "bit-write.log")

    server = make_server(probe, log_w)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        asked = head + tok(server, END_A)
        r = server.make_request("POST", "/completion", data={
            "prompt": asked, "n_predict": 8, "temperature": 0.0, "top_k": 1,
            "seed": 42, "ignore_eos": True, "return_tokens": True, "cache_prompt": True})
        assert r.status_code == 200, r.body
        rec = asked + r.body["tokens"]
        probe_prompt = rec + tok(server, TAIL)
        time.sleep(1.0)  # the record lands after the reply returned
    finally:
        server.stop()

    records = glob.glob(os.path.join(probe, "l2p-*.spill"))
    assert len(records) == 1, f"expected one record, got {records}"
    name = os.path.basename(records[0])
    ntok = int(name.split("-")[-2])  # l2p-<alias>-<model key>-<NTOK>-<hash>.spill

    # a directory name is the only free variable in the hashed path, and the hash is free in its top bit:
    # pick one where the record's key has the install bit set
    peer = None
    for i in range(8192):
        cand = str(tmp_path / f"bit-peer-{i}")
        if fnv1a(cand + "/" + name, ntok) >> 63:
            peer = cand
            break
    assert peer is not None, "no directory name in 8192 hashed the record's key into the top bit"
    assert fnv1a(peer + "/" + name, ntok) >> 63
    shutil.copytree(probe, peer)

    log_r = str(tmp_path / "bit-read.log")
    server = make_server(own, log_r, cache_disk_peer=[peer], cache_peer_refresh_ms=200)
    server.start()
    try:
        data = {
            "prompt": probe_prompt, "n_predict": 12, "temperature": 0.0, "top_k": 1, "seed": 42,
            "ignore_eos": True, "return_tokens": True, "n_probs": 1, "cache_prompt": True,
        }
        try:
            r = server.make_request("POST", "/completion", data=data, timeout=HANG_TIMEOUT_S)
        except Exception as e:
            pytest.fail(
                f"the peer restore hung: the read's key {fnv1a(peer + '/' + name, ntok):#018x} carries the "
                f"install bit and the task was left with a seat it cannot take and a key nothing pops: {e}")
        assert r.status_code == 200, f"request failed: {r.body}"
        timings = r.body["timings"]
    finally:
        server.stop()

    text = read(log_r)
    assert RESTORED.search(text) and peer in text, (
        f"precondition: the peer's record was not the thing restored:\n{l2_lines(text)}")
    assert timings["cache_n"] >= 0.9 * len(rec), (
        f"the peer record gave back {timings['cache_n']} of {len(rec)} tokens: {timings}")
