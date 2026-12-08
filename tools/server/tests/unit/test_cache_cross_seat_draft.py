import os
import re

import pytest
from utils import *

# [cross-seat] A live decoding seat loses ALL its draft acceptance while ANOTHER seat restores a record from the
# cache tier. Production (darwin@0, rel-37, lifetime from darwin-0.log:1128173): slot 1 task 88174 decoded healthy
# (175 t/s, n_gen 527), went to `draft acceptance 0.000 over the last 64 drafted tokens` mid-decode and never
# recovered. Nothing was restored into slot 1: in between, only slot 3 acted - restore of a peer's 213473-token
# record, install_groups, then `restored context checkpoint` with `dropped 2 context checkpoint(s) above the new
# prefix`. On darwin@1 two seats went to 0.000 within 2 s of each other, both right after an in-seat checkpoint
# restore, with a `cache ladder: giving back the 2 checkpoint state(s)` and a 250 MiB ckpt-state reclaim between.
#
# The invariant: a seat's greedy tokens and its draft acceptance depend on its OWN sequence only. A restore into
# seq X that writes rows another sequence reads - the QSA k-pool indexer adopts the attention cache's cells
# (src/llama-memory-hybrid-idx.cpp:376-433) and pooled cells share a position across sequences - poisons a live
# seat's draft rows for good, because only decoding writes them. That is the sticky 0.000.
#
# qwen4exp-moe is the production-shaped fixture (qwen4exp arch: recurrent + attention + kpool indexer + nextn
# head). small-test (qwen35: recurrent + attention + nextn, no indexer) is the control: if the collapse needs the
# indexer, it does not happen there.

QWEN4EXP = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

N_PREDICT = 128           # several 64-token acceptance windows

STEM_A = "the quick brown fox jumps over the lazy dog while the old farmer watches from the wooden fence"
STEM_B = "in a distant harbor under a pale moon the fishing boats knock against each other and the gulls circle"


def _prose(stem: str, n: int) -> str:
    return ". ".join(f"{i} {stem}" for i in range(n)) + "."


def _mk(model: str, log_path: str, save_dir: str) -> ServerProcess:
    sp = ServerProcess()
    sp.model_file = model
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "cross-seat"
    sp.offline = True
    sp.jinja = False
    sp.n_gpu_layer = 0
    sp.n_ctx = 2048
    sp.n_batch = 256
    sp.n_slots = 3
    sp.parallel_max = 3
    sp.kv_unified = True
    sp.kv_unified_per_slot = 1024      # one pool, a slice per seat, as production runs it
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 0                   # the request carries its own cap
    sp.slot_save_path = save_dir
    sp.cache_ram = 0                   # the disk tier alone: a conversation comes back from a file
    sp.cache_disk = 512
    sp.cache_group_tokens = 32
    sp.n_ctx_checkpoints = 4
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.cache_ckpt_tokens = 32
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_ARG_THREADS": "4", "LLAMA_ARG_THREADS_BATCH": "4"}
    if "qwen4exp" in model:
        sp.override_kv = "qwen4exp.context_length=int:2048"
        sp.spec_type = "draft-mtp"
        sp.spec_draft_n_max = 4
    else:
        sp.no_mmproj = True
        sp.spec_type = "draft-mtp"
        sp.spec_draft_n_max = 4
    os.makedirs(save_dir, exist_ok=True)
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _slot_lines(log: str, slot_id: int) -> list:
    pat = re.compile(rf"\bid\s+{slot_id}\s\|")
    return [line for line in log.splitlines() if pat.search(line)]


def _acceptance_of_slot(log: str, slot_id: int) -> list:
    """the per-task `draft acceptance = R (A / G)` lines of one slot, as (ratio, drafted)"""
    out = []
    for line in _slot_lines(log, slot_id):
        m = re.search(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\)", line)
        if m:
            out.append((float(m.group(1)), int(m.group(3))))
    return out


def _zero_windows_of_slot(log: str, slot_id: int) -> int:
    return sum(1 for line in _slot_lines(log, slot_id) if "draft acceptance 0.000 over the last" in line)


def _turn(server: ServerProcess, id_slot: int, prompt: str, n_predict: int = 32):
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": id_slot, "cache_prompt": True, "n_predict": n_predict,
        "temperature": 0.0, "ignore_eos": True}, timeout=600)
    assert r.status_code == 200, r.body
    return r.body


@pytest.mark.parametrize("model", ["qwen4exp", "small-test"])
def test_a_seat_restoring_a_record_does_not_poison_a_seat_that_is_decoding(tmp_path, model):
    if model == "qwen4exp":
        if not os.path.exists(QWEN4EXP):
            pytest.skip(f"test model not available: {QWEN4EXP}")
        target = QWEN4EXP
    else:
        target = "small-test"

    a_prompt = _prose(STEM_A, 12)
    b_prompt = _prose(STEM_B, 12)

    def decode_a(server):
        return _turn(server, 0, a_prompt, n_predict=N_PREDICT)

    # reference: seat A decodes alone, and again, so the comparison is against itself as much as against a rule
    ref_dir = str(tmp_path / "ref")
    ref = _mk(target, str(tmp_path / "ref.log"), ref_dir)
    ref.start(timeout_seconds=300)
    try:
        ref_body = decode_a(ref)
        ref2_body = decode_a(ref)
        ref_lines = _acceptance_of_slot(_log(ref.log_path), 0)
        assert ref_lines, f"no draft acceptance line for seat 0: {_log(ref.log_path)[-2500:]}"
        assert ref_ratio_ok(ref_lines[-1][0]), f"the reference run does not speculate: {ref_lines}"
        assert ref_body["content"] == ref2_body["content"], "a greedy seat is not even reproducible on its own"
    finally:
        ref.stop()

    # the interleaved run: B's conversation reaches the disk from seat 2, then comes BACK on seat 1 (which never
    # held it, so it is a tier restore) while seat A is mid-decode
    run_dir = str(tmp_path / "run")
    srv = _mk(target, str(tmp_path / "run.log"), run_dir)
    srv.start(timeout_seconds=300)
    try:
        _turn(srv, 2, b_prompt, n_predict=32)
        _turn(srv, 2, b_prompt + " " + _prose(STEM_B, 4), n_predict=32)

        import threading
        import time
        out = {}

        def run_a():
            try:
                out["body"] = decode_a(srv)
            except Exception as e:      # a server that dies is a failure, not a skip
                out["err"] = e

        t = threading.Thread(target=run_a)
        t.start()
        time.sleep(0.5)                 # A is decoding; B's request lands between its decode batches

        # a fresh seat takes the conversation: install_groups, and a checkpoint restore under the divergence
        _turn(srv, 1, b_prompt + " " + _prose(STEM_B, 4) + " and one more thing", n_predict=16)
        _turn(srv, 1, b_prompt + " but a different tail", n_predict=16)
        t.join(timeout=600)
        assert not t.is_alive(), "seat A never finished"
        assert "err" not in out, f"seat A failed: {out.get('err')}"

        text = _log(srv.log_path)
        assert "L2: restored" in text or "restored context checkpoint" in text, \
            f"the test did not reach a restore: {[l for l in text.splitlines() if 'L2:' in l][-15:]}"

        run_lines = _acceptance_of_slot(text, 0)
        assert run_lines, f"no draft acceptance line for seat 0: {text[-2500:]}"
        run_body = out["body"]

        print(f"\n[{model}] reference acceptance: {ref_lines[-1]}, interleaved: {run_lines[-1]}")
        print(f"[{model}] restores: {[l.split('|')[-1].strip() for l in text.splitlines() if 'L2: restored' in l][:3]}")
        print(f"[{model}] ckpt restores: {len([l for l in _slot_lines(text, 1) if 'restored context checkpoint' in l])}")

        assert _zero_windows_of_slot(text, 0) == 0, \
            "seat A logged a zero-acceptance window while seat B restored:\n" + \
            "\n".join(l for l in _slot_lines(text, 0) if "acceptance" in l)[-2500:]
        assert ref_ratio_ok(run_lines[-1][0]), \
            f"seat A's acceptance collapsed to {run_lines[-1]} (reference {ref_lines[-1]}) while seat B restored"
        assert run_body["content"] == ref_body["content"], \
            "seat A's greedy tokens changed while seat B restored a record into another seat"
    finally:
        srv.stop()


def ref_ratio_ok(ratio: float) -> bool:
    return ratio > 0.05
