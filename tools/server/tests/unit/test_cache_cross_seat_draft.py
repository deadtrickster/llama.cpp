from utils import *

import re
import threading
import time

# [cross-seat] A live decoding seat loses all draft acceptance while ANOTHER seat restores a record. Production
# (darwin@0, rel-37, lifetime from darwin-0.log:1128173): slot 1 task 88174 decoded healthy (175 t/s, n_gen 527),
# went to `draft acceptance 0.000 over the last 64 drafted tokens` mid-decode and never recovered; in between only
# slot 3 acted - restore-whole of a peer record, install_groups, then `restored context checkpoint` with `dropped 2
# context checkpoint(s) above the new prefix`. Nothing was restored into slot 1.
#
# The invariant this test guards: a seat's greedy tokens and its draft acceptance depend only on its own sequence.
# A restore on seat B is a write into B's cells; if it lands in A's, A's draft rows below the current position are
# poisoned for good (only decoding writes them), which is exactly the sticky 0.000.
#
# Run: seat A decodes a long greedy generation alone (reference), then again with seat B restoring a record from
# the tier in the middle of it. A's acceptance must not move.

N_PREDICT = 192           # enough decode steps that a 64-token acceptance window closes several times

PROMPT_A = ("the quick brown fox jumps over the lazy dog while the old farmer watches from the wooden fence "
            "beside the river that runs past the mill")
PROMPT_B = ("in a distant harbor under a pale moon the fishing boats knock against each other and the gulls "
            "circle the rope where the catch of the day hangs to dry")


def _prose(stem: str, n: int) -> str:
    return ". ".join(f"{i} {stem}" for i in range(n)) + "."


def _mk(log_path: str, save_dir: str) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 3
    sp.parallel_max = 3
    sp.n_predict = 0              # the request carries its own cap
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.slot_save_path = save_dir
    sp.cache_ram = 0              # the disk tier alone: a conversation leaves its seat and comes back from a file
    sp.cache_disk = 512
    sp.cache_group_tokens = 64
    sp.n_ctx_checkpoints = 4
    sp.checkpoint_grid = 64
    sp.cache_ckpt_tokens = 32
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_ARG_THREADS": "4", "LLAMA_ARG_THREADS_BATCH": "4"}
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _turn(server: ServerProcess, id_slot: int, prompt: str, n_predict: int = 48) -> str:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": id_slot, "cache_prompt": True, "n_predict": n_predict,
        "temperature": 0.0, "ignore_eos": True}, timeout=600)
    assert r.status_code == 200, r.body
    return prompt + r.body["content"]


def _acceptance_of_slot(log: str, slot_id: int) -> list:
    """the per-task `draft acceptance = R (A / G)` lines of one slot, as (ratio, drafted)"""
    out = []
    for line in log.splitlines():
        if f"id {slot_id} |" not in line:
            continue
        m = re.search(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted / \s*(\d+) generated\)", line)
        if m:
            out.append((float(m.group(1)), int(m.group(3))))
    return out


def _zero_windows_of_slot(log: str, slot_id: int) -> int:
    return sum(1 for line in log.splitlines()
               if f"id {slot_id} |" in line and "draft acceptance 0.000 over the last" in line)


def test_a_seat_restoring_a_record_does_not_poison_a_seat_that_is_decoding(tmp_path):
    a_prompt = _prose(PROMPT_A, 24)
    b_prompt = _prose(PROMPT_B, 24)

    # reference: seat A decodes alone, nothing else in the server
    ref_dir = str(tmp_path / "ref")
    ref = _mk(str(tmp_path / "ref.log"), ref_dir)
    ref.start(timeout_seconds=300)
    try:
        _turn(ref, 0, a_prompt, n_predict=N_PREDICT)
        ref_lines = _acceptance_of_slot(_log(ref.log_path), 0)
        assert ref_lines, f"no draft acceptance line for seat 0: {_log(ref.log_path)[-3000:]}"
        ref_ratio = ref_lines[-1][0]
        assert ref_ratio > 0.05, f"the reference run does not speculate at all: {ref_lines}"
    finally:
        ref.stop()

    # the interleaved run: B's conversation reaches the disk, then comes back while A is mid-decode
    run_dir = str(tmp_path / "run")
    srv = _mk(str(tmp_path / "run.log"), run_dir)
    srv.start(timeout_seconds=300)
    try:
        b_full = _turn(srv, 2, b_prompt, n_predict=64)
        b_full = _turn(srv, 2, b_full, n_predict=64)

        result = {}

        def decode_a():
            try:
                _turn(srv, 0, a_prompt, n_predict=N_PREDICT)
            except Exception as e:  # a server that dies is a failure, not a skip
                result["err"] = e

        t = threading.Thread(target=decode_a)
        t.start()
        time.sleep(1.0)           # A is generating; B's request lands between its decode batches

        b_back = _turn(srv, 2, b_full + " and one more thing", n_predict=16)
        t.join(timeout=600)
        assert not t.is_alive(), "seat A never finished"
        assert "err" not in result, f"seat A failed: {result.get('err')}"

        text = _log(srv.log_path)
        run_lines = _acceptance_of_slot(text, 0)
        assert run_lines, f"no draft acceptance line for seat 0: {text[-3000:]}"
        run_ratio = run_lines[-1][0]

        print(f"\nreference seat A acceptance: {ref_ratio:.4f}")
        print(f"interleaved seat A acceptance: {run_ratio:.4f}")
        print(f"restores: {[l for l in text.splitlines() if 'L2: restored' in l][:4]}")

        assert _zero_windows_of_slot(text, 0) == 0, \
            f"seat A logged a zero-acceptance window while seat B restored:\n" \
            f"{chr(10).join(l for l in text.splitlines() if 'id 0 |' in l and 'acceptance' in l)[-3000:]}"
        assert run_ratio > 0.05, \
            f"seat A's acceptance collapsed to {run_ratio:.4f} (reference {ref_ratio:.4f}) while seat B restored"
    finally:
        srv.stop()
