import os
import re
import tempfile
import threading
import time

import pytest
from utils import *

# [pool] The production shape of 2026-12-06 (darwin@0 and darwin@1, three aborts with "CUDA error: an
# illegal memory access"): a generation YIELDS its seat under --slot-quantum while a newcomer waits and
# stays RESIDENT - it holds its sequence id and its cells, and nothing is copied anywhere - then the
# newcomer needs one more id. The device cannot pay for it, so the pool is SHRUNK: the cells nobody holds
# go back, and the raise is asked again and taken. The suspended generation then resumes from its own
# cells into a pool that cannot grow.
#
# The id trade cannot be driven on a real device here, so LLAMA_SERVER_POOL_SELFTEST prices the
# device-less buffer type as a device of a given size with a given cost per id (test_pool_elastic.py
# documents the hook); the refusals, the shrink and the raise in between are the production code paths.
# --cache-ram 0 keeps the floor of a shrink at --pool-min-ctx: with a RAM tier the floor is the largest
# cached conversation's way back and nothing may be given back (that is what test_pool_elastic.py asserts).
#
# What is asserted is the CONVERSATION, not the answer to one request: a generation suspended through a
# pool shrink and a ceiling raise must produce exactly the tokens the uninterrupted one does. A pool that
# moved a cell and left its rows behind, or handed the same cell to two sequences, answers differently -
# and that is the quiet end of what the darwin servers aborted on.

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

PROMPT_B = "In a small village by the sea an old fisherman mended his nets every morning"

POOL_R   = 3072       # -c: where the pool starts before it is moved to its floor and grown back on demand
SELFTEST = "2.2:0.05" # a fake device of 2.2 MiB with 0.05 MiB of it per sequence id
N_A      = 1700       # tokens of the suspended conversation (n_ctx_train of tinyllama2 is 2048)
N_GEN    = 300        # tokens it generates: long enough for the newcomer to arrive mid-flight


def _mk(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = POOL_R
    sp.n_batch = 256
    sp.n_slots = 1
    sp.parallel_max = 1        # one seat: the newcomer has to wait for it
    sp.n_threads = 1           # slow enough that the 300-token generation is still running when B arrives
    sp.n_predict = None        # the preset's -n 64 is a cap on a request, and this generation is longer
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 0           # no RAM tier: the shrink's floor stays --pool-min-ctx
    sp.spec_type = "none"
    sp.slot_quantum = 16       # [seats] give the seat up after this many tokens while somebody waits
    sp.pool_min_ctx = 64
    sp.debug = True
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": SELFTEST}
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _wait_ready(sp: ServerProcess, timeout_s: int = 180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _gen(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": True, "ignore_eos": True, "return_tokens": True}, timeout=300)
    assert r.status_code == 200, r.body
    return r.body


def _shrink_lines(log: str):
    """(from, to, held) of every shrink the pool made for an id"""
    res = []
    for m in re.finditer(r"\[pool\] (\d+) -> (\d+) cells \((\d+) held, .*\): one more sequence id", log):
        n_from, n_to, held = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if n_to < n_from:
            res.append((n_from, n_to, held))
    return res


def test_a_suspended_generation_survives_a_shrink_for_an_id():
    """A generates on the only seat; B arrives, A gives the seat up and stays resident; B needs a
    sequence id, the fake device cannot pay for it, the pool gives cells back for it and the raise is
    taken; A resumes and must finish with exactly the tokens it would have produced uninterrupted."""
    with tempfile.TemporaryDirectory() as d:
        # the reference: the same generation, alone, on a server of its own
        ref_sp = _mk(os.path.join(d, "ref.log"))
        ref_sp.start(timeout_seconds=300)
        try:
            _wait_ready(ref_sp)
            prompt_a = _prompt_of(ref_sp, N_A)
            ref_tokens = _gen(ref_sp, prompt_a, N_GEN)["tokens"]
        finally:
            ref_sp.stop()
        assert len(ref_tokens) == N_GEN, ref_tokens

        log = os.path.join(d, "server.log")
        sp = _mk(log)
        sp.start(timeout_seconds=300)
        try:
            _wait_ready(sp)

            # the pool has to be grown and then under-used before the trade, which is the state the
            # darwin servers were in (494k cells, 124k held): a deep conversation fills and leaves it
            filler = _gen(sp, prompt_a, 4)
            assert filler["tokens"]

            out = {}

            def run_a():
                out["a"] = _gen(sp, prompt_a, N_GEN)

            def run_b():
                time.sleep(0.05)
                out["b"] = _gen(sp, PROMPT_B, 40)

            ta = threading.Thread(target=run_a)
            tb = threading.Thread(target=run_b)
            ta.start()
            tb.start()
            for t in (ta, tb):
                t.join(300)
            assert not ta.is_alive() and not tb.is_alive(), "a request never came back"

            text = _log(log)

            # the preconditions, from the log: the generation gave its seat up mid-flight and got it back,
            # and the id trade ran while it was away
            assert re.search(r"yielded the slot after \d+ tokens", text), \
                "the generation never yielded its seat: the suspension case did not arise"
            assert re.search(r"resumed at \d+ generated tokens", text) or "seat_acquire" in text, \
                "the suspended generation never resumed"
            shrinks = _shrink_lines(text)
            assert shrinks, "the pool was never shrunk for a sequence id: the id trade did not run"
            assert max(h for _, _, h in shrinks) >= N_A, (
                f"the shrink did not happen while the suspended conversation held its cells ({shrinks})")
            assert re.search(r"raised the sequence ceiling to (\d+)", text), \
                "the raise after the shrink was never taken: the production sequence did not arise"

            # the property
            assert out["a"]["tokens"] == ref_tokens, (
                "a generation suspended through a pool shrink for an id diverged from the "
                "uninterrupted one:\n"
                f"  got {out['a']['tokens']}\n  ref {ref_tokens}")
        finally:
            sp.stop()
