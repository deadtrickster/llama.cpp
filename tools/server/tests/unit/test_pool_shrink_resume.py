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
SELFTEST = "3.3:0.35" # a fake device of 3.3 MiB, 0.35 MiB per id: an id is refused and 256+ idle cells pay for it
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
        prompt_a, ref_tokens = _reference(d)

        # whether the trade arises depends on when B lands next to A's growth, so the scenario is retried
        # on a fresh server: a run that never reached the shrink proves nothing and is not a verdict
        why = "no attempt ran"
        for attempt in range(6):
            log = os.path.join(d, f"server{attempt}.log")
            sp = _mk(log)
            sp.start(timeout_seconds=300)
            try:
                _wait_ready(sp)

                # the pool has to be grown and then under-used before the trade, which is the state the
                # darwin servers were in (494k cells, 124k held): a deep conversation fills and leaves it
                _gen(sp, prompt_a, 4)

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
                shrinks = _shrink_lines(text)
                if not shrinks or not re.search(r"yielded the slot after \d+ tokens", text):
                    why = (f"attempt {attempt}: the scenario did not arise "
                           f"(shrinks {shrinks}, suspension {'yes' if 'yielded the slot' in text else 'no'})")
                    continue

                assert re.search(r"resumed at \d+ generated tokens", text) or "seat_acquire" in text, \
                    "the suspended generation never resumed"
                assert max(h for _, _, h in shrinks) >= N_A, (
                    f"the shrink did not happen while the suspended conversation held its cells ({shrinks})")
                assert re.search(r"raised the sequence ceiling to (\d+)", text), \
                    "the raise after the shrink was never taken: the production sequence did not arise"

                assert out["a"]["tokens"] == ref_tokens, (
                    "a generation suspended through a pool shrink for an id diverged from the "
                    "uninterrupted one:\n"
                    f"  got {out['a']['tokens']}\n  ref {ref_tokens}")
                return
            finally:
                sp.stop()
        pytest.fail(f"the production scenario never arose in 6 attempts: {why}")


# ---------------------------------------------------------------------------------------------------
# The fallback branches. On a device that still has room, every resize takes the side-by-side path: build
# the new tensors next to the old, copy, free the old. At a memory wall - where all four darwin aborts sat,
# "stays at ... do not fit", 4.4 GiB free - the same resize frees the old tensors first, and if that build
# fails it rebuilds the old layout, in host memory as a last resort. Those branches move or free the
# tensors a scheduled graph points at, and no box without a device wall reaches them, so
# LLAMA_SERVER_RESIZE_FAIL injects the allocation failures that a wall would give.
# ---------------------------------------------------------------------------------------------------

FAIL_ENV = "LLAMA_SERVER_RESIZE_FAIL"


def _mk_fail(log_path: str, n_fail: int, pool_min_ctx: int | None = None) -> ServerProcess:
    sp = _mk(log_path)
    sp.env[FAIL_ENV] = str(n_fail)
    if pool_min_ctx is not None:
        sp.pool_min_ctx = pool_min_ctx
    return sp


def _reference(d: str) -> tuple[str, list]:
    ref_sp = _mk(os.path.join(d, "ref.log"))
    ref_sp.start(timeout_seconds=300)
    try:
        _wait_ready(ref_sp)
        prompt_a = _prompt_of(ref_sp, N_A)
        tokens = _gen(ref_sp, prompt_a, N_GEN)["tokens"]
    finally:
        ref_sp.stop()
    return prompt_a, tokens


def test_a_resize_that_frees_the_old_tensors_first_keeps_every_row():
    """One injected failure per resize: the side-by-side build is refused, so every grow, the shrink for
    an id and the raise that follows free the old tensors before building the new ones. The suspended
    generation must come back with exactly the tokens it would have produced uninterrupted - a row read
    out of a freed tensor answers differently, and ASan reports the read."""
    with tempfile.TemporaryDirectory() as d:
        prompt_a, ref_tokens = _reference(d)

        log = os.path.join(d, "server.log")
        sp = _mk_fail(log, 1)
        sp.start(timeout_seconds=300)
        try:
            _wait_ready(sp)
            _gen(sp, prompt_a, 4)  # the pool grows for a deep conversation, which now frees first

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
            injected = len(re.findall(r"injected failure", text))
            assert injected >= 2, (
                f"the fallback branch did not run: {injected} injected allocation failure(s) in the log")
            assert re.search(r"no room for the old and the new KV tensors at once", text) or \
                   re.search(r"no room for the old and the new state buffers at once", text), \
                "no resize took the free-before-alloc branch: nothing about it is proven"
            assert out["a"]["tokens"] == ref_tokens, (
                "a generation suspended through a resize that freed its tensors first diverged:\n"
                f"  got {out['a']['tokens']}\n  ref {ref_tokens}")
        finally:
            sp.stop()


def test_a_resize_that_cannot_be_restored_leaves_the_pool_usable():
    """Every allocation refused: the new layout, the old one in its place, and the old one again. The
    resize reports a refusal and the context keeps the layout it had - a conversation that fits the pool
    must still be served correctly afterwards, and nothing may read what the attempts freed."""
    with tempfile.TemporaryDirectory() as d:
        prompt_a, ref_tokens = _reference(d)

        log = os.path.join(d, "server.log")
        sp = _mk_fail(log, 3, pool_min_ctx=N_A + 128)  # the pool starts big enough: no grow is needed
        sp.start(timeout_seconds=300)
        try:
            _wait_ready(sp)
            a1 = _gen(sp, prompt_a, N_GEN)  # resident, and the resize for it cannot succeed
            assert a1["tokens"] == ref_tokens, (
                "the first generation itself diverged:\n"
                f"  got {a1['tokens']}\n  ref {ref_tokens}")

            b = _gen(sp, PROMPT_B, 40)  # needs an id: every resize it asks for is refused
            assert b["tokens"]

            a2 = _gen(sp, prompt_a, N_GEN)
            text = _log(log)
            assert len(re.findall(r"injected failure", text)) >= 2, "no resize was refused by injection"
            assert re.search(r"failed to allocate KV tensors for \d+ cells, restoring the previous", text) or \
                   re.search(r"failed to allocate state buffers for \d+ cells, restoring the previous", text), \
                "no resize got as far as rebuilding the old layout: nothing about it is proven"
            assert re.search(r"could not rebuild the previous \d+ cells where they were", text) or \
                   re.search(r"could not rebuild the previous \d+ cells where they were; rebuilding them in", text), \
                "the host fallback was never reached"
            assert a2["tokens"] == ref_tokens, (
                "a conversation diverged after a pool resize that could not be restored:\n"
                f"  got {a2['tokens']}\n  ref {ref_tokens}")
        finally:
            sp.stop()


# ---------------------------------------------------------------------------------------------------
# The same fallback branches in the RECURRENT module: a ceiling raise reallocates one state row per
# sequence id (llama_memory_recurrent::seq_max_resize), which at a wall frees the old rows first and
# rebuilds them in host memory as a last resort. Only a hybrid model has them, so this one runs on the
# fork's qwen4exp fixture (recurrent layer + attention layer with the QSA indexer).
# ---------------------------------------------------------------------------------------------------

HYBRID_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

HYBRID_PROMPTS = [
    " ".join(f"tok_{i}" for i in range(3, 100)),
    " ".join(f"tok_{i}" for i in range(11, 108)),
    " ".join(f"tok_{i}" for i in range(29, 126)),
]


def _mk_hybrid(log_path: str, n_fail: int | None) -> ServerProcess:
    if not os.path.exists(HYBRID_MODEL):
        pytest.skip(f"test model not available: {HYBRID_MODEL}")
    sp = ServerProcess()
    sp.model_file = HYBRID_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_ctx = 2048
    sp.n_batch = 128
    sp.n_ubatch = 128
    sp.n_slots = 1
    sp.parallel_max = 6
    sp.seq_max = 8
    sp.kv_unified = True
    sp.kv_unified_per_slot = 256
    sp.temperature = 0.0
    sp.n_predict = None
    sp.cache_ram = 0
    sp.spec_type = "none"
    sp.pool_min_ctx = 256
    sp.debug = True
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": "600:6"}
    if n_fail is not None:
        sp.env[FAIL_ENV] = str(n_fail)
    return sp


def _three_raises(d: str, n_fail: int | None, tag: str) -> tuple[list, str]:
    log = os.path.join(d, f"{tag}.log")
    sp = _mk_hybrid(log, n_fail)
    sp.start(timeout_seconds=300)
    try:
        _wait_ready(sp)
        out = []
        for p in HYBRID_PROMPTS:
            out.append(_gen(sp, p, 40)["tokens"])
    finally:
        sp.stop()
    return out, _log(log)


def test_a_ceiling_raise_that_frees_the_recurrent_rows_first_keeps_them():
    """Each raise reallocates the recurrent state rows with the side-by-side build refused, so it frees the
    old rows first. Every sequence's state must survive it: each conversation answers exactly as it does on
    a server whose raises all succeed the easy way."""
    with tempfile.TemporaryDirectory() as d:
        ref, _ = _three_raises(d, None, "ref")
        got, text = _three_raises(d, 1, "fail1")

        assert len(re.findall(r"raised the sequence ceiling to (\d+)", text)) >= 2, \
            "the ceiling was raised fewer than twice: the recurrent resize did not run"
        assert re.search(r"no room for the old and the new state buffers at once", text), \
            "no raise took the free-before-alloc branch of the recurrent module: nothing about it is proven"
        assert got == ref, (
            "a conversation diverged across a ceiling raise that freed the recurrent rows first:\n"
            f"  got {got}\n  ref {ref}")


def test_a_resize_with_no_memory_at_all_aborts_the_server():
    """Every allocation refused, the host rebuild included: n_ctx_resize and seq_max_resize throw ("no
    device and no host memory for them") and nothing catches it - llama_set_n_ctx/set_n_seq_max guard only
    sched_reserve(), and pool_resize/seq_ceiling_raise guard nothing - so std::terminate takes the server.
    Pinned as it behaves today: a graceful refusal has to answer what a context with no KV tensors does,
    which is a decision, not a catch. What this also proves is that no earlier branch is a silent no-op."""
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "server.log")
        sp = _mk_hybrid(log, 4)  # side-by-side, in place, the old size, then the host rebuild
        with pytest.raises(RuntimeError, match="Server process died"):
            sp.start(timeout_seconds=120)
            _wait_ready(sp, timeout_s=60)
        text = _log(log)
        assert re.search(r"failed to allocate (?:KV tensors|state buffers) for \d+ cells, restoring the previous", text), \
            "the resize did not get as far as the last-resort rebuild: nothing is proven"
        assert re.search(r"no device and no host memory for them", text), \
            "the last-resort throw was not the cause: something else killed the server"


def test_a_save_after_make_room_keeps_the_conversation():
    """The lab1x3 shape: a RAM tier smaller than the conversations in it, so saving a seat's state runs
    make_room first and the oldest entry is removed - and the state of the seat that is being saved must
    still come out whole and come back. On CPU a stale or unregistered host buffer shows as an ASan report;
    on the box it was an illegal access inside the batched copy."""
    with tempfile.TemporaryDirectory() as d:
        # the reference: the same conversation on a server with a tier big enough never to evict
        ref_sp = _mk(os.path.join(d, "ref.log"))
        ref_sp.cache_ram = 1000
        ref_sp.start(timeout_seconds=300)
        try:
            _wait_ready(ref_sp)
            prompt_a = _prompt_of(ref_sp, N_A)
            prompt_b = _prompt_of(ref_sp, N_A - 200) + " and then the road turned north"
            ref_b = _gen(ref_sp, prompt_b, N_GEN)["tokens"]
        finally:
            ref_sp.stop()

        log = os.path.join(d, "server.log")
        sp = _mk(log)
        sp.cache_ram = 2          # MiB: two 1700-1900 token states do not fit, so a save runs make_room
        sp.start(timeout_seconds=300)
        try:
            _wait_ready(sp)
            _gen(sp, prompt_a, 4)      # fills the tier
            b = _gen(sp, prompt_b, N_GEN)   # this save is the one that has to make room
            assert b["tokens"] == ref_b, (
                "a conversation diverged when its save ran make_room:\n"
                f"  got {b['tokens']}\n  ref {ref_b}")

            text = _log(log)
            assert "make_room" in text or "cache size limit reached" in text, \
                "the tier never had to make room: nothing about a save after make_room is proven"
            assert re.search(r"saving prompt with length \d+", text), "no state was saved"

            # and the entry that was written comes back whole
            back = _gen(sp, prompt_b, N_GEN)
            assert back["timings"]["cache_n"] >= N_A - 300, (
                f"the saved conversation did not restore after make_room: {back['timings']}")
            assert back["tokens"] == ref_b, (
                "a conversation restored after a save that ran make_room diverged:\n"
                f"  got {back['tokens']}\n  ref {ref_b}")
        finally:
            sp.stop()
