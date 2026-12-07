import threading
import time

import pytest
from utils import *

# [draft-price] A suspended generation's state is two halves: the conversation in the target's KV and its draft
# rows in the draft context. The pool counts a sequence in the target's tokens, so a resume can be priced for the
# half that fits and then fail on the half nobody priced. darwin-0, task 24024: the draft rows of a 2241 MiB state
# would not land, and the old answer rolled the whole restore back and retried it every tick for 58 s, copying the
# target's 2241 MiB again on each attempt.
#
# --pool-resume-draft-drop (the default) keeps the target half - the conversation is what the restore is for - and
# stops drafting for that sequence. A draft's rows are only ever rebuilt by decoding the tokens they stand for, so
# dropping them costs proposals and nothing else.
#
# Every CPU model here has one geometry, so a draft half that will not fit while the target's does cannot be
# produced from outside the process: LLAMA_SERVER_DRAFT_RESTORE_TEST is the hook inside seq_restore that says so.
# The wall itself is LLAMA_SERVER_POOL_SELFTEST, which prices the device-less buffer type as a device of a fixed
# size (test_pool_elastic.py documents it); the suspension, the wait and the resume are production code paths.

SELFTEST = "13.0:0"   # a fake device of 13 MiB: A and B together do not fit it, so one of them is suspended

A_GEN = 1200          # A is generating when B asks for the room it is holding
B_TOKENS = 700        # B's prompt, deep enough that A meets the wall while B is still running
B_GEN = 400

DROP_LINE = "keeping the restored target and dropping the draft"
FAIL_LINE = "restore: failed to restore draft KV state"
OFFLOAD_LINE = "offloaded sequence"
# ", giving up" is the end of the retry: the state does not fit an empty pool, so the task is answered with a 500
# and the conversation is dropped. The other line with the same prefix ("no room in the KV pool yet, waiting") is
# the ordinary wait and says nothing about the flag.
GIVE_UP_LINE = "), giving up"
WAIT_LINE = "no room in the KV pool yet, waiting"

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def _mk(log_path: str, drop: bool) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.n_predict = 0          # the preset's 512 is a cap on a request, and A is longer than that
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 0          # nothing to evict into: the wall stays the wall
    sp.no_mmproj = True       # one text model; its projector is not what is under test
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.pool_admit = "quantum"
    sp.slot_quantum = 16
    sp.slot_resume_after = 2000
    sp.pool_resume_draft_drop = drop
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": SELFTEST,
              "LLAMA_SERVER_DRAFT_RESTORE_TEST": "1"}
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


def _complete(sp: ServerProcess, prompt: str, n_predict: int, id_slot: int) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "cache_prompt": False, "id_slot": id_slot}, timeout=300)
    return {"status": r.status_code, "body": r.body}


def _run(log_path: str, drop: bool) -> dict:
    """A generates; B arrives and asks for room, the pool runs out while both are growing, and the ladder suspends
    the generation holding the most cells (measured here: B, at its own 685-token prompt plus what it has decoded).
    When the room appears its restore meets a draft half that will not install. Whether the conversation comes
    back is the flag."""
    sp = _mk(log_path, drop)
    sp.start(timeout_seconds=300)
    try:
        _wait_ready(sp)
        b_prompt = _prompt_of(sp, B_TOKENS)

        a = {}

        def gen_a():
            a.update(_complete(sp, "Once upon a time in a land far away, there lived a brave knight.",
                               A_GEN, 0))

        t = threading.Thread(target=gen_a)
        t.start()
        time.sleep(0.5)   # A is generating when B arrives, so the pool is already committed when B asks for room
        b = _complete(sp, b_prompt, B_GEN, 1)
        t.join(timeout=300)

        text = _log(log_path)
        return {"log": text, "suspended": OFFLOAD_LINE in text,
                "dropped": DROP_LINE in text, "failed": FAIL_LINE in text,
                "gave_up": GIVE_UP_LINE in text, "waited": WAIT_LINE in text,
                "a_status": a.get("status"), "a_n": (a.get("body") or {}).get("timings", {}).get("predicted_n"),
                "a_error": (a.get("body") or {}).get("error"),
                "b_status": b.get("status"),
                "drop": drop}
    finally:
        sp.stop()


def _run_suspended(log_path: str, drop: bool, attempts: int = 4) -> dict:
    """The wall is met between two growing generations, so when it lands depends on the machine: a run that never
    suspended anyone proves nothing and is not a verdict. Retry on a fresh server, and say so if none did."""
    last = {}
    for i in range(attempts):
        path = log_path if i == 0 else f"{log_path}.{i}"
        last = _run(path, drop)
        if last["suspended"]:
            return last
    pytest.fail(f"precondition: no generation was suspended for the room in {attempts} runs; "
                f"a_status {last.get('a_status')} n {last.get('a_n')}, b_status {last.get('b_status')}, "
                f"log at {log_path}")


def test_a_resume_whose_draft_half_will_not_land_keeps_the_conversation(tmp_path):
    r = _run_suspended(str(tmp_path / "drop.log"), drop=True)
    assert r["dropped"], f"the draft half refused and nothing said so: {r['a_status']} {r['a_error']}"
    assert not r["failed"], f"the restore was rolled back although the flag is on: {r}"
    # the conversation, not half of it: the generation that was suspended comes back and answers all its tokens,
    # and no resume is given up on - that is the whole point of keeping the target half
    assert r["a_status"] == 200, f"A did not come back: {r['a_status']} {r['a_error']}"
    assert r["a_n"] == A_GEN, f"A came back short: {r}"
    assert r["b_status"] == 200, f"B did not come back: {r}"
    assert not r["gave_up"], f"a resume was given up on although the flag is on: {r}"


def test_without_the_drop_the_whole_restore_is_rolled_back(tmp_path):
    r = _run_suspended(str(tmp_path / "keep.log"), drop=False)
    assert r["failed"], f"the draft half installed although the hook refused it: {r}"
    assert not r["dropped"], f"the drop ran with the flag off: {r}"
    # half a state is worse than none, which is the old answer: the restore is rolled back, retried once, and the
    # generation is given up on with a 500 - the conversation is lost along with the draft. This is what
    # --pool-resume-draft-drop exists to change; if it stops holding, the flag is not what decides it
    assert r["gave_up"], f"the rollback did not lose the generation, so the flag decided nothing: {r}"
