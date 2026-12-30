import glob
import os
import time

from utils import *

from test_delta_peer import HOLD_TIP, Pool
from test_delta_turns import SYSTEM, error_of, state_of
from test_delta_zero import plain_body, post_body

# [delta-partial] a resolved record names every token of the previous prompt, so a delta never answers 409 gone: the
# deepest state any tier holds is restored and the rest prefilled, which is what the client's full resend would cost.
# [delta-stub] the id's record with its tokens is written at the turn's end, so the id resolves on another box after
# the box that made it dies before any record carried it.

# production: finals are not held for their record, the crash window is open
PROD = {"LLAMA_ARG_DELTA_DURABLE_MS": "0"}

# write-through every 1024 tokens: the one record of a prompt of ~1500 tokens sits at 68% of it, under the 90% floor
# on any chat template (the floor is of the record's own prompt, not of the delta's)
GROUPS = ["--cache-tier-wt-tokens", "1024", "--cache-tier-group-tokens", "256"]
# the next user turn is long enough that the previous prompt is under 90% of the delta's, on any template
LONG_TAIL = "And then? " + "More detail here. " * 60


def make_pool(tmp_path, env: dict | None = None, extra_y: list | None = None) -> Pool:
    return Pool(tmp_path, ["x", "y"], extra={"x": HOLD_TIP + GROUPS, "y": HOLD_TIP + GROUPS + (extra_y or [])},
                env={**PROD, **(env or {})})


def first_turn(pool: Pool):
    # long enough that a mid-prefill write-through record leaves a gap over the 90% floor, on any template
    history = [SYSTEM, {"role": "user", "content": "Tell me about a box that dies. " + "Some context here. " * 220}]
    b1, h1 = plain_body(history)
    r1 = post_body(pool.srv("x"), b1)
    id1 = state_of(r1)["response_id"]
    assert id1
    reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}
    return history, h1, id1, reply1


def kill(srv: ServerProcess) -> None:
    srv.process.kill()
    srv.process.wait()


def stubs(pool: Pool, name: str) -> list:
    return glob.glob(os.path.join(pool.boxes[name]["dir"], "dls-*.bin"))


def test_a_delta_after_its_owner_was_killed_runs_partial_and_answers_like_the_full_request(tmp_path):
    pool = make_pool(tmp_path)
    try:
        history, h1, id1, reply1 = first_turn(pool)
        time.sleep(1.0)     # turn 1's write-through records land; the tip is held
        assert stubs(pool, "x"), "precondition: no stub was written at the turn's end"
        kill(pool.srv("x"))

        tail = [reply1, {"role": "user", "content": LONG_TAIL}]
        b2, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        r2 = post_body(pool.srv("y"), b2)
        st = state_of(r2)
        assert st["hit"] == "partial", st
        assert st["gap"] > 0 and st["depth"] >= 0, st
        # a killed owner is not waited for: its sidecar cannot reach it, so nothing is coming
        assert st["host_ms"] < 10000, st
        log = pool.log("y")
        assert f"[delta-stub] {id1}: resolved from" in log, "the id was not resolved from x's stub"
        assert "hit partial" in log

        # the same conversation sent whole, on the same box: the same greedy answer
        bf, _ = plain_body(history + tail)
        rf = post_body(pool.srv("y"), bf)
        assert rf.status_code == 200, rf.text[:300]
        assert r2.json()["choices"][0]["message"]["content"] == rf.json()["choices"][0]["message"]["content"]
    finally:
        pool.stop()


def test_a_stub_resolves_an_id_whose_box_died_right_after_the_final(tmp_path):
    # the turn's records are delayed past the kill: only the stub and nothing of the state is on x's disk
    pool = make_pool(tmp_path, env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "30000"})
    try:
        history, h1, id1, reply1 = first_turn(pool)
        kill(pool.srv("x"))
        found = stubs(pool, "x")
        assert len(found) == 1, found
        size = os.path.getsize(found[0])
        windows = glob.glob(os.path.join(pool.boxes["x"]["dir"], "dlw-*.json"))
        assert len(windows) == 1, windows

        tail = [reply1, {"role": "user", "content": "Go on."}]
        b2, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        st = state_of(post_body(pool.srv("y"), b2))
        assert st["hit"] == "partial", st
        assert st["response_id"], st
        # wear: the token ids and the record's fields, and the window once
        n_tokens = st["depth"] + st["gap"]
        print(f"stub {size} bytes for a {n_tokens}-token prompt ({size / max(1, n_tokens):.2f} B/token), "
              f"window {os.path.getsize(windows[0])} bytes")
        # a token is 4 bytes in the record and the blob holds the prompt's tokens, not its state (KiB a token)
        assert size < 16 * n_tokens + 8192, size
    finally:
        pool.stop()


def test_the_window_is_written_once_for_turns_that_share_it(tmp_path):
    pool = make_pool(tmp_path)
    try:
        history, h1, id1, reply1 = first_turn(pool)
        tail = [reply1, {"role": "user", "content": "One more."}]
        b2, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        assert state_of(post_body(pool.srv("x"), b2))["response_id"]
        assert len(stubs(pool, "x")) == 2
        assert "(new)" in pool.log("x")
        windows = glob.glob(os.path.join(pool.boxes["x"]["dir"], "dlw-*.json"))
        # the window keeps the system message and the last user turn: a new user turn is a new window
        assert 1 <= len(windows) <= 2, windows
    finally:
        pool.stop()


def test_min_reuse_is_opt_in_and_restores_the_409(tmp_path):
    pool = make_pool(tmp_path, env={"LLAMA_DELTA_MIN_REUSE": "0.9"})
    try:
        history, h1, id1, reply1 = first_turn(pool)
        time.sleep(1.0)
        kill(pool.srv("x"))
        tail = [reply1, {"role": "user", "content": LONG_TAIL}]
        b2, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        assert error_of(post_body(pool.srv("y"), b2))["reason"] == "gone"
    finally:
        pool.stop()


def test_stubs_are_not_listed_to_peers(tmp_path):
    pool = make_pool(tmp_path)
    try:
        first_turn(pool)
        assert stubs(pool, "x")
        side = pool.boxes["x"]["side"]
        import requests
        res = requests.get(side.base + "/cache/v1/list/0", timeout=10)
        assert res.status_code == 200 and "l2p-" in res.text, res.text[:300]
        assert "dls-" not in res.text and "dlw-" not in res.text
        name = os.path.basename(stubs(pool, "x")[0])
        assert requests.get(side.base + "/cache/v1/file/0/" + name, timeout=10).status_code == 200
    finally:
        pool.stop()
