import glob
import os
import time

from utils import *

from test_delta_turns import SYSTEM, body_bytes, error_of, make_server, post, state_of

# [delta-partial] a resolved record names every token of the previous prompt, so a delta never answers 409 gone: the
# deepest state any tier holds is restored and the rest prefilled, which is what the client's full resend would cost.
# [delta-stub] the id's record with its tokens is written at the turn's end, so the id resolves after a crash or a
# restart that no record of the turn survived.

# the reply-end record is not written: the state that answered is in the seat only
HOLD_TIP = ["--cache-tier-hold-tip"]
# write-through every 1024 tokens: the one record of a prompt of ~1500 tokens sits at 68% of it, under the 90% floor
# on any chat template (the floor is of the record's own prompt, not of the delta's)
GROUPS = ["--cache-tier-wt-tokens", "1024", "--cache-tier-group-tokens", "256"]
# the next user turn is long enough that the previous prompt is under 90% of the delta's, on any template
LONG_TAIL = "And then? " + "More detail here. " * 60


def make_disk_server(tmp_path, env: dict | None = None, extra: list | None = None) -> ServerProcess:
    srv = make_server(tmp_path, disk=True, disk_mib=8192, extra_env=env)
    srv.cache_wt_tokens = 1024
    srv.cache_group_tokens = 256
    srv.extra_args += HOLD_TIP + GROUPS + (extra or [])
    return srv


def first_turn(server: ServerProcess, session: str | None = None):
    # long enough that a mid-prefill write-through record leaves a gap over the 90% floor, on any template
    history = [SYSTEM, {"role": "user", "content": "Tell me about a box that dies. " + "Some context here. " * 220}]
    headers = {"X-Session-Id": session} if session else None
    b1, h1 = body_bytes(history)
    r1 = post(server, b1, headers)
    id1 = state_of(r1)["response_id"]
    assert id1
    reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}
    return history, reply1, id1, h1


def kill(srv: ServerProcess) -> None:
    srv.process.kill()
    srv.process.wait()


def stubs(server: ServerProcess) -> list:
    return glob.glob(os.path.join(server.slot_save_path, "dls-*.bin"))


def windows(server: ServerProcess) -> list:
    return glob.glob(os.path.join(server.slot_save_path, "dlw-*.json"))


def test_a_delta_after_its_owner_was_killed_runs_partial_and_answers_like_the_full_request(tmp_path):
    server = make_disk_server(tmp_path)
    server.start()
    try:
        history, reply1, id1, h1 = first_turn(server)
        time.sleep(1.0)     # turn 1's write-through records land; the tip is held
        assert stubs(server), "precondition: no stub was written at the turn's end"
        kill(server)
    finally:
        server.stop()
    server.start()
    try:
        tail = [reply1, {"role": "user", "content": LONG_TAIL}]
        b2, _ = body_bytes(tail, None, previous_response_id=id1, conversation_hash=h1)
        r2 = post(server, b2)
        st = state_of(r2)
        assert st["hit"] == "partial", st
        assert st["gap"] > 0 and st["depth"] >= 0, st
        with open(server.log_path, errors="replace") as f:
            log = f.read()
        assert f"[delta-stub] {id1}: resolved from" in log, "the id was not resolved from its stub"

        # the same conversation sent whole, on a fresh server: the same greedy answer
        ref = make_server(tmp_path / "ref")
        ref.start()
        try:
            rf = post(ref, body_bytes(history + tail)[0])
        finally:
            ref.stop()
        assert rf.status_code == 200, rf.text[:300]
        assert r2.json()["choices"][0]["message"]["content"] == rf.json()["choices"][0]["message"]["content"]
    finally:
        server.stop()


def test_a_stub_resolves_an_id_whose_server_died_right_after_the_final(tmp_path):
    # the turn's records are delayed past the kill: only the stub and nothing of the state is on disk
    server = make_disk_server(tmp_path, env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "30000"})
    server.start()
    try:
        history, reply1, id1, h1 = first_turn(server)
        kill(server)
        found = stubs(server)
        assert len(found) == 1, found
        assert len(windows(server)) == 1
    finally:
        server.stop()
    server.start()
    try:
        tail = [reply1, {"role": "user", "content": "Go on."}]
        b2, _ = body_bytes(tail, None, previous_response_id=id1, conversation_hash=h1)
        st = state_of(post(server, b2))
        assert st["hit"] == "partial", st
        assert st["response_id"], st
        n_tokens = st["depth"] + st["gap"]
        size = os.path.getsize(found[0])
        print(f"stub {size} bytes for a {n_tokens}-token prompt ({size / max(1, n_tokens):.2f} B/token)")
        # a token is 4 bytes in the record and the blob holds the prompt's tokens, not its state (KiB a token)
        assert size < 16 * n_tokens + 8192, size
    finally:
        server.stop()


def test_the_window_is_written_once_for_turns_that_share_it(tmp_path):
    server = make_disk_server(tmp_path)
    server.start()
    try:
        history, reply1, id1, h1 = first_turn(server)
        b2, _ = body_bytes([reply1, {"role": "user", "content": "One more."}], None, previous_response_id=id1,
                           conversation_hash=h1)
        assert state_of(post(server, b2))["response_id"]
        assert len(stubs(server)) == 2
        # the window keeps the system message and the last user turn: a new user turn is a new window
        assert 1 <= len(windows(server)) <= 2
    finally:
        server.stop()


def test_min_reuse_is_opt_in_and_restores_the_409(tmp_path):
    server = make_disk_server(tmp_path, env={"LLAMA_DELTA_MIN_REUSE": "0.9"})
    server.start()
    try:
        history, reply1, id1, h1 = first_turn(server)
        time.sleep(1.0)
        kill(server)
    finally:
        server.stop()
    server.start()
    try:
        b2, _ = body_bytes([reply1, {"role": "user", "content": LONG_TAIL}], None, previous_response_id=id1,
                           conversation_hash=h1)
        assert error_of(post(server, b2))["reason"] == "gone"
    finally:
        server.stop()


def test_a_released_session_drops_its_stubs(tmp_path):
    server = make_disk_server(tmp_path)
    server.start()
    try:
        _, reply1, id1, h1 = first_turn(server, session="s-drop")
        assert stubs(server), "precondition: no stub was written"
        res = server.make_request("DELETE", "/v1/sessions/s-drop")
        assert res.status_code == 200, res.body
        assert not stubs(server), "the released session's stub is still there"
        # the id went with its session: a delta on it is a 409, never a partial run from the stub
        b2, _ = body_bytes([reply1, {"role": "user", "content": "Go on."}], None, previous_response_id=id1,
                           conversation_hash=h1)
        assert error_of(post(server, b2))["reason"] == "unknown_id"
    finally:
        server.stop()
