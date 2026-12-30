import hashlib
import json
import threading
import time

import requests
from utils import *

from test_delta_turns import SYSTEM, make_server, state_of

# [delta] zero 409s on one server: a restart, a kill or a stop in the middle of a conversation leaves every id a
# client holds resolvable, or answers 503 where a 409 would make the client resend the whole conversation.


def plain_body(messages: list, **after) -> tuple[bytes, str]:
    """a byte-stable body without tools; returns the bytes and the hash a delta on it sends"""
    s = '{"model":"stories","messages":[' + ",".join(json.dumps(m) for m in messages)
    end = len(s)
    tail = {"max_tokens": 8, "temperature": 0.0, **after}
    s += "]," + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in tail.items()) + "}"
    return s.encode(), hashlib.sha256(s.encode()[:end]).hexdigest()


def post_body(server: ServerProcess, b: bytes) -> requests.Response:
    return requests.post(server.make_url("/v1/chat/completions"), data=b, timeout=300,
                         headers={"Content-Type": "application/json"})


def ids_in(events: list) -> list:
    return [(e.get("delta_state") or {}).get("response_id") for _, e in events if "delta_state" in e]


def stream_chat(server: ServerProcess, b: bytes, events: list, done: threading.Event) -> None:
    try:
        with requests.post(server.make_url("/v1/chat/completions"), data=b, stream=True, timeout=120,
                           headers={"Content-Type": "application/json"}) as res:
            for line in res.iter_lines():
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    events.append((time.time(), json.loads(line[6:])))
    except (requests.RequestException, ValueError):
        pass
    finally:
        done.set()


def kill(srv: ServerProcess) -> None:
    srv.process.kill()
    srv.process.wait()


def test_a_delta_turn_on_a_stopping_server_is_503_not_409(tmp_path):
    """a delta turn reaches the server after SIGTERM, while its shutdown flush is still writing: the answer is a 503
    (or nothing), never a 409 that makes the client resend the whole conversation. After the stop the id resolves
    from the record the flush wrote"""
    server = make_server(tmp_path, disk=True, extra_env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "1500"})
    server.start()
    try:
        history = [SYSTEM, {"role": "user", "content": "Tell me a story about a server that stops."}]
        b1, h1 = plain_body(history)
        r1 = post_body(server, b1)
        id1 = state_of(r1)["response_id"]
        reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}
        b2, _ = plain_body([reply1, {"role": "user", "content": "And then?"}], previous_response_id=id1,
                           conversation_hash=h1)

        server.process.terminate()   # SIGTERM: the stop begins, the flush runs behind it
        got = None
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                r = post_body(server, b2)
            except requests.RequestException:
                break       # the server is gone
            got = r
            if r.status_code != 200:
                break
            time.sleep(0.05)
        assert got is None or got.status_code != 409, f"a stopping server answered 409: {got.text[:300]}"
        if got is not None and got.status_code != 200:
            # the stop refused the turn, or it reached the queue just as the flag went up and the probe was not answered
            assert got.status_code == 503 and ("shutting down" in got.text or "not answered" in got.text), got.text[:300]
        # the flush behind the stop lands before anything reads the directory again (a second signal would cut it)
        server.process.wait(timeout=120)
    finally:
        server.stop()
    server.start()
    try:
        st = state_of(post_body(server, b2))
        assert st["reused"] > 0, st
        # a graceful stop writes the whole state: the resend is a hit, not a stub and a gap
        assert st["hit"] != "partial", st
    finally:
        server.stop()


def test_a_record_written_mid_turn_from_a_restored_seat_carries_the_id(tmp_path):
    """turn 1 is restored from disk after a restart, turn 2 continues it and writes records while it prefills, and
    the server dies before turn 2 ends. The client retries turn 2 on turn 1's id: the records turn 2 left carry
    that id, or the one they superseded is still there"""
    srv = make_server(tmp_path, disk=True, extra_env={"LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"})
    srv.cache_wt_tokens = 32
    srv.cache_group_tokens = 32
    srv.start()
    try:
        history = [SYSTEM, {"role": "user", "content": "Tell me a story about a restart."}]
        b1, h1 = plain_body(history)
        r1 = post_body(srv, b1)
        id1 = state_of(r1)["response_id"]
        reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}
        srv.stop()          # graceful: turn 1 is on disk
        srv.start()

        tail = [reply1, {"role": "user", "content": "A long note. " + "The quick brown fox jumps over the lazy dog. " * 40}]
        b2, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1, max_tokens=300, ignore_eos=True,
                           stream=True)
        events, done = [], threading.Event()
        t = threading.Thread(target=stream_chat, args=(srv, b2, events, done))
        t.start()
        deadline = time.time() + 60
        while time.time() < deadline and len(events) < 5:
            time.sleep(0.02)
        assert len(events) >= 5, "precondition: turn 2 never started streaming"
        time.sleep(0.5)     # its write-through records land
        kill(srv)
        done.wait(timeout=30)
    finally:
        srv.stop()

    srv.start()
    try:
        b2r, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        st = state_of(post_body(srv, b2r))
        assert st["reused"] > 0, st
    finally:
        srv.stop()
