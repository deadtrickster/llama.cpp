import json
import os
import random
import threading
import time

import pytest
import requests
from utils import *

from test_delta_peer import HOLD_TIP, Pool, pool2  # noqa: F401 (pool2 is a fixture)
from test_delta_turns import SYSTEM, TOOLS, Conversation, body_bytes, make_server, state_of

# DELTA_DURABLE_MS sets --delta-durable-ms for the cases that need it (default 30000, the feature they test); 0 runs
# them as production does, where the crash window stays open.
DURABLE = {"LLAMA_ARG_DELTA_DURABLE_MS": os.environ.get("DELTA_DURABLE_MS", "30000")}

# [delta-durable] zero 409s: an id a client holds is always resolvable. The final event that carries the id is sent
# only once the turn's record is on a disk, so a crash before that point leaves the client without an id (its next
# turn is a full request), and a crash after it leaves a record any box can find. A delta on an id whose next turn is
# still running on its owner waits for it instead of answering 409.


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


def ids_in(events: list) -> list:
    return [(e.get("delta_state") or {}).get("response_id") for _, e in events if "delta_state" in e]


def test_a_crash_before_the_record_lands_leaves_the_client_without_an_id(tmp_path):
    """the server is killed after the last token and before the turn's record lands: the client got the content
    and never an id, so no delta can name a state that does not exist"""
    srv = make_server(tmp_path, disk=True, extra_env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "4000", **DURABLE})
    srv.cache_wt_tokens = 32
    srv.cache_group_tokens = 32
    srv.extra_args += HOLD_TIP
    srv.start()
    msgs = [SYSTEM, {"role": "user", "content": "Tell me a long story about a crash."}]
    b, _ = body_bytes(msgs, stream=True)
    events, done = [], threading.Event()
    t = threading.Thread(target=stream_chat, args=(srv, b, events, done))
    t.start()
    try:
        # the content is streamed; the final event is what waits for the record
        deadline = time.time() + 60
        while time.time() < deadline and not done.is_set():
            if events and time.time() - events[-1][0] > 1.5:
                break
            time.sleep(0.05)
        assert events, "precondition: nothing was streamed"
        srv.process.kill()
        srv.process.wait()
    finally:
        done.wait(timeout=30)
        t.join(timeout=30)
        srv.stop()
    got = [i for i in ids_in(events) if i]
    assert not got, f"the client holds {got}, an id whose record never landed"


def test_the_final_waits_for_the_record_and_then_carries_the_id(tmp_path):
    """the same slow disk without the crash: the final arrives once the record landed, with the id, and a delta on
    it after a restart hits the record"""
    srv = make_server(tmp_path, disk=True, extra_env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "1000", **DURABLE})
    srv.cache_wt_tokens = 32
    srv.cache_group_tokens = 32
    srv.extra_args += HOLD_TIP
    srv.start()
    try:
        a = Conversation(srv, "D")
        state_of(a.turn())
        assert a.prev_id, "the final carried no id"
        srv.process.kill()
        srv.process.wait()
        srv.stop()
        srv.start()
        a.add_user("Continue the story.")
        st = state_of(a.turn())
        assert st["hit"] in ("disk", "ram", "seat"), st
    finally:
        srv.stop()


def plain_body(messages: list, **after) -> tuple[bytes, str]:
    """body_bytes without tools: a generation with ignore_eos runs as long as it is asked to"""
    import hashlib
    s = '{"model":"stories","messages":[' + ",".join(json.dumps(m) for m in messages)
    end = len(s)
    tail = {"max_tokens": 8, "temperature": 0.0, **after}
    s += "]," + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in tail.items()) + "}"
    return s.encode(), hashlib.sha256(s.encode()[:end]).hexdigest()


def post_body(server: ServerProcess, b: bytes) -> requests.Response:
    return requests.post(server.make_url("/v1/chat/completions"), data=b, timeout=300,
                         headers={"Content-Type": "application/json"})


def test_a_delta_on_an_id_whose_next_turn_runs_on_its_owner_waits(pool2):
    """x runs the turn that continues X (a long generation). Another branch of X goes to y: y waits for x instead of
    answering 409"""
    pool = pool2(extra={"x": HOLD_TIP, "y": HOLD_TIP}, env={"LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"})
    history = [SYSTEM, {"role": "user", "content": "Tell me a story about a busy owner."}]
    b0, x_hash = plain_body(history)
    r0 = post_body(pool.srv("x"), b0)
    st0 = state_of(r0)
    x_id = st0["response_id"]
    reply = {"role": "assistant", "content": r0.json()["choices"][0]["message"]["content"]}

    b1, _ = plain_body([reply, {"role": "user", "content": "Write a very long continuation."}],
                       previous_response_id=x_id, conversation_hash=x_hash, max_tokens=300, ignore_eos=True)
    r1 = {}
    t1 = threading.Thread(target=lambda: r1.update(res=post_body(pool.srv("x"), b1)))
    t1.start()
    try:
        time.sleep(1.0)   # x is generating the continuation of X: 300 steps of 20 ms
        b2, _ = plain_body([reply, {"role": "user", "content": "A different branch."}],
                           previous_response_id=x_id, conversation_hash=x_hash)
        st = state_of(post_body(pool.srv("y"), b2))
        assert st["reused"] > st["prefilled"], st
    finally:
        t1.join(timeout=300)
    assert r1["res"].status_code == 200, r1["res"].text[:300]


def test_soak_500_random_delta_turns_over_three_boxes(tmp_path):
    """500 delta turns, 24 conversations, 3 boxes behind no router: every turn goes to a random box, half of them
    right after the previous answer on another box. Zero 409s"""
    pool = Pool(tmp_path, ["x", "y", "z"], extra={n: HOLD_TIP for n in ("x", "y", "z")})
    try:
        names = ["x", "y", "z"]
        rng = random.Random(1229)
        convs = [Conversation(pool.srv(rng.choice(names)), f"S{i}") for i in range(24)]
        for c in convs:
            state_of(c.turn())
        lock = threading.Lock()
        counts = {"turns": 0, "409": [], "hits": {}}

        def drive(mine: list, seed: int) -> None:
            r = random.Random(seed)
            while True:
                with lock:
                    if counts["turns"] >= 500:
                        return
                    counts["turns"] += 1
                c = r.choice(mine)
                c.server = pool.srv(r.choice(names))
                c.add_user(f"Turn {len(c.history)}: and then?")
                res = c.turn()
                with lock:
                    if res.status_code == 409:
                        counts["409"].append(res.json()["error"])
                    elif res.status_code == 200:
                        h = res.json()["delta_state"].get("hit")
                        counts["hits"][h] = counts["hits"].get(h, 0) + 1
                if res.status_code != 200:
                    c.turn(delta=False)

        threads = [threading.Thread(target=drive, args=(convs[i::3], i)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=1800)
        print("soak:", counts["turns"], "turns, hits", counts["hits"])
        assert not counts["409"], f"{len(counts['409'])} 409s: {counts['409'][:5]}"
        # and no turn lost its id to a record that did not land in time: every turn after the first is a delta
        assert counts["hits"].get("full", 0) == 0, counts["hits"]
        lost = [n for n in names if "did not reach a disk" in pool.log(n)]
        assert not lost, f"finals sent without their id on {lost}"
    finally:
        pool.stop()


def test_an_owner_down_at_the_turn_end_does_not_lose_the_turn(tmp_path):
    """y continues a conversation x owns, so its records are forwarded to x. x's model server is down (its sidecar
    still serves reads and answers the forward 503). y's seat then goes to another conversation: the turn must be
    written here first, and the next delta on z hits"""
    fallback = ["--cache-tier-peer-fallback"]
    # y writes nothing at the reply end and its RAM tier is smaller than a state, as on the halos: the turn is in its
    # seat only when the seat is wanted, and the save that frees the seat goes to the owner
    pool = Pool(tmp_path, ["x", "y", "z"],
                extra={"x": fallback, "y": fallback + HOLD_TIP + ["--cache-ram", "1"], "z": fallback})
    try:
        a = Conversation(pool.srv("x"), "Owner")
        state_of(a.turn())
        a.add_user("Continue the story.")
        state_of(a.turn())
        time.sleep(2)   # x's reply-end record lands
        pool.srv("x").stop()

        a.server = pool.srv("y")
        a.add_user("And then?")
        res = a.turn()
        if res.status_code == 409:
            res = a.turn(delta=False)
        st = state_of(res)
        assert st["reused"] > 0, f"precondition: y did not restore from x's sidecar: {st}"

        b = Conversation(pool.srv("y"), "Other")
        state_of(b.turn())

        a.server = pool.srv("z")
        a.add_user("What happened next?")
        st = state_of(a.turn())
        assert st["reused"] > st["prefilled"], st
    finally:
        pool.stop()


def test_a_delta_sent_the_instant_the_answer_ends_hits_on_any_box(tmp_path):
    """y continues a conversation x owns. Another conversation waits for y's only seat, so the seat goes the moment
    the answer ends and the state leaves as a forward to x. The client's next delta goes out the instant the answer
    is in its hands: on another box first, then on y itself"""
    pool = Pool(tmp_path, ["x", "y", "z"], extra={"y": HOLD_TIP + ["--cache-ram", "1"]},
                env={"LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"})
    try:
        a = Conversation(pool.srv("x"), "Instant")
        state_of(a.turn())
        a.add_user("Continue the story.")
        state_of(a.turn())
        time.sleep(2)   # x's reply-end record lands: y restores from it and forwards to x

        a.server = pool.srv("y")
        a.add_user("And then?")
        b = Conversation(pool.srv("y"), "Waiting")
        tb = threading.Thread(target=lambda: state_of(b.turn()))
        res = {}
        ta = threading.Thread(target=lambda: res.update(r=a.turn()))
        ta.start()
        time.sleep(0.05)
        tb.start()      # queued behind a: it takes the seat when a's answer ends
        ta.join(timeout=120)
        r = res["r"]
        if r.status_code == 409:
            r = a.turn(delta=False)
        state_of(r)

        a.server = pool.srv("z")
        a.add_user("Instantly, on z.")
        st = state_of(a.turn())
        assert st["reused"] > st["prefilled"], st

        a.server = pool.srv("y")
        a.add_user("Instantly, back on y.")
        st = state_of(a.turn())
        assert st["reused"] > st["prefilled"], st
        tb.join(timeout=120)
    finally:
        pool.stop()


def test_a_retry_of_the_previous_turn_resolves_after_the_next_turn_superseded_it(tmp_path):
    """turn 2 continued turn 1's id on x and its record superseded turn 1's. A client retry of turn 2 names turn 1's
    id again, after x's seat went to another conversation, and arrives on y: turn 2's record carries the id it
    continued, so the retry resolves"""
    pool = Pool(tmp_path, ["x", "y"], extra={"x": ["--cache-ram", "1"], "y": []})
    try:
        a = Conversation(pool.srv("x"), "Retry")
        state_of(a.turn())
        id1, hash1, sent1 = a.prev_id, a.prev_hash, a.sent
        a.add_user("Continue the story.")
        state_of(a.turn())
        b = Conversation(pool.srv("x"), "Other")
        state_of(b.turn())          # x's seat goes to another conversation: turn 2 lives in its record only
        time.sleep(1)

        # the retry: the same tail as turn 2, on turn 1's id
        tail = a.history[sent1:sent1 + 2]
        body, _ = body_bytes(tail, previous_response_id=id1, conversation_hash=hash1)
        st = state_of(requests.post(pool.srv("y").make_url("/v1/chat/completions"), data=body, timeout=300,
                                    headers={"Content-Type": "application/json"}))
        assert st["reused"] > st["prefilled"], st
    finally:
        pool.stop()


def test_a_retry_after_an_answer_cut_by_a_dying_server_hits_elsewhere(tmp_path):
    """x dies in the middle of turn 3's answer: the client never got turn 3's id, so its retry names turn 2's, and it
    goes to y at once. Turn 2's id was handed out only with its record on x's disk, which x's sidecar still serves"""
    pool = Pool(tmp_path, ["x", "y"], extra={"x": HOLD_TIP, "y": HOLD_TIP},
                env={"LLAMA_SERVER_TEST_STEP_DELAY_US": "20000", **DURABLE})
    try:
        history = [SYSTEM, {"role": "user", "content": "Tell me a story about a server that stops."}]
        b1, h1 = plain_body(history)
        r1 = post_body(pool.srv("x"), b1)
        id1 = state_of(r1)["response_id"]
        reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}

        tail = [reply1, {"role": "user", "content": "Go on, at length."}]
        b3, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1, max_tokens=300, ignore_eos=True,
                           stream=True)
        events, done = [], threading.Event()
        t = threading.Thread(target=stream_chat, args=(pool.srv("x"), b3, events, done))
        t.start()
        deadline = time.time() + 60
        while time.time() < deadline and len(events) < 5:
            time.sleep(0.02)
        assert len(events) >= 5, "precondition: the answer never started streaming"
        pool.srv("x").process.kill()
        pool.srv("x").process.wait()
        done.wait(timeout=30)
        assert not [i for i in ids_in(events) if i], "precondition: the cut answer handed out an id"

        # the retry names the last complete turn's id
        b3r, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        st = state_of(post_body(pool.srv("y"), b3r))
        assert st["reused"] > st["prefilled"], st
    finally:
        pool.stop()


def test_a_retry_after_an_answer_cut_by_a_graceful_stop_hits_elsewhere(tmp_path):
    """production's setting (--delta-durable-ms 0): x is stopped in the middle of turn 2's answer. Its shutdown flush
    writes the seat, which still carries turn 1's id, and the retry on y names that id"""
    pool = Pool(tmp_path, ["x", "y"], extra={"x": HOLD_TIP, "y": HOLD_TIP},
                env={"LLAMA_SERVER_TEST_STEP_DELAY_US": "20000", "LLAMA_ARG_DELTA_DURABLE_MS": "0"})
    try:
        history = [SYSTEM, {"role": "user", "content": "Tell me a story about a server that stops."}]
        b1, h1 = plain_body(history)
        r1 = post_body(pool.srv("x"), b1)
        id1 = state_of(r1)["response_id"]
        reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}

        tail = [reply1, {"role": "user", "content": "Go on, at length."}]
        b2, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1, max_tokens=300, ignore_eos=True,
                           stream=True)
        events, done = [], threading.Event()
        t = threading.Thread(target=stream_chat, args=(pool.srv("x"), b2, events, done))
        t.start()
        deadline = time.time() + 60
        while time.time() < deadline and len(events) < 5:
            time.sleep(0.02)
        assert len(events) >= 5, "precondition: the answer never started streaming"
        stopper = threading.Thread(target=pool.srv("x").stop)
        stopper.start()
        done.wait(timeout=60)
        assert not [i for i in ids_in(events) if i], "precondition: the cut answer handed out an id"

        # the retry goes out as soon as the stream broke, while x may still be flushing
        b2r, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        st = state_of(post_body(pool.srv("y"), b2r))
        assert st["reused"] > st["prefilled"], st
        # a stopping owner is waited for: its flush lands the whole state, not a stub and a gap
        assert st["hit"] != "partial", st
        stopper.join(timeout=120)
    finally:
        pool.stop()


def test_a_record_written_mid_turn_from_a_restored_seat_carries_the_id(tmp_path):
    """turn 1 is restored from disk after a restart, turn 2 continues it and writes records while it prefills, and
    the server dies before turn 2 ends. The client retries turn 2 on turn 1's id: the records turn 2 left must carry
    that id (the seat's record came from disk and is resolved before it is written again), or the one they superseded
    must still be there"""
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
        srv.process.kill()
        srv.process.wait()
        done.wait(timeout=30)
        srv.stop()

        srv.start()
        b2r, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        st = state_of(post_body(srv, b2r))
        assert st["reused"] > 0, st
    finally:
        srv.stop()


def test_a_delta_turn_on_a_stopping_server_is_503_and_hits_elsewhere(pool2):
    """x has begun to stop (its shutdown flush is slow) when a delta turn arrives there: the answer is 503 shutting
    down, which the router resends as it is, never 409. The same delta on y hits once x's flush has landed"""
    pool = pool2(extra={"x": HOLD_TIP, "y": HOLD_TIP},
                 env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "1500", "LLAMA_ARG_DELTA_DURABLE_MS": "0"})
    history = [SYSTEM, {"role": "user", "content": "Tell me a story about a stop."}]
    b1, h1 = plain_body(history)
    r1 = post_body(pool.srv("x"), b1)
    id1 = state_of(r1)["response_id"]
    reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}
    b2, _ = plain_body([reply1, {"role": "user", "content": "And then?"}], previous_response_id=id1,
                       conversation_hash=h1)

    pool.srv("x").process.terminate()   # SIGTERM: the stop begins, the flush runs behind it
    got = None
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            r = post_body(pool.srv("x"), b2)
        except requests.RequestException:
            break       # x is gone
        got = r
        if r.status_code != 200:
            break
        time.sleep(0.05)
    assert got is None or got.status_code != 409, f"a stopping server answered 409: {got.text[:300]}"
    if got is not None and got.status_code != 200:
        # the stop refused the turn, or it reached the queue just as the flag went up and the probe was not answered
        assert got.status_code == 503 and ("shutting down" in got.text or "not answered" in got.text), got.text[:300]

    # the resend on y is a delta hit, not a 409; how deep it resumes depends on which of x's records landed first
    st = state_of(post_body(pool.srv("y"), b2))
    assert st["reused"] > 0, st
