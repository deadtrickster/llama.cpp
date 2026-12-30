import json
import os
import time

import pytest

from test_delta_turns import Conversation, body_bytes, post, state_of
from test_delta_peer import Pool


def takeover_replay(server, body: bytes, owner: str, n_predict: int = 1):
    """the router's takeover request: the conversation's last body, cut to a token, with owner and takeover"""
    v = json.loads(body)
    v["max_tokens"] = n_predict
    v["n_predict"] = n_predict
    v["stream"] = False
    v.pop("stream_options", None)
    return post(server, json.dumps(v).encode(),
                headers={"X-Cache-Owner": owner, "X-Cache-Takeover": "1"})


def stubs_of(box: dict, response_id: str) -> list[str]:
    return [os.path.join(box["dir"], f) for f in os.listdir(box["dir"])
            if f.startswith("dls-") and f.endswith("-" + response_id + ".bin")]


def records_of(box: dict) -> list[str]:
    return [f for f in os.listdir(box["dir"]) if f.startswith("l2p-") and f.endswith(".spill")]


def newest_record_tokens(box: dict) -> int:
    return max([int(f.split("-")[-2]) for f in records_of(box)] or [0])


def wait_for_new_record(box: dict, before: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and newest_record_tokens(box) <= before:
        time.sleep(0.05)
    assert newest_record_tokens(box) > before, "no record past the conversation's state landed on disk"


def test_a_delta_id_survives_a_takeover_and_release(tmp_path):
    # the third box does not wait the 10 minutes a production peer wait allows: the id is either resolvable or gone
    pool = Pool(tmp_path, ["x", "y", "z"], extra={"z": ["--delta-peer-wait-ms", "3000"]})
    try:
        x, y = pool.boxes["x"], pool.boxes["y"]
        a = Conversation(pool.srv("x"), "T")
        st1 = state_of(a.turn())
        id1 = st1["response_id"]
        assert id1
        h1 = a.prev_hash

        # turn 2 on x: a delta turn naming id1, its last request body is what a takeover replays
        before = newest_record_tokens(x)
        a.add_user("Continue the story.")
        tail2 = a.history[a.sent:]
        b2, h2 = body_bytes(tail2, None, previous_response_id=id1, conversation_hash=h1)
        r2 = post(pool.srv("x"), b2)
        assert r2.status_code == 200, r2.text[:500]
        id2 = r2.json()["delta_state"]["response_id"]
        assert id2
        # the reply-end record of turn 2 must be on disk before the takeover lists this box
        wait_for_new_record(x, before)

        recs = sorted(f for f in os.listdir(x["dir"]) if f.startswith("l2p-"))
        assert recs, os.listdir(x["dir"])

        # the bounded stub store dropped the reply-end stub of this id (or never wrote it): the released record's
        # header is the only place the id is still named
        for f in stubs_of(x, id2):
            os.remove(f)
        assert not stubs_of(x, id2)

        # takeover by y, replaying the turn-2 body; x hands its record over and drops it
        res = takeover_replay(pool.srv("y"), b2, x["side"].base, n_predict=1)
        assert res.status_code == 200, res.text[:500]
        deadline = time.time() + 20
        while time.time() < deadline and "released" not in pool.log("x"):
            time.sleep(0.2)
        assert "released" in pool.log("x"), pool.log("x")[-2000:]

        # the client's next turn names the response x made before the takeover; it lands on a third box
        a.add_user("And then?")
        tail3 = a.history[a.sent:]       # the assistant reply of turn 2 and the new user message
        b3, _ = body_bytes(tail3, None, previous_response_id=id2, conversation_hash=h2)
        res = post(pool.srv("z"), b3)
        if res.status_code != 200:
            pytest.fail(f"{res.status_code} after takeover: {res.text[:800]}\n"
                        f"x log tail:\n{pool.log('x')[-4000:]}\n\ny log tail:\n{pool.log('y')[-4000:]}\n\n"
                        f"z log tail:\n{pool.log('z')[-4000:]}")
        st3 = res.json()["delta_state"]
        assert st3["hit"] != "gone", st3
        assert st3["reused"] > st3["prefilled"], st3
    finally:
        pool.stop()


def test_the_old_owner_still_answers_the_released_id(tmp_path):
    pool = Pool(tmp_path, ["x", "y"])
    try:
        x = pool.boxes["x"]
        a = Conversation(pool.srv("x"), "R")
        st1 = state_of(a.turn())
        id1 = st1["response_id"]
        assert id1
        h1 = a.prev_hash

        before = newest_record_tokens(x)
        a.add_user("Continue the story.")
        tail2 = a.history[a.sent:]
        b2, h2 = body_bytes(tail2, None, previous_response_id=id1, conversation_hash=h1)
        r2 = post(pool.srv("x"), b2)
        assert r2.status_code == 200, r2.text[:500]
        id2 = r2.json()["delta_state"]["response_id"]
        assert id2
        wait_for_new_record(x, before)
        for f in stubs_of(x, id2):
            os.remove(f)

        res = takeover_replay(pool.srv("y"), b2, x["side"].base, n_predict=1)
        assert res.status_code == 200, res.text[:500]
        deadline = time.time() + 20
        while time.time() < deadline and "released" not in pool.log("x"):
            time.sleep(0.2)
        assert "released" in pool.log("x"), pool.log("x")[-2000:]

        # the turn comes back to the old owner before the new owner's record is listed here
        a.add_user("And then?")
        tail3 = a.history[a.sent:]
        b3, _ = body_bytes(tail3, None, previous_response_id=id2, conversation_hash=h2)
        res = post(pool.srv("x"), b3)
        if res.status_code != 200:
            pytest.fail(f"{res.status_code} on the old owner: {res.text[:800]}\n"
                        f"x log tail:\n{pool.log('x')[-4000:]}\n\ny log tail:\n{pool.log('y')[-4000:]}")
        st3 = res.json()["delta_state"]
        assert st3["hit"] != "gone", st3
    finally:
        pool.stop()
