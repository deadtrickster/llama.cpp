import json
import os
import random
import threading
import time

import requests
from utils import *

from test_delta_peer import HOLD_TIP, Pool
from test_delta_turns import Conversation, body_bytes, post, reply_of, state_of

# [delta-409] zero 409s while boxes die, stop and restart under the conversations, and while the router's takeover
# sends a re-serialized copy of a turn to another box. Production's setting: finals are not held for their record.
PROD = {"LLAMA_ARG_DELTA_DURABLE_MS": "0"}
NAMES = ["x", "y", "z"]


class Client(Conversation):
    """a Conversation that keeps the bytes of its last request, which a takeover re-sends"""

    def turn(self, delta: bool = True, extra: dict | None = None) -> requests.Response:
        if delta and self.prev_id is not None:
            b, h = body_bytes(self.history[self.sent:], extra, previous_response_id=self.prev_id,
                              conversation_hash=self.prev_hash)
        else:
            b, h = body_bytes(self.history, extra)
        res = post(self.server, b, self.headers)
        self.last = res
        if res.status_code == 200:
            body = res.json()
            st = body.get("delta_state") or {}
            self.prev_id = st.get("response_id")
            self.prev_hash = h
            self.sent = len(self.history)
            self.history.append(reply_of(body))
            self.last_body = b
        return res


def takeover_body(b: bytes) -> bytes:
    """what the router's take_over sends: the last prompt re-serialized with sorted keys, as a one-token request"""
    v = json.loads(b)
    v.update({"max_tokens": 1, "n_predict": 1, "stream": False})
    v.pop("stream_options", None)
    return json.dumps(v, sort_keys=True, separators=(",", ":")).encode()


class Boxes:
    def __init__(self, pool: Pool):
        self.pool = pool
        self.up = {n: True for n in NAMES}
        self.lock = threading.Lock()

    def pick(self, r: random.Random, avoid: str | None = None) -> str | None:
        with self.lock:
            ups = [n for n in NAMES if self.up[n] and n != avoid]
        return r.choice(ups) if ups else None

    def down(self, name: str) -> None:
        with self.lock:
            self.up[name] = False

    def back(self, name: str) -> None:
        with self.lock:
            self.up[name] = True


def test_all_owners_stop_gracefully_together_and_every_delta_hits(tmp_path):
    """every box restarts at once (a fleet-wide deploy): each stop flushes its seats, and the next delta of every
    conversation, on any box, continues without a 409"""
    pool = Pool(tmp_path, NAMES, extra={n: HOLD_TIP for n in NAMES}, env=PROD)
    try:
        rng = random.Random(1230)
        convs = [Client(pool.srv(NAMES[i % 3]), f"G{i}") for i in range(6)]
        for c in convs:
            state_of(c.turn())
            c.add_user("And then?")
            state_of(c.turn())
        stoppers = [threading.Thread(target=pool.srv(n).stop) for n in NAMES]
        for t in stoppers:
            t.start()
        for t in stoppers:
            t.join(timeout=120)
        for n in NAMES:
            pool.srv(n).start()
        hits = []
        for c in convs:
            c.server = pool.srv(rng.choice(NAMES))
            c.add_user("Still there?")
            res = c.turn()
            assert res.status_code == 200, f"{res.status_code}: {res.text[:400]}"
            hits.append(res.json()["delta_state"]["hit"])
        print("after a fleet restart:", hits)
    finally:
        pool.stop()


def test_chaos_soak_500_turns_with_kills_restarts_and_takeovers(tmp_path):
    """500 delta turns, 24 conversations, 3 boxes. Meanwhile one box at a time is SIGKILLed or stopped gracefully and
    started again, and a seventh of the turns are followed by a router-style takeover on another box. A request that
    finds its box down goes to another one, as the router does. Zero 409s, on the turns and on the takeovers"""
    pool = Pool(tmp_path, NAMES, extra={n: HOLD_TIP for n in NAMES}, env=PROD)
    boxes = Boxes(pool)
    stop = threading.Event()
    counts = {"turns": 0, "409": [], "takeover_409": [], "hits": {}, "kills": 0, "restarts": 0, "retries": 0,
              "takeovers": 0}
    lock = threading.Lock()
    try:
        rng = random.Random(1230)
        convs = [Client(pool.srv(NAMES[i % 3]), f"C{i}") for i in range(24)]
        for c in convs:
            state_of(c.turn())

        def chaos() -> None:
            r = random.Random(7)
            while not stop.wait(r.uniform(0.5, 1.5)):
                name = boxes.pick(r)
                if name is None:
                    continue
                srv = pool.srv(name)
                boxes.down(name)
                if r.random() < 0.5:
                    srv.process.kill()
                    srv.process.wait()
                    srv.stop()
                    with lock:
                        counts["kills"] += 1
                else:
                    srv.stop()
                    with lock:
                        counts["restarts"] += 1
                # the next start truncates the log: keep this life's
                if srv.log_path and os.path.exists(srv.log_path):
                    os.rename(srv.log_path, f"{srv.log_path}.{time.time():.3f}")
                time.sleep(r.uniform(0.2, 1.0))
                srv.start()
                boxes.back(name)

        def send(c: Client, r: random.Random, fn) -> requests.Response | None:
            avoid = None
            for _ in range(20):
                name = boxes.pick(r, avoid)
                if name is None:
                    time.sleep(0.5)
                    continue
                c.server = pool.srv(name)
                c.box = name
                try:
                    res = fn()
                except requests.RequestException:
                    res = None
                if res is not None and res.status_code not in (500, 502, 503):
                    return res
                with lock:
                    counts["retries"] += 1
                avoid = name
                time.sleep(0.2)
            return None

        def drive(mine: list, seed: int) -> None:
            r = random.Random(seed)
            while True:
                with lock:
                    if counts["turns"] >= 500:
                        return
                    counts["turns"] += 1
                c = r.choice(mine)
                c.add_user(f"Turn {len(c.history)}: and then?")
                res = send(c, r, lambda: c.turn())
                if res is None:
                    raise AssertionError("no box answered a turn in 20 tries")
                with lock:
                    if res.status_code == 409:
                        counts["409"].append(res.json()["error"])
                    elif res.status_code == 200:
                        h = res.json()["delta_state"].get("hit")
                        counts["hits"][h] = counts["hits"].get(h, 0) + 1
                if res.status_code != 200:
                    send(c, r, lambda: c.turn(delta=False))
                    continue
                if r.random() < 1 / 7 and getattr(c, "last_body", None):
                    tb = takeover_body(c.last_body)
                    to = boxes.pick(r, getattr(c, "box", None))
                    if to is not None:
                        try:
                            tres = requests.post(pool.srv(to).make_url("/v1/chat/completions"), data=tb, timeout=600,
                                                 headers={"Content-Type": "application/json"})
                        except requests.RequestException:
                            tres = None
                        with lock:
                            counts["takeovers"] += 1
                            if tres is not None and tres.status_code == 409:
                                counts["takeover_409"].append(tres.json()["error"])

        chaos_t = threading.Thread(target=chaos)
        chaos_t.start()
        threads = [threading.Thread(target=drive, args=(convs[i::3], i)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3600)
        stop.set()
        chaos_t.join(timeout=120)
        print("chaos soak:", json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in counts.items()}))
        for e in (counts["409"] + counts["takeover_409"])[:10]:
            print("409:", e.get("reason"), e.get("message", "")[:200])
        assert counts["kills"] >= 3 and counts["restarts"] >= 3, f"precondition: too little chaos {counts}"
        assert not counts["409"], f"{len(counts['409'])} 409s on turns: {counts['409'][:3]}"
        assert not counts["takeover_409"], f"{len(counts['takeover_409'])} 409s on takeovers: {counts['takeover_409'][:3]}"
    finally:
        stop.set()
        pool.stop()
