import glob
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from utils import *

from test_delta_turns import Conversation, body_bytes, error_of, make_server, state_of

# [delta-peer] a delta id is resolvable across the pool. The router moves a conversation about a second after its
# answer ends, before its state reaches the box it moved to (A), or sends the next turn back to a box that holds an
# older state (B). The box that gets the delta asks its peers, the one holding the id writes it, and the request
# waits for the record instead of answering 409. Every box runs as production does: llama-server writes, its sidecar
# (llama-cache-serve) serves the directory and forwards the write routes, and a conversation restored from a peer
# keeps that peer as its writer (--cache-tier-peer-forward).


def sidecar_bin() -> str:
    path = os.environ.get("LLAMA_CACHE_SERVE_BIN_PATH")
    if path:
        return path
    server = os.environ.get("LLAMA_SERVER_BIN_PATH")
    if server:
        return os.path.join(os.path.dirname(server), "llama-cache-serve")
    return "../../../build/bin/llama-cache-serve"


class Sidecar:
    def __init__(self, cache_dir, log: str, forward_port: int):
        self.bin = sidecar_bin()
        if not os.path.exists(self.bin):
            pytest.skip(f"llama-cache-serve is not built: {self.bin}")
        # one directory, or several in the server's own order (d0 is the first)
        self.cache_dirs = [cache_dir] if isinstance(cache_dir, str) else list(cache_dir)
        self.log_path = log
        self.forward = f"http://127.0.0.1:{forward_port}"
        self.port = 0
        self.base = ""
        self.proc = None
        self.log = None

    def start(self) -> "Sidecar":
        for _ in range(20):
            self.port = claim_port()
            self.base = f"http://127.0.0.1:{self.port}"
            self.log = open(self.log_path, "w")
            dirs = [a for d in self.cache_dirs for a in ("--dir", d)]
            self.proc = subprocess.Popen([self.bin, *dirs, "--listen", f"127.0.0.1:{self.port}",
                                          "--forward", self.forward], stdout=self.log, stderr=self.log)
            deadline = time.time() + 20
            while time.time() < deadline and self.proc.poll() is None:
                try:
                    if requests.get(self.base + "/cache/v1/dirs", timeout=2).status_code == 200:
                        return self
                except OSError:
                    pass
                time.sleep(0.05)
            self.proc.kill()
            self.proc.wait(timeout=10)
            self.log.close()
            self.log = None
        pytest.fail(f"llama-cache-serve did not start: {self.log_path}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.log is not None:
            self.log.close()
            self.log = None
        release_port(self.port)


class Pool:
    """boxes that read each other through their sidecars, each the only writer of its own directory"""

    def __init__(self, tmp_path, names: list[str], *, extra: dict | None = None, env: dict | None = None,
                 factory=None, peer_forward: bool = True):
        self.boxes = {}
        for name in names:
            d = tmp_path / name
            os.makedirs(d / "cache", exist_ok=True)
            write_port = claim_port()
            side = Sidecar(str(d / "cache"), str(d / "sidecar.log"), write_port).start()
            self.boxes[name] = {"dir": str(d / "cache"), "write_port": write_port, "side": side, "srv": None,
                                "tmp": d}
        for name in names:
            b = self.boxes[name]
            # a budget no test reaches: an evicted conversation is a 409 by design, and that is not what is measured
            srv = factory(b["tmp"], env) if factory is not None else make_server(b["tmp"], disk=True, disk_mib=8192,
                                                                                 extra_env=env)
            srv.slot_save_path = b["dir"]
            srv.cache_wt_tokens = 32
            srv.cache_group_tokens = 32
            srv.extra_args += ["--cache-tier-serve", f"127.0.0.1:{b['write_port']}", "--cache-tier-serve-ingest",
                               "--cache-tier-serve-advertise", b["side"].base]
            if peer_forward:
                srv.extra_args += ["--cache-tier-peer-forward"]
            for other in names:
                if other != name:
                    srv.extra_args += ["--cache-tier-peer-url", self.boxes[other]["side"].base]
            srv.extra_args += (extra or {}).get(name, [])
            b["srv"] = srv
        for name in names:
            self.boxes[name]["srv"].start()

    def srv(self, name: str) -> ServerProcess:
        return self.boxes[name]["srv"]

    def log(self, name: str) -> str:
        with open(self.boxes[name]["srv"].log_path, errors="replace") as f:
            return f.read()

    def stop(self) -> None:
        for b in self.boxes.values():
            if b["srv"] is not None:
                b["srv"].stop()
        for b in self.boxes.values():
            b["side"].stop()
            release_port(b["write_port"])


# the reply-end record is not written (production writes it under a budget, or not at all): the state that answered
# is in the seat only, which is what a move a second after the answer finds
HOLD_TIP = ["--cache-tier-hold-tip"]


@pytest.fixture
def pool2(tmp_path):
    pools = []

    def make(**kw) -> Pool:
        p = Pool(tmp_path, ["x", "y"], **kw)
        pools.append(p)
        return p

    yield make
    for p in pools:
        p.stop()


def test_a_move_right_after_the_answer_hits_the_peer(pool2):
    """class A: x answers, y gets the delta at once. y has no state of it and x has written none: y asks, x writes
    the seat's state, y waits for the record and restores from it"""
    pool = pool2(extra={"x": HOLD_TIP, "y": HOLD_TIP})
    a = Conversation(pool.srv("x"), "A")
    state_of(a.turn())
    a.add_user("Continue the story.")
    state_of(a.turn())

    a.server = pool.srv("y")
    a.add_user("And then?")
    res = a.turn()
    st = state_of(res)
    assert st["hit"] in ("peer", "disk"), st
    assert st["reused"] > st["prefilled"], st
    # found by y's listing of x's record, or asked of x: either way no 409


def test_back_to_the_old_box_after_a_move_hits(pool2):
    """class B: turn 2 moved to y, turn 3 goes back to x, which holds turn 1's state and not turn 2's id"""
    pool = pool2(extra={"x": HOLD_TIP, "y": HOLD_TIP})
    a = Conversation(pool.srv("x"), "B")
    state_of(a.turn())

    a.server = pool.srv("y")
    a.add_user("Continue the story.")
    res = a.turn()
    if res.status_code == 409:   # the client's rule: resend the whole conversation once
        res = a.turn(delta=False)
    state_of(res)

    a.server = pool.srv("x")
    a.add_user("And then?")
    st = state_of(a.turn())
    assert st["hit"] in ("peer", "disk", "seat", "ram"), st
    assert st["reused"] > st["prefilled"], st


def test_a_flush_of_a_live_seat_writes_its_record_while_the_seat_keeps_serving(pool2):
    """the conversation's previous response is on x's seat, and x is already decoding the next turn of it when
    y gets a delta on that id. x must write the record of the id at the depth it names while its seat keeps
    decoding, and y must restore from it: not wait for the long turn to end, and not answer 409"""
    def long_decode(tmp, env):
        sp = make_server(tmp, disk=True, disk_mib=8192, extra_env=env)
        sp.server_slots = True
        sp.n_predict = -1
        return sp

    # production writes no record during the turn (--cache-tier-wt-tokens 0): the id's only record is the flush's
    pool = pool2(extra={"x": HOLD_TIP + ["--cache-tier-wt-tokens", "0"],
                        "y": HOLD_TIP + ["--delta-peer-wait-ms", "4000"]},
                 env={"LLAMA_ARG_DELTA_DURABLE_MS": "0"}, factory=long_decode)
    x, y = pool.srv("x"), pool.srv("y")
    a = Conversation(x, "Live")
    st1 = state_of(a.turn())
    assert st1["response_id"], st1

    a.add_user("Tell me a long story about a boat.")
    b, _ = body_bytes(a.history[a.sent:], None, previous_response_id=a.prev_id, conversation_hash=a.prev_hash,
                      max_tokens=7000)

    def long_turn():
        requests.post(x.make_url("/v1/chat/completions"), data=b,
                      headers={"Content-Type": "application/json"}, timeout=600)

    t = threading.Thread(target=long_turn, daemon=True)
    t.start()
    deadline = time.time() + 60
    generating = False
    while time.time() < deadline and t.is_alive():
        try:
            body = requests.get(x.make_url("/slots"), timeout=5).json()
            slots = body.get("slots", []) if isinstance(body, dict) else body
            for s in slots:
                if s.get("is_processing") and s.get("next_token", [{}])[0].get("n_decoded", 0) >= 1:
                    generating = True
                    break
        except Exception:
            pass
        if generating:
            break
        time.sleep(0.05)
    assert generating, f"precondition: x is not decoding the long turn: {pool.log('x')[-3000:]}"

    a.server = y
    t0 = time.time()
    res = a.turn()
    took = time.time() - t0
    st = state_of(res)
    assert st["hit"] in ("peer", "disk"), st
    assert st["reused"] > st["prefilled"], st
    assert took < 30, f"y's delta waited {took:.1f} s on a live seat's record"
    assert t.is_alive(), f"x's long turn ended before y's delta returned: not a live seat ({took:.1f} s)"


class FlushPeer:
    """a peer whose flush answers `state` and never writes a record"""

    def __init__(self, state: str):
        self.state = state
        self.flushed = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body):
                data = body.encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/cache/v1/dirs":
                    self._send(200, "1\n")
                elif self.path.startswith("/cache/v1/list/"):
                    self._send(200, "")
                else:
                    self._send(404, "{}")

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(n)
                if self.path == "/cache/v1/flush":
                    outer.flushed.set()
                    self._send(200, json.dumps({"state": outer.state, "n_tokens": 0}))
                else:
                    self._send(404, "{}")

        self.port = claim_port()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        release_port(self.port)


@pytest.mark.parametrize("state", ["writing", "refused"])
def test_a_peer_that_will_not_write_the_record_ends_the_wait_early(tmp_path, state):
    """a peer that says it is writing without making byte progress, or that says it will not write the record,
    must end the wait early and answer 503: the conversation exists on a replica, so it is not 409 unknown_id"""
    wait_ms = 3000
    peer = FlushPeer(state)
    sp = make_server(tmp_path, disk=True, extra_env={"LLAMA_ARG_DELTA_DURABLE_MS": "0",
                                                     "LLAMA_SERVER_DELTA_PEER_STALL_MS": "1000"})
    sp.extra_args += ["--cache-tier-peer-url", peer.base, "--delta-peer-wait-ms", str(wait_ms)]
    sp.log_path = str(tmp_path / "server.log")
    sp.start()
    try:
        c = Conversation(sp, "F")
        c.prev_id = "chatcmpl-" + "Q" * 32
        c.prev_hash = "0" * 64
        c.add_user("Continue the story.")
        t0 = time.time()
        res = c.turn()
        took = time.time() - t0
        assert peer.flushed.is_set(), "the delta turn never asked the peer"
        assert res.status_code == 503, f"{res.status_code}: {res.text[:300]}"
        assert took < wait_ms / 1000.0 - 0.2, f"the wait did not end early: {took:.2f} s against {wait_ms} ms"
    finally:
        sp.stop()
        peer.stop()


def test_an_id_that_exists_nowhere_is_a_clean_409(pool2):
    """no regression: nothing in the pool carries the id, every peer says so, and the answer is 409 unknown_id
    without a wait"""
    pool = pool2(extra={"x": HOLD_TIP, "y": HOLD_TIP})
    a = Conversation(pool.srv("x"), "N")
    state_of(a.turn())
    a.prev_id = "chatcmpl-" + "Z" * 32
    a.add_user("Continue the story.")
    t0 = time.time()
    err = error_of(a.turn())
    assert err["reason"] == "unknown_id", err
    assert time.time() - t0 < 5, "a miss everywhere waited for a record nobody writes"


def test_a_seat_taken_while_its_save_is_refused_keeps_the_conversation(pool2):
    """class C: y continues a conversation x owns, so its records are forwarded to x. Its turn adds more windows than
    one stage holds, nothing is written at the reply end, and the RAM tier is too small for it. Another conversation
    then wants y's only seat: the save is refused ("not now"), and the seat must not change hands until the state is
    on a disk somewhere. The delta that follows hits"""
    tight = ["--cache-tier-wt-stage-mib", "1", "--cache-ram", "1", "--cache-tier-wt-tokens", "0"]
    pool = pool2(extra={"x": [], "y": HOLD_TIP + tight})
    a = Conversation(pool.srv("x"), "C")
    state_of(a.turn())
    a.add_user("Continue the story.")
    state_of(a.turn())
    # x's record lands at its reply end (no hold-tip there); y restores the conversation from it and forwards to x
    time.sleep(3)

    a.server = pool.srv("y")
    a.add_user("Here is a long note to keep in mind. " + "The quick brown fox jumps over the lazy dog. " * 60)
    res = a.turn()
    if res.status_code == 409:
        res = a.turn(delta=False)
    st = state_of(res)
    assert st["reused"] > 0, f"precondition: y did not restore the conversation from x: {st}"

    b = Conversation(pool.srv("y"), "Other")
    state_of(b.turn())

    a.add_user("What happened next?")
    res = a.turn()
    assert "conversation lost" not in pool.log("y")
    st = state_of(res)
    assert st["hit"] in ("peer", "disk", "seat", "ram"), st
    # the depth the delta found is the whole turn y answered, not x's older record. Which entry the restore then
    # installs is find_better's choice (on an attention-only model a shorter pure prefix can win on f_keep)
    depths = [int(m) for m in re.findall(r"\[delta\] \S+ -> \S+: hit \w+ depth (\d+)", pool.log("y"))]
    assert depths and depths[-1] > 1500, depths


def read_log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def free_port(start: int) -> int:
    """a port this call can bind, outside the block claim_port() hands out (that one collides with the servers a
    suite's own fixtures start before the test)"""
    import socket
    for p in range(start, start + 200):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            sock.close()
    raise RuntimeError(f"no free port from {start}")


def test_a_peer_that_says_disk_names_its_record_file_and_the_asker_reads_it(tmp_path):
    """[delta-peer] x serves two directories and writes its record into the second. y was started while x was down,
    so it takes x to serve one directory and lists only the first, which holds nothing. x's flush says the record is
    on its disk and names the file, and y reads that file as it is named. Before, the flush answered "disk" and y's
    own listing had nothing: 409 unknown_id after the wait"""
    xa, xb, yc = str(tmp_path / "x0"), str(tmp_path / "x1"), str(tmp_path / "y" / "cache")
    for d in (xa, xb, yc):
        os.makedirs(d, exist_ok=True)
    block = int(os.environ.get("LLAMA_SERVER_TEST_PORT_BASE", "8400")) + 100
    x_write = free_port(block)
    x_port = free_port(x_write + 1)

    y = make_server(tmp_path / "y", disk=True, disk_mib=256, extra_env={"LLAMA_ARG_DELTA_DURABLE_MS": "0"})
    y.slot_save_path = yc
    y.extra_args += ["--cache-tier-wt-tokens", "32", "--cache-tier-group-tokens", "32",
                     "--cache-tier-peer-url", f"http://127.0.0.1:{x_port}", "--cache-tier-peer-forward"]
    y.log_path = str(tmp_path / "y" / "server.log")
    y.start()

    x_side = Sidecar([xa, xb], str(tmp_path / "x-side.log"), x_write)
    x_side.port = x_port
    x_side.base = f"http://127.0.0.1:{x_port}"
    x = None
    try:
        # x is not there when y starts: y takes it to serve one directory (d0) and lists only that
        assert "does not answer" in read_log(y.log_path), "precondition: y saw x's directories at startup"

        x_side.log = open(x_side.log_path, "w")
        dirs = [a for d in (xa, xb) for a in ("--dir", d)]
        x_side.proc = subprocess.Popen([x_side.bin, *dirs, "--listen", f"127.0.0.1:{x_port}",
                                        "--forward", f"http://127.0.0.1:{x_write}"],
                                       stdout=x_side.log, stderr=x_side.log)
        up = False
        for _ in range(200):
            try:
                if requests.get(x_side.base + "/cache/v1/dirs", timeout=2).status_code == 200:
                    up = True
                    break
            except OSError:
                pass
            time.sleep(0.05)
        assert up, "x's sidecar did not start"

        # x: its first directory read-only, so every record lands in the second
        x = make_server(tmp_path / "x", disk=False, extra_env={"LLAMA_ARG_DELTA_DURABLE_MS": "0"})
        # the pool's first directory is the slot directory, given here as read-only: the records go to the second
        x.slot_save_path = xa
        x.extra_args += ["--cache-tier-dir", xa + "@ro", "--cache-tier-dir", xb + "@2048",
                         "--cache-tier-wt-tokens", "32", "--cache-tier-group-tokens", "32",
                         "--cache-tier-serve", f"127.0.0.1:{x_write}", "--cache-tier-serve-ingest",
                         "--cache-tier-serve-advertise", x_side.base]
        x.log_path = str(tmp_path / "x" / "server.log")
        x.start()

        a = Conversation(x, "D")
        st1 = state_of(a.turn())
        assert st1["response_id"], st1
        for _ in range(60):
            if glob.glob(os.path.join(xb, "l2p-*.spill")):
                break
            time.sleep(0.2)
        assert glob.glob(os.path.join(xb, "l2p-*.spill")), sorted(os.listdir(xb))
        assert not glob.glob(os.path.join(xa, "l2p-*.spill")), sorted(os.listdir(xa))

        # the next turn names the id on y: x's flush says "disk" and names the file
        a.server = y
        a.add_user("Continue the story.")
        st = state_of(a.turn())
        assert st["response_id"], st
        assert st["hit"] in ("peer", "disk"), st
        assert "no peer holds it" not in read_log(y.log_path), read_log(y.log_path)[-3000:]
    finally:
        if x is not None:
            x.stop()
        y.stop()
        x_side.stop()


def test_a_forwarded_write_through_whose_owner_ingest_refuses_stays_local(tmp_path):
    """class 2: y restored the conversation from x's disk and forwards its write-through record to x's sidecar;
    x's server is dead, so the ingest refuses the connection. The record must be written on y's own disk instead
    of vanishing: y's flush says disk, not none, and z can answer the next delta"""
    pool = Pool(tmp_path, ["x", "y", "z"], extra={n: ["--cache-tier-peer-fallback"] for n in ("x", "y", "z")},
                env={"LLAMA_ARG_DELTA_DURABLE_MS": "0"})
    try:
        a = Conversation(pool.srv("x"), "W")
        st1 = state_of(a.turn())
        assert st1["response_id"], st1
        xdir = pool.boxes["x"]["dir"]
        for _ in range(100):
            if glob.glob(os.path.join(xdir, "l2p-*.spill")):
                break
            time.sleep(0.2)
        assert glob.glob(os.path.join(xdir, "l2p-*.spill")), sorted(os.listdir(xdir))
        pool.srv("x").stop()

        a.server = pool.srv("y")
        a.add_user("Continue the story.")
        st2 = state_of(a.turn())
        id2 = st2["response_id"]
        assert id2, st2

        ydir = pool.boxes["y"]["dir"]
        for _ in range(100):
            if glob.glob(os.path.join(ydir, "l2p-*.spill")):
                break
            time.sleep(0.2)
        logy = pool.log("y")
        assert "writing the write-through record here" in logy, logy[-4000:]
        assert glob.glob(os.path.join(ydir, "l2p-*.spill")), sorted(os.listdir(ydir))

        flushed = requests.post(pool.boxes["y"]["side"].base + "/cache/v1/flush", data=id2, timeout=30)
        assert flushed.status_code == 200, flushed.text
        said = flushed.json()
        assert said.get("state") == "disk", said

        a.server = pool.srv("z")
        a.add_user("And then?")
        st3 = state_of(a.turn())
        assert st3["response_id"], st3
        assert "no peer holds it" not in pool.log("z"), pool.log("z")[-3000:]
    finally:
        pool.stop()

def test_a_peer_record_that_becomes_unreadable_after_the_probe_falls_back_to_prefill(tmp_path):
    """[delta] a probe that hits a peer record, whose read then fails, must not hang the turn: it logs the fallback,
    releases the pin and prefills the delta prompt"""
    pool = Pool(tmp_path, ["x", "y"], env={"LLAMA_SERVER_TEST_DELTA_PIN_HOLD_MS": "3000"})
    try:
        a = Conversation(pool.srv("x"), "R")
        st1 = state_of(a.turn())
        assert st1["response_id"], st1
        xdir = pool.boxes["x"]["dir"]
        for _ in range(100):
            if glob.glob(os.path.join(xdir, "l2p-*.spill")):
                break
            time.sleep(0.2)
        assert glob.glob(os.path.join(xdir, "l2p-*.spill")), sorted(os.listdir(xdir))

        a.server = pool.srv("y")
        a.add_user("Continue the story.")
        out = {}

        def run():
            out["r"] = a.turn()

        t = threading.Thread(target=run)
        t.start()
        ylog = pool.boxes["y"]["srv"].log_path
        deadline = time.time() + 30
        pinned = False
        while time.time() < deadline:
            if "[delta] pinned the state" in read_log(ylog):
                pinned = True
                break
            time.sleep(0.05)
        assert pinned, read_log(ylog)[-4000:]
        pool.boxes["x"]["side"].stop()
        t.join(timeout=60)
        assert not t.is_alive(), "the delta hung after its peer record became unreadable"
        res = out.get("r")
        assert res is not None, "no response"
        assert res.status_code == 200, res.text
        logy = read_log(ylog)
        assert "peer live prefix not pinned" in logy, logy[-4000:]
        assert "[delta] pinned peer state at depth" in logy and "falling back to prefill" in logy, logy[-5000:]
        st = state_of(res)
        assert st["prefilled"] > 0, st
    finally:
        pool.stop()
