"""A stop with a peer read and a write-through in flight ends within its bound.

On lu1 a restart hung for the supervisor's whole five minutes twice: the loop had stopped and the shutdown flush was
done, and the stop then waited on an HTTP worker still inside a delta turn's peer wait (--delta-peer-wait-ms is ten
minutes by default), and on a write-through that had not landed. The stop now has one clock
(LLAMA_SERVER_SHUTDOWN_SECONDS, 30 s by default): a handler waiting on a peer or on room stops with the server, the
write drain is bounded by the clock, and a stop still waiting at its bound names what it abandons and exits.
"""
import json
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests
from utils import *

from test_delta_turns import Conversation, make_server

# the stop's bound in these cases: short enough that the test does not wait out a production minute
BOUND_S = 3


class Peer:
    """a peer whose flush says the record is on its way and never lands: the wait a stop must not inherit"""

    def __init__(self):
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
                    self._send(200, json.dumps({"state": "writing", "n_tokens": 0}))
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


def peer_server(tmp_path, peer: Peer, env: dict, log: str, disk: bool = True):
    sp = make_server(tmp_path, disk=disk, extra_env=env)
    sp.extra_args += ["--cache-tier-peer-url", peer.base, "--delta-peer-wait-ms", "600000"]
    sp.log_path = log
    sp.start()
    return sp


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def wait_for(path: str, pattern, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if pattern.search(read(path)):
            return True
        time.sleep(0.05)
    return False


def stop(sp) -> None:
    assert sp.process is not None
    sp.process.send_signal(signal.SIGTERM)


def wait_exit(sp, timeout_s: float):
    """the exit code and how long the stop took; None when the server outlived the timeout"""
    t0 = time.time()
    try:
        rc = sp.process.wait(timeout=timeout_s)
    except Exception:
        return None, time.time() - t0
    return rc, time.time() - t0


def unknown_delta_request(sp, tag: str) -> None:
    """a delta turn whose previous id no tier holds: the handler asks the peer and waits for its record"""
    def run():
        c = Conversation(sp, tag)
        c.prev_id = "chatcmpl-" + "Q" * 32
        c.prev_hash = "0" * 64
        c.add_user("Continue the story.")
        try:
            res = c.turn()
            print("delta request answered", res.status_code, res.text[:200], flush=True)
        except Exception as e:
            print("delta request failed:", type(e), e, flush=True)
    threading.Thread(target=run, daemon=True).start()


def test_a_stop_ends_a_peer_wait_without_waiting_out_its_bound(tmp_path):
    """the wait is the handler's, not the stop's: SIGTERM with a delta turn waiting on a peer answers 503 and exits
    at once, not at --delta-peer-wait-ms and not at the stop's bound"""
    peer = Peer()
    log = str(tmp_path / "server.log")
    sp = peer_server(tmp_path, peer, {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_SHUTDOWN_SECONDS": "30"}, log)
    try:
        unknown_delta_request(sp, "P")
        assert peer.flushed.wait(timeout=30), "the delta turn never asked the peer for its record"
        stop(sp)
        rc, took = wait_exit(sp, timeout_s=15)
        assert rc == 0, f"the server did not exit within 15 s (rc {rc}): {took:.1f} s"
        assert took < 10, f"the stop took {took:.1f} s with a peer read in flight against a 30 s bound"
        text = read(log)
        assert "the stop ended the wait" in text, (
            "the delta peer wait did not end with the stop:\n" +
            "\n".join(l for l in text.splitlines() if "delta-peer" in l)[-2000:])
    finally:
        if sp.process is not None and sp.process.poll() is None:
            sp.process.kill()
            sp.process.wait(timeout=10)
        peer.stop()


def test_a_stop_with_a_write_through_in_flight_abandons_it_at_its_bound(tmp_path):
    """a write-through that does not land must not hold the stop: past the bound the log names the write it abandons
    and the server exits, instead of the supervisor's SIGKILL five minutes later"""
    peer = Peer()
    log = str(tmp_path / "server.log")
    env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_SHUTDOWN_SECONDS": str(BOUND_S),
           # the writer thread holds the record it is writing for two minutes
           "LLAMA_SERVER_L2_WRITE_STALL_MS": "120000"}
    sp = peer_server(tmp_path, peer, env, log)
    try:
        c = Conversation(sp, "W")
        assert c.turn().status_code == 200
        assert wait_for(log, re.compile(r"wrote through|spilled"), 60), \
            f"precondition: no write-through reached the writer thread:\n{read(log)[-2000:]}"

        unknown_delta_request(sp, "W")
        assert peer.flushed.wait(timeout=30), "the delta turn never asked the peer for its record"
        stop(sp)
        rc, took = wait_exit(sp, timeout_s=BOUND_S + 15)
        assert rc is not None, f"the server did not exit within {BOUND_S + 15} s with a write in flight"
        assert rc == 0, f"the stop exited rc={rc}, not 0: {read(log)[-2000:]}"
        assert took < BOUND_S + 10, f"the stop took {took:.1f} s against a {BOUND_S} s bound"

        text = read(log)
        assert "abandoning the write drain" in text, (
            f"the stop abandoned a write at its {BOUND_S} s bound and never said what:\n{text[-3000:]}")
        assert re.search(r"(write-through|record|rows|checkpoint) seq -?\d+ [\d.]+ MiB", text), (
            "the abandoned write is not named (kind, sequence, size):\n" + text[-3000:])
        assert "shutdown: bound reached, abandoning" in text, (
            "the stop outlived its bound without saying what it abandoned:\n" + text[-3000:])
        assert "writes in flight:" in text, text[-3000:]
    finally:
        if sp.process is not None and sp.process.poll() is None:
            sp.process.kill()
            sp.process.wait(timeout=10)
        peer.stop()
