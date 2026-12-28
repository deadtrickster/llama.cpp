import http.client
import json
import re
import socket
import threading
import time

import pytest
from utils import *

# [queue-since] a request the client is resending carries X-Queue-Since (the original enqueue time, unix ms): the
# server takes min(now, header) as its arrival, so the resend keeps its place in the queue instead of joining the
# back. One seat here, so every request after the first waits; the test moves the queue by closing streams.

server: ServerProcess

HOLD_N = 1000000  # tokens a seat holder may generate; it is closed long before
HEADERS_S = 10    # an early header must come this fast


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = 2048
    server.enable_ctx_shift = True   # a seat holder runs until it is closed: past the context it shifts
    server.n_predict = None
    server.temperature = 0.0
    server.spec_type = "none"
    server.n_threads = 2
    server.env = {"CUDA_VISIBLE_DEVICES": ""}


def now_ms() -> int:
    return int(time.time() * 1000)


class Stream:
    """one streamed /completion read line by line on its own thread; `close()` is the client going away"""

    def __init__(self, name: str, n_predict: int, query_since_ms: int | None = None):
        body = {"prompt": f"Once upon a time {name}", "n_predict": n_predict, "temperature": 0.0,
                "ignore_eos": True, "stream": True, "cache_prompt": False}
        self.body = json.dumps(body)
        self.req_headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if query_since_ms is not None:
            self.req_headers["X-Queue-Since"] = str(query_since_ms)
        self.status = None
        self.headers = {}
        self.lines: list[str] = []
        self.got_headers = threading.Event()
        self.got_data = threading.Event()
        self.done = threading.Event()
        self.conn = None
        self.closed = False
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def run(self):
        try:
            self.conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=120)
            self.conn.request("POST", "/completion", body=self.body, headers=self.req_headers)
            resp = self.conn.getresponse()
            self.status = resp.status
            self.headers = {k.lower(): v for k, v in resp.getheaders()}
            self.got_headers.set()
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode(errors="replace").rstrip("\r\n")
                if not line:
                    continue
                self.lines.append(line)
                if line.startswith("data:") or line.startswith("{"):
                    self.got_data.set()
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            if not self.closed:
                raise
        finally:
            self.got_headers.set()
            self.done.set()

    def close(self):
        self.closed = True
        try:
            self.conn.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.conn.close()

    def seated(self) -> bool:
        return ": seated" in self.lines

    def position(self) -> int:
        return int(self.headers["x-llama-queue-position"])


def wait_for(pred, timeout: float, what: str):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def seat_holder(name: str) -> Stream:
    s = Stream(name, HOLD_N).start()
    assert s.got_data.wait(60), f"{name} never started generating"
    assert "x-llama-queue-position" not in s.headers, s.headers
    return s


def queued_stream(name: str, query_since_ms: int | None = None) -> Stream:
    # once seated it holds the seat like the first holder: the test moves the queue by closing streams
    s = Stream(name, HOLD_N, query_since_ms).start()
    assert s.got_headers.wait(HEADERS_S), f"{name}: no headers in {HEADERS_S} s while queued"
    assert s.status == 200, s.status
    return s


def test_queue_since_oldest_is_admitted_first():
    server.start()

    a = seat_holder("A")
    b = queued_stream("B")
    c = queued_stream("C")
    d = queued_stream("D")
    assert d.position() == 3, d.headers

    # a resend whose original enqueue time is older than every waiting request takes the head of the line
    r = queued_stream("R", query_since_ms=now_ms() - 600000)
    assert r.position() == 1, r.headers
    assert r.headers.get("x-llama-queue-depth") == "4", r.headers

    # the seat frees: the resend is admitted first, the requests that arrived after it stay queued
    a.close()
    wait_for(r.seated, 15, "R to be seated")
    assert not b.seated() and not c.seated() and not d.seated(), (b.lines[:4], c.lines[:4], d.lines[:4])

    # and behind it the queue is still arrival order: B is next
    r.close()
    wait_for(b.seated, 15, "B to be seated after R")
    assert not c.seated() and not d.seated(), (c.lines[:4], d.lines[:4])
    b.close()
    wait_for(c.seated, 15, "C to be seated after B")
    assert not d.seated(), d.lines[:4]
    c.close()
    wait_for(d.seated, 15, "D to be seated after C")
    d.close()


def test_queue_since_future_or_too_old_is_ignored():
    server.start()

    a = seat_holder("A")
    b = queued_stream("B")
    f = queued_stream("F", query_since_ms=now_ms() + 60000)        # in the future
    t = queued_stream("T", query_since_ms=now_ms() - 3 * 3600 * 1000)  # past the 2 h cap
    assert b.position() == 1, b.headers
    assert f.position() == 2, f.headers
    assert t.position() == 3, t.headers

    a.close()
    wait_for(b.seated, 15, "B to be seated first")
    assert not f.seated() and not t.seated(), (f.lines[:4], t.lines[:4])
    b.close()
    wait_for(f.seated, 15, "F to be seated second")
    assert not t.seated(), t.lines[:4]
    f.close()
    wait_for(t.seated, 15, "T to be seated third")
    t.close()


def test_queue_since_does_not_jump_an_earlier_arrival():
    server.start()

    a = seat_holder("A")
    b = queued_stream("B")
    assert b.position() == 1, b.headers
    time.sleep(0.5)
    # R's claimed arrival is before its own send, but after B genuinely arrived: B stays ahead of it
    r = queued_stream("R", query_since_ms=now_ms() - 100)
    assert r.position() == 2, r.headers

    a.close()
    wait_for(b.seated, 15, "B to be seated first")
    assert not r.seated(), r.lines[:4]
    b.close()
    wait_for(r.seated, 15, "R to be seated after B")
    r.close()
