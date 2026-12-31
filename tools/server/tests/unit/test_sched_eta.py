import http.client
import os
import json
import re
import socket
import threading
import time

import pytest
from utils import *

# [eta] the scheduler's time to first token: GET /sched/eta for a hypothetical request, `eta_ms=` on the queue's SSE
# comments and X-Llama-Queue-Eta-Ms on a queued stream's head, and one `[eta]` line per request at its first token
# with the estimate made when the loop first saw it beside what it took. One seat, so every request after the first
# waits; the model is stories260K, so the numbers are small and only their shape is checked.

server: ServerProcess

HOLD_N = 1000000
ETA_LINE = re.compile(r"\[eta\] task (\d+): actual (\d+) ms, estimated (unknown|(-?\d+) ms, error [+-]\d+ ms)")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = 2048
    server.enable_ctx_shift = True
    server.n_predict = None
    server.temperature = 0.0
    server.spec_type = "none"
    server.server_metrics = True
    server.n_threads = 2
    server.log_path = server_log_path()
    server.env = {"CUDA_VISIBLE_DEVICES": ""}


class Stream:
    def __init__(self, name: str, n_predict: int):
        self.body = json.dumps({"prompt": f"Once upon a time {name}", "n_predict": n_predict, "temperature": 0.0,
                                "ignore_eos": True, "stream": True, "cache_prompt": False})
        self.headers = {}
        self.lines: list[str] = []
        self.times: list[float] = []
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
            self.conn.request("POST", "/completion", body=self.body, headers={"Content-Type": "application/json"})
            resp = self.conn.getresponse()
            self.headers = {k.lower(): v for k, v in resp.getheaders()}
            self.got_headers.set()
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode(errors="replace").rstrip("\r\n")
                if line:
                    self.lines.append(line)
                    self.times.append(time.time())
                    if line.startswith("data:"):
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

    def etas(self) -> list[int]:
        return [e for _, e in self.etas_at()]

    def etas_at(self) -> list[tuple[float, int]]:
        """(when the line came, eta ms) per queued line"""
        out = []
        for t, l in zip(self.times, self.lines):
            m = re.match(r"^: queued \d+/\d+ eta_ms=(-?\d+)$", l)
            if m:
                out.append((t, int(m.group(1))))
        return out


def wait_for(pred, timeout: float, what: str):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def eta(**q) -> dict:
    qs = "&".join(f"{k}={v}" for k, v in q.items())
    res = server.make_request("GET", f"/sched/eta?{qs}")
    assert res.status_code == 200, res.body
    return res.body


def warm(n: int = 3):
    # measured rates: a prefill of 512 tokens or more, a turn of 16 or more, a release
    for i in range(n):
        res = server.make_request("POST", "/completion", data={
            "prompt": f"Once upon a time warm {i} " + "the fox ran to the river " * 80, "n_predict": 24,
            "temperature": 0.0,
            "cache_prompt": False})
        assert res.status_code == 200, res.body


def eta_lines() -> list[tuple[int, int, int | None]]:
    out = []
    for m in ETA_LINE.finditer(open(server.log_path).read()):
        out.append((int(m.group(1)), int(m.group(2)), int(m.group(4)) if m.group(4) is not None else None))
    return out


def test_eta_endpoint_answers_in_a_few_ms():
    global server
    server.start()
    warm()
    body = eta(n=1000, d=0)
    for k in ("known", "eta_ms", "wait_ms", "wait_seat_ms", "wait_cells_ms", "restore_ms", "prefill_ms", "ahead",
              "seats", "running", "waiting", "prefill_tps", "turn_ms", "age_ms"):
        assert k in body, body
    assert body["known"] is True, body
    assert body["eta_ms"] >= 0 and body["wait_ms"] == 0 and body["ahead"] == 0, body
    # a longer prompt is never sooner
    assert eta(n=1800)["eta_ms"] >= body["eta_ms"], body

    times = []
    conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=10)
    for i in range(200):
        t0 = time.perf_counter()
        conn.request("GET", f"/sched/eta?n={1000 + i}&d=500&src=peer")
        r = conn.getresponse()
        r.read()
        times.append(time.perf_counter() - t0)
        assert r.status == 200
    conn.close()
    times.sort()
    p50, p99 = times[len(times) // 2], times[int(len(times) * 0.99)]
    print(f"/sched/eta round trip p50 {p50 * 1000:.2f} ms p99 {p99 * 1000:.2f} ms")
    assert p50 < 0.005, times[:10]
    assert p99 < 0.050, times[-10:]


def test_eta_logged_against_the_first_token():
    global server
    server.start()
    warm(4)
    lines = eta_lines()
    assert len(lines) >= 4, open(server.log_path).read()[-3000:]
    # the first request has nothing measured; the later ones are priced
    known = [l for l in lines[1:] if l[2] is not None]
    assert known, lines
    for _, actual, est in known:
        assert actual >= 0 and est >= 0


def test_queued_streams_carry_an_eta_that_grows_down_the_line():
    global server
    server.start()
    warm()
    a = Stream("A", HOLD_N).start()
    assert a.got_data.wait(60), "A never started"
    # the holder runs past a typical turn; its end is predicted from that turn
    time.sleep(0.5)
    b = Stream("B", 16).start()
    assert b.got_headers.wait(10)
    assert b.headers.get("x-llama-queue-position") == "1", b.headers
    c = Stream("C", 16).start()
    assert c.got_headers.wait(10)
    assert c.headers.get("x-llama-queue-position") == "2", c.headers
    hb = int(b.headers.get("x-llama-queue-eta-ms", "-2"))
    hc = int(c.headers.get("x-llama-queue-eta-ms", "-2"))
    assert hb != -2 and hc != -2, (b.headers, c.headers)
    # the first queued comment can land before the pass that lists the task in the snapshot: it says -1 then,
    # and the next one carries the estimate
    wait_for(lambda: [e for e in b.etas() if e >= 0] and [e for e in c.etas() if e >= 0], 10, "eta comments")
    (tb, eb), (tc, ec) = b.etas_at()[-1], c.etas_at()[-1]
    assert eb >= 0 and ec >= 0, (b.lines[:4], c.lines[:4])
    # the lines came at different times: C's first token, as a wall-clock time, is not before B's
    assert tc + ec / 1000 >= tb + eb / 1000 - 0.05, (tb, eb, tc, ec)

    # the endpoint places a new request behind both
    body = eta(n=50)
    assert body["waiting"] == 2 and body["ahead"] == 2, body
    assert body["eta_ms"] >= ec - 1000, (body, ec)

    a.close()
    assert b.done.wait(60) and c.done.wait(60)
    lines = {t: (act, est) for t, act, est in eta_lines()}
    assert len(lines) >= 5, lines
    # B and C were estimated behind A's seat, not into a free one
    waited = [est for act, est in lines.values() if act >= 100 and est is not None]
    assert len(waited) >= 2 and all(e >= 20 for e in waited), lines


def test_a_conversation_held_here_is_priced_from_memory():
    global server
    server.start()
    warm()
    res = server.make_request("POST", "/completion", headers={"X-Session-Id": "conv-eta-1"}, data={
        "prompt": "Once upon a time held " + "the fox ran " * 40, "n_predict": 8, "temperature": 0.0})
    assert res.status_code == 200, res.body
    held = eta(n=1500, d=0, key="conv-eta-1")
    assert held["src"] == "vram" and held["d"] > 0, held
    assert held["restore_ms"] == 0, held
    other = eta(n=1500, d=0, key="conv-eta-2")
    assert other["src"] == "none" and other["d"] == 0, other
    assert other["prefill_ms"] >= held["prefill_ms"], (held, other)
    # a prompt shorter than what is held does not extend it: the launch could not reuse the cells
    short = eta(n=5, d=0, key="conv-eta-1")
    assert short["src"] == "none" and short["d"] == 0, short


def test_measured_rates_survive_a_restart():
    global server
    server.slot_save_path = take_tmpdir("llama-eta-rates-")
    server.env = {**server.env, "LLAMA_SERVER_ETA_SAVE_MS": "200"}
    server.start()
    assert eta(n=1000)["known"] is False, "nothing measured yet"
    warm()
    time.sleep(0.6)
    warm(1)   # a pass after the interval writes the file
    assert os.path.exists(os.path.join(server.slot_save_path, "eta-rates.txt"))
    server.stop()
    server.start()
    body = eta(n=1000)
    assert body["known"] is True and body["prefill_tps"] > 0, body

    # another shape (here the ubatch) does not take them
    server.stop()
    server.n_ubatch = 16
    server.start()
    assert eta(n=1000)["known"] is False
    assert "for another shape" in open(server.log_path).read()
