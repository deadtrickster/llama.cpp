import http.client
import json
import re
import select
import socket
import threading
import time

import pytest
from utils import *

# [queue-pos] a streaming request that waits for a seat gets its headers at once, with its place in the queue, and
# SSE comments while it waits: `: queued N/M`, `: restoring <tier> <done>/<total> tokens`, `: seated`. One seat here,
# so every request after the first waits. The seat holders generate until their client goes away: the test moves the
# queue by closing streams, not by guessing how long a generation takes on a loaded box.

server: ServerProcess

HOLD_N = 1000000  # tokens a seat holder may generate; it is closed long before
HEADERS_S = 10    # an early header must come this fast; without the feature it comes when the seat frees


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
    server.server_metrics = True
    server.n_threads = 2
    server.env = {"CUDA_VISIBLE_DEVICES": ""}


class Stream:
    """one streamed /completion read line by line on its own thread; `close()` is the client going away"""

    def __init__(self, name: str, n_predict: int, stream: bool = True, pad: int = 0, accept: bool = False,
                 chat: bool = False, extra: dict | None = None):
        self.name = name
        self.path = "/v1/chat/completions" if chat else "/completion"
        if chat:
            body = {"messages": [{"role": "user", "content": f"Once upon a time {name}"}], "max_tokens": n_predict,
                    "temperature": 0.0, "stream": stream}
        else:
            body = {"prompt": f"Once upon a time {name}", "n_predict": n_predict, "temperature": 0.0,
                    "ignore_eos": True, "stream": stream, "cache_prompt": False}
        body.update(extra or {})
        if pad:
            body["x_pad"] = "x" * pad   # a body past the gate's 64 KiB floor; the server ignores the field
        self.body = json.dumps(body)
        self.req_headers = {"Content-Type": "application/json"}
        if accept:
            self.req_headers["Accept"] = "text/event-stream"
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
            self.conn.request("POST", self.path, body=self.body, headers=self.req_headers)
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
            # a close from the test thread races the reader: whatever it raises then is the close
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

    def comments(self) -> list[str]:
        return [l for l in self.lines if l.startswith(":")]

    def queued(self) -> list[tuple[int, int]]:
        out = []
        for l in self.lines:
            m = re.match(r"^: queued (\d+)/(\d+)( eta_ms=-?\d+)?$", l)
            if m:
                out.append((int(m.group(1)), int(m.group(2))))
        return out

    def first_data(self) -> int:
        for i, l in enumerate(self.lines):
            if l.startswith("data:"):
                return i
        return -1

    def final(self) -> dict:
        for l in reversed(self.lines):
            if l.startswith("data:"):
                d = json.loads(l[5:])
                if d.get("stop"):
                    return d
        return {}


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


def queued_stream(name: str, n_predict: int) -> Stream:
    s = Stream(name, n_predict).start()
    assert s.got_headers.wait(HEADERS_S), f"{name}: no headers in {HEADERS_S} s while queued"
    assert s.status == 200, s.status
    assert s.headers.get("content-type", "").startswith("text/event-stream"), s.headers
    return s


def metrics() -> str:
    m = server.make_request("GET", "/metrics")
    assert m.status_code == 200
    return m.body


def metric(body: str, name: str) -> float:
    m = re.search(rf"^llamacpp:{re.escape(name)} ([\d.e+-]+)$", body, re.M)
    assert m, f"{name} not in /metrics"
    return float(m.group(1))


def test_queued_streams_get_positions_and_count_down():
    global server
    server.start()

    a = seat_holder("A")
    b = queued_stream("B", HOLD_N)
    assert b.headers.get("x-llama-queue-position") == "1", b.headers
    assert b.headers.get("x-llama-queue-depth") == "1", b.headers
    c = queued_stream("C", 16)
    assert c.headers.get("x-llama-queue-position") == "2", c.headers
    assert c.headers.get("x-llama-queue-depth") == "2", c.headers
    # B is told the depth grew
    wait_for(lambda: (1, 2) in b.queued(), 5, "B to see the depth grow to 2")

    body = metrics()
    assert metric(body, "queue_depth") == 2, body[-1500:]

    # A goes: B takes the seat, C moves up
    a.close()
    wait_for(lambda: ": seated" in b.lines, 15, "B to be seated")
    wait_for(lambda: (1, 1) in c.queued(), 15, "C to move to 1/1")
    assert ": seated" not in c.lines

    # B goes: C takes the seat and finishes
    b.close()
    assert c.done.wait(60), "C did not finish"

    assert a.comments() == [], a.comments()
    assert b.queued()[0] == (1, 1), b.lines[:5]
    assert b.lines.index(": seated") < b.first_data(), b.lines[:8]

    q = c.queued()
    assert q[0] == (2, 2), c.lines[:5]
    positions = [p for p, _ in q]
    assert positions == sorted(positions, reverse=True), f"C's position went up: {q}"
    assert c.lines.index(": seated") < c.first_data(), c.lines[:8]
    assert c.lines[-1].startswith("data:"), c.lines[-3:]
    # comments carry no data line: every data line still parses
    for l in c.lines:
        if l.startswith("data:"):
            json.loads(l[5:])

    fin = c.final()
    assert fin.get("timings", {}).get("queued_ms", 0) > 200, fin.get("timings")

    body = metrics()
    assert metric(body, "queue_depth") == 0, body[-1500:]
    assert metric(body, "queue_wait_seconds_count") >= 3, body[-1500:]
    assert re.search(r'^llamacpp:queue_wait_seconds_bucket\{le="\+Inf"\} \d+$', body, re.M), body[-1500:]


def test_cancel_while_queued_shifts_the_others():
    global server
    server.start()

    a = seat_holder("A")
    b = queued_stream("B", 16)
    c = queued_stream("C", 16)
    assert c.headers.get("x-llama-queue-position") == "2", c.headers

    # B's client goes while B waits: C moves up, A keeps its seat and keeps generating
    n_a = len(a.lines)
    b.close()
    wait_for(lambda: (1, 1) in c.queued(), 10, "C to move to 1/1 after B's cancel")
    assert ": seated" not in c.lines
    wait_for(lambda: len(a.lines) > n_a + 10, 10, "A to keep generating")
    assert not a.done.is_set()

    body = metrics()
    assert metric(body, "queue_depth") == 1, body[-1500:]
    assert metric(body, "restores_dropped_total") == 0, body[-1500:]

    a.close()
    assert c.done.wait(60), "C did not finish"
    assert c.lines.index(": seated") < c.first_data(), c.lines[:8]
    assert c.final(), c.lines[-3:]

    body = metrics()
    assert metric(body, "queue_depth") == 0, body[-1500:]
    assert metric(body, "restores_dropped_total") == 0, body[-1500:]


def test_non_streaming_queued_request_reports_queued_ms():
    global server
    server.start()

    a = seat_holder("A")
    b = Stream("B", 8, stream=False).start()
    time.sleep(1.5)
    assert not b.got_headers.is_set(), f"a non-streaming request cannot answer before its seat: {b.status} {b.lines[:3]} A done={a.done.is_set()} {a.lines[-2:]}"
    a.close()
    assert b.done.wait(60)
    assert b.status == 200
    res = json.loads("\n".join(b.lines))
    assert res["timings"]["queued_ms"] >= 1000, res["timings"]


def test_unqueued_stream_has_no_comments():
    global server
    server.start()
    s = Stream("A", 16).start()
    assert s.done.wait(60)
    assert s.comments() == [], s.comments()
    assert "x-llama-queue-position" not in s.headers
    assert s.final()["timings"]["queued_ms"] >= 0


def test_queue_feedback_off():
    global server
    server.env["LLAMA_SERVER_QUEUE_FEEDBACK"] = "0"
    server.start()

    a = seat_holder("A")
    b = Stream("B", 8).start()
    time.sleep(1.5)
    assert not b.got_headers.is_set(), f"with the feedback off a queued stream waits for its first result: {b.status} {b.headers} {b.lines[:3]} A done={a.done.is_set()}"
    a.close()
    assert b.done.wait(60)
    assert b.comments() == [], b.comments()
    assert "x-llama-queue-position" not in b.headers


# --- the --http-admit gate: a stream that says Accept: text/event-stream is told its place there too ----

PAD = 80 << 10


def gate_server():
    server.extra_args = ["--http-admit", "1"]


class Trickle:
    """a POST to the ingest path whose body stops one byte short. The gate admits it on its declared length, so it
    holds that many bytes there until finish() sends the rest or close() drops it"""

    def __init__(self, host: str, port: int, path: str, body: dict):
        self.data = json.dumps(body).encode()
        self.sock = socket.create_connection((host, port), timeout=300)
        head = (f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(self.data)}\r\nConnection: close\r\n\r\n")
        self.sock.sendall(head.encode() + self.data[:-1])

    def answered(self) -> bool:
        """the server answered or hung up before the body was complete"""
        r, _, _ = select.select([self.sock], [], [], 0)
        return bool(r)

    def finish(self) -> tuple[int, bytes]:
        self.sock.sendall(self.data[-1:])
        out = b""
        while True:
            chunk = self.sock.recv(1 << 16)
            if not chunk:
                break
            out += chunk
        self.sock.close()
        head, _, rest = out.partition(b"\r\n\r\n")
        return int(head.split(b" ", 2)[1]), rest

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def gate_holder() -> Trickle:
    """a request leaves the gate once its work is posted, so the holder is one whose body never completes"""
    a = Trickle(server.server_host, server.server_port, "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "A"}], "max_tokens": 8, "x_pad": "x" * PAD})
    wait_for(lambda: metric(metrics(), "http_admitted") == 1, 30, "A to hold the gate")
    return a


def test_gate_stream_gets_positions_with_accept():
    global server
    gate_server()
    server.start()

    a = gate_holder()

    b = Stream("B", HOLD_N, pad=PAD, accept=True).start()
    assert b.got_headers.wait(HEADERS_S), "B: no headers while at the gate"
    assert b.headers.get("x-llama-queue-position") == "1", b.headers
    c = Stream("C", 16, pad=PAD, accept=True).start()
    assert c.got_headers.wait(HEADERS_S), "C: no headers while at the gate"
    assert c.headers.get("x-llama-queue-position") == "2", c.headers
    assert c.headers.get("x-llama-queue-depth") == "2", c.headers
    wait_for(lambda: (1, 2) in b.queued(), 5, "B to see the depth grow to 2")

    body = metrics()
    assert metric(body, "queue_depth") == 2, body[-1500:]

    a.close()
    wait_for(lambda: ": seated" in b.lines, 15, "B to be admitted and seated")
    wait_for(lambda: (1, 1) in c.queued(), 15, "C to move to 1/1")
    b.close()
    assert c.done.wait(60), "C did not finish"

    assert c.queued()[0] == (2, 2), c.lines[:5]
    assert c.lines.index(": seated") < c.first_data(), c.lines[:8]
    assert c.final(), c.lines[-3:]
    assert metric(metrics(), "queue_depth") == 0


def test_gate_stream_cancel_shifts_the_others():
    global server
    gate_server()
    server.start()

    a = gate_holder()
    b = Stream("B", 16, pad=PAD, accept=True).start()
    assert b.got_headers.wait(HEADERS_S)
    c = Stream("C", 16, pad=PAD, accept=True).start()
    assert c.got_headers.wait(HEADERS_S)
    assert c.headers.get("x-llama-queue-position") == "2", c.headers

    b.close()
    wait_for(lambda: (1, 1) in c.queued(), 10, "C to move to 1/1 after B's cancel")
    assert not a.answered()
    assert metric(metrics(), "queue_depth") == 1

    a.close()
    assert c.done.wait(60)
    assert c.final(), c.lines[-3:]


def test_gate_stream_without_accept_waits_silent():
    global server
    gate_server()
    server.start()

    a = gate_holder()
    b = Stream("B", 8, pad=PAD).start()
    time.sleep(1.5)
    assert not b.got_headers.is_set(), "without Accept: text/event-stream a gate wait sends nothing"
    a.close()
    assert b.done.wait(60)
    assert "x-llama-queue-position" not in b.headers
    assert b.comments() == [] or b.comments()[0] == ": seated" or b.comments()[0].startswith(": queued"), b.comments()
    assert b.final(), b.lines[-3:]


def test_gate_stream_accept_without_stream_is_an_error_event():
    global server
    gate_server()
    server.start()

    a = gate_holder()
    b = Stream("B", 8, stream=False, pad=PAD, accept=True).start()
    assert b.got_headers.wait(HEADERS_S)
    assert b.headers.get("content-type", "").startswith("text/event-stream"), b.headers
    a.close()
    assert b.done.wait(60)
    err = [l for l in b.lines if l.startswith("data:")]
    assert len(err) == 1, b.lines
    e = json.loads(err[0][5:])
    assert "stream expected" in e["error"]["message"], e


def test_gate_stream_chat_through_the_ingest_ring():
    """/v1/chat/completions takes the ingest path: the held body is written into a ring once admitted"""
    global server
    gate_server()
    server.start()

    a = gate_holder()
    b = Stream("B", 16, pad=PAD, accept=True, chat=True).start()
    assert b.got_headers.wait(HEADERS_S), "B: no headers while at the gate"
    assert b.headers.get("x-llama-queue-position") == "1", b.headers
    a.close()
    assert b.done.wait(60), "B did not finish"
    assert b.queued()[0] == (1, 1), b.lines[:4]
    i = b.lines.index(": seated")
    assert i < b.first_data(), b.lines[:6]
    assert b.lines[-1] == "data: [DONE]", b.lines[-3:]
    text = "".join(json.loads(l[5:])["choices"][0]["delta"].get("content") or ""
                   for l in b.lines if l.startswith("data:") and l != "data: [DONE]" and json.loads(l[5:])["choices"])
    assert text, b.lines[:8]


# --- [delta] a delta turn the server refuses is a real 409, also for a stream that would wait at the gate ----

def test_gate_stream_delta_refusal_is_a_409_not_an_event():
    """the refusal is decided before the gate stream sends its 200 headers: the client sees the status it acts on"""
    global server
    gate_server()
    server.start()

    a = gate_holder()
    b = Stream("B", 16, pad=PAD, accept=True, chat=True,
               extra={"previous_response_id": "chatcmpl-nobody", "conversation_hash": "0" * 64}).start()
    assert b.done.wait(HEADERS_S), "B: a refused delta waited at the gate"
    assert b.status == 409, (b.status, b.headers, b.lines[:3])
    assert "x-llama-queue-position" not in b.headers, b.headers
    err = json.loads("".join(b.lines))["error"]
    assert err["code"] == "resend_full" and err["reason"] == "unknown_id", err
    assert not a.answered(), "the gate holder was disturbed"
    a.close()


def test_gate_stream_refusal_after_admission_carries_its_status():
    """a refusal only the handler can make comes after the 200 headers: its event names the status it stands for"""
    global server
    gate_server()
    server.start()

    a = gate_holder()
    b = Stream("B", 16, pad=PAD, accept=True, chat=True, extra={"n": 0}).start()
    assert b.got_headers.wait(HEADERS_S)
    assert b.status == 200 and b.headers.get("x-llama-queue-position") == "1", (b.status, b.headers)
    a.close()
    assert b.done.wait(60)
    data = [l for l in b.lines if l.startswith("data:")]
    assert len(data) == 1, b.lines
    e = json.loads(data[0][5:])["error"]
    assert e["status"] >= 400, e
