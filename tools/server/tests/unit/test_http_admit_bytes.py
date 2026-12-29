import http.client
import json
import re
import select
import socket
import threading
import time

import pytest
from utils import *

# [admit] the HTTP admission gate bounds request-body memory, it is not a scheduler: a request posted and deferred
# for cells or a seat holds no place there. The runner holds most of a pinned 1024-cell pool and generates slowly
# (LLAMA_SERVER_TEST_STEP_DELAY_US), so 500-token fillers wait posted. An unused 80 KiB field gets past the 64 KiB floor.
#
# NOTE: run this file with PORT set to something free, e.g.
#   PORT=8340 pytest unit/test_http_admit_bytes.py

POOL = 1024
RUNNER_PROMPT = 600
RUNNER_TOKENS = 380
FILLER_PROMPT = 500
N_FILLERS = 8
STEP_DELAY_US = 50000   # 380 tokens take about 19 s
PAD = 80 << 10
SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def _mk(log_path: str, extra: list[str] | None = None) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = 2
    sp.n_ctx = POOL
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 0
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.pool_admit = "wait"
    sp.server_metrics = True
    sp.log_path = log_path
    sp.extra_args = extra
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": str(STEP_DELAY_US)}
    return sp


def _wait_ready(sp: ServerProcess, timeout_s: int = 180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _text_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _metrics(sp: ServerProcess) -> str:
    m = sp.make_request("GET", "/metrics")
    assert m.status_code == 200
    return m.body


def _metric(body: str, name: str) -> float:
    m = re.search(rf"^llamacpp:{re.escape(name)} ([\d.e+-]+)$", body, re.M)
    assert m, f"{name} not in /metrics"
    return float(m.group(1))


def _posted(sp: ServerProcess) -> int:
    """POSTs past the gate with their task posted: received and no longer at the gate, rendering or tokenizing"""
    body = _metrics(sp)
    return int(_metric(body, "requests_received") - _metric(body, "requests_parsing"))


def _wait_for(pred, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


class Req:
    """one POST read to its end on its own thread"""

    def __init__(self, sp: ServerProcess, path: str, body: dict, stream: bool):
        self.sp = sp
        self.path = path
        body = dict(body)
        body["stream"] = stream
        self.body = json.dumps(body)
        self.status = None
        self.lines: list[str] = []
        self.data = b""
        self.done = threading.Event()
        self.error = None
        self.conn = None
        self.closed = False
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def run(self):
        try:
            self.conn = http.client.HTTPConnection(self.sp.server_host, self.sp.server_port, timeout=300)
            self.conn.request("POST", self.path, body=self.body, headers={"Content-Type": "application/json"})
            resp = self.conn.getresponse()
            self.status = resp.status
            self.data = resp.read()
            self.lines = [l for l in self.data.decode(errors="replace").splitlines() if l]
        except (OSError, http.client.HTTPException, ValueError, AttributeError) as e:
            if not self.closed:
                self.error = e
        finally:
            self.done.set()

    def close(self):
        self.closed = True
        try:
            self.conn.sock.shutdown(socket.SHUT_RDWR)
        except (OSError, AttributeError):
            pass
        self.conn.close()

    def timings(self) -> dict:
        """the timings of a finished request, streamed or not"""
        if self.data.startswith(b"{"):
            return json.loads(self.data).get("timings", {})
        for l in reversed(self.lines):
            if l.startswith("data:") and l != "data: [DONE]":
                d = json.loads(l[5:])
                if "timings" in d:
                    return d["timings"]
        return {}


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


def _body(path: str, text: str, n_predict: int, pad: int) -> dict:
    if path == "/completion":
        b = {"prompt": text, "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True, "cache_prompt": False}
    else:
        b = {"messages": [{"role": "user", "content": text}], "max_tokens": n_predict, "temperature": 0.0}
    if pad:
        b["x_pad"] = "x" * pad
    return b


def _start_runner(sp: ServerProcess) -> Req:
    runner = Req(sp, "/completion", {
        "prompt": _text_of(sp, RUNNER_PROMPT), "id_slot": 0, "n_predict": RUNNER_TOKENS, "temperature": 0.0,
        "ignore_eos": True, "cache_prompt": False}, stream=False).start()
    assert _wait_for(lambda: _metric(_metrics(sp), "requests_processing") >= 1, 30), "the runner never seated"
    return runner


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("path", ["/completion", "/v1/chat/completions"])
def test_small_request_is_posted_past_deferred_requests(path, stream):
    """Eight requests sit posted and deferred behind a runner that holds the pool. They are past the gate and out of
    the receive rings, so a small request after them is parsed and posted at once, not after the pool frees."""
    log = server_log_path()
    sp = _mk(log)
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        runner = _start_runner(sp)

        filler_text = _text_of(sp, FILLER_PROMPT)
        fillers = [Req(sp, path, _body(path, filler_text, 8, PAD), stream=stream).start() for _ in range(N_FILLERS)]
        # all of them posted, where the gate lets them through; a gate that holds their places stops short
        _wait_for(lambda: _posted(sp) >= 1 + N_FILLERS, 10)
        time.sleep(1.0)
        n0 = _posted(sp)
        assert not runner.done.is_set(), "the runner finished before the probe: no contention, the case proves nothing"

        t0 = time.time()
        probe = Req(sp, path, _body(path, "Hello", 4, PAD), stream=True).start()
        posted = _wait_for(lambda: _posted(sp) >= n0 + 1, 1.0)
        dt = time.time() - t0
        assert not runner.done.is_set(), "the runner finished while the probe waited: the case proves nothing"
        assert posted, (f"the probe was not posted within {dt:.2f} s behind {N_FILLERS} deferred requests "
                        f"(posted {n0} before it): it waited at the gate")

        body = _metrics(sp)
        assert _metric(body, "http_gate_waiting") == 0, body[-1200:]
        assert _metric(body, "http_admitted") == 0, "a posted request still counts at the gate"
        assert _metric(body, "http_admitted_bytes") == 0, body[-1200:]

        for r in [runner, probe] + fillers:
            assert r.done.wait(240), "a request did not finish"
            assert r.error is None and r.status == 200, (r.status, r.error, r.data[:300])
        t = probe.timings()
        assert "gate_ms" in t and t["gate_ms"] < 1000, t
        assert t["queued_ms"] >= t["gate_ms"], t
    finally:
        sp.stop()


def test_byte_budget_still_bounds_resident_bodies():
    """--http-admit-mib 1: a 700 KiB body still arriving holds its bytes at the gate, so a second 700 KiB body waits
    until the first is posted. The wait shows up in the waiter's queued_ms and gate_ms."""
    big = 700 << 10
    log = server_log_path()
    sp = _mk(log, ["--http-admit-mib", "1"])
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        runner = _start_runner(sp)

        holder = Trickle(sp.server_host, sp.server_port, "/v1/chat/completions",
                         _body("/v1/chat/completions", "Hello", 4, big))
        assert _wait_for(lambda: _metric(_metrics(sp), "http_admitted_bytes") >= big, 10), _metrics(sp)[-1200:]

        t0 = time.time()
        waiter = Req(sp, "/completion", _body("/completion", "Hello", 4, big), stream=True).start()
        assert _wait_for(lambda: _metric(_metrics(sp), "http_gate_waiting") == 1, 5), _metrics(sp)[-1200:]
        time.sleep(2.0)
        body = _metrics(sp)
        assert not holder.answered(), "the holder was answered early: the case proves nothing"
        assert _metric(body, "http_gate_waiting") == 1, "a body past the budget was admitted"
        assert _metric(body, "http_gate_waiting_bytes") >= big, body[-1200:]
        assert _metric(body, "http_admitted_bytes") < 2 * big, body[-1200:]

        # the rest of the holder's body: it is parsed and posted, and the waiter goes in behind it
        status, out = holder.finish()
        assert status == 200, out[:300]
        for r in (runner, waiter):
            assert r.done.wait(240), "a request did not finish"
            assert r.error is None and r.status == 200, (r.status, r.error, r.data[:300])
        elapsed_ms = (time.time() - t0) * 1000.0
        t = waiter.timings()
        assert t.get("gate_ms", 0) >= 2000, t
        assert t["gate_ms"] <= elapsed_ms, (t, elapsed_ms)
        assert t["queued_ms"] >= t["gate_ms"], t
        body = _metrics(sp)
        assert _metric(body, "http_admitted_bytes") == 0 and _metric(body, "http_gate_waiting") == 0, body[-1200:]
    finally:
        sp.stop()
