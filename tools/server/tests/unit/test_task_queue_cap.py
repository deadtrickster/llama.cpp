import json
import re
import socket
import threading
import time

import pytest
from utils import *

# [queue-cap] Tasks waiting for a seat hold their prompt tokens and task_params outside the HTTP admission
# gate. The waiting task queues are capped in bytes: a work task that would push them past the cap is
# refused with 503 instead of queued. The cap is measured from the server itself: one deferred request's
# task_queue_bytes, so the test does not depend on the size of server_task.

PROMPT_TOKENS = 1500

server: ServerProcess


def make_server(cap_bytes: int) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = 2048
    sp.enable_ctx_shift = True
    sp.n_predict = None
    sp.temperature = 0.0
    sp.seed = 42
    sp.spec_type = "none"
    sp.server_metrics = True
    sp.n_threads = 2
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TASK_QUEUE_BYTES": str(cap_bytes)}
    return sp


def metric(body: str, name: str) -> float:
    m = re.search(rf"^llamacpp:{re.escape(name)} ([\d.eE+-]+)$", body, re.M)
    assert m, f"llamacpp:{name} is missing from /metrics"
    return float(m.group(1))


def scrape(sp: ServerProcess) -> str:
    res = sp.make_request("GET", "/metrics")
    assert res.status_code == 200, res.body
    return res.body


def prompt_text(sp: ServerProcess, n_tokens: int) -> str:
    unit = "Once upon a time in a land far away. "
    res = sp.make_request("POST", "/tokenize", data={"content": unit})
    assert res.status_code == 200, res.body
    per = len(res.body["tokens"])
    assert per > 0
    return unit * (n_tokens // per + 1)


class SeatHolder:
    """a streaming request that keeps the one seat until close()"""

    def __init__(self, sp: ServerProcess):
        self.sock = socket.create_connection((sp.server_host, sp.server_port), timeout=60)
        body = json.dumps({
            "prompt": "Once upon a time",
            "n_predict": 1000000,
            "temperature": 0.0,
            "seed": 42,
            "ignore_eos": True,
            "stream": True,
            "cache_prompt": False,
        }).encode()
        req = (
            b"POST /completion HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nConnection: close\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        )
        self.sock.settimeout(60)
        self.sock.sendall(req)
        buf = b""
        deadline = time.time() + 30
        while b"data:" not in buf and time.time() < deadline:
            part = self.sock.recv(4096)
            if not part:
                break
            buf += part
        assert b"data:" in buf, "the seat holder never got its first token"

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


class Deferred:
    """a non-streaming request that waits for the seat until the holder closes"""

    def __init__(self, sp: ServerProcess, prompt: str):
        self.sp = sp
        self.prompt = prompt
        self.status = None
        self.body = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            res = self.sp.make_request("POST", "/completion", timeout=120, data={
                "prompt": self.prompt,
                "n_predict": 2,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
                "cache_prompt": False,
            })
            self.status = res.status_code
            self.body = res.body
        except Exception as e:  # noqa: BLE001 - surfaced by join()
            self.status = -1
            self.body = str(e)

    def join(self, timeout: float = 120) -> None:
        self.thread.join(timeout)
        assert not self.thread.is_alive(), "the request thread did not finish"


def wait_metric(sp: ServerProcess, pred, what: str, timeout: float = 20.0) -> str:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = scrape(sp)
        if pred(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}; last metrics: {last}")


def measure_one_task(sp: ServerProcess, prompt: str, cap_bytes: int) -> int:
    """start one holder, post one request that must wait, return its queued bytes"""
    holder = SeatHolder(sp)
    try:
        pending = Deferred(sp, prompt)
        m = wait_metric(sp, lambda b: metric(b, "task_queue_bytes") > 0 and metric(b, "requests_deferred") >= 1,
                        "the request to be deferred")
        bytes_queued = int(metric(m, "task_queue_bytes"))
        assert metric(m, "task_queue_cap_bytes") == cap_bytes, "the task queue cap was not the configured one"
        holder.close()
        pending.join()
        assert pending.status == 200, f"the deferred request failed: {pending.status} {pending.body}"
        return bytes_queued
    finally:
        try:
            holder.close()
        except OSError:
            pass


def test_a_full_task_queue_refuses_with_503():
    # 1. one deferred task's size, on a server with no effective cap
    global server
    calibration = make_server(1 << 30)
    calibration.start()
    try:
        prompt = prompt_text(calibration, PROMPT_TOKENS)
        one_task = measure_one_task(calibration, prompt, 1 << 30)
    finally:
        calibration.stop()
    assert one_task > 0, "the deferred task held no bytes"
    cap = one_task + max(4096, one_task // 4)   # the first task fits, two do not

    # 2. the capped server: the first request waits, the second is refused with 503
    server = make_server(cap)
    server.start()
    holder = SeatHolder(server)
    try:
        first = Deferred(server, prompt)
        m = wait_metric(server, lambda b: metric(b, "task_queue_bytes") > 0 and metric(b, "requests_deferred") >= 1,
                        "the first request to be deferred")
        used = metric(m, "task_queue_bytes")
        assert used <= cap, f"a task that fits the cap was queued at {used} > {cap}"

        second = server.make_request("POST", "/completion", timeout=60, data={
            "prompt": prompt,
            "n_predict": 2,
            "temperature": 0.0,
            "seed": 42,
            "stream": False,
            "cache_prompt": False,
        })
        assert second.status_code == 503, f"expected 503 from a full task queue, got {second.status_code}: {second.body}"
        assert isinstance(second.body, dict) and second.body["error"]["code"] == 503, second.body

        m = scrape(server)
        assert metric(m, "task_queue_refused_total") >= 1, "the refusal was not counted"
        assert metric(m, "task_queue_bytes") <= cap, "the refused task was counted against the queue"

        holder.close()
        first.join()
        assert first.status == 200, f"the queued request failed after the seat freed: {first.status} {first.body}"

        m = wait_metric(server, lambda b: metric(b, "task_queue_bytes") == 0, "the task queue to drain")
        assert metric(m, "task_queue_entries") == 0
    finally:
        try:
            holder.close()
        except OSError:
            pass
        server.stop()
