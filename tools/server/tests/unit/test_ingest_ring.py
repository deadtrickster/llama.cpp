import json
import re
import socket
import threading
import time

import pytest
import requests

from utils import *

# [ingest-ring] the receive rings are sized from a measured default (a 2 MiB ring, not n_ctx * 8), populated at
# init and resident: no page faults under a body, and the whole cost is n_rings x ring. A body the ring cannot
# hold waits at the admission gate before it is read: an ingest that does not fit is "not now" (503 +
# Retry-After), never a whole-body buffer held while it waits.

FILLER = "the caravan crossed the desert counting wells and arguing about maps; water was rationed\n" * 30


def _server(env=None, extra=None, metrics=False):
    s = ServerPreset.tinyllama2()
    s.n_slots = 1
    s.n_ctx = 4096
    s.n_batch = 512
    s.n_predict = 1
    s.jinja = True
    s.chat_template_file = "../../../models/templates/Qwen4-35B-A3B.jinja"
    s.server_metrics = metrics
    s.log_path = server_log_path()
    s.env = {"CUDA_VISIBLE_DEVICES": "", **(env or {})}
    s.extra_args = extra
    return s


def _body(text):
    return json.dumps({"model": "x", "messages": [{"role": "user", "content": text}],
                       "temperature": 0, "max_tokens": 1}, separators=(",", ":"), ensure_ascii=False).encode()


def _ring_rss_kib(pid):
    """the RSS of the process's llama-ingest-ring mappings, in KiB"""
    total = 0
    in_ring = False
    with open(f"/proc/{pid}/smaps") as f:
        for line in f:
            if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
                in_ring = "llama-ingest-ring" in line
            elif in_ring and line.startswith("Rss:"):
                total += int(line.split()[1])
    return total


def _metric(sp, name):
    body = requests.get(sp.make_url("/metrics"), timeout=10).text
    m = re.search(rf"^llamacpp:{re.escape(name)} ([\d.e+-]+)$", body, re.M)
    assert m, f"{name} not in /metrics"
    return float(m.group(1))


def _wait_for(pred, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.1)
    return pred()


def test_the_ring_is_sized_from_a_measured_default_and_holds_its_pages_steady():
    """The default is a 2 MiB ring (production's largest body was 0.67 MiB), populated at init: the process
    starts with exactly n_rings x ring resident, and a chat body leaves that figure where it was. The ring is
    scratch, so the pages are not punched back out - that would be a page-fault storm on the next body."""
    s = _server()
    s.start()
    try:
        assert _ring_rss_kib(s.process.pid) == 5 * 2048, (
            f"the rings hold {_ring_rss_kib(s.process.pid)} KiB at startup, not 5 x 2 MiB populated")
        r = requests.post(s.make_url("/v1/chat/completions/input_tokens"), data=_body("hello " + FILLER),
                          headers={"Content-Type": "application/json"}, timeout=120)
        assert r.status_code == 200, r.text
        assert _ring_rss_kib(s.process.pid) == 5 * 2048, (
            f"a body moved the ring's resident pages: {_ring_rss_kib(s.process.pid)} KiB")
        log = open(s.log_path).read()
    finally:
        s.stop()

    m = re.search(r"ingest: (\d+) receive rings of (\d+) MiB", log)
    assert m, f"no ingest ring line:\n{log[-3000:]}"
    n, mib = int(m.group(1)), int(m.group(2))
    assert (n, mib) == (5, 2), f"{n} rings of {mib} MiB: the default is not the measured 2 MiB ring"
    assert n * mib <= 32, f"{n} x {mib} MiB is past the 32 MiB the rings may cap at"


def test_a_body_over_the_ring_waits_at_the_gate_before_it_is_read():
    """A 1.5 MiB body against a 1 MiB ring takes the full path. It waits at the admission gate on its declared
    length, holding its socket only: a second oversize body waits in line, and a third past --http-wait-mib is
    answered "not now" (503 + Retry-After) without a body read."""
    s = _server(env={"LLAMA_SERVER_INGEST_RING_MIB": "1"},
                extra=["--http-admit-mib", "1", "--http-wait-mib", "1"], metrics=True)
    s.start()
    try:
        big = _body("a" * (1536 << 10))
        assert len(big) > (1 << 20), "precondition: the body must be larger than the 1 MiB ring"

        sock = socket.create_connection((s.server_host, s.server_port), timeout=120)
        head = (f"POST /v1/chat/completions/input_tokens HTTP/1.1\r\nHost: {s.server_host}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(big)}\r\nConnection: close\r\n\r\n")
        sock.sendall(head.encode() + big[:-1])

        assert _wait_for(lambda: _metric(s, "http_admitted_bytes") >= len(big), 10), (
            "an oversize body was not admitted at the gate before its body was read")

        waiter = {}
        def post_waiter():
            r = requests.post(s.make_url("/v1/chat/completions/input_tokens"), data=big,
                              headers={"Content-Type": "application/json"}, timeout=120)
            waiter["code"], waiter["text"] = r.status_code, r.text
        t = threading.Thread(target=post_waiter, daemon=True)
        t.start()
        assert _wait_for(lambda: _metric(s, "http_gate_waiting") == 1, 10), (
            f"the second oversize body was not held at the gate: {_metric(s, 'http_gate_waiting')} waiting")

        # over the wait cap: "not now", and the body is never read
        third = requests.post(s.make_url("/v1/chat/completions/input_tokens"), data=_body("b" * (80 << 10)),
                              headers={"Content-Type": "application/json"}, timeout=30)
        assert third.status_code == 503, f"a body over the wait cap was answered {third.status_code}: {third.text[:300]}"
        assert third.headers.get("Retry-After") == "5", third.headers
        assert third.json()["error"]["type"] == "unavailable_error", third.text[:300]

        # the rest of the first body: it is read, posted, and the waiter goes in behind it
        sock.sendall(big[-1:])
        out = b""
        while True:
            chunk = sock.recv(1 << 16)
            if not chunk:
                break
            out += chunk
        sock.close()
        assert out.startswith(b"HTTP/1.1 200"), out[:300]
        assert t.join(120) is None and waiter.get("code") == 200, waiter

        assert _wait_for(lambda: _metric(s, "http_admitted_bytes") == 0 and _metric(s, "http_gate_waiting") == 0, 10)
    finally:
        s.stop()
