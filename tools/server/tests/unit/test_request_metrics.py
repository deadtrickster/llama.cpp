import glob
import http.client
import json
import os
import re
import socket
import struct
import threading
import time

import pytest
from utils import *

# [req-metrics] every accepted request is in exactly one state until its response finishes:
#   received = processing + deferred + receiving + parsing + queued + io_wait + restoring + suspended + streaming_tail

STATE_GAUGES = [
    "requests_received",
    "requests_processing",
    "requests_deferred",
    "requests_receiving",
    "requests_parsing",
    "requests_queued",
    "requests_io_wait",
    "requests_restoring",
    "requests_suspended",
    "requests_streaming_tail",
]

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.server_metrics = True
    server.n_threads = 2
    server.env = {"CUDA_VISIBLE_DEVICES": ""}


def scrape() -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, res.body
    body = res.body
    out = {}
    for name in STATE_GAUGES:
        m = re.search(rf"^llamacpp:{re.escape(name)} ([\d.eE+-]+)$", body, re.M)
        assert m, f"llamacpp:{name} is missing from /metrics:\n" + "\n".join(
            l for l in body.splitlines() if "requests_" in l)
        out[name] = float(m.group(1))
    return out


def assert_partition(m: dict, what: str = "") -> None:
    parts = sum(m[k] for k in STATE_GAUGES if k != "requests_received")
    assert m["requests_received"] == parts, (
        f"the request account does not add up{': ' + what if what else ''}: "
        f"received {m['requests_received']} != {parts}: {m}")
    for k, v in m.items():
        assert v >= 0, f"{k} is negative: {m}"


def wait_for(pred, timeout: float, what: str) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = scrape()
        assert_partition(last, what)
        if pred(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}; last metrics: {last}")


def test_idle_account_is_zero_and_adds_up():
    server.start()
    m = wait_for(lambda m: m["requests_received"] == 0, 5, "the idle account to be empty")
    assert all(v == 0 for v in m.values()), m


def test_request_receiving_its_body_is_counted():
    server.start()
    assert_partition(wait_for(lambda m: m["requests_received"] == 0, 5, "idle"))

    s = socket.create_connection((server.server_host, server.server_port))
    try:
        # the body is declared large and only its first byte is sent: the request is accepted, its response is not
        s.sendall(
            b"POST /completion HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            b"Content-Length: 4096\r\n\r\n{")
        m = wait_for(lambda m: m["requests_receiving"] >= 1, 10, "a request receiving its body")
        assert m["requests_received"] == 1, m
        assert m["requests_processing"] == 0 and m["requests_deferred"] == 0, m
        assert m["requests_parsing"] == 0, m
    finally:
        s.close()

    m = wait_for(lambda m: m["requests_received"] == 0, 10, "the aborted body request to leave the account")
    assert all(v == 0 for v in m.values()), m


def test_processing_and_deferred_partition_the_requests():
    server.n_slots = 1
    server.n_ctx = 2048
    server.enable_ctx_shift = True
    server.n_predict = None
    server.temperature = 0.0
    server.start()

    holder = {}

    class Holder:
        def __init__(self):
            self.conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=120)
            self.started = False
            self.thread = threading.Thread(target=self.run, daemon=True)

        def run(self):
            body = json.dumps({"prompt": "Once upon a time", "n_predict": 100000, "temperature": 0.0,
                               "ignore_eos": True, "stream": True, "cache_prompt": False})
            self.conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
            resp = self.conn.getresponse()
            assert resp.status == 200, resp.status
            while True:
                line = resp.readline()
                if not line:
                    return
                if line.startswith(b"data:"):
                    self.started = True
                    return

        def close(self):
            try:
                self.conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.conn.close()

    holder["h"] = Holder()
    holder["h"].thread.start()
    deadline = time.time() + 30
    while not holder["h"].started and time.time() < deadline:
        time.sleep(0.05)
    assert holder["h"].started, "the seat holder never started generating"

    second = {}

    def wait_second():
        second["r"] = server.make_request("POST", "/completion", data={
            "prompt": "The quick brown fox", "n_predict": 4, "temperature": 0.0, "cache_prompt": False})

    th2 = threading.Thread(target=wait_second, daemon=True)
    th2.start()
    m = wait_for(lambda m: m["requests_deferred"] >= 1, 15, "the second request to be deferred")
    assert m["requests_received"] == 2, m
    assert m["requests_processing"] == 1, m
    assert m["requests_deferred"] == 1, m
    assert m["requests_streaming_tail"] == 0, m

    holder["h"].close()
    th2.join(timeout=60)
    assert "r" in second and second["r"].status_code == 200, second
    m = wait_for(lambda m: m["requests_received"] == 0, 30, "both requests to finish")
    assert all(v == 0 for v in m.values()), m


def test_streaming_tail_counts_a_finished_generation_whose_response_is_still_open():
    server.n_slots = 1
    server.n_ctx = 2048
    server.enable_ctx_shift = True
    server.n_predict = None
    server.temperature = 0.0
    server.start()
    assert_partition(wait_for(lambda m: m["requests_received"] == 0, 5, "idle"))

    body = json.dumps({
        "prompt": "Once upon a time", "n_predict": 4000, "temperature": 0.0, "ignore_eos": True,
        "stream": True, "timings_per_token": True, "cache_prompt": False}).encode()
    req = (f"POST /completion HTTP/1.1\r\nHost: {server.server_host}:{server.server_port}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
    s.connect((server.server_host, server.server_port))
    try:
        s.sendall(req)
        # the client reads nothing: the socket fills, the HTTP thread blocks in its writes, while the server
        # finishes the generation and releases its seat
        m = wait_for(lambda m: m["requests_streaming_tail"] >= 1, 60,
                     "a finished generation whose stream is still being written")
        assert m["requests_received"] == 1, m
        assert m["requests_processing"] == 0, m
        assert m["requests_deferred"] == 0, m
    finally:
        s.close()

    m = wait_for(lambda m: m["requests_received"] == 0, 30, "the closed stream to leave the account")
    assert all(v == 0 for v in m.values()), m


# --- restore fetching: a conversation left on disk is read in units on the mover thread while the request waits ---

PROMPT_A = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 10
SPILL_NAME = re.compile(r"-(\d+)-[0-9a-f]{16}\.spill$")


def spill_token_ids(path: str) -> list[int]:
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        assert magic == 0x4C325350, f"{path}: not an L2 spill file"
        (header_bytes,) = struct.unpack("<Q", f.read(8))
        hdr = f.read(header_bytes)
    (packed_len,) = struct.unpack("<Q", hdr[:8])
    words = struct.unpack(f"<{packed_len // 4}I", hdr[8:8 + packed_len])
    n_tokens = words[2]
    return list(words[3:3 + n_tokens])


def disk_cached_prompt(cache_dir: str, log: str) -> list[int]:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 256
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.kv_unified = True
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 64
    sp.cache_ram = 2
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 0
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.start()
    try:
        r = sp.make_request("POST", "/completion", data={
            "prompt": PROMPT_A, "n_predict": 64, "cache_prompt": True})
        assert r.status_code == 200, r.body
        assert r.body["timings"]["cache_n"] == 0, r.body["timings"]
    finally:
        sp.stop()
    files = sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))
    assert files, f"nothing reached the disk tier: {os.listdir(cache_dir)}"
    tip = max(files, key=lambda p: int(SPILL_NAME.search(p).group(1)))
    return spill_token_ids(tip)


def test_restore_fetch_and_processing_are_accounted(tmp_path):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir, exist_ok=True)
    conversation = disk_cached_prompt(cache_dir, str(tmp_path / "server_a.log"))

    server.n_ctx = 256
    server.n_slots = 1
    server.kv_unified = True
    server.n_batch = 32
    server.n_ubatch = 32
    server.temperature = 0.0
    server.n_predict = 8
    server.cache_ram = 2
    server.slot_save_path = cache_dir
    server.cache_tier_disk_mib = 256
    server.cache_wt_tokens = 32
    server.cache_group_tokens = 0
    server.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_RESTORE_UNIT_BYTES": "16384",
                  "LLAMA_SERVER_RESTORE_DELAY_MS": "40"}
    server.start()

    out = {}

    def run():
        out["r"] = server.make_request("POST", "/completion", data={
            "prompt": conversation, "n_predict": 8, "cache_prompt": True})

    th = threading.Thread(target=run, daemon=True)
    th.start()
    m = wait_for(lambda m: m["requests_io_wait"] >= 1 or m["requests_restoring"] >= 1, 30,
                 "a restore waiting on its bytes")
    assert m["requests_received"] == 1, m
    assert m["requests_processing"] == 0, m
    assert m["requests_deferred"] == 0, m
    th.join(timeout=60)
    assert "r" in out and out["r"].status_code == 200, out
    m = wait_for(lambda m: m["requests_received"] == 0, 15, "the restored request to finish")
    assert all(v == 0 for v in m.values()), m
