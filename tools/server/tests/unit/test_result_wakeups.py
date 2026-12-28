import http.client
import json
import os
import threading
import time

import pytest
from utils import *

# A result wakes only the reader of its task. Requests waiting for the one seat sit in recv() while the seat
# streams tokens; if every token woke each of them, the server's voluntary context switches per token would grow
# by about two per waiter. Counted from /proc, so the bound does not depend on how fast the box is.

server: ServerProcess

N_WAITERS = 32
WINDOW_S = 4.0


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
    server.n_threads = 2
    server.extra_args = ["--threads-http", str(N_WAITERS + 16)]
    server.env = {"CUDA_VISIBLE_DEVICES": ""}


def voluntary_switches(pid: int) -> int:
    n = 0
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            with open(f"/proc/{pid}/task/{tid}/status") as f:
                for line in f:
                    if line.startswith("voluntary_ctxt_switches:"):
                        n += int(line.split()[1])
        except OSError:
            pass   # a thread that exited between listdir and open
    return n


class Holder:
    """the seat holder: streams until closed, counting tokens"""

    def __init__(self):
        self.tokens = 0
        self.conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=120)
        body = {"prompt": "Once upon a time", "n_predict": 1000000, "temperature": 0.0, "ignore_eos": True,
                "stream": True, "cache_prompt": False}
        self.conn.request("POST", "/completion", body=json.dumps(body), headers={"Content-Type": "application/json"})
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            r = self.conn.getresponse()
            while True:
                line = r.fp.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    self.tokens += 1
        except OSError:
            pass

    def close(self):
        try:
            self.conn.sock.shutdown(2)
        except OSError:
            pass
        self.thread.join(timeout=30)


def waiter(i: int, stream: bool):
    try:
        c = http.client.HTTPConnection(server.server_host, server.server_port, timeout=120)
        body = {"prompt": f"The {i} little bird", "n_predict": 4, "temperature": 0.0, "stream": stream}
        c.request("POST", "/completion", body=json.dumps(body), headers={"Content-Type": "application/json"})
        c.getresponse().read()
        c.close()
    except OSError:
        pass


def switches_per_token(pid: int, n_waiters: int, stream: bool) -> float:
    h = Holder()
    deadline = time.time() + 30
    while h.tokens < 100 and time.time() < deadline:
        time.sleep(0.01)
    assert h.tokens >= 100, "the seat holder did not start"
    ws = [threading.Thread(target=waiter, args=(i, stream), daemon=True) for i in range(n_waiters)]
    for w in ws:
        w.start()
    time.sleep(1.0)
    t0, s0 = h.tokens, voluntary_switches(pid)
    time.sleep(WINDOW_S)
    t1, s1 = h.tokens, voluntary_switches(pid)
    h.close()
    for w in ws:
        w.join(timeout=60)
    assert t1 - t0 >= 100, f"too few tokens in the window ({t1 - t0})"
    return (s1 - s0) / (t1 - t0)


@pytest.mark.parametrize("stream", [True, False])
def test_tokens_do_not_wake_waiting_requests(stream: bool):
    global server
    server.start()
    pid = listening_pid(server.server_port)
    assert pid is not None
    base = switches_per_token(pid, 0, stream)
    loaded = switches_per_token(pid, N_WAITERS, stream)
    extra = loaded - base
    # one wake per waiter per token is N_WAITERS; the waiters' own poll timeouts add well under one per token
    assert extra < N_WAITERS / 4, f"{extra:.1f} extra context switches per token with {N_WAITERS} waiters (base {base:.1f})"
