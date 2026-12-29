import glob
import http.client
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest
from utils import *

from test_cache_serve_sidecar import Sidecar

# [idle-progress] a restore that reads its record from a peer at a slow but steady rate: nothing runs, the task waits on
# the read, and bytes keep arriving. That is progress, and the idle watchdog must not force a release under it.

N_PROMPT = 400
SECONDS = 4.0   # the throttled read of the record, against a 1 s stuck bound


def _mk(cache_dir: str, log: str, extra: list[str] | None = None, env: dict | None = None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = 4096
    sp.n_batch = 128
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 0
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = 0     # whole-state records: one read unit, so only the peer's bytes show the progress
    sp.spec_type = "none"
    sp.n_threads = 2
    sp.debug = True
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if env:
        sp.env.update(env)
    sp.extra_args = list(extra or [])
    sp.log_path = log
    return sp


def _tokens(sp: ServerProcess, n: int) -> list:
    text = ""
    while True:
        text += "The lighthouse keeper climbed the spiral stairs each dusk and polished the great lens. "
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
        if len(r.body["tokens"]) >= n:
            return r.body["tokens"][:n]


def _turn(sp: ServerProcess, toks: list) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": toks, "n_predict": 4, "temperature": 0.0, "cache_prompt": True}, timeout=120)
    assert r.status_code == 200, r.body
    return r.body


class _Throttle:
    """an HTTP proxy in front of the peer that sends large bodies at `rate` bytes a second, in small pieces"""

    def __init__(self, upstream: str, rate: float):
        up = urlparse(upstream)
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _forward(self, method: str):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n > 0 else None
                c = http.client.HTTPConnection(up.hostname, up.port, timeout=30)
                hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection")}
                c.request(method, self.path, body=body, headers=hdrs)
                r = c.getresponse()
                data = r.read()
                self.send_response(r.status)
                for k, v in r.getheaders():
                    if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if len(data) < 16384:
                    self.wfile.write(data)
                    return
                outer.throttled += len(data)
                piece = 2048
                for i in range(0, len(data), piece):
                    self.wfile.write(data[i:i + piece])
                    self.wfile.flush()
                    time.sleep(piece / rate)

            def do_GET(self):
                self._forward("GET")

            def do_POST(self):
                self._forward("POST")

        self.throttled = 0
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self):
        self.srv.shutdown()


def test_a_slow_peer_read_is_progress_for_the_idle_watchdog(tmp_path):
    owner = str(tmp_path / "owner")
    os.makedirs(owner)
    # the record, on the owner's disk: written at the reply end, flushed by a clean stop
    w = _mk(owner, str(tmp_path / "owner.log"))
    w.start(timeout_seconds=120)
    try:
        toks = _tokens(w, N_PROMPT)
        _turn(w, toks)
    finally:
        w.stop()
    recs = glob.glob(os.path.join(owner, "l2p-*.spill"))
    assert recs, "precondition: the owner wrote no record"
    size = max(os.path.getsize(p) for p in recs)

    side = Sidecar([owner], str(tmp_path / "sidecar.log")).start()
    proxy = _Throttle(side.base, rate=max(4096.0, size / SECONDS))
    mine = str(tmp_path / "mine")
    os.makedirs(mine)
    log = str(tmp_path / "reader.log")
    r = _mk(mine, log, extra=["--cache-tier-peer-url", proxy.base],
            env={"LLAMA_SERVER_IDLE_STUCK_MS": "1000", "LLAMA_ARG_RESTORE_PREFETCH_MIB": "0"})
    r.start(timeout_seconds=120)
    try:
        t0 = time.time()
        body = _turn(r, toks)
        took = time.time() - t0
    finally:
        r.stop()
        proxy.stop()
        side.stop()
    with open(log, errors="replace") as f:
        text = f.read()
    assert body["timings"].get("cache_n", 0) > 0, f"precondition: nothing was restored from the peer: {body['timings']}"
    assert proxy.throttled > 0 and took >= 2.0, \
        f"precondition: the peer read was not slow ({proxy.throttled} bytes throttled, {took:.1f} s)"
    assert "[sched] idle with" in text, "precondition: the idle watch never saw the waiting restore"
    assert "__TEST_TAG_IDLE_FORCED__" not in text, "the watchdog fired while the peer was sending bytes"
