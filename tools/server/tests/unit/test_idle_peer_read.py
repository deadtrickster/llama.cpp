import glob
import http.client
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest
from utils import *

from test_cache_probe import _mk, _probe, _spill, _turn
from test_cache_serve_sidecar import Sidecar

# [idle-progress] a restore that reads its record from a peer at a slow but steady rate: nothing runs, the task waits on
# the read, and bytes keep arriving. That is progress, and the idle watchdog must not force a release under it.

SECONDS = 4.0   # the throttled read of the record, against a 1 s stuck bound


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
    # the record, on the owner's disk: pushed out of a small RAM tier by the conversations after it
    owner = str(tmp_path / "owner")
    os.makedirs(owner)
    w = _mk(str(tmp_path / "owner.log"), cache_ram=2, disk=owner, group_tokens=0)
    w.start(timeout_seconds=180)
    try:
        toks = _spill(w)
        time.sleep(0.5)
        assert _probe(w, toks)["best"]["tier"] == "disk", "precondition: the record is on the owner's disk"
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
    # whole-state records and the default read unit: one unit, so only the peer's bytes show the progress
    r = _mk(log, cache_ram=2, disk=mine, group_tokens=0,
            env={"LLAMA_SERVER_IDLE_STUCK_MS": "1000", "LLAMA_ARG_RESTORE_PREFETCH_MIB": "0"})
    r.extra_args = (r.extra_args or []) + ["--cache-tier-peer-url", proxy.base]
    r.debug = True
    r.start(timeout_seconds=180)
    try:
        t0 = time.time()
        body = _turn(r, toks, n_predict=4)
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
