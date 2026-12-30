import glob
import http.client
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest
from utils import *

from test_cache_arena_stream import _conv, _server
from test_cache_probe import _mk, _probe, _spill, _turn
from test_cache_release_reprefill import make_server
from test_cache_serve_sidecar import Sidecar

# [idle-progress] a restore that reads its record from a peer at a slow but steady rate: nothing runs, the task waits on
# the read, and bytes keep arriving. That is progress, and the idle watchdog must not force a release under it.
# A restore the state arena refuses is the other case: its bytes land nowhere, the idle rescan reads them again every
# second, and the watchdog must still force the release path.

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


REFUSED = "no room in the state arena to read the record now - keeping it, the turn waits"
FORCED_S = 10.0   # the stuck bound is 1 s and the watch looks once a second
NAMED = re.compile(r"wrote through\s+\d+ tokens \([^)]*checkpoints [\d.]+ in [1-9]")


def _log_text(log: str) -> str:
    with open(log, errors="replace") as f:
        return f.read()


@pytest.mark.parametrize("source", ["disk", "peer"])
def test_a_read_the_arena_refuses_is_not_progress_for_the_idle_watchdog(tmp_path, source):
    """nothing runs and a restore finds no room in the state arena: the task waits, and the idle rescan asks again every
    second. Each asking reads the record again - the main section, in units - before the first checkpoint state asks
    for room, and those units and bytes land nowhere. They are not progress: with a 1 s stuck bound the watchdog forces
    the release path anyway. The arena-stream case of 2026-12-29: four conversations a peer owns, the arena full of
    their checkpoint states, a turn's restore refused, and 118 askings with the release path never forced"""
    reader_dir = tmp_path / "cache"                       # _server's directory: a restart on the writer's own tier
    writer_dir = reader_dir if source == "disk" else tmp_path / "owner" / "cache"
    os.makedirs(writer_dir)
    wlog = str(tmp_path / "w.log")
    o = make_server(str(writer_dir), wlog, "--seq-max", "4", n_slots=4, n_ctx=8192,
                    override_kv="qwen4exp.context_length=int:4096", cache_ram=0, cache_wt_tokens=0,
                    n_ctx_checkpoints=4, checkpoint_min_step=128)
    o.start()
    try:
        _conv(o, 0)
    finally:
        o.stop()                                          # a clean stop lands the record and its checkpoint states
    assert NAMED.search(_log_text(wlog)), "precondition: the record names no checkpoint state"

    side = None
    args = []
    if source == "peer":
        side = Sidecar([str(writer_dir)], str(tmp_path / "sidecar.log")).start()
        args = ["--cache-tier-peer-url", side.base]
    # a strict arena of one 2 MiB granule: the main section takes it, and the first checkpoint state is refused
    sp, log = _server(tmp_path, args, {"LLAMA_STATE_BUF_ARENA_MIB": "2", "LLAMA_STATE_BUF_ARENA_STRICT": "1",
                                       "LLAMA_SERVER_IDLE_STUCK_MS": "1000", "LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768"})
    sp.debug = True                                      # the force is a debug line
    sp.start()
    forced = False
    try:
        def ask():
            try:
                _conv(sp, 0)
            except Exception:
                pass   # the server stops under the request: the log is the evidence

        threading.Thread(target=ask, daemon=True).start()
        deadline = time.time() + FORCED_S
        while time.time() < deadline:
            text = _log_text(log)
            forced = text.count(REFUSED) >= 2 and "__TEST_TAG_IDLE_FORCED__" in text
            if forced:
                break
            time.sleep(0.1)
    finally:
        sp.stop()
        if side is not None:
            side.stop()
    text = _log_text(log)

    assert "[restore-wait] no room in the state arena for the record" in text, "precondition: the restore was never refused"
    assert text.count(REFUSED) >= 2, "precondition: the refused restore was never asked again"
    assert "[sched] idle with" in text, "precondition: the idle watch never saw the waiting restore"
    assert re.search(r"- L2: restored\s+\d+ tokens", text) is None, "precondition: a later asking restored the record after all"
    assert forced, f"the watchdog never forced the release path in {FORCED_S:.0f} s: {text.count(REFUSED)} refused reads " \
                   "counted as progress"
