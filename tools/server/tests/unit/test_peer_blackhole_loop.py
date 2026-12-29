import json

import pytest
import os
import socket
import threading
import time

from utils import *

# [loop-io] lu1 and lu3 16:00 of 12-29: lu2 froze (ping and TCP handshakes answered, nothing above the kernel did), and
# a peer refresh on each decode loop sat on its sidecar for 78.6 s and 90.1 s: no decode, no launch, /health 503. A
# peer that accepts and never answers is a listening socket nobody accepts from. A long stream runs while new
# conversations miss the cache and make the loop refresh its peers; the longest gap between the stream's tokens is
# what the clients saw.

N_GEN = 2000


def _blackhole() -> tuple[socket.socket, int]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    s.listen(512)   # the kernel completes every handshake; nothing ever reads or answers
    return s, s.getsockname()[1]


@pytest.mark.parametrize("kind", ["accepts", "drops"])
def test_a_frozen_peer_does_not_stall_the_decode_loop(tmp_path, kind):
    # accepts: the handshake completes and nothing answers (lu2 frozen). drops: a SYN nobody answers (TEST-NET-1)
    hole, port = _blackhole()
    host = "127.0.0.1" if kind == "accepts" else "192.0.2.1"
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 3
    sp.n_ctx = 8192
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 0
    sp.slot_save_path = str(tmp_path)
    sp.spec_type = "none"
    sp.n_threads = 1
    sp.debug = True
    sp.log_path = os.path.join(str(tmp_path), "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"}
    sp.extra_args = ["--cache-tier-peer-url", f"http://{host}:{port}", "--cache-tier-peer-refresh-ms", "200"]
    sp.start(timeout_seconds=120)
    gaps: list[float] = []
    try:
        def stream():
            import http.client
            c = http.client.HTTPConnection(sp.server_host, sp.server_port, timeout=600)
            c.request("POST", "/completion", body=json.dumps({
                "prompt": "Once upon a time the long stream", "n_predict": N_GEN, "ignore_eos": True,
                "temperature": 0.0, "stream": True, "cache_prompt": False}),
                headers={"Content-Type": "application/json"})
            r = c.getresponse()
            last = None
            while True:
                line = r.readline()
                if not line:
                    break
                if line.startswith(b"data:"):
                    now = time.time()
                    if last is not None:
                        gaps.append(now - last)
                    last = now

        # a conversation in the cache, whose later turns are restored and so list the peers first
        base = "Once upon a time there was a cat who sailed the sea. " * 12
        r = sp.make_request("POST", "/completion", data={"prompt": base, "n_predict": 4, "temperature": 0.0,
                                                         "cache_prompt": True})
        assert r.status_code == 200
        t = threading.Thread(target=stream, daemon=True)
        t.start()
        # past the down window the start-up probe opened, so the loop asks the peer again
        time.sleep(12.0)
        # new conversations: each finds nothing here and lists the peer before it is priced
        for i in range(6):
            sp.make_request("POST", "/completion", data={
                "prompt": f"A brand new question number {i} about boats and the sea. " * 6, "n_predict": 4,
                "temperature": 0.0, "cache_prompt": True}, timeout=300)
            time.sleep(0.5)
        t.join(timeout=600)
    finally:
        sp.stop()
        hole.close()
    assert len(gaps) > N_GEN // 2, f"the stream did not run: {len(gaps)} tokens"
    worst = max(gaps)
    print(f"longest gap between tokens {worst:.2f} s over {len(gaps)} tokens")
    assert worst < 1.0, f"the decode loop stalled {worst:.1f} s on a frozen peer"


def test_a_delta_peer_wait_holds_its_bound_against_a_frozen_peer(tmp_path):
    # [loop-io] the 20 s delta flush held 144 s live: each call to the frozen peer waited longer than the whole bound
    from test_delta_turns import Conversation, error_of, make_server, state_of
    hole, port = _blackhole()
    sp = make_server(tmp_path, disk=True)
    sp.extra_args += ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--delta-peer-wait-ms", "3000"]
    sp.start(timeout_seconds=120)
    try:
        time.sleep(11.0)   # past the down window the start-up probe opened
        a = Conversation(sp, "B")
        state_of(a.turn())
        a.prev_id = "chatcmpl-" + "Q" * 32
        a.add_user("Continue the story.")
        t0 = time.time()
        err = error_of(a.turn())
        took = time.time() - t0
    finally:
        sp.stop()
        hole.close()
    print(f"409 after {took:.2f} s against a 3 s bound")
    assert err["reason"] == "unknown_id", err
    assert took < 4.5, f"the delta peer wait took {took:.1f} s against its 3 s bound"
