"""
A stop is bounded by the server, not by its clients: SIGTERM ends the process within SHUTDOWN_BOUND_S even when a
client went quiet in the middle of a request or stopped reading its stream.

The HTTP workers are joined after the prompt cache is flushed. A worker reading a request whose client stopped sending,
or writing to a client that stopped reading, waited out the read or write timeout (3600 s by default) before the join
could return, so the process sat silent after the flush until the supervisor killed it.
"""
import json
import os
import signal
import socket
import threading
import time

import pytest
import requests

from utils import *

SHUTDOWN_BOUND_S = 30

CACHE_TIER_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
OWL = "A grey owl watched from the barn roof as the last light went out of the sky. "


def sigterm_and_wait(sp: ServerProcess) -> float:
    proc = sp.process
    t0 = time.time()
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=SHUTDOWN_BOUND_S)
    except Exception:
        proc.kill()
        proc.wait()
        sp.process = None
        pytest.fail(f"the server did not exit within {SHUTDOWN_BOUND_S} s of SIGTERM")
    sp.process = None
    return time.time() - t0


def stalled_client(sp: ServerProcess, what: str) -> socket.socket:
    """a connection that sent part of a request and then nothing more"""
    s = socket.create_connection((sp.server_host, sp.server_port))
    if what == "headers":
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n")
    else:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: 1000000\r\n\r\n{\"messages\": [")
    time.sleep(0.5)
    return s


@pytest.mark.parametrize("what", ["headers", "body"])
def test_stop_does_not_wait_for_a_stalled_request(tmp_path, what):
    sp = ServerPreset.tinyllama2()
    sp.log_path = str(tmp_path / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.start()
    s = stalled_client(sp, what)
    try:
        took = sigterm_and_wait(sp)
    finally:
        s.close()
        sp.stop()
    print(f"exited in {took:.1f} s")


def test_stop_does_not_wait_for_a_client_that_stopped_reading(tmp_path):
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 4096
    sp.n_slots = 1
    sp.log_path = str(tmp_path / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.start()

    # a big chunk per token and a small receive window: the server's writes block once the buffers are full. n_probs
    # is capped at 20 (the top_logprobs ceiling), so the chunk is the 20 probabilities and the token's piece
    body = json.dumps({"prompt": "Once upon a time", "n_predict": 20000, "ignore_eos": True, "stream": True,
                       "n_probs": 20, "temperature": 1.0}).encode()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    s.connect((sp.server_host, sp.server_port))
    s.sendall(b"POST /completion HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    try:
        time.sleep(5.0)  # the generation runs until its stream can no longer be written
        took = sigterm_and_wait(sp)
    finally:
        s.close()
        sp.stop()
    print(f"exited in {took:.1f} s")


def complete(sp: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = sp.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, res.body
    return res.body


def cache_tier_server(cache_dir: str, log: str) -> ServerProcess:
    sp = ServerProcess()
    sp.model_file = CACHE_TIER_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.n_ctx = 1024
    sp.n_slots = 4
    sp.kv_unified = True
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.n_threads = 4
    sp.n_gpu_layer = 0
    sp.temperature = 0.0
    sp.cache_ram = 2
    sp.cache_tier_disk_mib = 2
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.slot_save_path = cache_dir
    sp.log_path = log
    sp.server_metrics = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_L2_GROUP_DELAY_MS": "20"}
    return sp


def test_stop_with_the_disk_tier_over_its_limit_and_writes_in_flight(tmp_path):
    """the production shape: the disk tier past its limit, write-through passes in flight and a punch deferred at the
    flush, a client stalled mid-request. The stop is bounded and a conversation written before it restores after"""
    if not os.path.exists(CACHE_TIER_MODEL):
        pytest.skip(f"test model not available: {CACHE_TIER_MODEL}")
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    sp = cache_tier_server(cache_dir, str(tmp_path / "server.log"))
    sp.start()
    late = f"#late0# {OWL * 6}"
    s = None
    try:
        for i in range(12):
            complete(sp, f"#{i}# {(FOX if i % 2 else OWL) * 7}")

        # generations in flight at the signal, so the flush writes while passes are on their way
        def one(i: int):
            try:
                requests.post(sp.make_url("/completion"), json={"prompt": f"#late{i}# {OWL * 6}", "n_predict": 64,
                                                                "cache_prompt": True}, timeout=120)
            except Exception:
                pass
        clients = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(4)]
        for th in clients:
            th.start()
        s = stalled_client(sp, "body")
        time.sleep(0.5)
        took = sigterm_and_wait(sp)
    finally:
        if s is not None:
            s.close()
        sp.stop()
    text = open(tmp_path / "server.log").read()
    assert "disk limit reached" in text, "the disk tier never went past its limit: the case is not exercised"
    assert not [f for f in os.listdir(cache_dir) if f.endswith(".tmp")], "a record was left half written"
    print(f"exited in {took:.1f} s")

    sp = cache_tier_server(cache_dir, str(tmp_path / "server2.log"))
    sp.cache_tier_disk_mib = 64
    sp.start()
    try:
        again = complete(sp, late + "And then the tide came in.")
    finally:
        sp.stop()
    text = open(tmp_path / "server2.log").read()
    assert again["timings"]["cache_n"] > 0 or "L2: restored" in text, "nothing written before the stop was read back"
