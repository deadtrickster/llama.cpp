import json
import re
import socket
import time

import pytest
from utils import *

# [result-cap] A streaming client that stops reading must not let the server queue one partial result per
# generated token without limit. The result queue of a task is bounded in bytes: while it is at the cap the
# generation waits, and it resumes when the reader drains it. What the client finally gets is unchanged.
#
# The bound is silent unless something is scraped: /metrics carries result_queue_bytes, the per-task cap and
# the number of times a generation was held back (result_queue_backpressure_total).

CAP = 16 << 10
N_PREDICT = 3000
HOLD_S = 4.0
# each partial carries its top-N probabilities, so the stream fills the socket's send buffer quickly
N_PROBS = 20

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = 8192
    server.enable_ctx_shift = True
    server.n_predict = None
    server.temperature = 0.0
    server.seed = 42
    server.spec_type = "none"
    server.server_metrics = True
    server.n_threads = 2
    server.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_RESULT_QUEUE_BYTES": str(CAP)}


def scrape() -> str:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, res.body
    return res.body


def metric(body: str, name: str) -> float:
    m = re.search(rf"^llamacpp:{re.escape(name)} ([\d.eE+-]+)$", body, re.M)
    assert m, f"llamacpp:{name} is missing from /metrics"
    return float(m.group(1))


def dechunk(raw: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(raw):
        j = raw.find(b"\r\n", i)
        if j < 0:
            break
        size = int(raw[i:j].split(b";")[0], 16)
        i = j + 2
        if size == 0:
            break
        out += raw[i:i + size]
        i += size + 2
    return bytes(out)


def parse_sse(raw: bytes) -> list[dict]:
    chunks = []
    for line in raw.split(b"\n"):
        line = line.strip()
        if line.startswith(b"data: "):
            chunks.append(json.loads(line[6:]))
    return chunks


def stream_request(body: dict, *, slow: bool, hold_s: float = 0.0, sample=None) -> list[dict]:
    payload = json.dumps(body).encode()
    s = socket.socket()
    if slow:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    s.settimeout(120)
    s.connect((server.server_host, server.server_port))
    try:
        head = (
            b"POST /completion HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nConnection: close\r\n"
            b"Content-Length: " + str(len(payload)).encode() + b"\r\n\r\n"
        )
        s.sendall(head + payload)
        buf = b""
        while b"\r\n\r\n" not in buf:
            part = s.recv(4096)
            if not part:
                break
            buf += part
        header, rest = buf.split(b"\r\n\r\n", 1)
        assert b"200" in header.split(b"\r\n")[0], header
        chunked = b"transfer-encoding: chunked" in header.lower()
        if slow and hold_s > 0:
            deadline = time.time() + hold_s
            while time.time() < deadline:
                if sample is not None:
                    sample()
                time.sleep(0.1)
        parts = [rest]
        while True:
            try:
                part = s.recv(65536)
            except socket.timeout:
                break
            if not part:
                break
            parts.append(part)
        raw = b"".join(parts)
    finally:
        s.close()
    if chunked:
        raw = dechunk(raw)
    return parse_sse(raw)


def answer_of(chunks: list[dict]) -> tuple[list[str], str, list[int]]:
    pieces = []
    tokens = []
    for c in chunks:
        if c.get("stop"):
            break
        pieces.append(c.get("content", ""))
        if "tokens" in c and len(c["tokens"]) == 1:
            tokens.append(c["tokens"][0])
    return pieces, "".join(pieces), tokens


def test_a_slow_stream_is_bounded_and_loses_nothing():
    server.start()

    body = {
        "prompt": "Once upon a time",
        "n_predict": N_PREDICT,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": True,
        "stream": True,
        "cache_prompt": False,
        "n_probs": N_PROBS,
    }

    # the reader that does not read: the server's result queue must stay within its byte cap
    samples = []

    def sample():
        m = scrape()
        samples.append((metric(m, "result_queue_bytes"), metric(m, "result_queue_backpressure_total")))

    slow_chunks = stream_request(body, slow=True, hold_s=HOLD_S, sample=sample)
    assert samples, "no metrics sample was taken while the client was not reading"
    max_bytes = max(b for b, _ in samples)
    assert max_bytes <= CAP + 8192, f"result queue grew past its cap while the client stalled: {max_bytes} bytes (cap {CAP})"
    assert max_bytes > 0, "the result queue never held anything: the client was not slow enough to stall it"
    assert max(bp for _, bp in samples) >= 1, "the generation was never held back by the result queue cap"

    # after the drain the queue is empty again
    m = scrape()
    assert metric(m, "result_queue_bytes") <= CAP, "the result queue did not drain"

    fast_chunks = stream_request(body, slow=False)
    slow_pieces, slow_text, slow_tokens = answer_of(slow_chunks)
    fast_pieces, fast_text, fast_tokens = answer_of(fast_chunks)

    assert slow_tokens, "the slow stream produced no tokens"
    assert slow_text == fast_text, "the slow stream lost or reordered content"
    assert slow_tokens == fast_tokens, "the slow stream generated different tokens"
    assert slow_pieces == fast_pieces, "backpressure changed the stream's chunks"


def test_the_result_pools_stay_within_their_byte_caps():
    server.start()

    # n_probs puts the largest vector the request path allows into every partial result: the pooled objects must not
    # keep it. N_PROBS is the ceiling the schema sets (n_probs above 20 is a 400)
    body = {
        "prompt": "Once upon a time",
        "n_predict": 4,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": True,
        "stream": True,
        "cache_prompt": False,
        "n_probs": N_PROBS,
    }
    stream_request(body, slow=False)

    m = scrape()
    assert metric(m, "partial_pool_bytes") <= metric(m, "partial_pool_cap_bytes")
    assert metric(m, "partial_pool_bytes") <= 64 << 10, (
        f"the partial result pool kept an oversized buffer: {metric(m, 'partial_pool_bytes')} bytes")
    assert metric(m, "msg_pool_bytes") <= metric(m, "msg_pool_cap_bytes")
