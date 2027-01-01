import base64
import hashlib
import json
import struct
import zlib

import pytest
import requests

from utils import *

# [ingest] a server with a multimodal projector loaded: keyed text turns go through the byte-prefix path and its
# verification; a conversation with an image takes the full path from that turn on. Delta turns share the plumbing.

SYSTEM = {"role": "system", "content": "You are terse. " + "Rivers run to the sea and the sea is never full. " * 20}


def _png(w=32, h=32):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\x00" + bytes([200, 30, 30]) * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


IMAGE = "data:image/png;base64," + base64.b64encode(_png()).decode()


def _turns():
    """two text turns, an image turn, a text turn"""
    msgs = [SYSTEM, {"role": "user", "content": "Name three rivers."}]
    out = [list(msgs)]
    for t, user in enumerate(["And two more?",
                              [{"type": "text", "text": "What colour is this?"},
                               {"type": "image_url", "image_url": {"url": IMAGE}}],
                              "And the sea?"]):
        msgs = msgs + [{"role": "assistant", "content": f"Nile, Amazon, Danube {t}."}, {"role": "user", "content": user}]
        out.append(list(msgs))
    return out


def _server(ingest, verify=False, delta=False, token_cache=False):
    s = ServerPreset.tinygemma3()
    s.offline = False
    s.n_slots = 1
    s.n_ctx = 4096
    s.n_predict = 1
    s.jinja = True
    s.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_INGEST": "1" if ingest else "0",
             "LLAMA_SERVER_INGEST_VERIFY": "1" if verify else "0"}
    if delta:
        # the delta render starts at a window of the history: gemma's template refuses one that opens on an assistant
        s.chat_template_file = "../../../models/templates/Qwen4-35B-A3B.jinja"
        s.extra_args = ["--delta-turns"]
        s.env["LLAMA_DELTA_VERIFY"] = "1"
    if token_cache:
        s.env["LLAMA_SERVER_TOKEN_CACHE_MIB"] = "64"
    return s


def _body(msgs, stream=False, **after):
    b = {"model": "x", "messages": msgs, "temperature": 0, "max_tokens": 1, **after}
    if stream:
        b["stream"] = True
        b["stream_options"] = {"include_usage": True}
    return json.dumps(b, separators=(",", ":")).encode()


def _post(s, body, key):
    return requests.post(s.make_url("/v1/chat/completions"), data=body, timeout=120,
                         headers={"Content-Type": "application/json", "X-Session-Id": key})


def _prompt_tokens(r):
    assert r.status_code == 200, r.text
    if r.headers.get("Content-Type", "").startswith("text/event-stream"):
        usage = None
        for line in r.text.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                usage = json.loads(line[6:]).get("usage") or usage
        return usage["prompt_tokens"]
    return r.json()["usage"]["prompt_tokens"]


def _collect(s):
    out = []
    for i, msgs in enumerate(_turns()):
        out.append(_prompt_tokens(_post(s, _body(msgs, stream=(i == 1)), "mtmd-conv")))
    assert requests.get(s.make_url("/health"), timeout=10).status_code == 200
    return out


@pytest.mark.parametrize("verify", [False, True])
def test_ingest_keyed_turns_with_projector_loaded(verify):
    old = _server(ingest=False)
    old.start()
    try:
        ref = _collect(old)
    finally:
        old.stop()

    new = _server(ingest=True, verify=verify)
    new.start()
    try:
        got = _collect(new)
        st = requests.get(new.make_url("/ingest/stats"), timeout=10).json()
    finally:
        new.stop()

    assert got == ref
    assert ref[2] > ref[1] + 16, ref  # the image turn carries the image's tokens
    assert st["verify_fail"] == 0, st
    assert st["requests"] == 4, st
    # turn 1 matched its prefix; the image turn falls back from the tail path; the turn after it skips the match
    assert st["hits"] == 1 and st["fallback"] == 1 and st["full"] == 3, st
    assert st["verify_ok"] >= 1, st


def _delta_body(messages, **after):
    """a byte-stable body, and the hash of its bytes through the last message element"""
    s = '{"model":"x","messages":[' + ",".join(json.dumps(m) for m in messages)
    end = len(s)
    tail = {"max_tokens": 1, "temperature": 0, **after}
    s += "]," + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in tail.items()) + "}"
    b = s.encode()
    return b, hashlib.sha256(b[:end]).hexdigest()


@pytest.mark.parametrize("token_cache", [False, True])
def test_delta_turns_with_projector_loaded(token_cache):
    s = _server(ingest=True, verify=True, delta=True, token_cache=token_cache)
    s.start()
    try:
        turns = _turns()
        prev = None
        for msgs in turns[:2]:
            b, h = _delta_body(msgs)
            r = _post(s, b, "mtmd-delta")
            assert r.status_code == 200, r.text
            prev = (r.json()["delta_state"]["response_id"], h)
        assert prev[0], "no delta record for a text-only turn"

        tail = [{"role": "assistant", "content": "Rhine."}, {"role": "user", "content": "And the sea?"}]
        b, _ = _delta_body(tail, previous_response_id=prev[0], conversation_hash=prev[1])
        r = _post(s, b, "mtmd-delta")
        if token_cache:
            assert r.status_code == 200, r.text
            assert r.headers["x-llama-delta-hit"] == "seat", r.headers
        else:
            assert r.status_code == 409 and r.json()["error"]["reason"] == "template_unsafe", r.text

        tail = [{"role": "assistant", "content": "Rhine."}, turns[2][-1]]
        b, _ = _delta_body(tail, previous_response_id=prev[0], conversation_hash=prev[1])
        r = _post(s, b, "mtmd-delta")
        if token_cache:
            assert r.status_code == 200, r.text
            assert r.headers["x-llama-delta-hit"] in ("seat", "ram"), r.headers
        else:
            assert r.status_code == 409 and r.json()["error"]["reason"] == "template_unsafe", r.text

        # the full body with the image still works on the same conversation
        b, _ = _delta_body(turns[2])
        assert _post(s, b, "mtmd-delta").status_code == 200
        assert requests.get(s.make_url("/health"), timeout=10).status_code == 200
        st = requests.get(s.make_url("/ingest/stats"), timeout=10).json()
        assert st["verify_fail"] == 0, st
    finally:
        s.stop()


@pytest.mark.parametrize("ingest", [True, False])
def test_a_conversation_with_an_image_keeps_its_delta_records(ingest):
    """once an image is in the history every full body has media; its response still gets a record, and a text
    delta on it reuses the prefix with the image chunk and matches a full render token for token"""
    s = _server(ingest=ingest, verify=True, delta=True, token_cache=True)
    s.start()
    try:
        turns = _turns()
        history = turns[2] + [{"role": "assistant", "content": "Red."}, {"role": "user", "content": "And the sea?"}]
        b, h = _delta_body(history)
        r = _post(s, b, "mtmd-delta-image")
        assert r.status_code == 200, r.text
        st = r.json()["delta_state"]
        assert st["response_id"], f"no record for a turn whose history holds an image: {st}"

        tail = [{"role": "assistant", "content": "Blue."}, {"role": "user", "content": "And the sky?"}]
        b2, h2 = _delta_body(tail, previous_response_id=st["response_id"], conversation_hash=h)
        r = _post(s, b2, "mtmd-delta-image")
        assert r.status_code == 200, r.text
        assert r.headers["x-llama-delta-hit"] in ("seat", "ram", "disk"), r.headers
        st2 = r.json()["delta_state"]
        assert st2["response_id"], st2

        # and the chain goes on from the delta's own record
        tail = [{"role": "assistant", "content": "Grey."}, {"role": "user", "content": "And the land?"}]
        b3, _ = _delta_body(tail, previous_response_id=st2["response_id"], conversation_hash=h2)
        r = _post(s, b3, "mtmd-delta-image")
        assert r.status_code == 200, r.text
    finally:
        s.stop()


def test_an_image_conversations_delta_turn_hits_after_a_restart(tmp_path):
    """the record of a response whose history holds an image rides the disk record of its state, its media named by
    the record's own chunk ids: after a restart the next delta turn continues it instead of answering unknown_id"""
    s = _server(ingest=True, verify=True, delta=True, token_cache=True)
    s.slot_save_path = str(tmp_path / "cache")
    s.cache_tier_disk_mib = 256
    os.makedirs(s.slot_save_path, exist_ok=True)
    s.start()
    try:
        turns = _turns()
        history = turns[2] + [{"role": "assistant", "content": "Red."}, {"role": "user", "content": "And the sea?"}]
        b, h = _delta_body(history)
        r = _post(s, b, "mtmd-delta-restart")
        assert r.status_code == 200, r.text
        st = r.json()["delta_state"]
        assert st["response_id"], st
    finally:
        s.stop()

    s.start()
    try:
        tail = [{"role": "assistant", "content": "Blue."}, {"role": "user", "content": "And the sky?"}]
        b2, _ = _delta_body(tail, previous_response_id=st["response_id"], conversation_hash=h)
        r = _post(s, b2, "mtmd-delta-restart")
        assert r.status_code == 200, r.text
        assert r.headers["x-llama-delta-hit"] == "disk", r.headers
    finally:
        s.stop()
