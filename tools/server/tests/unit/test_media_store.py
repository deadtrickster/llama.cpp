"""
[media-store] Decoded image data is bounded by construction: one store of chunks shared by every prompt, a byte cap
fixed at startup, admission that waits instead of decoding past it.

Before the store every tokenized prompt deep-copied every image chunk of its conversation (6-15 MiB each in
production), so the held bytes were admitted plus deferred requests times images per conversation. The counters
read here are the server's own: `llamacpp:media_chunk_copies_total` counts those copies on both sides of the change,
the `media_store_*` series exist only with the store.

MEDIA_STORE_RECORD=<file> writes the outputs of the identity test, MEDIA_STORE_EXPECT=<file> compares them: the same
script run on a build without the store and on one with it shows the answers did not change.
"""
import base64
import json
import os
import re
import struct
import threading
import zlib

import pytest
import requests

from utils import *

N_CONV = 20
N_SLOTS = 4


def png(seed: int, w: int = 256, h: int = 256) -> str:
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13 + seed * 31) % 256, (x * y + seed * 5) % 256, (x + y * 3 + seed) % 256))
                                       for x in range(w)) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


IMAGES = [png(i) for i in range(12)]
_OWN: dict[int, str] = {}


def own_image(i: int) -> str:
    """images no other conversation has"""
    if i not in _OWN:
        _OWN[i] = png(1000 + i)
    return _OWN[i]


def metrics(server: ServerProcess) -> dict[str, float]:
    res = requests.get(server.make_url("/metrics"), timeout=30)
    assert res.status_code == 200, res.text
    out = {}
    for line in res.text.splitlines():
        m = re.match(r"llamacpp:(\w+) ([0-9.eE+-]+)$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def make_server(log: str, extra: list[str] | None = None, **kw) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = N_SLOTS
    sp.n_ctx = 4096 * N_SLOTS
    sp.n_batch = 2048
    sp.n_ubatch = 512
    sp.n_predict = 4
    sp.temperature = 0.0
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(extra or [])
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def user_turn(conv: int, n_img: int, distinct: bool = False) -> dict:
    # conversations share some images and have some of their own; `distinct`: none shared
    content = [{"type": "text", "text": f"Conversation {conv}. Look at these pictures."}]
    for k in range(n_img):
        url = own_image(conv * 8 + k) if distinct else IMAGES[(conv * 3 + k) % len(IMAGES)]
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": "What do they have in common?"})
    return {"role": "user", "content": content}


def chat(server: ServerProcess, messages: list, top: bool = False, timeout: int = 600) -> dict:
    body = {"messages": messages, "max_tokens": 4, "temperature": 0.0, "top_k": 1, "cache_prompt": True}
    if top:
        body["logprobs"] = True
        body["top_logprobs"] = 5
    res = requests.post(server.make_url("/v1/chat/completions"), timeout=timeout, json=body)
    assert res.status_code == 200, res.text
    return res.json()


def answer(r: dict) -> dict:
    """the greedy text and the top-5 of every generated token"""
    ch = r["choices"][0]
    tops = []
    for tok in (ch.get("logprobs") or {}).get("content") or []:
        tops.append([[t["token"], round(t["logprob"], 4)] for t in tok["top_logprobs"]])
    return {"text": ch["message"]["content"], "top": tops}


def run_conversations(server: ServerProcess, n_conv: int, n_img: int, turns: int = 2, distinct: bool = False) -> list[str]:
    errors: list[str] = []
    replies: dict[int, str] = {}

    def one(c: int):
        try:
            msgs = [user_turn(c, n_img, distinct)]
            for t in range(turns):
                r = chat(server, msgs)
                reply = r["choices"][0]["message"]["content"]
                msgs = msgs + [{"role": "assistant", "content": reply},
                               {"role": "user", "content": f"And turn {t + 2}?"}]
            replies[c] = reply
        except Exception as e:  # noqa: BLE001 - every failure is reported, not just the first
            errors.append(f"conversation {c}: {e}")

    threads = [threading.Thread(target=one, args=(c,)) for c in range(n_conv)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, errors
    assert len(replies) == n_conv
    return list(replies.values())


def test_prompts_share_image_chunks_and_the_store_stays_under_its_cap(tmp_path):
    """20 conversations, two turns each, 4 images per turn over 4 seats: no prompt copies a chunk, and the bytes of
    decoded media never pass the cap"""
    server = make_server(str(tmp_path / "server.log"))
    server.start()
    try:
        run_conversations(server, N_CONV, n_img=4)
        m = metrics(server)
    finally:
        server.stop()
    copies = m.get("media_chunk_copies_total")
    print(f"chunk copies {copies}, copied bytes {m.get('media_chunk_copy_bytes_total')}, "
          f"store peak {m.get('media_store_peak_bytes')} of {m.get('media_store_cap_bytes')}, "
          f"hits {m.get('media_store_hits_total')}, decodes {m.get('media_store_decodes_total')}")
    assert copies is not None, "the server does not count chunk copies"
    assert copies == 0, f"prompts deep-copied {copies:.0f} media chunks ({m.get('media_chunk_copy_bytes_total', 0) / 2**20:.1f} MiB)"
    assert "media_store_peak_bytes" in m, "no media store"
    assert m["media_store_peak_bytes"] <= m["media_store_cap_bytes"]
    # 2 turns x 4 images x 20 conversations, of 12 distinct images: most of them are found, not decoded
    assert m["media_store_hits_total"] > 0
    assert m["media_store_decodes_total"] < 2 * 4 * N_CONV
    # everything let go once the requests are done
    assert m["media_store_bytes"] == 0, m["media_store_bytes"]


def test_over_cap_requests_wait_and_complete(tmp_path):
    """a cap that holds a few requests' images (one image here is 0.75 MiB decoded, ~2 MiB while it decodes): the
    rest wait at admission and all complete"""
    server = make_server(str(tmp_path / "server.log"), extra=["--media-store-mib", "24"])
    server.start()
    try:
        run_conversations(server, N_CONV, n_img=4, turns=1, distinct=True)
        m = metrics(server)
    finally:
        server.stop()
    print({k: v for k, v in m.items() if k.startswith("media_")})
    assert m.get("media_chunk_copies_total") == 0
    assert m["media_store_peak_bytes"] <= m["media_store_cap_bytes"] == 24 << 20
    assert m["media_store_waits_total"] > 0, "nothing had to wait: the cap is not exercised"
    assert m["media_store_bytes"] == 0


def test_a_request_larger_than_the_store_decodes_at_prefill(tmp_path):
    """the images of one request do not fit at once: they are decoded chunk by chunk at prefill and let go"""
    log = str(tmp_path / "server.log")
    # 6 images need ~12 MiB to decode at once, half of an 8 MiB store is 4: one file at a time at prefill
    server = make_server(log, extra=["--media-store-mib", "8"])
    server.start()
    try:
        r = answer(chat(server, [user_turn(0, 6)], top=True))
        m = metrics(server)
    finally:
        server.stop()
    ref_server = make_server(str(tmp_path / "ref.log"), extra=["--media-store-chunks", "0"])
    ref_server.start()
    try:
        ref = answer(chat(ref_server, [user_turn(0, 6)], top=True))
    finally:
        ref_server.stop()
    print({k: v for k, v in m.items() if k.startswith("media_")})
    assert m["media_store_lazy_total"] >= 1
    assert m["media_store_peak_bytes"] <= m["media_store_cap_bytes"]
    assert r == ref


def identity_requests(server: ServerProcess) -> dict:
    """fresh, cached (same seat, next turn) and restored (the seat taken by another conversation in between)"""
    out = {}
    a1 = [user_turn(1, 3)]
    r = chat(server, a1, top=True)
    out["fresh"] = answer(r)
    a2 = a1 + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]},
               {"role": "user", "content": "Describe the second one."}]
    r = chat(server, a2, top=True)
    out["cached"] = answer(r)
    out["_cached_n"] = r["timings"]["cache_n"]
    # one seat: another conversation takes it, then the first one comes back from the cache
    chat(server, [user_turn(2, 2)])
    a3 = a2 + [{"role": "assistant", "content": out["cached"]["text"]},
               {"role": "user", "content": "And the third?"}]
    r = chat(server, a3, top=True)
    out["restored"] = answer(r)
    # not compared: the proof that the arms ran what they name
    out["n_cached"] = {"cached": out.pop("_cached_n", None), "restored": r["timings"]["cache_n"]}
    return out


def make_identity_server(tmp_path, name: str, extra: list[str], env: dict | None = None) -> ServerProcess:
    sp = make_server(str(tmp_path / f"{name}.log"), extra=extra, n_slots=1, n_ctx=8192, cache_ram=256)
    if env:
        sp.env = {**sp.env, **env}
    return sp


def supports_store() -> bool:
    binary = os.environ.get("LLAMA_SERVER_BIN_PATH") or os.path.join(
        os.environ.get("LLAMA_SERVER_BUILD_PATH", "build"), "bin", "llama-server")
    import subprocess
    out = subprocess.run([binary, "--help"], capture_output=True, text=True).stdout
    return "--media-store-chunks" in out


@pytest.mark.parametrize("arm", ["store", "store-decoded-again"])
def test_outputs_are_identical_with_and_without_the_store(tmp_path, arm):
    """greedy text and top-5 equal for image conversations fresh, cached and restored; `store-decoded-again` lets go
    of every chunk's data before its prefill, so each one is decoded again from its file, as after a lost state"""
    if not supports_store():
        record = os.environ.get("MEDIA_STORE_RECORD")
        if record and arm == "store":
            server = make_identity_server(tmp_path, "base", [])
            server.start()
            try:
                got = identity_requests(server)
            finally:
                server.stop()
            with open(record, "w") as f:
                json.dump(got, f, indent=1)
            print(f"recorded the build's outputs in {record}")
        pytest.fail("no --media-store-chunks: this build has no media store")

    env = {"LLAMA_SERVER_MEDIA_DROP_TEST": "1"} if arm == "store-decoded-again" else None
    server = make_identity_server(tmp_path, arm, [], env)
    server.start()
    try:
        got = identity_requests(server)
        m = metrics(server)
    finally:
        server.stop()
    off = make_identity_server(tmp_path, "off", ["--media-store-chunks", "0"])
    off.start()
    try:
        ref = identity_requests(off)
    finally:
        off.stop()
    print(json.dumps(got)[:400])
    assert m.get("media_chunk_copies_total") == 0
    for k in ("fresh", "cached", "restored"):
        assert got[k] == ref[k], (k, got[k], ref[k])
    # the second turn and the conversation that came back both start from the first turn's state
    assert got["n_cached"]["cached"] > 0 and got["n_cached"]["restored"] > 0, got["n_cached"]
    if arm == "store-decoded-again":
        assert m["media_store_decodes_total"] > 3, "nothing was decoded again"
    expect = os.environ.get("MEDIA_STORE_EXPECT")
    if expect and arm == "store":
        with open(expect) as f:
            base = json.load(f)
        for k in ("fresh", "cached", "restored"):
            assert got[k] == base[k], (k, got[k], base[k])
