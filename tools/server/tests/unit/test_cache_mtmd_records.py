import base64
import os
import re
import struct
import time
import zlib

import pytest
import requests

from utils import *

# A conversation with an image after a long shared preamble loses its only seat to another conversation over the same
# preamble, with no RAM tier to hold it. Its record is written by position and restored past the image; an image with
# other bytes stops the match at the image. The preamble is the first user text: this template refuses a system turn.

PREAMBLE = ("You are a careful assistant. Read everything before answering and keep the answer short. " * 8).rstrip()
FILLER = "The lighthouse keeper counted the ships that passed the rocky shore each night and wrote them down. " * 30
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")


def png(seed: int, w: int = 384, h: int = 384) -> str:
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13 + seed) % 256, (x * y + seed * 5) % 256, (x + y * 3) % 256))
                                       for x in range(w)) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


# large enough that the image spans several windows' worth of tokens and fewer positions
IMG_A = png(1)
IMG_B = png(2)


def make_server(cache_dir: str, log: str, ingest: bool = False, reply_end: bool = True, **kw) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.n_predict = 8
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = 32
    sp.cache_wt_tokens = 0
    # no RAM tier: what a conversation that loses its seat has not written to the disk is gone
    sp.cache_ram = 0
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_INGEST": "1" if ingest else "0"}
    # off: the record is written only when the seat is taken
    sp.extra_args = [] if reply_end else ["--cache-tier-write-at-reply-end", "off"]
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def first_turn(img: str) -> list:
    return [{"role": "user", "content": [{"type": "text", "text": PREAMBLE},
                                         {"type": "image_url", "image_url": {"url": img}},
                                         {"type": "text", "text": "Describe the picture. " + FILLER}]}]


def second_turn(img: str, reply: str) -> list:
    return first_turn(img) + [{"role": "assistant", "content": reply}, {"role": "user", "content": "And then?"}]


def chat(server: ServerProcess, messages: list, key: str | None, cache: bool = True) -> dict:
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["X-Session-Id"] = key
    res = requests.post(server.make_url("/v1/chat/completions"), timeout=120, headers=headers, json={
        "messages": messages, "max_tokens": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": cache})
    assert res.status_code == 200, res.text
    return res.json()


def n_text_before_image(server: ServerProcess) -> int:
    """the tokens ahead of the image: the user turn's opening and the preamble"""
    msgs = [{"role": "user", "content": PREAMBLE + "x"}]
    res = server.make_request("POST", "/apply-template", data={"messages": msgs})
    assert res.status_code == 200
    prompt = res.body["prompt"]
    head = prompt[:prompt.rindex("x")]
    res = server.make_request("POST", "/tokenize", data={"content": head, "parse_special": True})
    assert res.status_code == 200
    return len(res.body["tokens"])


def run(tmp_path, img_first: str, img_second: str, key: str | None, ingest: bool,
        reply_end: bool = True) -> tuple[dict, dict, int, int]:
    """turn 1 with img_first, a second conversation over the same system prompt takes the only seat, then turn 2 of
    the first conversation with img_second in place of its image. Returns turn 2, the same request on a server that
    prefills it in full, turn 1's prompt length and the tokens ahead of the image"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    server = make_server(cache, str(tmp_path / "server.log"), ingest=ingest, reply_end=reply_end)
    server.start()
    try:
        r1 = chat(server, first_turn(img_first), key)
        n_first = r1["timings"]["prompt_n"] + r1["timings"]["cache_n"]
        head = n_text_before_image(server)
        chat(server, [{"role": "user", "content": PREAMBLE + " Another topic entirely."}],
             None if key is None else key + "-other")
        time.sleep(0.5)
        reply = r1["choices"][0]["message"]["content"]
        r2 = chat(server, second_turn(img_second, reply), key)
    finally:
        server.stop()

    cold_dir = str(tmp_path / "cold")
    os.makedirs(cold_dir)
    cold = make_server(cold_dir, str(tmp_path / "cold.log"), cache_tier_disk_mib=None, slot_save_path=None)
    cold.start()
    try:
        ref = chat(cold, second_turn(img_second, reply), None, cache=False)
    finally:
        cold.stop()

    return r2, ref, n_first, head


@pytest.mark.parametrize("reply_end", [True, False])
@pytest.mark.parametrize("keyed", [False, True])
def test_a_conversation_with_an_image_restores_past_the_image(tmp_path, keyed, reply_end):
    r2, ref, n_first, head = run(tmp_path, IMG_A, IMG_A, "mtmd-rec" if keyed else None, ingest=keyed,
                                 reply_end=reply_end)

    text = open(tmp_path / "server.log").read()
    assert n_first > head + 200, (n_first, head)
    assert RESTORED.search(text), "nothing came back from the disk"
    assert r2["timings"]["cache_n"] >= n_first - 32, (
        f"turn 2 reused {r2['timings']['cache_n']} of the {n_first} tokens turn 1 left; the image starts at {head}")
    assert r2["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"], (r2, ref)


@pytest.mark.parametrize("keyed", [False, True])
def test_another_image_is_not_restored_past(tmp_path, keyed):
    r2, ref, n_first, head = run(tmp_path, IMG_A, IMG_B, "mtmd-rec" if keyed else None, ingest=keyed)

    assert n_first > head + 200, (n_first, head)
    # the image's own opening marker is text and may be shared
    assert r2["timings"]["cache_n"] <= head + 2, (
        f"turn 2 with another image reused {r2['timings']['cache_n']} tokens; the image starts at {head}")
    assert r2["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"], (r2, ref)
