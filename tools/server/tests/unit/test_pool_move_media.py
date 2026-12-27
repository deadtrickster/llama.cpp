"""
[l2-arena] A generation with an image, parked under a full pool, goes to disk as a record and comes back from it.

The disk move refused any prompt with media, so a full pool copied an image conversation's whole sequence into the
state arena instead (1.3-2.9 GiB on darwin), and with the arena full the sequence stayed resident and the pool
livelocked. Here every conversation has an image and the pool holds one and a half of them: some must leave their
seats mid-generation. They go to disk (`[move] ... went to disk`), nothing is copied to the host, and every
conversation's greedy tokens and top-5 match the same conversation run alone.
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

GT = 32
N_CONV = 4
GEN = 160
FILLER = "The lighthouse keeper counted the ships that passed the rocky shore each night and wrote them down. " * 6

MOVED = re.compile(r"\[move\] sequence \d+ mid-flight \(task \d+, \d+ tokens, \d+ cells\) went to disk")
HOST_COPY = re.compile(r"offloaded sequence \d+ mid-flight|no room to copy sequence")


def png(seed: int, w: int = 256, h: int = 256) -> str:
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13 + seed) % 256, (x * y + seed * 5) % 256, (x + y * 3) % 256))
                                       for x in range(w)) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def messages(i: int) -> list:
    return [{"role": "user", "content": [{"type": "text", "text": f"Conversation {i}. " + FILLER},
                                         {"type": "image_url", "image_url": {"url": png(i)}},
                                         {"type": "text", "text": "Describe the picture in detail."}]}]


def make_server(log: str, n_ctx: int, cache_dir: str | None) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.spec_type = "none"
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = N_CONV - 1
    sp.n_ctx = n_ctx
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.kv_unified = True
    sp.pool_static = True
    sp.pool_admit = "quantum"
    sp.pool_turn_tokens = 0
    sp.temperature = 0.0
    sp.cache_ram = 0
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = 512
        sp.cache_group_tokens = GT
        sp.cache_wt_tokens = 0
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "200",
              "LLAMA_STATE_BUF_ARENA_MIB": "64", "LLAMA_STATE_BUF_ARENA_STRICT": "1"}
    return sp


def stream(sp: ServerProcess, i: int, out: dict) -> None:
    body = {"messages": messages(i), "max_tokens": GEN, "temperature": 0.0, "top_k": 1, "seed": 42, "stream": True,
            "logprobs": True, "top_logprobs": 5, "ignore_eos": True, "cache_prompt": True}
    toks, err, n_prompt = [], None, 0
    try:
        with requests.post(f"http://{sp.server_host}:{sp.server_port}/v1/chat/completions", json=body, stream=True,
                           timeout=900) as r:
            for raw in r.iter_lines():
                line = raw.decode(errors="replace")
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                if "error" in ev:
                    err = ev["error"]
                    break
                n_prompt = max(n_prompt, (ev.get("timings") or {}).get("prompt_n", 0) or 0)
                for ch in ev.get("choices", []):
                    for t in (ch.get("logprobs") or {}).get("content") or []:
                        toks.append((t["token"], t["logprob"], [(y["token"], y["logprob"]) for y in t["top_logprobs"]]))
    except Exception as e:
        err = repr(e)
    out[i] = (toks, err, n_prompt)


def run(sp: ServerProcess, conv: list[int]) -> dict:
    out: dict = {}
    th = [threading.Thread(target=stream, args=(sp, i, out)) for i in conv]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_an_image_generation_parked_under_a_full_pool_goes_to_disk_and_restores_exactly(tmp_path):
    # alone, one at a time, a pool with room for all of it: the reference
    cold = make_server(str(tmp_path / "cold.log"), 8192, None)
    cold.start()
    try:
        ref = {}
        for i in range(N_CONV):
            ref.update(run(cold, [i]))
    finally:
        cold.stop()
    for i, (toks, err, _) in ref.items():
        assert err is None and len(toks) == GEN, (i, err, len(toks))

    # the cells one conversation takes at its end: the pool gets one and a half
    n_prompt = max(n for _, _, n in ref.values())
    assert n_prompt > 0, "the stream reported no prompt size"
    per = n_prompt + GEN
    pool = int(per * 1.5)

    sp = make_server(str(tmp_path / "pool.log"), pool, str(tmp_path / "kv"))
    sp.start()
    try:
        got = run(sp, list(range(N_CONV)))
    finally:
        sp.stop()
    text = read(str(tmp_path / "pool.log"))

    assert MOVED.search(text), (
        f"no generation went to disk (pool {pool} cells, {per} per conversation): nothing was tested\n"
        + "\n".join(l for l in text.splitlines() if "[move]" in l or "suspend" in l or "offload" in l)[-3000:])
    assert not HOST_COPY.search(text), [l for l in text.splitlines() if HOST_COPY.search(l)][:4]

    for i in range(N_CONV):
        toks, err, _ = got[i]
        assert err is None and len(toks) == GEN, (i, err, len(toks))
        want = ref[i][0]
        for k, (a, b) in enumerate(zip(toks, want)):
            assert a[0] == b[0], f"conversation {i} parts from the cold run at token {k}: {a[0]!r} vs {b[0]!r}"
            assert [t for t, _ in a[2]] == [t for t, _ in b[2]], f"conversation {i} top-5 differs at token {k}"
            assert abs(a[1] - b[1]) < 1e-3, f"conversation {i} logprob at token {k}: {a[1]} vs {b[1]}"
