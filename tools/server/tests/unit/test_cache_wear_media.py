import base64
import os
import re
import struct
import time
import zlib

import pytest
from utils import *

# [wear] a conversation with an image in it was written whole every time it left the RAM tier: every grouped writer
# refused it, because its windows are by position and an image's tokens are not one position each. Production
# (darwin-1, rel-35): a 260k-token letibot conversation with screenshots wrote 4.1-8.4 GB per turn, 9 times in an hour.
# The off-seat split now windows such a state by its positions, which is what its rows are keyed by.

# a record from the RAM tier (spilled) or from the seat (wrote through), whose windows are by position as well
SPILLED = re.compile(r"L2: (?:spilled|wrote through)\s+(\d+) tokens \(([0-9.]+) MiB: main ([0-9.]+), draft ([0-9.]+)")
ROWS_NEW = re.compile(r"\+\s+(\d+) of (\d+) (?:draft )?row groups new, ([0-9.]+) MiB written")

FILLER = "The lighthouse keeper counted the ships that passed the rocky shore each night and wrote them down. " * 120


def png(w: int = 96, h: int = 96) -> str:
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13) % 256, (x * y) % 256, (x + y * 3) % 256)) for x in range(w))
                    for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


IMG = png()


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.n_predict = 8
    sp.temperature = 0.0
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    sp.cache_group_tokens = 32
    sp.cache_wt_tokens = 0
    sp.cache_ram = 256
    sp.idle_write_seconds = 1
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_WEAR_LOG_MS": "1"}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def messages(turns: int) -> list:
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMG}},
                                         {"type": "text", "text": "Describe the picture. " + FILLER}]}]
    for i in range(turns):
        msgs.append({"role": "assistant", "content": f"Noted, part {i}."})
        msgs.append({"role": "user", "content": f"Part {i + 1}: the keeper went on counting. " * 6})
    return msgs


def chat(server: ServerProcess, turns: int, cache: bool = True) -> dict:
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages(turns), "max_tokens": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": cache})
    assert res.status_code == 200, res.body
    return res.body


def drive(cache_dir: str, log: str, turns: int, **kw) -> dict:
    """one conversation with an image, `turns` turns, each re-sending the history with a different reply than the
    one the model gave: the seat's state diverges at the reply, so the turn saves it to the RAM tier, and the idle
    write takes it to the disk"""
    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        for t in range(turns):
            chat(server, t)
        for _ in range(5):
            time.sleep(0.5)
            server.make_request("POST", "/completion", data={"prompt": "Fish and ships.", "n_predict": 2})
        time.sleep(0.5)
    finally:
        server.stop()

    text = open(log).read()
    costs = []
    for line in text.splitlines():
        m = SPILLED.search(line)
        if m:
            costs.append(float(m[2]) if int(m[1]) > 100 else None)
            continue
        m = ROWS_NEW.search(line)
        if m and costs and costs[-1] is not None:
            costs[-1] += float(m[3])
    return {"costs": [round(c, 3) for c in costs if c is not None], "text": text}


def test_a_conversation_with_an_image_written_from_ram_writes_only_its_new_rows(tmp_path):
    cache = str(tmp_path / "m")
    os.makedirs(cache)
    got = drive(cache, str(tmp_path / "m.log"), turns=4)
    c = got["costs"]
    assert len(c) >= 3, c
    first, later = c[0], c[1:]
    assert sum(later) < 0.35 * first * len(later), (
        f"each write of the image conversation after the first cost {later} MiB against {first} MiB: {c}")


def test_the_grouped_image_conversation_restores_to_the_same_answer(tmp_path):
    """the record names windows by position, not by token: a fresh process must install it and answer exactly as
    a process that prefilled the conversation itself"""
    cache = str(tmp_path / "r")
    os.makedirs(cache)
    drive(cache, str(tmp_path / "r1.log"), turns=3)

    server = make_server(cache, str(tmp_path / "r2.log"))
    server.start()
    try:
        warm = chat(server, 2)
    finally:
        server.stop()

    cold_dir = str(tmp_path / "cold")
    os.makedirs(cold_dir)
    server = make_server(cold_dir, str(tmp_path / "r3.log"), cache_ram=0)
    server.start()
    try:
        cold = chat(server, 2, cache=False)
    finally:
        server.stop()

    assert warm["timings"]["cache_n"] > 0, f"the conversation did not come back from the disk: {warm['timings']}"
    assert warm["choices"][0]["message"]["content"] == cold["choices"][0]["message"]["content"], (warm, cold)
