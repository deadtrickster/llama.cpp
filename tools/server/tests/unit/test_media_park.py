import base64
import os
import re
import struct
import threading
import time
import zlib

import pytest
import requests

from utils import *

from test_kv_pool_oversubscribe import LogReader, _join_guarded, _prompt_of, _wait_ready

# [media-park] a prefill parked with its prompt half in the KV and half still to come resumes through the prompt
# loop: what it still has to encode is its own prompt's media, and that is the client's own chunks - the files it
# sent, not the metadata-only chunks a record keeps. lu1 02:35 task 32507, lu3 08:57 task 53244 and lu3 09:27
# task 59775: the resume reached the image chunk, which lies after the parked prefix, and answered 500 "a media
# chunk to encode has no data".


def _png(w=32, h=32):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\x00" + bytes([200, 30, 30]) * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


IMAGE = "data:image/png;base64," + base64.b64encode(_png()).decode()


def _mk_mm(log_path: str, n_ctx: int = 512, cache_dir: str | None = None) -> ServerProcess:
    """the pool test's server, with a projector: a pool of n_ctx cells shared by two slots, and a policy that
    takes a running generation for room (the default waits, and nothing would ever be parked)"""
    sp = ServerPreset.tinygemma3()
    sp.offline = False
    sp.n_slots = 2
    sp.n_ctx = n_ctx
    sp.n_batch = 128
    sp.n_ubatch = 128
    sp.n_threads = 1     # a slow generation: the window in which the prefill waits for cells is seconds, not ms
    sp.n_predict = 512     # the cap -n: a request may ask for less, never for more
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.pool_static = True
    sp.pool_admit = "quantum"
    sp.jinja = True
    sp.cache_ram = 100
    sp.server_metrics = True
    sp.log_path = log_path
    sp.debug = True
    if cache_dir is not None:
        # [media-embd] the rows the tower makes live beside the cache tier: the resumed prefill decodes them
        sp.slot_save_path = cache_dir
    return sp


def _chat(server: ServerProcess, messages: list, n_predict: int = 1, timeout: int = 900):
    return requests.post(server.make_url("/v1/chat/completions"), timeout=timeout, json={
        "messages": messages, "max_tokens": n_predict, "temperature": 0.0, "cache_prompt": True})


def _wait_log(log: LogReader, pattern: str, timeout: float, acc: list) -> bool:
    end = time.time() + timeout
    rx = re.compile(pattern)
    while time.time() < end:
        acc.append(log.drain())
        if rx.search("".join(acc)):
            return True
        time.sleep(0.05)
    return False


def test_a_parked_prefill_resumes_and_encodes_its_own_image(tmp_path):
    """A holds the pool while it generates. B, the client's prompt with an image after its text, gets its text
    into the KV and then wants cells for the image chunk; with nothing suspensible the prefill is parked. Its
    record carries the prefix, not the image, and the task still holds the image the client sent: the resume
    encodes it from those bytes, and the vision tower runs once for the image, not twice."""
    log_path = server_log_path()
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    sp = _mk_mm(log_path, n_ctx=512, cache_dir=cache)
    saved = dict(os.environ)
    os.environ["LLAMA_SERVER_POOL_NO_SUSPEND"] = "1"     # the prefill, not the generation, is what gives way
    try:
        sp.start(timeout_seconds=300)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    acc = []
    try:
        _wait_ready(sp)
        log = LogReader(log_path)
        log.drain()

        prompt_a = _prompt_of(sp, 200)
        out = {}
        ta = threading.Thread(target=lambda: out.setdefault(
            "A", _chat(sp, [{"role": "user", "content": prompt_a}], n_predict=400)))
        ta.start()
        assert _wait_log(log, r"n_gen = \d+, n_remaining", 300, acc), "A never started generating"

        # B: the text first, the image after it. The text takes its cells; the image asks for 256 more, and the
        # pool has no room for them while A generates (nothing may be suspended, so the prefill is parked)
        msgs = [{"role": "user", "content": [{"type": "text", "text": _prompt_of(sp, 100)},
                                             {"type": "image_url", "image_url": {"url": IMAGE}}]}]
        tb = threading.Thread(target=lambda: out.setdefault("B", _chat(sp, msgs, n_predict=4)))
        tb.start()
        _join_guarded([ta, tb], sp, log_path, 900)
        acc.append(log.drain())
        text_log = "".join(acc)
        mm = {}
        res = sp.make_request("GET", "/metrics")
        if res.status_code == 200:
            for line in res.body.splitlines():
                if line.startswith("llamacpp:"):
                    k, _, v = line.rpartition(" ")
                    mm[k.replace("llamacpp:", "")] = float(v)
    finally:
        sp.stop()

    report = {k: (v.status_code, v.text[:200]) for k, v in out.items()}
    for k in ("A", "B"):
        assert k in out, f"{k}: no response ({report})"
        assert out[k].status_code == 200, f"{k} failed: {out[k].text[:400]}"

    # PRECONDITIONS: the prefill really was parked before its image and resumed from that prefix
    assert "__TEST_TAG_POOL_PARK_PREFILL__" in text_log, f"no prefill was parked ({report})"
    m = re.search(r"parked at (\d+) of (\d+) prompt tokens", text_log)
    assert m, "the parked prefill did not leave its seat"
    parked_at = int(m.group(1))
    assert parked_at > 0, f"parked before a token was in the KV: {m.group(0)}"
    m2 = re.search(r"resumed prefill at (\d+) of (\d+) prompt tokens", text_log)
    assert m2, "the parked prefill never resumed"
    assert int(m2.group(1)) == parked_at, f"the resume did not continue from the parked prefix: {m2.group(0)}"
    # the image lies past the parked prefix: this is the resume that used to 500 on the chunk it had to encode
    assert "a media chunk to encode has no data" not in text_log, "the resumed prefill could not encode its image"
    # and the tower ran once for that image: whatever the resume had to prefill, it did not run the tower again
    assert mm.get("media_tower_runs_total") == 1, f"the tower ran {mm.get('media_tower_runs_total')} time(s): {mm}"
    assert mm.get("media_tower_reencodes_total") == 0, f"the tower ran again for an image it had: {mm}"
    assert "the tower ran again" not in text_log, "the tower ran twice for one image"
