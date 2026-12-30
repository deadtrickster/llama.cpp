import base64
import json
import re
import struct
import zlib

import pytest
import requests

from utils import *

# [vision] the vision encoder's compute buffer is reserved and its warm-up is named at load, the encoder
# clamps images to the warm-up's patch count, and an image below the cap is tokenized exactly as before.

CAP_TOKENS = 128
MIN_TOKENS = 120
CAP_PATCHES = CAP_TOKENS * 4  # qwen3vl: patch 16, merge 2 -> 4 patches per token


def _png(w, h):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13) % 256, (x * 3 + y) % 256, (x + y * 5) % 256))
                                          for x in range(w)) for y in range(h))
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def _server(log_path):
    s = ServerPreset.small_test()
    s.n_gpu_layer = 0
    s.n_threads = 4
    s.n_slots = 1
    s.n_ctx = 4096
    s.n_batch = 512
    s.n_predict = 1
    s.extra_args = ["-lv", "4", "--image-min-tokens", str(MIN_TOKENS), "--image-max-tokens", str(CAP_TOKENS)]
    s.env = {"CUDA_VISIBLE_DEVICES": ""}
    s.log_path = log_path
    return s


def _prompt_tokens(sp, content):
    body = {"model": "x", "max_tokens": 1, "temperature": 0,
            "messages": [{"role": "user", "content": content}]}
    r = requests.post(sp.make_url("/v1/chat/completions"), data=json.dumps(body), timeout=180,
                      headers={"Content-Type": "application/json"})
    assert r.status_code == 200, r.text
    return r.json()["usage"]["prompt_tokens"]


def _read_log(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def test_vision_memory_static_after_warmup():
    log = server_log_path()
    sp = _server(log)
    sp.start()
    try:
        props = sp.make_request("GET", "/props").body
        assert props["modalities"]["vision"] is True

        text = _prompt_tokens(sp, "What is this?")

        # under the cap: the preprocessor's own sizing decides the token count and is unchanged;
        # above the cap the preprocessor clamps to the same bound
        expected = {
            (64, 64): 121,
            (128, 128): 121,
            (256, 256): 121,
            (360, 360): 121,
            (1024, 120): 128,   # 512 patches, the token cap exactly
            (1000, 100): 128,   # the min_pixels branch aligns up and the long edge is cut back to the cap
        }
        for (w, h), n_img in expected.items():
            content = [{"type": "text", "text": "What is this?"},
                       {"type": "image_url", "image_url": {"url": _png(w, h)}}]
            delta = _prompt_tokens(sp, content) - text
            assert delta == n_img + 2, f"{w}x{h}: image tokens {delta - 2}, expected {n_img}"
            assert delta - 2 <= CAP_TOKENS, f"{w}x{h}: over the token cap"
    finally:
        sp.stop()

    txt = _read_log(log)

    m = re.search(r"mtmd_context: vision compute ([0-9.]+) MiB, output ([0-9.]+) MiB, cap (\d+) patches, "
                  r"warm-up (\d+)x(\d+) = (\d+) patches ran (\d+) time", txt)
    assert m, "the load log has no WARN vision line naming the compute buffer and the warm-up:\n" + txt[-4000:]
    load_compute = float(m.group(1))
    cap_patches = int(m.group(3))
    warmup_patches = int(m.group(6))
    assert load_compute > 0.0
    assert cap_patches >= CAP_PATCHES, f"cap {cap_patches} below the token cap's {CAP_PATCHES} patches"
    assert warmup_patches >= CAP_PATCHES and warmup_patches <= cap_patches, \
        f"warm-up {warmup_patches} patches does not cover the cap {cap_patches}"

    m = re.search(r"\[mem-plan\] vision: compute ([0-9.]+) MiB .* cap (\d+) patches, .* ran (\d+) time\(s\), "
                  r"grew (\d+) time\(s\)", txt)
    assert m, "the [mem-plan] vision line is missing"
    assert abs(float(m.group(1)) - load_compute) < 0.2, (m.group(1), load_compute)
    assert int(m.group(2)) == cap_patches
    assert int(m.group(4)) == 0

    encodes = re.findall(r"encode: image (\d+)x(\d+) \((\d+) patches\), compute ([0-9.]+) MiB "
                         r"\(peak ([0-9.]+), grows (\d+), clamped (\d+)\)", txt)
    assert len(encodes) >= len(expected), f"expected at least {len(expected)} vision encodes, saw {len(encodes)}"
    for w, h, patches, compute, peak, grows, clamped in encodes:
        assert int(patches) <= cap_patches, f"encoded image {w}x{h} with {patches} patches over cap {cap_patches}"
        assert abs(float(compute) - load_compute) < 0.2, f"compute buffer moved {load_compute} -> {compute}"
        assert abs(float(peak) - load_compute) < 0.2, f"compute buffer peak moved {load_compute} -> {peak}"
        assert int(grows) == 0, "the vision compute buffer grew after load"
    assert "compute buffer grew" not in txt
