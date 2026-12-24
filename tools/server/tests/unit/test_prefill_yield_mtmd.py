import base64
import glob
import json
import os
import threading
import time

import pytest
import requests
from utils import *

# --prefill-yield-layers with an image prompt beside a generating slot. The image chunk is decoded inside
# yield_to_queue; a pause in that decode stepped the generating slots, whose draft runs in yield_to_queue too, and
# the nested yield aborted the server. An image ubatch must not pause, and a step must never run inside a yield.

DECODER_TOKENS = 600
IMG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "media", "matmul.png")


def _model_path() -> str:
    cache = os.environ.get("LLAMA_CACHE", "tmp")
    paths = glob.glob(os.path.join(cache, "models--ggml-org-dev--tinygemma3-GGUF", "snapshots", "*", "tinygemma3-Q8_0.gguf"))
    if not paths:
        pytest.skip("tinygemma3 is not in LLAMA_CACHE")
    return paths[0]


def _mk(spec: bool) -> ServerProcess:
    os.environ["LLAMA_MEDIA_MARKER"] = "<__media__>"
    sp = ServerPreset.tinygemma3()
    if spec:
        # the target drafts for itself: the step inside a pause drafts through yield_to_queue
        sp.model_draft = _model_path()
        sp.spec_type = "draft-simple"
        sp.spec_draft_n_min = 2
        sp.spec_draft_n_max = 4
    sp.n_slots = 2
    sp.n_ctx = 8192
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.cache_ram = 0
    sp.n_predict = DECODER_TOKENS
    sp.temperature = 0.0
    sp.extra_args = ["--prefill-yield-layers", "1", "--prefill-yield-min", "64"]
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def _wait_ready(sp: ServerProcess, timeout_s: int = 180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _stream(sp: ServerProcess, out: dict):
    body = {"prompt": "Tell me a story about a lighthouse keeper.", "n_predict": DECODER_TOKENS,
            "temperature": 0.0, "top_k": 1, "seed": 42, "ignore_eos": True, "stream": True,
            "cache_prompt": False, "id_slot": 0}
    out["n"] = 0
    out["done"] = False
    try:
        with requests.post(sp.make_url("/completion"), json=body, stream=True, timeout=600) as r:
            assert r.status_code == 200, r.text
            for line in r.iter_lines():
                s = line.decode("utf-8") if line else ""
                if not s.startswith("data: "):
                    continue
                if "[DONE]" in s:
                    break
                ev = json.loads(s[6:])
                if ev.get("content"):
                    out["n"] += 1
                if ev.get("stop"):
                    out["done"] = True
                    break
    except Exception as e:
        out["err"] = repr(e)


@pytest.mark.parametrize("spec", [True, False])
def test_prefill_yield_image_prompt_beside_a_decoder(spec):
    with open(IMG_PATH, "rb") as f:
        img = "data:image/png;base64," + base64.b64encode(f.read()).decode()

    sp = _mk(spec)
    sp.start()
    try:
        _wait_ready(sp)
        dec = {}
        th = threading.Thread(target=_stream, args=(sp, dec))
        th.start()
        deadline = time.time() + 60
        while dec.get("n", 0) < 16 and time.time() < deadline and "err" not in dec:
            time.sleep(0.01)
        assert dec.get("n", 0) >= 16, f"the decoder never started: {dec}"

        # three images: their chunks are decoded while slot 0 generates, each a hold tick
        content = [{"type": "text", "text": "Describe these images."}]
        content += [{"type": "image_url", "image_url": {"url": img}} for _ in range(3)]
        r = sp.make_request("POST", "/chat/completions", data={
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 8, "temperature": 0.0, "id_slot": 1, "cache_prompt": False}, timeout=600)
        th.join(timeout=600)

        assert r.status_code == 200, r.body
        assert r.body["usage"]["prompt_tokens"] >= 3 * 64, "the image chunks are too small to pause"
        assert "err" not in dec, dec["err"]
        assert dec["done"] and dec["n"] >= DECODER_TOKENS - 1, f"the decoder stopped early: {dec}"
        h = sp.make_request("GET", "/health")
        assert h.status_code == 200
    finally:
        sp.stop()
