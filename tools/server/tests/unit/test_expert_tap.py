import os
import re

import pytest
from utils import *

# --expert-tap reads every MoE layer's expert picks of the target and logs the mean distinct experts a layer by
# window rows. One row picks n_expert_used distinct experts; more rows pick at least that and at most rows x it.

MODEL = os.environ.get("DSV4_TINY_MODEL") or "/build/tmp/hostram-models/test-models/deepseek41-moe.gguf"
TAP = re.compile(r"expert tap: rows +(\d+): (\d+) layer windows over (\d+) layers, distinct experts a layer mean ([0-9.]+)")


def make_server(tmp_path, name: str, extra: list[str]) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "deepseek41"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 2
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = extra
    return sp


def run(tmp_path, name, extra):
    server = make_server(tmp_path, name, extra)
    server.start()
    try:
        res = server.make_request("POST", "/completion", data={
            "prompt": "The quick brown fox jumps over the lazy dog. " * 4, "n_predict": 8, "temperature": 0.0})
        assert res.status_code == 200
    finally:
        server.stop()
    with open(server.log_path, errors="replace") as f:
        return res.body["content"], f.read()


def test_expert_tap(tmp_path):
    content_off, log_off = run(tmp_path, "off", [])
    content_on, log_on = run(tmp_path, "on", ["--expert-tap", "1"])
    assert "expert tap" not in log_off
    assert content_on == content_off, "the tap only reads"
    rows = {}
    for r, n, layers, mean in TAP.findall(log_on):
        rows[int(r)] = (int(n), int(layers), float(mean))
    assert 1 in rows, "a decode of one row was tapped"
    # one row reads n_expert_used distinct experts in every layer
    n_used = rows[1][2]
    assert n_used == int(n_used) and n_used >= 1
    for r, (_, _, mean) in rows.items():
        assert n_used <= mean + 1e-9 and mean <= r * n_used + 1e-9
