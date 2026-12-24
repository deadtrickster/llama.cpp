import os
import re
import subprocess

import pytest
from utils import *

# LLAMA_LM_HEAD_2STAGE_GUARD: a row the screen's bound does not clear gets the rest of the head computed, so greedy
# output equals the full head's. A 2-group shortlist of a q2_K screen misses often enough to need it.

SRC_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> str:
    """the test model with a q8_0 head: the two-stage head needs a quantized one"""
    if not os.path.exists(SRC_MODEL):
        pytest.skip(f"test model not available: {SRC_MODEL}")
    quantize = os.path.join(os.path.dirname(os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")),
                            "llama-quantize")
    if not os.path.exists(quantize):
        pytest.skip(f"llama-quantize not built: {quantize}")
    out = str(tmp_path_factory.mktemp("model") / "qwen4exp-moe-q8_0.gguf")
    subprocess.run([quantize, "--output-tensor-type", "q8_0", SRC_MODEL, out, "F32"], check=True, capture_output=True)
    return out

PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets.",
    "Once upon a time there was a little robot who wanted to learn how to paint.",
    "In 1492 the ships left the harbour at dawn,",
]


def run(model: str, tmp_path, name: str, env: dict) -> tuple[list[str], str]:
    sp = ServerProcess()
    sp.model_file = model
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.temperature = 0.0
    sp.n_predict = 48
    sp.spec_type = "none"
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **env}
    sp.start()
    try:
        out = []
        for p in PROMPTS:
            res = sp.make_request("POST", "/completion", data={"prompt": p, "n_predict": 48, "temperature": 0.0,
                                                               "cache_prompt": False})
            assert res.status_code == 200, res.body
            out.append(res.body["content"])
    finally:
        sp.stop()
    return out, open(sp.log_path).read()


def guard_counts(log: str) -> tuple[int, int, int]:
    m = re.findall(r"\[lm-head-2stage\] guard final: (\d+) rows, (\d+) not cleared by the bound, (\d+) graphs", log)
    assert m, "the guard printed no counts"
    return tuple(int(x) for x in m[-1])


TIGHT = {"LLAMA_LM_HEAD_2STAGE": "q2_K", "LLAMA_LM_HEAD_2STAGE_GROUP": "8", "LLAMA_LM_HEAD_2STAGE_BLOCKS": "1"}


def test_guard_greedy_equals_full_head(model, tmp_path):
    full, _ = run(model, tmp_path, "full", {})
    raw, _ = run(model, tmp_path, "raw", TIGHT)
    guarded, log = run(model, tmp_path, "guard", {**TIGHT, "LLAMA_LM_HEAD_2STAGE_GUARD": "1"})

    assert guarded == full, f"the guarded head changed the output:\n{guarded}\n{full}"
    rows, uncovered, fallbacks = guard_counts(log)
    assert rows > 0 and uncovered > 0 and fallbacks > 0, (rows, uncovered, fallbacks)
    # the unguarded shortlist is what makes the guard necessary here
    assert raw != full, "the shortlist never missed: this test cannot tell the guard from the plain head"


def test_guard_clears_rows_with_a_good_screen(model, tmp_path):
    full, _ = run(model, tmp_path, "full", {})
    env = {"LLAMA_LM_HEAD_2STAGE": "q8_0", "LLAMA_LM_HEAD_2STAGE_GROUP": "8", "LLAMA_LM_HEAD_2STAGE_BLOCKS": "4",
           "LLAMA_LM_HEAD_2STAGE_GUARD": "1"}
    guarded, log = run(model, tmp_path, "guard", env)
    assert guarded == full
    rows, uncovered, _ = guard_counts(log)
    assert uncovered < rows, f"the bound never cleared a row: {rows} rows, {uncovered} not cleared"
