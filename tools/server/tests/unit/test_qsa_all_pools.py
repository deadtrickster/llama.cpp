import os

import pytest
from utils import *

# LLAMA_QSA_ALL_POOLS skips the QSA indexer while every pool fits in its top-k: the top-k would keep them all, so
# the selection, and the output, are the same. Pool counts are padded to 64, so a top-k of 252 cells (63 pools)
# skips up to 252 cells and scores past them: the long prompt crosses that during its generation.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

PROMPTS = [
    "The quick brown fox",
    "Once upon a time there was a little robot who wanted to learn how to paint.",
]
LONG = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "


def run(tmp_path, name: str, on: bool, top_k: int | None, fa: str, prompts: list[str]) -> tuple[list, str]:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 48
    sp.spec_type = "none"
    sp.fa = fa
    if top_k is not None:
        sp.override_kv = f"qwen4exp.attention.indexer.top_k=int:{top_k}"
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_QSA_ALL_POOLS": "1" if on else "0"}
    sp.start()
    try:
        out = []
        for p in prompts:
            res = sp.make_request("POST", "/tokenize", data={"content": p})
            n = len(res.body["tokens"])
            if n > 220:
                p = res.body["tokens"][:220]
            res = sp.make_request("POST", "/completion", data={"prompt": p, "n_predict": 48, "temperature": 0.0,
                                                               "cache_prompt": False, "n_probs": 4})
            assert res.status_code == 200, res.body
            out.append((res.body["content"], [[(t["id"], t["logprob"]) for t in c["top_logprobs"]]
                                              for c in res.body["completion_probabilities"]]))
    finally:
        sp.stop()
    return out, open(sp.log_path).read()


@pytest.mark.parametrize("top_k", [None, 252], ids=["fits", "crosses"])
@pytest.mark.parametrize("fa", ["on", "off"])
def test_all_pools_same_output(tmp_path, top_k, fa):
    prompts = PROMPTS
    if top_k is not None:
        # past 252 cells within the 48 generated tokens
        prompts = [LONG * 40]
    off, _ = run(tmp_path, "off", False, top_k, fa, prompts)
    on, log = run(tmp_path, "on", True, top_k, fa, prompts)
    assert "[qsa-all-pools]" in log, "the indexer was never skipped"
    for (c_on, p_on), (c_off, p_off) in zip(on, off):
        assert c_on == c_off
        for a, b in zip(p_on, p_off):
            assert [t for t, _ in a] == [t for t, _ in b]
            for (_, la), (_, lb) in zip(a, b):
                assert la == pytest.approx(lb, abs=1e-4)
