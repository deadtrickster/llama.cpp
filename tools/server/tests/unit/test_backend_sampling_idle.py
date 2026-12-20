import os

import pytest
from utils import *

# [bs-idle] common_init binds a default backend chain to every sequence id of the context. The server binds ids to
# seats as they are needed and binds a request's chain only to its own id, so the other ids kept the default chain.
# A greedy request that asks for logprobs samples on the host, and its probabilities moved by up to 4.8 against the
# same request without --backend-sampling (restore-equivalence, the concurrent-generation case).

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

PROMPT = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 12


def answer(backend_sampling: bool, slot: int) -> dict:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_slots = 3
    sp.n_ctx = 3 * 2048
    sp.override_kv = "qwen4exp.context_length=int:8192"
    sp.n_predict = 16
    sp.temperature = 0.0
    sp.seed = 42
    sp.backend_sampling = backend_sampling
    # the fix is default-off; LLAMA_SERVER_BS_UNBIND_IDLE=0 shows the bug
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_BS_UNBIND_IDLE": os.environ.get("LLAMA_SERVER_BS_UNBIND_IDLE", "1")}
    sp.start()
    try:
        r = sp.make_request("POST", "/completion", data={
            "prompt": PROMPT, "n_predict": 16, "temperature": 0.0, "top_k": 1, "seed": 42, "ignore_eos": True,
            "return_tokens": True, "n_probs": 5, "cache_prompt": False, "id_slot": slot})
        assert r.status_code == 200, r.body
        return r.body
    finally:
        sp.stop()


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_logprobs_with_backend_sampling_match_host_sampling(slot):
    want = answer(False, slot)
    got = answer(True, slot)
    assert got["tokens"] == want["tokens"]
    for i, (g, w) in enumerate(zip(got["completion_probabilities"], want["completion_probabilities"])):
        gl = {p["id"]: p["logprob"] for p in g["top_logprobs"]}
        wl = {p["id"]: p["logprob"] for p in w["top_logprobs"]}
        assert gl.keys() == wl.keys(), f"position {i}: top ids {sorted(gl)} vs {sorted(wl)}"
        worst = max(abs(gl[k] - wl[k]) for k in gl)
        assert worst <= 1e-3, f"position {i}: a top logprob moved {worst:.4f} under --backend-sampling (slot {slot})"
