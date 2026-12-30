import os
import re

import pytest
from utils import *

# A model that resumes only at a checkpoint at or below where the new prompt diverges (a hybrid, or DSV4 whose
# records carry whole states) resumes a seat at the start of the last user turn for exactly the resend that re-renders
# that turn. With --ctx-checkpoints 4 the cap erased it a moment later for the near-tip states taken after it, and a
# divergence a few tokens below the tip fell back to a checkpoint thousands of tokens deep (production: 106,645
# tokens, then 127,085 re-prefilled).

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

SYSTEM = "You are a careful assistant with a long and detailed set of instructions. " * 4
FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

KEPT = re.compile(r"kept a context checkpoint at the start of the last user turn \(n_tokens = (\d+)\)")


def make_server(log: str) -> ServerProcess:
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
    sp.n_ctx = 4096
    sp.override_kv = "qwen4exp.context_length=int:4096"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.n_ctx_checkpoints = 4
    sp.checkpoint_min_step = 32
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def chat(server: ServerProcess, messages: list[dict]) -> dict:
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages, "n_predict": 4, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def test_a_resend_that_rewrites_the_last_user_turn_resumes_at_its_start(tmp_path):
    log = str(tmp_path / "server.log")
    server = make_server(log)
    server.start()
    try:
        history = [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": "First. " + FOX * 12},
                   {"role": "assistant", "content": "Noted."},
                   {"role": "user", "content": "Second. " + FOX * 12},
                   {"role": "assistant", "content": "Noted again."}]
        last = "Third. " + FOX * 6 + "\nA trailing line the client drops on the resend."
        chat(server, history + [{"role": "user", "content": last}])
        # the client re-renders its last message: one line shorter, everything before it the same
        out = chat(server, history + [{"role": "user", "content": last.rsplit("\n", 1)[0] + " Go on."}])
    finally:
        server.stop()

    with open(log, errors="replace") as f:
        text = f.read()
    kept = [int(m) for m in KEPT.findall(text)]
    assert kept, "precondition: the seat marked no checkpoint at the start of the last user turn"
    turn_at = kept[0]
    assert out["timings"]["cache_n"] >= turn_at, \
        f"the resend resumed at {out['timings']['cache_n']}, below the last user turn's start {turn_at}"
