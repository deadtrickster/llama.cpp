import os

import pytest
from utils import *

# A client that replays thinking as vLLM's `reasoning` field must render the same prompt as one that sends
# reasoning_content, so the replayed turn hits the prefix cache instead of re-prefilling from the think block.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

REASONING = "The user wants a short answer. " * 12

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    server = ServerProcess()
    server.model_file = MODEL
    server.model_hf_repo = None
    server.model_hf_file = None
    server.offline = True
    server.n_gpu_layer = 0
    server.n_threads = 4
    server.n_slots = 1
    server.n_ctx = 2048
    server.override_kv = "qwen4exp.context_length=int:4096"
    server.jinja = True
    server.chat_template_file = "../../../models/templates/deepseek-ai-DeepSeek-V4.jinja"
    server.env = {"CUDA_VISIBLE_DEVICES": ""}


def chat(assistant_fields: dict) -> dict:
    res = server.make_request("POST", "/chat/completions", data={
        "messages": [
            {"role": "user", "content": "What is two plus two?"},
            {"role": "assistant", "content": "Four.", **assistant_fields},
            {"role": "user", "content": "And three plus three?"},
        ],
        "max_tokens": 1,
        "temperature": 0.0,
        "cache_prompt": True,
        "chat_template_kwargs": {"thinking": True, "drop_thinking": False},
    })
    assert res.status_code == 200, res.body
    return res.body["timings"]


def test_replayed_reasoning_hits_prefix_cache():
    server.start()
    first = chat({"reasoning_content": REASONING})
    assert first["cache_n"] == 0
    n_prompt = first["prompt_n"]

    # baseline: the same reasoning_content again (a hybrid model re-evaluates a few tail tokens)
    again = chat({"reasoning_content": REASONING})
    assert again["cache_n"] + again["prompt_n"] == n_prompt
    assert again["cache_n"] > n_prompt // 2, again

    alias = chat({"reasoning": REASONING})
    assert alias["cache_n"] + alias["prompt_n"] == n_prompt
    assert alias["cache_n"] == again["cache_n"], alias

    # control: dropping the thinking changes the prompt inside the assistant turn
    bare = chat({})
    assert bare["cache_n"] < again["cache_n"] // 2, bare
