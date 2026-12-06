import os
import re

import pytest
from utils import *

# A client re-sends its system prompt and tool definitions with every conversation. letibot's are ~25.5k tokens,
# and at the per-conversation cap production logged `full re-prefill: shared prefix 25562..25632, cached ~250k,
# checkpoints from n=32768/98304 up` - the preamble was re-prefilled on every compaction because no state sat at
# its end. The first user turn's start is that boundary, and it is the deepest state a conversation has.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

PINNED = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)\)")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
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
    sp.n_predict = 8
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_disk = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 64
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def chat(server: ServerProcess, messages: list[dict], n_predict: int = 8) -> dict:
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
SYSTEM = "You are a careful assistant with a long and detailed set of instructions. " * 4
USER_A = "First question about the river. " + FOX
USER_B = "A different question entirely, about a mountain path and the snow on it. "


def test_a_request_that_shares_only_the_preamble_resumes_at_its_end(tmp_path):
    """The system prompt and tools are re-sent with every conversation; at the per-conversation cap that is all a
    compaction shares, and without a state at its end the whole preamble is re-prefilled (production: 25.5k tokens
    every time). The first user turn's start is that boundary; the checkpoint taken there is pinned, so it
    survives the thinning, and it is the deepest state, so the record carries it."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        # a conversation that grows well past the preamble
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_A}]
        first = chat(server, messages)
        for turn in ["Then it slept.", "The river went on.", "A boat passed by.", "The sun came up."]:
            messages = messages + [{"role": "assistant", "content": first["choices"][0]["message"]["content"]},
                                   {"role": "user", "content": turn}]
            chat(server, messages)

        # what a compaction sends: the same preamble, a different conversation after it
        other = chat(server, [{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": USER_B}])
        timings = other["timings"]
        text = open(log).read()
    finally:
        server.stop()

    pinned = [int(m) for m in PINNED.findall(text)]
    assert pinned, ("no checkpoint was taken and pinned at the end of the preamble: "
                    f"{[l for l in text.splitlines() if 'checkpoint' in l][-6:]}")
    at = pinned[0]
    assert at > 0, f"the pinned checkpoint is at {at} tokens, which is not a preamble boundary: {pinned}"

    # the request shares only the preamble, and it resumes there: without the state it would prefilled from 0
    assert timings["cache_n"] >= at - 2, (
        f"the request reused {timings['cache_n']} of its {timings['prompt_n'] + timings['cache_n']} tokens while a "
        f"state at the end of the preamble ({at}) was there to resume from: {timings}")
