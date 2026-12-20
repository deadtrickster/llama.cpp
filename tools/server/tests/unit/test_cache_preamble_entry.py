import os
import re

import pytest
from utils import *

# Every conversation of a client starts with the same system/tools block. A seat that holds another conversation
# sharing that block, but no state at its end, used to keep its own prompt (its lcp outranked every cached state at
# the preamble) and roll back to a grid checkpoint far below it: deepseek41 re-prefilled 216k tokens from 8192 under
# a preamble of 28114. The preamble's state is a prompt-cache entry of its own now, kept across restarts.

MODEL = os.environ.get("PREAMBLE_ENTRY_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))
ARCH = os.environ.get("PREAMBLE_ENTRY_ARCH", "qwen4exp")

# tools and the system message render as one block, as production's templates do
TEMPLATE = (
    "{%- if tools -%}<|im_start|>system\n# Tools\n{%- for t in tools %}\n{{ t | tojson }}{%- endfor %}\n"
    "{%- if messages[0].role == 'system' %}{{ messages[0].content }}{%- endif %}<|im_end|>\n"
    "{%- set rest = messages[1:] if messages[0].role == 'system' else messages -%}"
    "{%- else -%}{%- set rest = messages -%}{%- endif -%}"
    "{%- for m in rest -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)

N_PREDICT = 6
TOP = 5
TOL = 1e-3

WORDS = ("river mill gate lock ferry oar shed rain snow path climber noon keeper cold high stone bridge "
         "lantern harbor tide gull rope anchor sail mast deck crate barrel wheel cart road field").split()


def text(seed: int, n: int) -> str:
    out, x = [], seed * 7919 + 17
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(WORDS[x % len(WORDS)])
    return " ".join(out)


PREAMBLE = "You are a careful agent. Rules follow. " + text(1, 1400)
TOOLS = [{"type": "function", "function": {"name": f"tool_{i}", "description": text(100 + i, 30),
          "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}} for i in range(4)]

PINNED = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)")
SAVED = re.compile(r"saved the preamble state as a prompt-cache entry \(n_tokens = (\d+)")
LISTED = re.compile(r"L2: (\d+) preamble entr")


def make_server(cache_dir: str, log: str) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "preamble"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_ctx = 16384
    sp.override_kv = f"{ARCH}.context_length=int:16384"
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.pool_static = True
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = N_PREDICT
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.slot_save_path = cache_dir
    sp.cache_ram = 256
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def chat(server: ServerProcess, messages: list[dict], cache_prompt: bool = True) -> dict:
    r = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages, "tools": TOOLS, "max_tokens": N_PREDICT, "temperature": 0.0, "top_k": 1,
        "seed": 42, "ignore_eos": True, "logprobs": True, "top_logprobs": TOP, "cache_prompt": cache_prompt,
    })
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def cached(body: dict) -> int:
    return body["timings"]["cache_n"]


def assert_same(got: dict, want: dict, label: str) -> None:
    g, w = got["choices"][0], want["choices"][0]
    assert g["message"]["content"] == w["message"]["content"], f"{label}: answer differs from a fresh prefill"
    for i, (gt, wt) in enumerate(zip(g["logprobs"]["content"], w["logprobs"]["content"])):
        gm = {t["token"]: t["logprob"] for t in gt["top_logprobs"]}
        for t in wt["top_logprobs"]:
            if t["token"] in gm:
                d = abs(gm[t["token"]] - t["logprob"])
                assert d <= TOL, f"{label}: token {i} logprob moved {d:.4g}"


def session(seed: int) -> list[dict]:
    return [{"role": "system", "content": PREAMBLE},
            {"role": "user", "content": f"session {seed}: " + text(seed * 100, 120)}]


def long_conversation(seed: int, turns: int) -> list[dict]:
    # its system message carries the preamble AND its own tail rendered as a user turn: the tokens match a new
    # session's past the preamble's end, while the request's own spans pin only past the tail - a seat holding it
    # has no state at the preamble, which is what production's seats held when they rolled back to the grid
    m = [{"role": "system", "content": PREAMBLE + "<|im_end|><|im_start|>user\nnotes: " + text(seed * 31, 80)}]
    for i in range(turns):
        m.append({"role": "user", "content": text(seed * 100 + i, 150)})
        if i + 1 < turns:
            m.append({"role": "assistant", "content": text(seed * 100 + 50 + i, 60)})
    return m


def more(m: list[dict], seed: int) -> list[dict]:
    return m + [{"role": "assistant", "content": text(seed, 40)}, {"role": "user", "content": text(seed + 1, 40)}]


def test_a_new_session_resumes_at_the_preamble_from_a_seat_holding_another_conversation(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    log = str(tmp_path / "server.log")

    x = long_conversation(9, 4)

    server = make_server(cache, log)
    server.start()
    try:
        chat(server, x)
        chat(server, session(10))              # the first session pays the preamble once
        x = more(x, 901)
        chat(server, x)                         # X is back on the seat
        t = session(11)
        t_body = chat(server, t)
        x = more(x, 903)
        chat(server, x)
    finally:
        server.stop()

    text1 = open(log, encoding="utf-8", errors="replace").read()
    pinned = [int(n) for n in PINNED.findall(text1)]
    assert pinned, "precondition: no preamble was pinned"
    n_preamble = min(pinned)

    # the session resumed at the preamble, not at a checkpoint below it
    assert cached(t_body) >= n_preamble, f"T reused {cached(t_body)} of a {n_preamble}-token preamble"
    assert n_preamble in [int(n) for n in SAVED.findall(text1)], "no preamble entry was saved"

    # a restart: the seats and the RAM tier are gone, the record and the list beside it are what is left
    server = make_server(cache, log + ".2")
    server.start()
    try:
        chat(server, more(x, 905))
        u = session(12)
        u_body = chat(server, u)
    finally:
        server.stop()

    text2 = open(log + ".2", encoding="utf-8", errors="replace").read()
    assert LISTED.search(text2), "the preamble entry was not found again after the restart"
    assert cached(u_body) >= n_preamble, f"U reused {cached(u_body)} of a {n_preamble}-token preamble after a restart"

    # and the state it resumed from is the preamble's: the answers match a fresh prefill
    fresh = make_server(str(tmp_path / "fresh"), str(tmp_path / "fresh.log"))
    fresh.cache_ram = 0
    fresh.slot_save_path = None
    fresh.start()
    try:
        assert_same(t_body, chat(fresh, t, cache_prompt=False), "T from the preamble entry")
        assert_same(u_body, chat(fresh, u, cache_prompt=False), "U from the preamble record")
    finally:
        fresh.stop()
