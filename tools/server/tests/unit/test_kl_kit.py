import math
import os
import re

import pytest
from utils import *

# The served-path measurement kit on the tiny DeepSeek V4.1: --cache-salt keys a prompt's cached state by the
# request's cache_salt, --prompt-logprobs-rows scores the prompt rows a request computes, --boot-digest hashes the
# logits of fixed windows at load. Off, each leaves a request as it was.

MODEL = os.environ.get("DSV4_TINY_MODEL") or "/build/tmp/hostram-models/test-models/deepseek41-moe.gguf"

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 3
MORE = " Then the fox ran into the woods and found a small stream full of fish."
N_PREDICT = 6

DIGEST_ALL = re.compile(r"boot digest: all ([0-9a-f]{64}) over (\d+) windows of (\d+) cases")
DIGEST_CASE = re.compile(r"boot digest: rows \d+\+\d+\+\d+\+\d+ logits [0-9a-f]{64} repeats (\d+) differ (\d+)")


def make_server(tmp_path, name: str, extra: list[str] | None = None, n_slots: int = 1) -> ServerProcess:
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
    sp.n_slots = n_slots
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = N_PREDICT
    sp.cache_ram = 16
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(extra or [])
    return sp


def complete(server: ServerProcess, prompt: str, **kw) -> dict:
    data = {"prompt": prompt, "n_predict": N_PREDICT, "cache_prompt": True, "temperature": 0.0}
    data.update(kw)
    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def log_text(server: ServerProcess) -> str:
    with open(server.log_path, errors="replace") as f:
        return f.read()


def test_salt_off_is_ignored(tmp_path):
    server = make_server(tmp_path, "salt-off")
    server.start()
    try:
        complete(server, PROMPT, cache_salt="a")
        got = complete(server, PROMPT, cache_salt="b")
        assert "prompt_logprobs" not in got
    finally:
        server.stop()
    assert got["timings"]["cache_n"] > 0, "without --cache-salt a salt must not change the reuse"


def test_salt_keys_the_reuse(tmp_path):
    server = make_server(tmp_path, "salt-on", ["--cache-salt"])
    server.start()
    try:
        a1 = complete(server, PROMPT, cache_salt="a")
        b = complete(server, PROMPT, cache_salt="b")
        a2 = complete(server, PROMPT, cache_salt="a")
        none = complete(server, PROMPT)
        none2 = complete(server, PROMPT)
        a3 = complete(server, PROMPT + MORE, cache_salt="a")
    finally:
        server.stop()
    assert a1["timings"]["cache_n"] == 0
    assert b["timings"]["cache_n"] == 0, "another salt shares nothing"
    assert a2["timings"]["cache_n"] > 0, "the same salt finds its state again"
    assert none["timings"]["cache_n"] == 0, "no salt shares nothing with a salted prompt"
    assert none2["timings"]["cache_n"] > 0
    assert a3["timings"]["cache_n"] > 0, "the salted state survives other salts in the cache"
    assert a1["content"] == b["content"] == a2["content"] == none["content"]


def test_salt_two_seats(tmp_path):
    server = make_server(tmp_path, "salt-seats", ["--cache-salt"], n_slots=2)
    server.start()
    try:
        complete(server, PROMPT, cache_salt="a")
        b = complete(server, PROMPT, cache_salt="b")
        a = complete(server, PROMPT, cache_salt="a")
        b2 = complete(server, PROMPT + MORE, cache_salt="b")
    finally:
        server.stop()
    assert b["timings"]["cache_n"] == 0
    assert a["timings"]["cache_n"] > 0
    assert b2["timings"]["cache_n"] > 0


def test_prompt_logprobs_off_is_ignored(tmp_path):
    server = make_server(tmp_path, "lp-off")
    server.start()
    try:
        got = complete(server, PROMPT, prompt_logprobs=3)
    finally:
        server.stop()
    assert "prompt_logprobs" not in got


def check_entry(e: dict, n_top: int):
    assert e["logprob"] <= 1e-6
    top = e["top_logprobs"]
    assert len(top) == n_top
    assert all(top[i]["logprob"] >= top[i + 1]["logprob"] for i in range(n_top - 1))
    assert top[0]["logprob"] >= e["logprob"] - 1e-6
    if e["id"] in [t["id"] for t in top]:
        assert math.isclose([t["logprob"] for t in top if t["id"] == e["id"]][0], e["logprob"], abs_tol=1e-9)


def test_prompt_logprobs_cold_and_resumed(tmp_path):
    server = make_server(tmp_path, "lp-on", ["--prompt-logprobs-rows", "256", "--cache-salt"])
    server.start()
    try:
        plain = complete(server, PROMPT, cache_salt="plain")
        cold = complete(server, PROMPT, prompt_logprobs=3, cache_salt="cold")
        # the conversation goes on: the second request computes only what it adds
        resumed = complete(server, PROMPT + MORE, prompt_logprobs=3, cache_salt="cold")
        full = complete(server, PROMPT + MORE, prompt_logprobs=3, cache_salt="full")
    finally:
        server.stop()

    assert plain["content"] == cold["content"], "scoring the prompt must not change the reply"
    assert "prompt_logprobs" not in plain

    lp = cold["prompt_logprobs"]
    n_prompt = cold["tokens_evaluated"]
    assert lp["from"] == 1 and lp["n_cached"] == 0
    assert len(lp["content"]) == n_prompt - 1
    for e in lp["content"]:
        assert e is not None
        check_entry(e, 3)

    rl = resumed["prompt_logprobs"]
    assert rl["n_cached"] > 0
    assert rl["from"] == rl["n_cached"] + 1
    assert len(rl["content"]) == resumed["tokens_evaluated"] - rl["from"]

    # the resumed rows against the same rows read cold: the measurement this kit exists for
    fl = full["prompt_logprobs"]
    assert fl["from"] == 1 and len(fl["content"]) == full["tokens_evaluated"] - 1
    assert [e["id"] for e in rl["content"]] == [e["id"] for e in fl["content"][rl["from"] - 1:]]
    diffs = [abs(r["logprob"] - fl["content"][rl["from"] - 1 + i]["logprob"]) for i, r in enumerate(rl["content"])]
    print(f"resumed vs cold: {len(diffs)} rows, max |dlogprob| {max(diffs):.3e}")
    assert max(diffs) < 1e-2
    # the shared head is read the same way twice
    n_same = 0
    while n_same < len(lp["content"]) and lp["content"][n_same]["id"] == fl["content"][n_same]["id"]:
        n_same += 1
    assert n_same > 0
    head = [abs(a["logprob"] - b["logprob"]) for a, b in zip(lp["content"][:n_same], fl["content"][:n_same])]
    print(f"cold vs cold (shared head): {len(head)} rows, max |dlogprob| {max(head):.3e}")
    assert max(head) < 1e-2


def test_prompt_logprobs_row_cap(tmp_path):
    server = make_server(tmp_path, "lp-cap", ["--prompt-logprobs-rows", "8"])
    server.start()
    try:
        got = complete(server, PROMPT, prompt_logprobs=0, cache_prompt=False)
    finally:
        server.stop()
    lp = got["prompt_logprobs"]
    n_prompt = got["tokens_evaluated"]
    assert lp["from"] == n_prompt - 8
    assert len(lp["content"]) == 8
    assert all(e is not None and "top_logprobs" not in e for e in lp["content"])


@pytest.mark.parametrize("pin", [True, False])
def test_prompt_logprobs_pin_preamble(tmp_path, pin):
    """resumed vs cold over a chat with a system preamble, with the preamble checkpoint pinned or not"""
    extra = ["--prompt-logprobs-rows", "512", "--cache-salt", "--jinja",
             "--cache-tier-pin-preamble" if pin else "--no-cache-tier-pin-preamble"]
    server = make_server(tmp_path, f"lp-pin-{int(pin)}", extra)
    server.start()
    try:
        system = "You are a careful agent. " + FOX * 4
        turn1 = [{"role": "system", "content": system}, {"role": "user", "content": "Tell me about the fox."}]
        r1 = server.make_request("POST", "/chat/completions", data={
            "messages": turn1, "max_tokens": 4, "temperature": 0.0, "cache_salt": "s"})
        assert r1.status_code == 200
        turn2 = [{"role": "system", "content": system}, {"role": "user", "content": "And about the dog?"}]
        warm = server.make_request("POST", "/chat/completions", data={
            "messages": turn2, "max_tokens": 4, "temperature": 0.0, "prompt_logprobs": 0, "cache_salt": "s"}).body
        cold = server.make_request("POST", "/chat/completions", data={
            "messages": turn2, "max_tokens": 4, "temperature": 0.0, "prompt_logprobs": 0, "cache_salt": "c"}).body
    finally:
        server.stop()
    w, c = warm["prompt_logprobs"], cold["prompt_logprobs"]
    assert c["n_cached"] == 0
    assert w["n_cached"] > 0, "the second chat resumes the shared preamble"
    off = w["from"] - c["from"]
    diffs = [abs(e["logprob"] - c["content"][off + i]["logprob"]) for i, e in enumerate(w["content"])]
    print(f"pin_preamble={pin}: resumed at {w['n_cached']}, {len(diffs)} rows, max |dlogprob| {max(diffs):.3e}")
    assert max(diffs) < 1e-2


def test_boot_digest_repeats(tmp_path):
    alls = []
    for i in range(2):
        server = make_server(tmp_path, f"digest-{i}", ["--boot-digest", "2"], n_slots=4)
        server.start()
        try:
            got = complete(server, PROMPT)
        finally:
            server.stop()
        text = log_text(server)
        m = DIGEST_ALL.search(text)
        assert m, "no digest line"
        cases = DIGEST_CASE.findall(text)
        assert len(cases) == int(m.group(3)) == 16 + 15 + 16
        assert all(r == "2" and d == "0" for r, d in cases)
        alls.append(m.group(1))
    assert alls[0] == alls[1], "two boots of one build must log the same digest"
