import json
import os

import pytest
import requests

from utils import *

# [ingest] LLAMA_SERVER_INGEST: chat bodies through a fixed receive ring, matched by bytes against the previous
# body of the same conversation (X-Session-Id). The matched prefix reuses the previous prompt's tokens; only the
# tail is parsed, rendered and tokenized. LLAMA_SERVER_INGEST_VERIFY runs the old path on every hit and counts
# any difference. Each test fails on a server without ingest: /ingest/stats is missing there.

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a command.",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                     "required": ["command"]}}},
]

FILLER = ("the caravan crossed the desert counting wells and arguing about maps; water was rationed\n" * 60)


def _turns(n):
    msgs = [{"role": "system", "content": "You are a careful assistant.\n" + FILLER},
            {"role": "user", "content": "Find the bug in src/main.c"}]
    out = []
    for t in range(n):
        out.append([dict(m) for m in msgs])
        if t % 4 == 3:
            msgs.append({"role": "assistant", "reasoning_content": "thinking " * 50, "content": "Found it.\n" + FILLER})
            msgs.append({"role": "user", "content": "And the next one? " + "x" * 300})
        else:
            cid = f"call_{t}"
            msgs.append({"role": "assistant", "reasoning_content": "step " * 80 if t % 2 else "", "content": "",
                         "tool_calls": [{"id": cid, "type": "function",
                                         "function": {"name": "read", "arguments": json.dumps({"path": f"src/{t}.c"})}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": f"// file {t}\n" + FILLER})
    return out


def _body(msgs, max_tokens=1):
    # letibot's byte-stable layout: fixed fields, then messages, then the per-request ones; compact JSON
    b = {"model": "x", "tools": TOOLS, "messages": msgs, "temperature": 0, "max_tokens": max_tokens}
    return json.dumps(b, separators=(",", ":"), ensure_ascii=False).encode()


def _server(ingest, verify=True, ring_mib=None, chat_input_special=None):
    s = ServerPreset.tinyllama2()
    s.chat_input_special = chat_input_special
    s.n_slots = 1
    s.n_ctx = 16384
    s.n_batch = 512
    s.n_predict = 1
    s.jinja = True
    s.chat_template_file = "../../../models/templates/Qwen4-35B-A3B.jinja"
    s.env = {"CUDA_VISIBLE_DEVICES": ""}
    if ingest:
        s.env["LLAMA_SERVER_INGEST"] = "1"
        s.env["LLAMA_SERVER_INGEST_VERIFY"] = "1" if verify else "0"
        if ring_mib is not None:
            s.env["LLAMA_SERVER_INGEST_RING_MIB"] = str(ring_mib)
    else:
        s.env["LLAMA_SERVER_INGEST"] = "0"
    return s


def _post(s, path, body, key=None):
    h = {"Content-Type": "application/json"}
    if key is not None:
        h["X-Session-Id"] = key
    r = requests.post(s.make_url(path), data=body, headers=h, timeout=120)
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, r.text


def _stats(s):
    r = requests.get(s.make_url("/ingest/stats"), timeout=10)
    assert r.status_code == 200, "no ingest on this server"
    return r.json()


def _collect(s, key):
    """status and token count of every turn, and of a few odd bodies, on both endpoints"""
    out = []
    for i, msgs in enumerate(_turns(9)):
        body = _body(msgs)
        out.append(("tok", i) + _post(s, "/v1/chat/completions/input_tokens", body, key))
        st, res = _post(s, "/v1/chat/completions", body, key + "-chat")
        out.append(("chat", i, st, res["usage"]["prompt_tokens"] if st == 200 else res))
    good = _body(_turns(3)[-1])
    for bad in [good[:-3], good[:-1] + b",}", good.replace(b'"Find', b'"Fi\\qnd'),
                good.replace(b'"temperature":0', b'"temperature":01'), good + b"x",
                good.replace(b'"messages":', b'"messag\\u0065s":')]:
        st, res = _post(s, "/v1/chat/completions", bad, key + "-bad")
        out.append(("bad", st, res["error"]["message"] if st != 200 else res["usage"]["prompt_tokens"]))
    return out


# the test model's vocab has none of the template's special tokens, so a prompt tokenized as one string
# (--chat-input-special, the default) is one segment: the tail path runs and gives up, nothing is reused
@pytest.mark.parametrize("cis", [False, True])
def test_ingest_same_tokens_and_errors_as_the_old_path(cis):
    old = _server(ingest=False, chat_input_special=cis)
    old.start()
    try:
        ref = _collect(old, "conv")
    finally:
        old.stop()

    new = _server(ingest=True, chat_input_special=cis)
    new.start()
    try:
        got = _collect(new, "conv")
        st = _stats(new)
    finally:
        new.stop()

    assert got == ref
    assert st["verify_fail"] == 0, st
    # every turn after the first of each conversation matched its prefix
    assert st["hits"] + st["fallback"] >= 2 * 8 - 2, st
    if not cis:
        assert st["hits"] >= 2 * 8 - 2, st
        assert st["verify_ok"] >= st["hits"], st


def test_ingest_without_session_key_takes_the_full_path():
    s = _server(ingest=True)
    s.start()
    try:
        for msgs in _turns(4):
            assert _post(s, "/v1/chat/completions/input_tokens", _body(msgs))[0] == 200
        st = _stats(s)
    finally:
        s.stop()
    assert st["hits"] == 0 and st["full"] == 4, st


def test_ingest_takes_a_body_larger_than_the_ring_on_the_full_path():
    s = _server(ingest=True, ring_mib=1)
    s.start()
    try:
        big = _body([{"role": "user", "content": "a" * (2 << 20)}])
        st, res = _post(s, "/v1/chat/completions/input_tokens", big, "big")
        assert st == 200, res
        # a body that fits still takes the ring on the same connection pool
        assert _post(s, "/v1/chat/completions/input_tokens", _body(_turns(2)[-1]), "small")[0] == 200
    finally:
        s.stop()


def _long_conversation(n_msgs=263, fill_lines=345):
    """letibot-shaped: system, a user turn, read/result pairs, a closing user turn; about 4 MB at the defaults"""
    fill = "the caravan crossed the desert counting wells and arguing about maps; water was rationed\n" * fill_lines
    msgs = [{"role": "system", "content": "You are careful.\n" + fill}, {"role": "user", "content": "Find the bug"}]
    t = 0
    while len(msgs) < n_msgs - 1:
        cid = f"call_{t}"
        msgs.append({"role": "assistant", "reasoning_content": "step " * 80, "content": "",
                     "tool_calls": [{"id": cid, "type": "function",
                                     "function": {"name": "read", "arguments": json.dumps({"path": f"src/{t}.c"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"// file {t}\n" + fill})
        t += 1
    msgs.append({"role": "user", "content": "and now?"})
    return msgs


# the full path counts the message spans from the prompt's own tokens: a span offset costs the rest of its segment, not
# a tokenization of the prompt up to it (the last user turn of a 4 MB body is a 4 MB tokenization). The verify run
# counts every offset the old way too and fails on any difference
# the test models have none of the template's special tokens, so a whole-prompt tokenization is one segment: this
# needs a vocab that has them (INGEST_VOCAB_MODEL, e.g. a Qwen3 GGUF)
VOCAB_MODEL = os.environ.get("INGEST_VOCAB_MODEL", "")


def _vocab_server(**kw):
    if not VOCAB_MODEL or not os.path.exists(VOCAB_MODEL):
        pytest.skip("INGEST_VOCAB_MODEL not set")
    s = _server(**kw)
    s.model_hf_repo = None
    s.model_hf_file = None
    s.model_file = VOCAB_MODEL
    s.n_gpu_layer = 0
    s.n_ctx = 4096
    s.offline = True
    return s


def test_ingest_full_path_counts_spans_without_tokenizing_prefixes():
    s = _vocab_server(ingest=True, verify=True, ring_mib=8)
    s.start()
    try:
        body = _body(_long_conversation())
        assert len(body) > 4_000_000
        st, res = _post(s, "/v1/chat/completions/input_tokens", body, "long")
        assert st == 200, res
        stats = _stats(s)
    finally:
        s.stop()
    assert stats["full"] == 1, stats
    assert stats["verify_fail"] == 0, stats
    assert stats["span_direct"] == 0, stats
    assert stats["span_tokenized"] < len(body) // 100, stats


# the span renders take the conversation with its long strings stubbed: no render of the real 4 MB prefix
def test_ingest_full_path_span_renders_are_stubbed():
    s = _vocab_server(ingest=True, verify=False, ring_mib=8)
    s.env["LLAMA_CHAT_SPANS_VERIFY"] = "1"  # every stub offset is checked against a real render, which aborts on a difference
    s.start()
    try:
        body = _body(_long_conversation())
        st, res = _post(s, "/v1/chat/completions/input_tokens", body, "stub")
        assert st == 200, res
        stats = _stats(s)
    finally:
        s.stop()
    assert stats["full"] == 1, stats
    s = _vocab_server(ingest=True, verify=False, ring_mib=8)
    s.start()
    try:
        st, res = _post(s, "/v1/chat/completions/input_tokens", body, "stub")
        assert st == 200, res
        stats = _stats(s)
    finally:
        s.stop()
    assert stats["span_real_renders"] == 0, stats


# heap calls of the full path through the counting shim (tools/server/bench/alloc-count.c, ALLOC_COUNT_LIB): the
# tokenizer reuses its word buffers and bigram queue, so what is left does not scale with the prompt's tokens
ALLOC_COUNT_LIB = os.environ.get("ALLOC_COUNT_LIB", "")


def test_ingest_full_path_heap_calls_per_token():
    if not ALLOC_COUNT_LIB or not os.path.exists(ALLOC_COUNT_LIB):
        pytest.skip("ALLOC_COUNT_LIB not set")
    s = _vocab_server(ingest=True, verify=False, ring_mib=8)
    s.env["LD_PRELOAD"] = ALLOC_COUNT_LIB
    s.start()
    try:
        body = _body(_long_conversation())
        st, res = _post(s, "/v1/chat/completions/input_tokens", body, "heap")
        assert st == 200, res
        n_tokens = res["input_tokens"] if isinstance(res, dict) and "input_tokens" in res else None
        stats = _stats(s)
    finally:
        s.stop()
    assert n_tokens, res
    assert stats["full"] == 1 and stats["last_allocs"] > 0, stats
    assert stats["last_allocs"] < 3 * n_tokens, (stats["last_allocs"], n_tokens)
