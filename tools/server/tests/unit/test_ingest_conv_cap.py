import json

import pytest
import requests

from utils import *

# [ingest-cap] what each conversation keeps for its next turn is capped in bytes, not only counted: the table
# holds n_convs conversations, each under conv_cap bytes (default two rings; LLAMA_SERVER_INGEST_CONV_BYTES).
# A conversation whose commit passes its cap keeps nothing - the next turn takes the full path - so the table
# is n_convs caps by construction, never unbounded. LLAMA_SERVER_INGEST_CONV_STATS=1 adds conv_bytes and
# conv_cap to /ingest/stats (off by default: same bytes as before). On the base there is no byte cap and no
# conv_bytes field: the small-cap server hits on the second turn and the field lookups raise KeyError.

# Bodies stay under the test model's 2048-token training context (about 1 token per byte there) while the
# bytes one turn keeps stay above the small cap: turn 1 is ~1.2K tokens, ~5 KB of retained state.
FILLER = "the caravan crossed the desert counting wells; " * 8


def _server(conv_bytes=None):
    s = ServerPreset.tinyllama2()
    s.chat_input_special = False  # per-part tokenization: the only mode where the tail path can match here
    s.n_slots = 1
    s.n_ctx = 2048
    s.n_batch = 512
    s.n_predict = 1
    s.jinja = True
    s.chat_template_file = "../../../models/templates/Qwen4-35B-A3B.jinja"
    s.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_INGEST": "1",
        "LLAMA_SERVER_INGEST_VERIFY": "1",
        "LLAMA_SERVER_INGEST_CONV_STATS": "1",
    }
    if conv_bytes is not None:
        s.env["LLAMA_SERVER_INGEST_CONV_BYTES"] = str(conv_bytes)
    return s


def _msgs(n):
    msgs = [{"role": "system", "content": "You are careful.\n" + FILLER},
            {"role": "user", "content": "Find the bug in src/main.c"}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": f"looking at {i}: " + "x" * 80})
        msgs.append({"role": "user", "content": f"and {i}? " + "y" * 80})
    return msgs


def _post(s, msgs, key):
    body = json.dumps({"model": "x", "messages": msgs, "temperature": 0, "max_tokens": 1},
                      separators=(",", ":"), ensure_ascii=False).encode()
    r = requests.post(s.make_url("/v1/chat/completions"), data=body,
                      headers={"Content-Type": "application/json", "X-Session-Id": key}, timeout=120)
    return r.status_code, r.text


def _stats(s):
    return requests.get(s.make_url("/ingest/stats"), timeout=10).json()


def test_ingest_conv_state_is_counted_and_capped_in_bytes():
    # default cap (two rings): the byte match works as before and the kept bytes are visible and under the cap
    s = _server()
    s.start()
    try:
        st, _ = _post(s, _msgs(3), "cap")
        assert st == 200
        st, _ = _post(s, _msgs(5), "cap")
        assert st == 200
        stats = _stats(s)
    finally:
        s.stop()
    assert stats["hits"] == 1, stats                     # under the cap the byte match still matches
    assert stats["verify_fail"] == 0, stats
    assert stats["conv_bytes"] > 0, stats                # the kept state is counted in bytes
    assert stats["conv_bytes"] <= stats["conv_cap"], stats


def test_ingest_conv_over_the_cap_keeps_nothing():
    # a cap below what one turn keeps: the commit is refused, so the next turn takes the full path
    s = _server(conv_bytes=2048)
    s.start()
    try:
        st, _ = _post(s, _msgs(3), "over")
        assert st == 200
        st, _ = _post(s, _msgs(5), "over")
        assert st == 200
        stats = _stats(s)
    finally:
        s.stop()
    assert stats["conv_bytes"] == 0, stats               # over the cap: nothing is kept
    assert stats["hits"] == 0, stats                     # the next turn cannot match: full path
    assert stats["full"] == 2, stats
