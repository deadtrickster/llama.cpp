import os
import re

import pytest
from utils import *

# A client re-renders its whole conversation on every turn, and the server compares the result with the tokens it
# cached - which include the reply it generated itself. One character of drift inside that reply costs every token
# after it: darwin loses 1-2k tokens of prefix on ~25% of returning turns, and about half of those diverge inside
# the previous reply. f_keep to three decimals cannot say where, and none of the three candidates (a `|trim` in the
# template, a re-serialized tool call, a non-canonical BPE split) is visible from the token count alone, so the
# server prints the two sequences at the seam, escaped, plus the token ids there.

_WIN = r"((?:\\.|[^'\\])*)"

DIVERGENCE = re.compile(
    r"prompt diverges from the cached one at (\d+) of (\d+) tokens: the reply starts at (\d+), "
    r"lcp (\d+) (before|inside) it"
    r" \| cached before '" + _WIN + r"' after '" + _WIN + r"'"
    r" \| new before '" + _WIN + r"' after '" + _WIN + r"'"
    r" \| ids cached ([\d ]*) \| new ([\d ]*)")

PROMPT = ("Once upon a time there was a little girl named Lily.\n"
          "She lived in a small house at the edge of the woods.\n")


def completion(server: ServerProcess, prompt: str, n_predict: int = 16) -> dict:
    res = server.make_request("POST", "/completion",
                              data={"prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def test_a_reply_that_drifted_by_one_character_says_where_it_parted(tmp_path):
    """Turn 2 re-sends turn 1's reply with its first character changed - the shape a client-side re-render takes
    when it is not byte-identical to what the server generated. The prefix the seat can reuse therefore stops
    inside the reply, and the line has to name that seam, its distance from the reply's start, and what the two
    sequences hold there; before this line all a reader had was f_keep, which cannot tell a drift inside the
    reply from a divergence at the turn's own boundary."""
    log = str(tmp_path / "srv.log")

    sp = ServerPreset.stories15m_moe()
    sp.offline = False  # fetched on first use, the way load_all() warms the presets the other tests read
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 512
    sp.n_batch = 128
    sp.n_ubatch = 128
    sp.temperature = 0.0
    sp.n_predict = 16
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}

    sp.start()
    try:
        turn1 = completion(sp, PROMPT)
        reply = turn1["content"]
        assert reply, "the model generated nothing: the test has no reply to send back"

        # the first character is the one changed, so the drift sits at the reply's own start and the distance the
        # line reports is 0 - anything later would also have to be tokenized here to be predicted
        drifted = ("Q" if reply[0] != "Q" else "Z") + reply[1:]
        completion(sp, PROMPT + drifted)
        time.sleep(0.5)
    finally:
        sp.stop()

    with open(log) as f:
        text = f.read()

    hits = [line for line in text.splitlines() if "prompt diverges from the cached one at" in line]
    assert hits, "no divergence line for a returning turn whose prefix stopped inside the reply:\n" + "\n".join(
        line for line in text.splitlines() if "prompt" in line and "slot" in line)[-4000:]

    line = hits[-1]
    m = DIVERGENCE.search(line)
    assert m, f"the line does not have the documented shape: {line}"

    lcp         = int(m.group(1))
    n_cached    = int(m.group(2))
    reply_start = int(m.group(3))
    dist        = int(m.group(4))
    side        = m.group(5)
    before_c, after_c = m.group(6), m.group(7)
    before_n, after_n = m.group(8), m.group(9)

    # the reply's start is the previous task's prompt length, and the conversation has that much cached
    assert reply_start == turn1["tokens_evaluated"], \
        f"the reply start is not the prompt length of the turn that generated it: {line}"
    assert n_cached > reply_start, f"the cached prompt holds no reply to diverge inside: {line}"

    # the seam is inside the reply, at the distance the line names
    assert side == "inside", f"a drift inside the reply was reported as {side}: {line}"
    assert lcp >= reply_start and lcp < n_cached, f"the seam is not inside the cached reply: {line}"
    assert dist == lcp - reply_start, f"the distance does not match the seam: {line}"

    # the changed character is on the new side of the seam and nowhere on the cached side
    assert "Q" in after_n, f"the new sequence's text past the seam is not the reply that was sent: {line}"
    assert "Q" not in before_n and "Q" not in after_c, f"the cached side carries the changed text: {line}"

    # the prompt ends in a newline, so the window before the seam must carry it escaped and not raw
    assert "\\n" in before_c, f"the window around the seam is not escaped: {line}"

    # the ids say what actually parted: the first token of each side differs, which is what a common prefix means
    ids_c = [int(v) for v in m.group(10).split()]
    ids_n = [int(v) for v in m.group(11).split()]
    assert len(ids_c) == 8 and len(ids_n) == 8, f"the line does not carry 8 ids per side: {line}"
    assert ids_c[0] != ids_n[0], f"the ids at the seam are equal, so nothing diverged there: {line}"

    assert len(line) <= 800, f"the line is past its byte budget ({len(line)}): {line}"
