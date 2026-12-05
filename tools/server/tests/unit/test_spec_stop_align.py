import re
import time

import pytest
import requests
from utils import *

# [draft-align] The MTP head drafts from the trunk's last row. It is warmed only by the batches the trunk decodes,
# so a row it missed is never filled in, and every later draft is proposed from a head that is not where the trunk
# is. A turn can end in four ways production sees - its own token, n_predict, a stop string, a cancelled stream - and
# each of them can land between two speculative steps. These tests drive all four and ask the next turn what the head
# is worth: a head left off the trunk shows up as no drafting or as acceptance near zero, not as an error.

PROMPT = "<|im_start|>user\nList three colors, one per line.<|im_end|>\n<|im_start|>assistant\n"
FOLLOW = "\n<|im_end|>\n<|im_start|>user\nNow list three animals the same way.<|im_end|>\n<|im_start|>assistant\n"

SHAPES = ["eos", "max", "word", "abort"]

# what the server says when the head and the trunk disagree, either shape
ALIGN_LINE = re.compile(r"the draft was at -?\d+, the trunk at -?\d+ \([^)]*\)")


def make_server(log_path: str) -> ServerProcess:
    # small-test carries its own MTP head, so draft-mtp needs no second model file
    server = ServerPreset.small_test()
    server.n_slots = 1
    server.n_ctx = 4096
    server.n_predict = 512
    server.temperature = 0.0
    server.spec_type = "draft-mtp"
    server.server_slots = True  # the abort shape has to wait for the seat the cancelled stream left behind
    server.log_path = log_path
    return server


def tok(server: ServerProcess, text: str) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": False})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def seat_idle(server: ServerProcess) -> None:
    for _ in range(240):
        body = server.make_request("GET", "/slots").body
        slots = body["slots"] if isinstance(body, dict) else body
        if all(not s.get("is_processing") for s in slots):
            return
        time.sleep(0.25)
    raise AssertionError("the seat never went idle after the cancelled stream")


def first_turn(server: ServerProcess, shape: str) -> dict | None:
    data = {
        "prompt": PROMPT, "id_slot": 0, "temperature": 0.0, "cache_prompt": True,
        "return_tokens": True, "n_predict": 256,
    }

    if shape == "max":
        data["n_predict"] = 24
    elif shape == "word":
        data["stop"] = ["\n"]
    elif shape == "abort":
        # the client stops reading; the server logs "stop: cancel task" and releases the seat where it stands
        with requests.post(server.make_url("/completion"), json={**data, "stream": True},
                           stream=True, timeout=120) as res:
            assert res.status_code == 200
            seen = 0
            for line in res.iter_lines():
                if line.startswith(b"data: ") and b'"content"' in line:
                    seen += 1
                if seen >= 5:
                    break
        seat_idle(server)
        return None

    r = server.make_request("POST", "/completion", data=data)
    assert r.status_code == 200, r.body
    return r.body


def second_turn(server: ServerProcess, first: dict | None) -> dict:
    if first is None:
        # the reply never reached the client, so the follow-up is the same conversation asked again
        prompt = tok(server, PROMPT)
    else:
        # the reply goes back as the ids the server produced: a re-tokenized string is a different sequence
        prompt = tok(server, PROMPT) + list(first["tokens"]) + tok(server, FOLLOW)

    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": 0, "temperature": 0.0, "cache_prompt": True, "n_predict": 64})
    assert r.status_code == 200, r.body
    return r.body["timings"]


@pytest.mark.parametrize("shape", SHAPES)
def test_a_stop_leaves_the_head_on_the_trunk(shape):
    log_path = server_log_path()
    server = make_server(log_path)
    server.start(timeout_seconds=120)
    try:
        first = first_turn(server, shape)
        if first is not None:
            # the shape really was the one asked for: the stop the server reports is the one under test
            assert first["stop_type"] == {"eos": "eos", "max": "limit", "word": "word"}[shape], first
        t2 = second_turn(server, first)
    finally:
        server.stop()

    assert t2["cache_n"] > 0, f"the follow-up did not continue the seat's conversation: {t2}"
    assert t2.get("draft_n", 0) > 0, f"the head stopped drafting after a {shape} stop: {t2}"

    acc = t2["draft_n_accepted"] / t2["draft_n"]
    assert acc >= 0.10, (
        f"acceptance collapsed after a {shape} stop: {t2['draft_n_accepted']}/{t2['draft_n']} accepted")

    with open(log_path, errors="replace") as f:
        text = f.read()
    off = ALIGN_LINE.search(text)
    assert off is None, f"a {shape} stop left the head off the trunk: {off.group(0)}"


# A head that is short of the trunk cannot be brought forward - what it lacks was computed for the trunk only - so it
# is emptied and starts blind rather than drafting from a position the trunk has not reached. Nothing over HTTP
# removes rows from a draft, so the server drops its own last rows at the moment a request starts drafting.
# Before the guard the request was drafted from that hole; the line and the blind start are what it does instead.


def test_a_head_short_of_the_trunk_starts_blind():
    log_path = server_log_path()
    server = make_server(log_path)
    server.env = {"LLAMA_SERVER_DRAFT_SHORT_TEST": "1"}
    server.start(timeout_seconds=120)
    try:
        r = server.make_request("POST", "/completion", data={
            "prompt": tok(server, PROMPT), "id_slot": 0, "temperature": 0.0, "n_predict": 64})
        assert r.status_code == 200, r.body
        timings = r.body["timings"]
    finally:
        server.stop()

    with open(log_path, errors="replace") as f:
        text = f.read()

    assert re.search(r"draft-align self-test: dropped the draft's rows \d+\.\.\d+ of \d+", text), (
        "precondition: the draft was never short, nothing was tested: " + text[-2000:])

    repaired = re.search(
        r"the draft was at (-?\d+), the trunk at (-?\d+) \(drafting starts\): dropped the draft's rows, it starts blind", text)
    assert repaired is not None, "a head short of the trunk was drafted from anyway: " + text[-4000:]
    assert int(repaired.group(1)) < int(repaired.group(2)), "the shortfall was reported backwards"

    # the repair is a restart, not a switch-off: the request still drafts, from an empty head
    assert timings.get("draft_n", 0) > 0, f"the repair stopped speculation instead of restarting it: {timings}"


# A request whose drafts are never accepted pays a full verification batch for one token each time. Sixteen
# verification steps under 20% is the point where that is a loss, and the decision belongs to the request: the next
# one on the same seat drafts again, so a seat can never be stuck speculating for a whole conversation.
# --spec-synth-rates 0 rejects every draft token deterministically, with a healthy head on both contexts.


def test_a_request_that_accepts_nothing_stops_drafting():
    log_path = server_log_path()
    server = make_server(log_path)
    server.spec_draft_n_max = 4
    server.spec_synth_rates = [0.0, 0.0, 0.0, 0.0]
    server.start(timeout_seconds=120)
    try:
        prompt = tok(server, PROMPT)
        r1 = server.make_request("POST", "/completion", data={
            "prompt": prompt, "id_slot": 0, "temperature": 0.0, "cache_prompt": True, "n_predict": 256})
        assert r1.status_code == 200, r1.body
        t1 = r1.body["timings"]

        r2 = server.make_request("POST", "/completion", data={
            "prompt": prompt, "id_slot": 0, "temperature": 0.0, "cache_prompt": True, "n_predict": 64})
        assert r2.status_code == 200, r2.body
        t2 = r2.body["timings"]
    finally:
        server.stop()

    with open(log_path, errors="replace") as f:
        text = f.read()

    gave_up = re.findall(
        r"draft acceptance (\d+\.\d+) over (\d+) rounds \((\d+) of (\d+) drafted\): no draft for the rest of this request",
        text)
    assert gave_up, "a request that accepted nothing never stopped drafting: " + text[-4000:]
    assert int(gave_up[0][1]) >= 16, f"the verdict came after {gave_up[0][1]} rounds, not 16"
    assert float(gave_up[0][0]) < 0.20, f"the verdict fired on healthy acceptance: {gave_up[0][0]}"

    # 16 rounds of at most 4 drafted tokens, against one drafted batch per generated token without the verdict
    assert t1.get("draft_n", 0) <= 4 * 20, (
        f"the request went on drafting after the verdict: {t1['draft_n']} drafted for 256 tokens")
    assert t2.get("draft_n", 0) > 0, f"the verdict stuck to the seat: the next request did not draft: {t2}"
