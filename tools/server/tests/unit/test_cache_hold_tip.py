import glob
import os
import re
import time

import pytest
from utils import *

# [hold-tip] One record per turn, and most of them die unread: agent turns arrive 2-10 s apart, so the state a turn
# writes at its reply's end is superseded by the next turn before anything reads it (232 of 232 records on darwin-0,
# 68% of everything the tier wrote). With --cache-tier-hold-tip that state stays in host RAM - in the seat, and then in
# the RAM tier - and reaches the disk only when the conversation leaves RAM: the idle clock, an eviction, an unload
# or a shutdown. The cost is the crash window: at most one --cache-tier-ckpt-tokens interval of re-prefill per live
# conversation.
#
# A turn that extends the held state replaces it in RAM, which is what --cache-tier-respell makes the next turn do: the
# prompt takes the cached tokens as its prefix instead of branching off them. Without it the held state is a branch
# the conversation has left, and leaving it in RAM would only move its write to the idle clock.

MODEL = os.environ.get("RESPELL_MODEL") or os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "stories15M-q4_0.gguf"))

# stories15M is trained at 256 tokens and the server caps a seat there
CTX = 256
N_BATCH = 32
GROUP_TOKENS = 32
RAM_MIB = 64
IDLE_S = 1

TEXT = ("Once upon a time there was a little fox who lived near the river bank. "
        "Every morning he walked to the water and looked at the sky. ")
STEP2 = "And then he went home to his warm den under the hill. "
STEP3 = "And he slept until the morning came again. "
# a different, short conversation: it keeps the update loop turning while the idle clock on the first one runs
NUDGE = "A passing remark, and the seat has to change hands."

SPILL_LEN = re.compile(r"l2p-.+-([0-9]+)-[0-9a-f]{16}\.spill")
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")
RESPELLED = re.compile(r"respelled \d+ token\(s\) of the cached sequence")

# the tokens a tokenizer parses and a client can spell out: which of them a vocabulary has is the model's business
CONTROL_LOOKING = ["</s>", "<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|end_of_text|>"]


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "stories"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = CTX
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 0
    # the state has to be held somewhere: a resident entry is what --cache-tier-hold-tip keeps the tip in
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    # no chunk writes at all: with write-through off the only writer a turn has is its reply-end record, which is
    # exactly what this flag suppresses - so a byte written while the conversation is live is a byte this test is
    # about
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_at_tip = True
    sp.cache_hold_tip = True
    # the next turn takes the held spelling as its prefix, which is what lets the held state be replaced in RAM
    sp.cache_respell = True
    sp.idle_write_seconds = IDLE_S
    sp.server_metrics = False
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt, n_predict: int = 0) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def tokenize(server: ServerProcess, text: str, add_special: bool = True, parse_special: bool = True) -> list[int]:
    res = server.make_request("POST", "/tokenize", data={
        "content": text, "add_special": add_special, "parse_special": parse_special})
    assert res.status_code == 200, f"/tokenize failed: {res.body}"
    return res.body["tokens"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def records(cache_dir: str) -> dict[int, str]:
    """token count -> path, for every record on disk: the count in a record's name is the tip it was written at"""
    out = {}
    for path in glob.glob(os.path.join(cache_dir, "l2p-*")):
        m = SPILL_LEN.search(os.path.basename(path))
        if m:
            out[int(m.group(1))] = path
    return out


def settle(cache_dir: str, quiet_s: float = 0.4, timeout_s: float = 20.0) -> dict[int, str]:
    """the records once the writer has stopped moving: a snapshot is handed to the L2 thread and the reply goes out
    first, so a read straight after the response races the write"""
    deadline = time.time() + timeout_s
    prev = records(cache_dir)
    quiet = time.time() + quiet_s
    while time.time() < deadline:
        time.sleep(0.05)
        cur = records(cache_dir)
        if cur != prev:
            prev, quiet = cur, time.time() + quiet_s
        elif time.time() >= quiet:
            return cur
    return prev


def diverging_spelling(server: ServerProcess, text: str):
    """the text plus a token the tokenizer parses, and an ids spelling of the whole that the tokenizer would not
    choose: the prefix a later turn can be respelled onto. None when this vocabulary has no such token"""
    for token in CONTROL_LOOKING:
        whole = text + token
        literal = tokenize(server, whole, parse_special=False)
        parsed = tokenize(server, whole, parse_special=True)
        lcp = 0
        while lcp < min(len(literal), len(parsed)) and literal[lcp] == parsed[lcp]:
            lcp += 1
        if 0 < lcp < len(literal):
            return whole, literal, lcp
    return None


def tip_of(body: dict) -> int:
    """what the conversation holds after this turn: the prompt, and any token it generated that reached the KV"""
    return body["timings"]["cache_n"] + body["timings"]["prompt_n"]


def test_quick_turns_write_no_tip_state(tmp_path):
    """Three turns of one conversation write no record at all. The idle clock then writes exactly one, at the
    conversation's tip, and a fresh seat restores the reply's end from it."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    log2 = str(tmp_path / "server2.log")

    server = make_server(cache_dir, log)
    server.start()
    try:
        found = diverging_spelling(server, TEXT)
        assert found is not None, f"this vocabulary has none of {CONTROL_LOOKING} as a token"
        text, ids, _ = found

        # turn 1 is the client's own spelling, so the cached sequence is one a later turn can be respelled onto
        complete(server, ids)
        complete(server, text + STEP2)
        last = complete(server, text + STEP2 + STEP3)

        assert settle(cache_dir) == {}, \
            f"the turns wrote to the disk with --cache-tier-hold-tip:\n" \
            f"{''.join(l for l in read_log(log).splitlines(True) if 'L2:' in l)[-3000:]}"

        tip = tip_of(last)

        # the same conversation cut short at its end: the seat hands its state to the tier, which is the one the idle
        # clock then writes. Nothing reaches the disk for this either
        complete(server, text + STEP2 + STEP3[:12])
        assert settle(cache_dir) == {}, \
            f"the turn wrote to the disk with --cache-tier-hold-tip:\n{read_log(log)[-3000:]}"

        # the idle clock: a conversation no seat has touched for --cache-tier-idle-write-seconds, written once. The loop
        # only turns when there is a task, so another conversation's request is what lets the pass run
        time.sleep(IDLE_S + 0.5)
        complete(server, NUDGE)

        deadline = time.time() + 20.0
        written = {}
        while not written and time.time() < deadline:
            time.sleep(0.1)
            # the records of THIS conversation's tip: a shorter state of it is the branch a later turn left
            written = {n: p for n, p in settle(cache_dir).items() if abs(n - tip) <= 2}
            if not written:
                complete(server, NUDGE + " again")

        assert written, f"the idle clock wrote nothing:\n{read_log(log)[-4000:]}"
        assert len(written) == 1, f"the idle clock wrote {sorted(written)} tokens of this conversation, expected one"
        held = next(iter(written))
        assert abs(held - tip) <= 2, f"the idle write is at {held} tokens, not the conversation's tip {tip}"
    finally:
        server.stop()

    # a fresh process reads the record back from the disk index, and the restore lands at that tip
    server = make_server(cache_dir, log2)
    server.start()
    try:
        body = complete(server, text + STEP2 + STEP3 + " One more thing.")
        text_log = read_log(log2)
        restored = [int(n) for n in RESTORED.findall(text_log)]
        assert body["timings"]["cache_n"] == held, \
            f"the restore landed at {body['timings']['cache_n']} tokens, not at the held tip {held} " \
            f"(restored: {restored}):\n{''.join(l for l in text_log.splitlines(True) if 'restored' in l)[-2000:]}"
    finally:
        server.stop()


def test_a_shutdown_writes_the_held_tip(tmp_path):
    """The state a shutdown holds is not lost: the next process finds the conversation at its tip."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    log2 = str(tmp_path / "server2.log")

    server = make_server(cache_dir, log)
    server.start()

    found = diverging_spelling(server, TEXT)
    assert found is not None, f"this vocabulary has none of {CONTROL_LOOKING} as a token"
    text, ids, _ = found

    complete(server, ids)
    last = complete(server, text + STEP2)
    tip = tip_of(last)

    assert settle(cache_dir) == {}, f"the turns wrote to the disk with --cache-tier-hold-tip:\n{read_log(log)[-3000:]}"

    server.stop()

    written = settle(cache_dir)
    assert written, "the shutdown wrote nothing: the held tip state went with the process"
    held = max(written)
    assert abs(held - tip) <= 2, f"the shutdown wrote {held} tokens, not the conversation's tip {tip}"

    server = make_server(cache_dir, log2)
    server.start()
    try:
        body = complete(server, text + STEP2 + " And then?")
        assert body["timings"]["cache_n"] == held, \
            f"the restore landed at {body['timings']['cache_n']} tokens, not at the held tip {held}"
    finally:
        server.stop()
