import os
import re
import time

import pytest
from utils import *

# A hybrid model resumes a seat only at a checkpoint at or below where the new prompt diverges. The seat marks the
# state at the start of the last user turn for exactly the resend that re-renders that turn; with --ctx-checkpoints 4
# the cap erased it a moment later for the near-tip states taken after it, and a divergence a few tokens below the
# tip fell back to a checkpoint thousands of tokens deep (production: 106,645 tokens, then 127,085 re-prefilled).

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

    text = open(log, errors="replace").read()
    kept = [int(m) for m in KEPT.findall(text)]
    assert kept, "precondition: the seat marked no checkpoint at the start of the last user turn"
    turn_at = kept[0]
    assert out["timings"]["cache_n"] >= turn_at, \
        f"the resend resumed at {out['timings']['cache_n']}, below the last user turn's start {turn_at}"


def test_a_resend_waits_for_its_own_sequence_when_its_save_is_refused(tmp_path):
    """The resend diverges inside the last user turn, so the seat's state past that point is saved before it is cut.
    The save is over the stage cap ("not now"): the task waits while the sequence is written in pieces. When it is
    asked again it must take its own sequence back and resume at the turn's start, not a free id and a re-prefill
    (production lu2 06:39: the free id restored another conversation's record at the shared 31,698-token preamble)"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    server = make_server(log)
    server.slot_save_path = cache_dir
    server.cache_tier_disk_mib = 256
    server.cache_ram = 0
    server.cache_wt_tokens = 0
    server.cache_group_tokens = 32
    server.cache_wt_stage_mib = 1
    server.kv_unified = True
    server.extra_args = ["--cache-tier-write-at-reply-end", "off"]
    server.start()
    try:
        history = [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": "First. " + FOX * 30},
                   {"role": "assistant", "content": "Noted."},
                   {"role": "user", "content": "Second. " + FOX * 30},
                   {"role": "assistant", "content": "Noted again."}]
        last = "Third. " + FOX * 6 + "\nA trailing line the client drops on the resend."
        chat(server, history + [{"role": "user", "content": last}])
        out = chat(server, history + [{"role": "user", "content": last.rsplit("\n", 1)[0] + " Go on."}])
    finally:
        server.stop()

    text = open(log, errors="replace").read()
    kept = [int(m) for m in KEPT.findall(text)]
    assert kept, "precondition: the seat marked no checkpoint at the start of the last user turn"
    assert out["timings"]["cache_n"] >= kept[0], \
        f"the resend resumed at {out['timings']['cache_n']}, below the last user turn's start {kept[0]}"


def test_an_identical_resend_resumes_from_the_record_after_a_restart(tmp_path):
    """A conversation's records are written with the checkpoint interval closed, so the second one carries no state
    of its own. After a restart the same prompt is sent again: the record holds a recurrent state only at its tip,
    which a request ending there cannot resume from. Every record keeps one state below its tip, so the resend
    resumes there and computes only the tokens above it (production: a 31,379-token resend prefilled from 0)"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    def server(log: str) -> ServerProcess:
        sp = make_server(log)
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = 256
        sp.cache_wt_tokens = 32
        sp.cache_group_tokens = 32
        # production's record flags: tip records at each reply end, states taken only every N tokens
        sp.extra_args = ["--cache-tier-ckpt-tokens", "100000", "--no-cache-tier-ckpt-interval-names",
                         "--cache-tier-tip-records"]
        return sp

    first = "Q. " + FOX * 20
    second = first + " Then the fox ran into the woods and found a small stream full of fish. " * 3

    sp = server(str(tmp_path / "seed.log"))
    sp.start()
    try:
        for p in (first, second):
            res = sp.make_request("POST", "/completion", data={"prompt": p, "n_predict": 0, "cache_prompt": True})
            assert res.status_code == 200, res.body
        time.sleep(1)   # the records land
        sp.process.kill()
        sp.process.wait()
    finally:
        sp.stop()

    sp = server(str(tmp_path / "again.log"))
    sp.start()
    try:
        res = sp.make_request("POST", "/completion", data={"prompt": second, "n_predict": 4, "cache_prompt": True})
        assert res.status_code == 200, res.body
        n_prompt = res.body["timings"]["prompt_n"] + res.body["timings"]["cache_n"]
        cached = res.body["timings"]["cache_n"]
    finally:
        sp.stop()

    text = open(str(tmp_path / "again.log"), errors="replace").read()
    assert "no position below the tip to resume at" not in text, "the record was refused for having no state below its tip"
    assert cached >= n_prompt - 64, f"the resend computed {n_prompt - cached} of {n_prompt} tokens"
