import os
import re
import time

import pytest
from utils import *

# [wear] a conversation the disk already holds must not be written out whole again. An evicted conversation that
# comes back, grows a little and leaves its seat once more was written as a full state every turn: on darwin-0 that
# was 58 records of one conversation growing 144k -> 250k tokens, ~8 GiB each, one per turn (354 GB/h of evict
# writes). The prefix of every one of them was already in a record, and none of the writes said so.
#
# The shape below is that one in miniature: a conversation that outgrows its seat between turns, a tier that keeps
# nothing in RAM (so every release writes), and whole-state records - the shape whose record carries no window list,
# which is what production's disk held and what leaves a seat with nothing to continue from.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 40
# a second conversation, so the first one leaves its seat instead of being decoded again in place
OTHER = "A passing remark, and the seat has to change hands."

GROUP_TOKENS = 32
TURNS = 6

# what a record or a spill wrote: its token count, the bytes behind it, and the non-row state it carries. `main` is
# the whole serialized KV for a whole-state record and the part a span cannot carry for a grouped one
RECORD = re.compile(r"L2: (?:wrote through|spilled)\s+(\d+) tokens \(([0-9.]+) MiB: main ([0-9.]+)")
RESTORED_CKPT = re.compile(r"restored (\d+) checkpoint state.*newest at (\d+) tokens")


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
    sp.n_ctx = 1024
    # the dummy is trained at 256 tokens and the server caps a seat at that, which is too short for a conversation
    # to chain several records over its own earlier ones
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    # no RAM tier: every release writes, which is the production path (a tier that refuses, or evicts, the copy)
    # without the tier's own timing deciding whether the test measures anything
    sp.cache_ram = 0
    sp.slot_save_path = cache_dir
    sp.cache_disk = -1
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = GROUP_TOKENS
    # records as production's disk holds them: one file, no window list, so a seat restored from one has nothing
    # to continue writing from
    sp.cache_record_shape = "whole"
    # a resume point below the tip, which is what makes a restore possible at all once the record is longer than
    # the request's common prefix
    sp.n_ctx_checkpoints = 4
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.cache_spill_checkpoint_mib = 1
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt: str, cache_prompt: bool = True) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": server.n_predict, "cache_prompt": cache_prompt})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def read(path: str) -> str:
    with open(path) as f:
        return f.read()


def metrics(server: ServerProcess) -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, f"/metrics failed: {res.body}"

    out = {}
    for line in res.body.splitlines():
        if line.startswith("llamacpp:cache_") and "{" in line:
            name, value = line.rsplit(" ", 1)
            label = name.split("{", 1)[1].split("=", 1)[1].strip('"}')
            out[(name.split("{", 1)[0], label)] = float(value)
    return out


def turn(server: ServerProcess, prompt: str, n: int) -> str:
    body = complete(server, prompt)
    prompt = prompt + body["content"] + f" Filler for turn {n}, the river went on and a boat passed by. "
    # the seat has to change hands, or the conversation is decoded in place and nothing is ever evicted
    complete(server, OTHER, cache_prompt=False)
    return prompt


def drive(cache_dir: str, log: str, turns: int = TURNS) -> dict:
    os.makedirs(cache_dir, exist_ok=True)

    server = make_server(cache_dir, log)
    server.start()
    prompt = PROMPT
    try:
        for n in range(turns):
            prompt = turn(server, prompt, n)

        m = metrics(server)
    finally:
        server.stop()

    text = read(log)

    return {
        "main":     m.get(("llamacpp:cache_write_bytes_total", "main"), 0.0) / (1024.0 * 1024.0),
        "rows":     m.get(("llamacpp:cache_write_bytes_total", "rows"), 0.0) / (1024.0 * 1024.0),
        "evict":    m.get(("llamacpp:cache_write_trigger_bytes_total", "evict"), 0.0) / (1024.0 * 1024.0),
        "records":  [(int(n), float(mib), float(main)) for n, mib, main in RECORD.findall(text)],
        "prompt":   prompt,
    }


def test_a_covered_conversation_is_not_written_out_whole_again(tmp_path):
    """Every turn evicts the conversation and every turn writes it: what the disk already holds is written again,
    because the state the tier is handed names no rows and the record it would continue carries no list. The whole
    state of a conversation is one write, not one per turn."""
    got = drive(str(tmp_path / "cache"), str(tmp_path / "server.log"))

    # the conversation's own records, apart from the second conversation's - which is the same state once over
    conv = [mib for n, mib, _ in got["records"] if n > 100]

    assert conv, f"the conversation was never written down at all: {got['records']}"

    # the first record of a conversation is its state; every one after it is the rows past that record plus the
    # little a span cannot carry, which is a tenth of it here. `main` counts both, so the record's own size is what
    # says whether the state was written again
    one   = max(conv)
    whole = [mib for mib in conv if mib > 0.5 * one]

    assert len(whole) == 1, (
        f"the conversation's whole state was written {len(whole)} times in {TURNS} turns, once per eviction: "
        f"{got['records']}")
    assert got["main"] < 0.5 * one * TURNS, (
        f"the tier wrote {got['main']:.2f} MiB of sequence state for a conversation whose state is {one:.2f} MiB: "
        f"each release took a copy the next eviction had to write out again")


def test_a_covered_release_still_restores_the_same_depth(tmp_path):
    """The constraint the cut is judged by: a conversation written this way still comes back. Its record carries a
    resume point, and a later request resumes at it - a shorter write must not cost the restore below the checkpoint
    the record names."""
    cache = str(tmp_path / "cache")
    got = drive(cache, str(tmp_path / "server.log"))

    log = str(tmp_path / "restart.log")
    server = make_server(cache, log)
    server.start()
    try:
        body = complete(server, got["prompt"])
    finally:
        server.stop()

    text = read(log)
    deepest = [int(m) for _, m in RESTORED_CKPT.findall(text)]

    assert body["timings"]["cache_n"] > 0, f"nothing was restored from the disk: {body['timings']}"
    assert deepest, f"the record carried no resume point:\n{text[-4000:]}"
    assert body["timings"]["cache_n"] >= max(deepest), (
        f"the restore resumed at {body['timings']['cache_n']} tokens, below the deepest state the record carries "
        f"({max(deepest)}): the write lost a resume point")
