import os
import re
import time

import pytest
from utils import *

# [ckpt-tier] a live conversation keeps only its newest checkpoint state in the state arena, plus its pinned
# preamble rung. The older ones go to the checkpoint store the records already name their states in, and a cut below
# the newest reads the state it resumes from back on demand. On lu2 the arena held 24 states of 125 MiB (3.0-3.2 GiB
# of a 4,776 MiB mapping) for six conversations; with the tier it holds one per conversation.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 8

# the periodic line: what the arena holds now, and what the tier did so far
TIER_LINE = re.compile(
    r"\[ckpt-tier\] on: (\d+) state\(s\) resident \(([0-9.]+) MiB\), (\d+) in the store \(([0-9.]+) MiB\)")
# a state that left the arena for the store
TIERED = re.compile(
    r"\[ckpt-tier\] the checkpoint state at (\d+) tokens \(([0-9.]+) MiB\) is in the checkpoint store")
# the cut that resumed from a state the arena does not hold
READ_BACK = re.compile(
    r"restored context checkpoint \(pos_min = -?\d+, pos_max = -?\d+, n_tokens = (\d+), n_past = (\d+), "
    r"size = ([0-9.]+) MiB, read back from the checkpoint store\)")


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
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 64
    sp.log_path = log
    # the [mem] tick carries the [ckpt-tier] line, a minute apart by default
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "1000"}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 8) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def three_turns(cache_dir: str, log: str, **kw) -> tuple[list[dict], str]:
    """a conversation of two turns in one process, then the prompt a client sends when it rewrites the tail of the
    last reply - which is what makes the cut land below the newest checkpoint - and one more turn after it, so the
    periodic line is written once the older states have left the arena"""
    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        out = []
        got = complete(server, PROMPT)
        out.append(got)
        r1 = got["content"]
        time.sleep(1.2)   # the tier write lands on its own thread, the loop applies it, the pass gives the slab back
        got = complete(server, PROMPT + r1 + " And then the fox said: ")
        out.append(got)
        r2 = got["content"]
        time.sleep(1.2)
        prompt = PROMPT + r1 + r2[:-20] + " So the fox went home. "
        got = complete(server, prompt)
        out.append(got)
        time.sleep(1.2)
        out.append(complete(server, prompt + got["content"] + " The end."))
        time.sleep(1.2)
    finally:
        server.stop()
    return out, open(log).read()


@pytest.fixture(scope="function")
def tiered(tmp_path):
    """the three-turn conversation with the tier on: its log and its answers"""
    cache = str(tmp_path / "on")
    os.makedirs(cache)
    out, text = three_turns(cache, str(tmp_path / "on.log"))
    return out, text


def test_a_tiered_state_leaves_the_arena_and_the_store_holds_it(tmp_path, tiered):
    """The precondition of the whole flag: the older checkpoint states are in the store, not in the arena."""
    _, text = tiered
    tiered_states = TIERED.findall(text)
    assert tiered_states, (
        "no checkpoint state left the arena for the store: "
        f"{[l for l in text.splitlines() if 'ckpt-tier' in l or 'checkpoint' in l][-8:]}")

    lines = TIER_LINE.findall(text)
    assert lines, f"no [ckpt-tier] line in the log: {[l for l in text.splitlines() if '[mem]' in l][-3:]}"
    # a line written after the pass that let the older states go: one state per live conversation stays resident,
    # two when a preamble rung is pinned as well
    kept = [(int(r), int(s)) for r, _, s, _ in lines]
    assert any(s >= 1 and r <= 2 for r, s in kept), (
        f"the periodic line never shows the arena holding one state and the store the rest: {lines}")


def test_a_cut_below_the_newest_reads_its_state_back(tmp_path, tiered):
    """The rewritten tail lands below the newest checkpoint, which stays resident; the one the cut resumes from is in
    the store and has to be read back."""
    _, text = tiered
    read_back = READ_BACK.findall(text)
    assert read_back, (
        "the cut below the newest checkpoint restored no state from the store: "
        f"{[l for l in text.splitlines() if 'restored context checkpoint' in l or 'ckpt-tier' in l][-8:]}")
    n_tokens, n_past, size = int(read_back[-1][0]), int(read_back[-1][1]), float(read_back[-1][2])
    assert n_past > 0 and n_past <= n_tokens, f"the read-back restore resumed at n_past {n_past} of {n_tokens} tokens"
    assert size > 0.0, f"the read-back state is {size} MiB"


def test_the_tiered_cut_is_greedy_identical_to_the_resident_run(tmp_path, tiered):
    """The state round trip is bit-exact: the same conversation cut at the same point answers exactly as a run whose
    every state stayed in the arena, and resumes from the same depth."""
    on_out, _ = tiered
    off_cache = str(tmp_path / "off")
    os.makedirs(off_cache)
    off_out, off_text = three_turns(off_cache, str(tmp_path / "off.log"), cache_ckpt_tier=False)

    assert "read back from the checkpoint store" not in off_text, \
        "a run with the tier off read a checkpoint state back from the store"
    assert "[ckpt-tier]" not in off_text, "a run with the tier off printed a [ckpt-tier] line"

    for i, (a, b) in enumerate(zip(on_out, off_out)):
        assert a["timings"]["cache_n"] == b["timings"]["cache_n"], (
            f"turn {i}: the tiered run resumed from a different depth ({a['timings']['cache_n']} cached tokens "
            f"against {b['timings']['cache_n']})")
        assert a["content"] == b["content"], (
            f"turn {i}: the tiered run answered differently\n{on_out[i]['content']!r}\n{off_out[i]['content']!r}")


def test_the_flag_turns_the_tier_off(tmp_path):
    """--no-cache-tier-ckpt-tier is the behaviour every run had before the flag: every checkpoint state stays in the
    arena, and no state is read back."""
    cache = str(tmp_path / "off")
    os.makedirs(cache)
    _, text = three_turns(cache, str(tmp_path / "off.log"), cache_ckpt_tier=False)
    assert "[ckpt-tier]" not in text, f"the tier is off and the log has a [ckpt-tier] line: {[l for l in text.splitlines() if 'ckpt-tier' in l][-4:]}"
    assert "read back from the checkpoint store" not in text
