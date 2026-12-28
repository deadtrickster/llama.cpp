import os
import re
import time

import pytest
from utils import *

# [spill-cost] a refused write costs nothing on later passes. A finished first-touch conversation sits resident
# with its idle walk pending, and the retention gate refuses every write of it. The walk is asked again on every
# pass of the loop; before the refusal was found it sized the conversation's windows - two walks over every cell
# of the pool - so one decoding seat paid for each idle conversation at every step.
#
# The stage-cap line is the count: with LLAMA_SERVER_L2_WT_CHUNK_WINDOWS=4 and a 1 MiB stage cap each sizing of
# the walk logs "write-through walks N of 4 window(s) this pass" before the gates are asked.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CELLS = 262144
STAGED = re.compile(r"write-through walks \d+ of \d+ window\(s\) this pass")
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau".split()


def make_server(cache_dir: str, log: str, spill_cost: bool) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.seq_max = 4
    sp.n_ctx = CELLS
    sp.override_kv = f"qwen4exp.context_length=int:{CELLS}"
    sp.pool_static = True
    sp.kv_unified = True
    sp.n_batch = 2048
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.spec_type = "none"
    sp.cache_ram = 2048
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 4096
    sp.cache_group_tokens = 256
    sp.cache_wt_tokens = 0
    sp.cache_wt_stage_mib = 1
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_L2_WT_CHUNK_WINDOWS": "4"}
    if spill_cost:
        sp.env["LLAMA_SERVER_SPILL_COST"] = "1"
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int, cache_prompt: bool = True) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": cache_prompt, "ignore_eos": True}, timeout=600)
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def run(tmp_path, spill_cost: bool) -> tuple[list[float], int, str]:
    d = tmp_path / ("on" if spill_cost else "off")
    os.makedirs(d / "cache")
    log = str(d / "server.log")
    sp = make_server(str(d / "cache"), log, spill_cost)
    sp.start(timeout_seconds=300)
    try:
        for i in range(3):
            text = f"Conversation {i}. " + " ".join(WORDS[(j * (i + 3)) % len(WORDS)] + str(j % 97) for j in range(3000))
            assert complete(sp, text, 4)["tokens_evaluated"] > 4000
        time.sleep(3.0)
        with open(log, errors="replace") as f:
            before = len(STAGED.findall(f.read()))
        steps = []
        for k in range(2):
            text = f"Decode run {k}. " + " ".join(WORDS[(j * 7 + k) % len(WORDS)] for j in range(400))
            steps.append(complete(sp, text, 256, cache_prompt=False)["timings"]["predicted_per_token_ms"])
    finally:
        sp.stop()
    with open(log, errors="replace") as f:
        text = f.read()
    return steps, len(STAGED.findall(text)) - before, text


def test_a_refused_idle_walk_is_not_sized_again_while_a_seat_decodes(tmp_path):
    steps_off, sized_off, _ = run(tmp_path, False)
    steps_on, sized_on, text = run(tmp_path, True)
    print(f"step ms off {steps_off} on {steps_on}; walks sized during decode off {sized_off} on {sized_on}")

    assert "not written (retention below the offload threshold)" in text, \
        "precondition: the retention gate never refused the idle conversations' writes"
    assert "keeps its cells: its walk has" in text, "precondition: no idle conversation was left with a walk pending"
    # 512 decode passes with three refused walks pending: each sizing before the gates is one line
    assert sized_on <= 6, f"a refused walk was sized again on {sized_on} passes while a seat decoded"
    assert min(steps_on) < 1.5 * min(steps_off), \
        f"a decode step with refused walks pending costs {min(steps_on):.3f} ms against {min(steps_off):.3f} ms"
