import os
import re

import pytest
from utils import *

# [checkpoint-gap] A conversation that is ONE long user turn, re-sent whole on every turn by an agent. Every
# checkpoint a turn takes near its own tip is another task's state on the next turn, and the exponential thinning in
# create_checkpoint() keeps a state only if it sits at least twice as far from the tip as the last one kept: on a
# 100k-token conversation that leaves about four, and a divergence that lands between two of them resumes from
# whatever survives below it. On darwin (task 13876) that was 53254 under a divergence at 98513 - 45,259 tokens of
# state thrown away, and 55,841 tokens prefilled again in 49 s.
#
# --checkpoint-max-gap N (default 0 = thinning alone) keeps a state the doubling rule would drop whenever the gap to
# the last kept one would otherwise exceed N, so the distance a divergence can fall back is bounded by N.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models",
                 "qwen4exp-moe.gguf"))

STEP = 512           # --checkpoint-min-step, so a resume point exists every 512 tokens of a fresh prefill
N_CTX = 16384
HEAD = 300           # filler copies before the rewrite: ~4.8k tokens
TAIL = 500           # ~8k tokens after it
FILLER = "The quick brown fox jumps over the lazy dog while the river runs past the old mill. "

RESUME = re.compile(r"restored context checkpoint \(pos_min = -?\d+, pos_max = -?\d+, "
                    r"n_tokens = (\d+), n_past = (\d+)")
DIVERGE = re.compile(r"prompt diverges from the cached one at (\d+) of (\d+) tokens")


def make_server(cache_dir: str, log: str, gap) -> ServerProcess:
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
    sp.n_ctx = N_CTX
    sp.override_kv = "qwen4exp.context_length=int:32768"
    sp.n_batch = 1024
    sp.n_ubatch = 1024
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.seed = 42
    sp.cache_ram = 128
    sp.cache_disk = 512
    sp.slot_save_path = cache_dir
    sp.cache_group_tokens = STEP
    sp.cache_wt_tokens = 0
    sp.cache_record_at_tip = True
    sp.cache_ckpt_tokens = STEP
    sp.checkpoint_min_step = STEP
    sp.n_ctx_checkpoints = 16
    sp.checkpoint_max_gap = gap
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_ARG_THREADS": "4"}
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
        "temperature": 0.0,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def arm(tmp_path, gap):
    """drive four turns of one long user turn, then rewrite its older half and see where the seat resumes"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, gap)
    server.start()
    try:
        head = FILLER * HEAD
        tail = FILLER * TAIL
        text = head + tail
        for i in range(4):
            complete(server, text + " line %d.\n" % i, n_predict=4)

        # the divergence: the older text rewritten at the head/tail boundary
        changed = head + " CHANGED.\n" + tail + " line 4.\n"
        r = complete(server, changed, n_predict=4)
        with open(log) as f:
            log_text = f.read()
        resume = RESUME.findall(log_text)
        div = DIVERGE.findall(log_text)
        t = r["timings"]
        return {
            "prompt_n": t["prompt_n"],
            "cache_n": t["cache_n"],
            "diverged_at": int(div[-1][0]) if div else None,
            "resumed_at": int(resume[-1][1]) if resume else None,
            "log": log_text,
        }
    finally:
        server.stop()


def test_a_keep_gap_bounds_how_far_a_deep_divergence_falls_back(tmp_path):
    """With --checkpoint-max-gap the seat resumes within the gap of the divergence; without it, the doubling rule has
    left nothing there and the seat goes back thousands of tokens."""
    off = arm(tmp_path / "off", None)
    on = arm(tmp_path / "on", STEP)

    assert on["diverged_at"] is not None and on["resumed_at"] is not None, \
        f"the turn neither diverged nor resumed from a checkpoint:\n{on['log'][-2500:]}"
    assert off["resumed_at"] is not None, f"the off arm did not resume at all:\n{off['log'][-2500:]}"

    fell_back = on["diverged_at"] - on["resumed_at"]
    assert fell_back <= STEP, \
        f"with a {STEP}-token keep gap the seat fell {fell_back} tokens behind the divergence at " \
        f"{on['diverged_at']} (resumed at {on['resumed_at']})\n{on['log'][-2500:]}"

    # and the gap is what did it: with the doubling rule alone the same divergence goes much further back
    fell_back_off = off["diverged_at"] - off["resumed_at"]
    assert fell_back_off > 2 * STEP, \
        f"the keep gap made no difference: {fell_back_off} tokens without it, {fell_back} with it"
