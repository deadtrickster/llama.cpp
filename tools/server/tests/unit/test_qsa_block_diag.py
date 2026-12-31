import os
import random
import re

import pytest
from utils import *

# [qsa-bd] a prompt graph scores each sequence's tokens against that sequence's pools only. The compute buffer then
# holds one sequence's score, whatever the sequence count, and the picks, and the output, are the dense score's.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

SCORE = re.compile(r"\[size-dump\] indexer_score\s+LIGHTNING_INDEXER\s+x\d+\s+max\s+([0-9.]+) MiB")


def _mk(tmp_path, name: str, seqs: int, per_slot: int, env: dict, n_ctx: int = 0) -> ServerProcess:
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
    sp.n_slots = seqs
    sp.seq_max = seqs
    sp.kv_unified = True
    sp.n_ctx = n_ctx or seqs * per_slot
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.fa = "on"
    sp.temperature = 0.0
    sp.spec_type = "none"
    sp.cache_ram = 0
    # a top-k well below the depth, so the selection decides the output
    sp.override_kv = "qwen4exp.context_length=int:65536,qwen4exp.attention.indexer.top_k=int:256"
    sp.extra_args = ["--kv-unified-per-slot", str(per_slot), "--pool-static"]
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **env}
    sp.debug = True
    return sp


def _score_mib(log: str) -> float:
    m = SCORE.findall(open(log, errors="replace").read())
    assert m, "no indexer score in the size dump"
    return max(float(x) for x in m)


def test_reserve_flat_in_sequences(tmp_path):
    """two more sequences at a 16384-cell cap in the same pool: the dense reserve scores 512 rows against 4096 more
    pools per sequence. The model's recurrent state grows with the sequences too, so the indexer score is read alone"""
    mib = {}
    for seqs in (2, 4):
        sp = _mk(tmp_path, f"s{seqs}", seqs, 16384, {"LLAMA_GRAPH_SIZE_DUMP": "40"}, n_ctx=65536)
        sp.start(timeout_seconds=120)
        sp.stop()
        mib[seqs] = _score_mib(sp.log_path)
    assert mib[4] == mib[2], f"the indexer score grows with the sequences: {mib}"


POOL_K_ROWS = re.compile(r"\[size-dump\] indexer_pool_k_rows\s+GET_ROWS\s+x\d+\s+max\s+([0-9.]+) MiB")


def _pool_k_rows_mib(log: str) -> float:
    m = POOL_K_ROWS.findall(open(log, errors="replace").read())
    assert m, "no new-pool gather in the size dump"
    return max(float(x) for x in m)


def test_reserve_new_pools_bound_to_ubatch(tmp_path):
    """one ubatch re-pools at most n_ubatch/kpool + n_seqs pools, so the reserve's new-pool gather is sized by the
    ubatch and not by the pools the cache can hold: the same ubatch at a double per-slot cap gathers the same bytes"""
    mib = {}
    for per_slot in (16384, 32768):
        sp = _mk(tmp_path, f"p{per_slot}", 2, per_slot, {"LLAMA_GRAPH_SIZE_DUMP": "300"})
        sp.start(timeout_seconds=120)
        sp.stop()
        mib[per_slot] = _pool_k_rows_mib(sp.log_path)
    assert mib[16384] == mib[32768], f"the new-pool gather grows with the pool: {mib}"
    # idx_dim 128 x kpool 4 x ((512 + 2 - 1)/4 + 2 = 130) x 4 B = 0.25 MiB
    assert mib[32768] <= 1.0, f"the new-pool gather is not bounded by the ubatch: {mib}"


def _run_concurrent(sp: ServerProcess, depth: int) -> list:
    rng = random.Random(1234 + depth)
    # different lengths, so the short prompts decode while the long ones still prefill
    lens = [depth, depth * 3 // 4, depth // 2, depth // 4 + 37]
    prompts = [[rng.randrange(3, 128) for _ in range(n)] for n in lens]

    def one(i):
        return sp.make_request("POST", "/completion", data={
            "prompt": prompts[i], "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": False,
            "n_probs": 8, "id_slot": i, "ignore_eos": True}, timeout=600)

    res = parallel_function_calls([(one, (i,)) for i in range(len(prompts))])
    out = []
    for r in res:
        assert r.status_code == 200, r.body
        out.append([(c["id"], [(t["id"], t["logprob"]) for t in c["top_logprobs"]])
                    for c in r.body["completion_probabilities"]])
    return out


@pytest.mark.parametrize("depth", [2048, 8192])
def test_block_diag_same_output(tmp_path, depth):
    """four sequences, prefill mixed with decode: block-diagonal and dense scoring give the same tokens and logprobs"""
    outs = {}
    for name, on in (("dense", "0"), ("bd", "1")):
        sp = _mk(tmp_path, name, 4, depth + 512, {"LLAMA_QSA_BLOCK_DIAG": on})
        sp.start(timeout_seconds=120)
        try:
            outs[name] = _run_concurrent(sp, depth)
        finally:
            sp.stop()
        log = open(sp.log_path, errors="replace").read()
        assert ("[qsa-bd]" in log) == (on == "1"), "block-diagonal scoring did not follow LLAMA_QSA_BLOCK_DIAG"
    assert outs["bd"] == outs["dense"]


def test_block_diag_chunk_bounds_the_score(tmp_path):
    """a block-diagonal prompt scores its tokens in chunks of LLAMA_QSA_BD_CHUNK rows (default 256): the picks and
    tokens are the unchunked ones and the score of one pass is smaller by the chunking"""
    depth = 8192
    outs, mib = {}, {}
    for name, chunk in (("whole", "0"), ("chunk64", "64")):
        sp = _mk(tmp_path, name, 4, depth + 512, {"LLAMA_QSA_BD_CHUNK": chunk, "LLAMA_GRAPH_SIZE_DUMP": "300"})
        sp.start(timeout_seconds=120)
        try:
            outs[name] = _run_concurrent(sp, depth)
        finally:
            sp.stop()
        mib[name] = _score_mib(sp.log_path)
    assert outs["chunk64"] == outs["whole"]
    assert mib["chunk64"] * 4 <= mib["whole"], f"the chunked score is not bounded by the chunk: {mib}"


NV = re.compile(r"\[size-dump\] kpool_pool_nv\s+NONE\s+x(\d+)\s+max\s+([0-9.]+) MiB")


def test_block_diag_mask_inputs_are_a_visible_key_count(tmp_path):
    """the block-diagonal mask is one I32 visible-key count per row, not an F16 [n_pool_seq, rows] row mask: a prompt
    chunk's host input is a few bytes a token instead of the per-sequence pool cap (66,048 columns) over the chunk, so
    the graph's mask inputs no longer hold the 258.5 MiB the dense mask rows did"""
    sp = _mk(tmp_path, "nv", 2, 16384, {"LLAMA_GRAPH_SIZE_DUMP": "3000"}, n_ctx=65536)
    sp.start(timeout_seconds=120)
    sp.stop()
    log = open(sp.log_path, errors="replace").read()
    assert "[qsa-bd]" in log, "the block-diagonal indexer did not run"
    assert "kpool_pool_mask" not in log, "the dense F16 block-diagonal mask is still a graph input"
    m = NV.findall(log)
    assert m, "no visible-key count input in the size dump"
    for n, mib in m:
        assert int(n) >= 1 and float(mib) <= 0.01, f"the nv input is {mib} MiB: {m}"


# LLAMA_MASK_ROWLIM (default 1): the range attention masks are row-limit tensors (a few ints per row); 0 builds
# the dense F16 [n_kv, rows] rows. Both must give the same tokens and logprobs, byte for byte.
STORIES = os.environ.get("CACHE_CAP_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "stories15M_MOE-F16.gguf"))


def _greedy(sp: ServerProcess, prompt: list) -> list:
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": False,
        "n_probs": 8, "ignore_eos": True}, timeout=300)
    assert res.status_code == 200, res.body
    return [(c["id"], [(t["id"], t["logprob"]) for t in c["top_logprobs"]]) for c in res.body["completion_probabilities"]]


def test_rowlim_same_output(tmp_path):
    """LLAMA_MASK_ROWLIM=0 and 1 give the same greedy tokens and logprobs on darwin (qwen4exp kpool masks) and on a
    standard causal-attention model (llama kq_mask)"""
    if not os.path.exists(MODEL) or not os.path.exists(STORIES):
        pytest.skip("test models not available")
    rng = random.Random(4242)
    prompt_q = [rng.randrange(3, 128) for _ in range(300)]
    prompt_s = [rng.randrange(3, 128) for _ in range(200)]
    outs = {}
    for name, env in (("off", {"LLAMA_MASK_ROWLIM": "0"}), ("on", {"LLAMA_MASK_ROWLIM": "1"})):
        sp = _mk(tmp_path, f"q_{name}", 1, 1024, {**env, "LLAMA_GRAPH_SIZE_DUMP": "300"}, n_ctx=2048)
        sp.start(timeout_seconds=120)
        try:
            outs[("qwen", name)] = _greedy(sp, prompt_q)
        finally:
            sp.stop()
        log = open(sp.log_path, errors="replace").read()
        assert ("kpool_pool_lim" in log) == (name == "on"), log[-2000:]
        sp = ServerProcess()
        sp.model_file = STORIES
        sp.model_hf_repo = None
        sp.model_hf_file = None
        sp.model_alias = "stories"
        sp.offline = True
        sp.n_gpu_layer = 0
        sp.n_threads = 4
        sp.n_slots = 1
        sp.seq_max = 1
        sp.n_ctx = 1024
        sp.n_batch = 256
        sp.n_ubatch = 256
        sp.kv_unified = True
        sp.fa = "on"
        sp.temperature = 0.0
        sp.spec_type = "none"
        sp.cache_ram = 0
        sp.log_path = str(tmp_path / f"s_{name}.log")
        sp.env = {"CUDA_VISIBLE_DEVICES": "", **env, "LLAMA_GRAPH_SIZE_DUMP": "300"}
        sp.debug = True
        sp.start(timeout_seconds=120)
        try:
            outs[("llama", name)] = _greedy(sp, prompt_s)
        finally:
            sp.stop()
        log = open(sp.log_path, errors="replace").read()
        assert ("attn_inp_kq_lim" in log) == (name == "on"), log[-2000:]
    assert outs[("qwen", "on")] == outs[("qwen", "off")], "the kpool row-limit mask changed the output"
    assert outs[("llama", "on")] == outs[("llama", "off")], "the kq_mask row-limit mask changed the output"

