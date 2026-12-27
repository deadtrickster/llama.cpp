import os
import re
import subprocess
import sys

import numpy as np
import pytest
from utils import *

# LLAMA_MTP_DRAFT_HEAD_2STAGE on a DSpark draft: the head it borrows from the target runs as a screen plus a
# shortlist. The target's head is untouched, so greedy text never changes. A shortlist that covers the whole vocab
# leaves the draft logits bit-equal, so the drafts and their acceptance do not change either.

TARGET = os.environ.get("DSV4_TINY_MODEL") or "/build/tmp/hostram-models/test-models/deepseek41-moe.gguf"
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets.",
    "Once upon a time there was a little robot who wanted to learn how to paint.",
    "In 1492 the ships left the harbour at dawn,",
]
N_PREDICT = 32


def write_dspark(path: str, target: str) -> None:
    """a one-stage DSpark draft on the target's vocab, with a Markov and a confidence head and no LM head"""
    sys.path.insert(0, os.path.join(REPO, "gguf-py"))
    import gguf

    r = gguf.GGUFReader(target)
    arch = r.fields["general.architecture"].contents()
    n_embd = int(r.fields[f"{arch}.embedding_length"].contents())
    n_layer = int(r.fields[f"{arch}.block_count"].contents())
    n_vocab = len(r.fields["tokenizer.ggml.tokens"].data)

    w = gguf.GGUFWriter(path, "dflash")
    w.add_uint32("dflash.context_length", 256)
    w.add_uint32("dflash.embedding_length", n_embd)
    w.add_uint32("dflash.block_count", 1)
    w.add_uint32("dflash.feed_forward_length", 256)
    w.add_uint32("dflash.attention.head_count", 4)
    w.add_uint32("dflash.attention.head_count_kv", 2)
    w.add_float32("dflash.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_float32("dflash.rope.freq_base", 10000.0)
    w.add_uint32("dflash.block_size", 5)
    w.add_array("dflash.target_layers", [0, n_layer // 2, n_layer - 1])
    w.add_bool("dflash.sample_from_anchor", True)
    w.add_bool("dflash.has_confidence_head", True)
    for name, field in r.fields.items():
        if not name.startswith("tokenizer."):
            continue
        if field.types[0] == gguf.GGUFValueType.ARRAY:
            val = field.contents()
            if len(val) > 0:
                w.add_array(name, val)
        else:
            w.add_key_value(name, field.contents(), field.types[0])
    w.add_uint32("tokenizer.ggml.mask_token_id", n_vocab - 1)

    rng = np.random.default_rng(42)

    def t(name: str, *ne: int, scale: float = 0.05) -> None:
        w.add_tensor(name, (rng.standard_normal(tuple(reversed(ne))) * scale).astype(np.float32))

    def ones(name: str, n: int) -> None:
        w.add_tensor(name, np.ones(n, dtype=np.float32))

    head = n_embd // 4
    rank = 16
    t("fc.weight", 3 * n_embd, n_embd)
    ones("enc.output_norm.weight", n_embd)
    ones("output_norm.weight", n_embd)
    t("markov_w1.weight", rank, n_vocab, scale=0.5)
    t("markov_w2.weight", rank, n_vocab, scale=0.5)
    t("conf_proj.weight", n_embd + rank, 1)
    ones("blk.0.attn_norm.weight", n_embd)
    t("blk.0.attn_q.weight", n_embd, 4 * head)
    t("blk.0.attn_k.weight", n_embd, 2 * head)
    t("blk.0.attn_v.weight", n_embd, 2 * head)
    t("blk.0.attn_output.weight", 4 * head, n_embd)
    ones("blk.0.ffn_norm.weight", n_embd)
    t("blk.0.ffn_gate.weight", n_embd, 256)
    t("blk.0.ffn_up.weight", n_embd, 256)
    t("blk.0.ffn_down.weight", 256, n_embd)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> tuple[str, str]:
    """the target with a q8_0 head, as the two-stage head needs a quantized one, and the DSpark draft"""
    if not os.path.exists(TARGET):
        pytest.skip(f"test model not available: {TARGET}")
    quantize = os.path.join(os.path.dirname(os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")),
                            "llama-quantize")
    if not os.path.exists(quantize):
        pytest.skip(f"llama-quantize not built: {quantize}")
    d = tmp_path_factory.mktemp("models")
    target = str(d / "deepseek41-q8_0-head.gguf")
    subprocess.run([quantize, "--output-tensor-type", "q8_0", TARGET, target, "F32"], check=True, capture_output=True)
    draft = str(d / "dspark-tiny.gguf")
    write_dspark(draft, TARGET)
    return target, draft


def run(models: tuple[str, str], tmp_path, name: str, env: dict) -> tuple[list[str], int, int, str]:
    target, draft = models
    sp = ServerProcess()
    sp.model_file = target
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "deepseek41"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = N_PREDICT
    sp.model_draft = draft
    sp.extra_args = ["--spec-type", "draft-dspark", "--spec-draft-n-max", "3", "-ngld", "0"]
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **env}
    sp.start()
    out, n_draft, n_acc = [], 0, 0
    try:
        for p in PROMPTS:
            res = sp.make_request("POST", "/completion", data={"prompt": p, "n_predict": N_PREDICT, "temperature": 0.0,
                                                               "cache_prompt": False})
            assert res.status_code == 200, res.body
            out.append(res.body["content"])
            n_draft += res.body["timings"].get("draft_n", 0)
            n_acc += res.body["timings"].get("draft_n_accepted", 0)
    finally:
        sp.stop()
    with open(sp.log_path, errors="replace") as f:
        return out, n_draft, n_acc, f.read()


# 16 groups of 8 rows hold the whole 128-token vocab
FULL = {"LLAMA_MTP_DRAFT_HEAD_2STAGE": "q8_0", "LLAMA_LM_HEAD_2STAGE_GROUP": "8", "LLAMA_LM_HEAD_2STAGE_BLOCKS": "16"}
TIGHT = {"LLAMA_MTP_DRAFT_HEAD_2STAGE": "q2_K", "LLAMA_LM_HEAD_2STAGE_GROUP": "8", "LLAMA_LM_HEAD_2STAGE_BLOCKS": "1"}


def test_draft_head2(models, tmp_path):
    base, base_n, base_acc, base_log = run(models, tmp_path, "base", {})
    assert base_n > 0, "the DSpark draft proposed nothing"
    assert "[lm-head-2stage]" not in base_log

    _, _, _, log = run(models, tmp_path, "check", {**FULL, "LLAMA_LM_HEAD_2STAGE_CHECK": "1"})
    assert re.search(r"\[lm-head-2stage\] q8_0 screen of output\.weight", log), "the draft head did not engage"
    m = re.findall(r"\[lm-head-2stage\] check draft final: (\d+) rows, argmax outside the shortlist (\d+), "
                   r"rows with a top-\d+ logit outside (\d+) \(\d+ logits\), listed logits with other bits (\d+)", log)
    assert m, "the draft check printed no counts"
    rows, argmax_miss, topk_rows, bit_diff = (int(x) for x in m[-1])
    assert rows > 0 and argmax_miss == 0 and topk_rows == 0 and bit_diff == 0, m[-1]
    assert "check target" not in log, "the target head took the two-stage path"

    full, full_n, full_acc, _ = run(models, tmp_path, "full", FULL)
    assert full == base
    assert (full_n, full_acc) == (base_n, base_acc)

    tight, tight_n, _, log = run(models, tmp_path, "tight", TIGHT)
    assert re.search(r"\[lm-head-2stage\] q2_K screen of output\.weight", log)
    assert tight == base, "a draft head changed the target's greedy text"
    assert tight_n > 0
