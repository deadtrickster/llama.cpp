import os
import subprocess
import sys

import numpy as np
import pytest

# A tiny DSpark draft over the tiny DeepSeek V4.1 target: one plain stage, Markov and confidence heads, the target's
# LM head and embeddings borrowed. Random weights, so it drafts but is rarely accepted.

TARGET = os.environ.get("DSV4_TINY_MODEL") or "/build/tmp/hostram-models/test-models/deepseek41-moe.gguf"
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))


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
