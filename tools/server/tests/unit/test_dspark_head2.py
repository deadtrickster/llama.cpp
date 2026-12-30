import re

from dspark_tiny import models  # noqa: F401 (fixture)
from utils import *

# LLAMA_MTP_DRAFT_HEAD_2STAGE on a DSpark draft: the head it borrows from the target runs as a screen plus a
# shortlist. The target's head is untouched, so greedy text never changes. A shortlist that covers the whole vocab
# leaves the draft logits bit-equal, so the drafts and their acceptance do not change either.

PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets.",
    "Once upon a time there was a little robot who wanted to learn how to paint.",
    "In 1492 the ships left the harbour at dawn,",
]
N_PREDICT = 32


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
