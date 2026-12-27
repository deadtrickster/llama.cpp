import re

import pytest

from dspark_tiny import models  # noqa: F401 (fixture)
from utils import *

# LLAMA_DSPARK_DRAFT_DTOH: the DSpark graph packs each draft row's confidence and top-10 ids and logits into one
# h_nextn copy, in place of the backend top-k sampler's per-row reads. The drafts, their probabilities and the
# confidence cut must come out exactly as before.

PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets.",
    "Once upon a time there was a little robot who wanted to learn how to paint.",
    "In 1492 the ships left the harbour at dawn,",
]
N_PREDICT = 32
CAND = re.compile(r"draft candidate +\d+, pos +\d+: +-?\d+ \( *[-0-9.]+\)")


def run(models: tuple[str, str], tmp_path, name: str, env: dict, p_min: float) -> tuple[list[str], int, list[str], str]:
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
    sp.debug = True
    sp.extra_args = ["--spec-type", "draft-dspark", "--spec-draft-n-max", "3", "--spec-draft-p-min", str(p_min),
                     "-ngld", "0"]
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **env}
    sp.start()
    out, n_draft = [], 0
    try:
        for p in PROMPTS:
            res = sp.make_request("POST", "/completion", data={"prompt": p, "n_predict": N_PREDICT, "temperature": 0.0,
                                                               "cache_prompt": False})
            assert res.status_code == 200, res.body
            out.append(res.body["content"])
            n_draft += res.body["timings"].get("draft_n", 0)
    finally:
        sp.stop()
    with open(sp.log_path, errors="replace") as f:
        log = f.read()
    return out, n_draft, CAND.findall(log), log


@pytest.mark.parametrize("p_min", [0.0, 0.5])
def test_draft_dtoh_same_drafts(models, tmp_path, p_min):
    base, base_n, base_cand, base_log = run(models, tmp_path, f"base-{p_min}", {}, p_min)
    assert base_n > 0 and base_cand, "the DSpark draft proposed nothing"
    assert "LLAMA_DSPARK_DRAFT_DTOH" not in base_log

    packed, packed_n, packed_cand, log = run(models, tmp_path, f"dtoh-{p_min}", {"LLAMA_DSPARK_DRAFT_DTOH": "1"}, p_min)
    assert "draft results in one h_nextn copy" in log
    assert packed == base
    assert packed_n == base_n
    assert packed_cand == base_cand
