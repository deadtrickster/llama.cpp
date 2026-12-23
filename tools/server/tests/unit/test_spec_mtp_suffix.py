import glob
import os

import pytest
from utils import *

# LLAMA_SPEC_MTP_SUFFIX extends a confident drafter chain whose tail re-enters the context with the text that
# followed it there. The verify decides every token, so greedy output must not change. The small test model's MTP
# head rarely gets three tokens right, so the extension is shown on a draft model that is the target itself.

# the small test model repeats this sentence: its tail re-enters the context every few tokens
PROMPT = ("<|im_start|>user\nRepeat: the cat sat on the mat. the cat sat on the mat.<|im_end|>\n<|im_start|>assistant\n"
          "the cat sat on the mat. the cat")


def run(on: bool, log_path: str, draft: str) -> dict:
    sp = ServerPreset.small_test()
    sp.n_ctx = 1024
    sp.temperature = 0.0
    sp.no_mmproj = True
    if draft == "mtp":
        sp.spec_type = "draft-mtp"
    else:
        sp.spec_type = "draft-simple"
        sp.model_draft = model_path()
    sp.spec_draft_n_max = 3
    sp.extra_args = ["--spec-copy"]
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SPEC_MTP_SUFFIX": "1" if on else "0", "LLAMA_SPEC_MTP_SUFFIX_JOINT": "0"}
    sp.start()
    try:
        res = sp.make_request("POST", "/completion", data={"prompt": PROMPT, "n_predict": 96, "temperature": 0.0,
                                                           "top_k": 1, "return_tokens": True})
        assert res.status_code == 200, res.body
        return res.body
    finally:
        sp.stop()


def model_path() -> str:
    hits = glob.glob(os.path.join(os.environ.get("LLAMA_CACHE", "tmp"), "models--ggml-org-dev--small-test",
                                  "snapshots", "*", "small-test-f16.gguf"))
    assert hits, "small-test-f16.gguf not in LLAMA_CACHE"
    return hits[0]


def test_mtp_suffix_same_tokens_mtp(tmp_path):
    off = run(False, str(tmp_path / "off.log"), "mtp")
    on = run(True, str(tmp_path / "on.log"), "mtp")
    assert on["tokens"] == off["tokens"]
    assert off["timings"]["draft_n"] > 0, "MTP never drafted: the test proves nothing"


def test_mtp_suffix_same_tokens(tmp_path):
    off = run(False, str(tmp_path / "off.log"), "self")
    on = run(True, str(tmp_path / "on.log"), "self")
    assert on["tokens"] == off["tokens"]
    assert off["timings"]["draft_n"] > 0, "the draft model never drafted: the test proves nothing"
    log = open(tmp_path / "on.log").read()
    assert "[mtp-suffix]" in log, "no chain was extended"
    assert "[mtp-suffix]" not in open(tmp_path / "off.log").read()
    # the extension drafts more and, on text that repeats, takes fewer verify rounds
    assert on["timings"]["draft_n"] > off["timings"]["draft_n"]
    steps_on = on["timings"]["predicted_n"] - on["timings"]["draft_n_accepted"]
    steps_off = off["timings"]["predicted_n"] - off["timings"]["draft_n_accepted"]
    print(f"steps off {steps_off} on {steps_on}; on {on['timings']}; off {off['timings']}")
    assert steps_on <= steps_off
