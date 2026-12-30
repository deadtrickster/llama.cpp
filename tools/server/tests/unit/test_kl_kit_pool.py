import re

import pytest

from dspark_tiny import models  # noqa: F401 (fixture)
from utils import *

# --boot-digest under production pool shapes with a DSpark drafter attached: the server must reach serving,
# log one digest over all cases with differ 0, give the same digest over two boots, then answer.

DIGEST_ALL = re.compile(r"boot digest: all ([0-9a-f]{64}) over (\d+) windows of (\d+) cases")
DIGEST_CASE = re.compile(r"boot digest: rows \d+\+\d+\+\d+\+\d+ logits [0-9a-f]{64} repeats (\d+) differ (\d+)")
SKIP = re.compile(r"boot digest[^\n]*skip", re.I)
PROMPT = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 3

POOLS = {
    "ds-prod": ["--parallel", "4", "--parallel-max", "4", "--pool-static"],
    "per-slot-dyn": ["--kv-unified-per-slot", "512", "--parallel", "1", "--parallel-max", "4"],
    "per-slot-4": ["--kv-unified-per-slot", "256", "--parallel", "4", "--parallel-max", "4"],
}


def boot(models, tmp_path, name, pool, draft):
    target, dft = models
    sp = ServerProcess()
    sp.model_file = target
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "deepseek41"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = None
    sp.n_ctx = 1024
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 6
    sp.cache_ram = 16
    extra = list(POOLS[pool]) + ["--boot-digest", "2"]
    if draft:
        sp.model_draft = dft
        extra += ["--spec-type", "draft-dspark", "--spec-draft-n-max", "3", "-ngld", "0"]
    sp.extra_args = extra
    sp.log_path = str(tmp_path / f"{name}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.start()
    try:
        res = sp.make_request("POST", "/completion", data={"prompt": PROMPT, "n_predict": 6, "temperature": 0.0})
        assert res.status_code == 200, res.body
        content = res.body["content"]
    finally:
        sp.stop()
    with open(sp.log_path, errors="replace") as f:
        log = f.read()
    return log, content


@pytest.mark.parametrize("draft", [True, False])
@pytest.mark.parametrize("pool", list(POOLS))
def test_boot_digest_pool(models, tmp_path, pool, draft):
    alls, contents = [], []
    for i in range(2):
        log, content = boot(models, tmp_path, f"{pool}-{int(draft)}-{i}", pool, draft)
        assert "GGML_ASSERT" not in log
        m = DIGEST_ALL.search(log)
        assert m, f"no digest line; skip lines: {SKIP.findall(log)}"
        cases = DIGEST_CASE.findall(log)
        # a dynamic pool starts with one sequence, so only the one-sequence windows run at boot
        want = 16 if pool == "per-slot-dyn" else 16 + 15 + 16
        assert len(cases) == int(m.group(3)) == want
        assert all(r == "2" and d == "0" for r, d in cases)
        alls.append(m.group(1))
        contents.append(content)
    assert alls[0] == alls[1]
    assert contents[0] == contents[1]
