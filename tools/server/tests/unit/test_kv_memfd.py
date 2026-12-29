import os

import pytest
from utils import *

# [kv-memfd] LLAMA_KV_MEMFD=1 puts the KV memory in a memfd mapping wrapped as the device's own buffer, so another
# process can hold it across a server crash. The answer must not change: same tokens, same probabilities.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "


def run(tmp_path, memfd: bool, env: dict | None = None) -> tuple[list, str]:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 2
    sp.n_ctx = 2048
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.temperature = 0.0
    sp.kv_unified = True
    # a memfd pool is mapped whole at start and cannot grow: both arms run the static pool
    sp.extra_args = ["--pool-static"]
    sp.debug = True   # the buffer sizes are logged at info
    sp.log_path = str(tmp_path / f"server-{int(memfd)}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **({"LLAMA_KV_MEMFD": "1"} if memfd else {}), **(env or {})}
    sp.start()
    try:
        out = []
        for prompt in ("Q. " + FOX * 12, "Q. " + FOX * 12 + "And then?", "Another one. " + FOX * 4):
            res = sp.make_request("POST", "/completion", data={
                "prompt": prompt, "n_predict": 24, "cache_prompt": True, "n_probs": 5})
            assert res.status_code == 200, res.body
            out.append((res.body["content"], res.body["completion_probabilities"]))
        # the mappings the KV memory lives in, as the kernel names them
        with open(f"/proc/{sp.process.pid}/maps") as f:
            maps = f.read()
    finally:
        sp.stop()
    return out, maps


def test_kv_in_a_memfd_answers_byte_identically(tmp_path):
    off, _ = run(tmp_path, False)
    on, maps = run(tmp_path, True)
    assert "memfd:kv cache" in maps, "precondition: the KV memory was not put in a memfd"
    assert on == off
    # the mapping holds the buffer and nothing more: views must not be counted again
    import re
    with open(tmp_path / "server-0.log") as f:
        # the zero-sized lines are the dry run that sizes the compute graph
        normal = [float(x) for x in re.findall(r"CPU (?:KV|RS) buffer size =\s*([\d.]+) MiB", f.read()) if float(x) > 0]
    with open(tmp_path / "server-1.log") as f:
        mapped = [float(x) for x in re.findall(r"([\d.]+) MiB of \S+ in memfd", f.read())]
    assert normal and len(mapped) == len(normal)
    assert sum(mapped) <= sum(normal) + 0.01 * len(normal), (mapped, normal)


def test_a_memfd_that_would_eat_the_margin_falls_back(tmp_path):
    # pinned pages cannot be reclaimed: a mapping that leaves less than the margin is refused before it is populated
    off, _ = run(tmp_path, False)
    on, maps = run(tmp_path, True, {"LLAMA_KV_MEMFD_MARGIN_MIB": str(1 << 30)})
    assert "memfd:kv cache" not in maps
    with open(tmp_path / "server-1.log") as f:
        log = f.read()
    assert "would leave less than the margin" in log and "LLAMA_KV_MEMFD could not wrap a memfd" in log
    assert on == off
