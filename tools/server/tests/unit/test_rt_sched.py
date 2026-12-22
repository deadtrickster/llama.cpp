import os
import threading
import time

import pytest
from utils import *

# [rt-sched] a short interactive generation beside a deep background one runs near its solo time with the flag,
# with the same tokens: exact top-k logprobs when the unscheduled path is itself batch-invariant (the control),
# within batch-composition noise otherwise

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIRS = [d for d in (os.environ.get("RT_SCHED_MODEL_DIR"),
                          os.path.normpath(os.path.join(_HERE, "..", "..", "..", "..", ".test-models")),
                          "/build/tmp/hostram-models/test-models",
                          "/build/tmp/rel38perf/testmodels") if d]

CASES = {
    # the DSV4 path production runs: per-sequence KV, a static pool
    "deepseek41": dict(file="deepseek41-moe.gguf", okv="deepseek41.context_length=int:65536",
                       unified=False, extra=["--pool-static"]),
    "qwen4exp":   dict(file="qwen4exp-moe.gguf", okv="qwen4exp.context_length=int:65536",
                       unified=False, extra=["--pool-static"]),
    "stories":    dict(file="stories15M_MOE-F16.gguf", okv="llama.context_length=int:65536",
                       unified=True, extra=[]),
}

DEEP_TOKENS = 8000
SHORT_N = 128
BG_N = 2500
CO_RUNS = 3                # the short request beside the deep one, median of these: a shared box stalls single runs
RT_ARGS = ["--rt-sched", "--rt-itl-ms", "1", "--rt-bg-share", "0.1", "--rt-deep-min", "1024"]
SHORT = "Once upon a time there was a little cat who lived by the sea. "
DEEP = "The quick brown fox jumps over the lazy dog near the river bank. " * (DEEP_TOKENS // 13)


def find_model(name: str) -> str:
    for d in MODEL_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    pytest.skip(f"test model not available: {name}")


def mk(case: dict, log: str, rt: bool) -> ServerProcess:
    sp = ServerProcess()
    sp.model_file = find_model(case["file"])
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.override_kv = case["okv"]
    sp.n_slots = 2
    sp.n_ctx = 2 * (DEEP_TOKENS + BG_N + 512)
    sp.kv_unified = case["unified"]
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.n_predict = -1
    sp.server_slots = True
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(case["extra"]) + (RT_ARGS if rt else [])
    return sp


def complete(sp: ServerProcess, prompt: str, n: int, priority: str | None = None) -> dict:
    headers = {"X-Llama-Priority": priority} if priority else None
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False,
        "ignore_eos": True, "n_probs": 5}, headers=headers, timeout=900)
    assert r.status_code == 200, r.body
    return r.body


def generating(sp: ServerProcess, n_min: int) -> bool:
    body = sp.make_request("GET", "/slots").body
    slots = body["slots"] if isinstance(body, dict) else body
    for s in slots:
        nt = s.get("next_token") or [{}]
        if s.get("is_processing") and nt[0].get("n_decoded", 0) >= n_min:
            return True
    return False


def scenario(sp: ServerProcess) -> dict:
    """the short request alone, then beside a background one that is already generating"""
    sp.start()
    try:
        solo = complete(sp, SHORT, SHORT_N)
        out: dict = {}
        th = threading.Thread(target=lambda: out.update(bg=complete(sp, DEEP, BG_N, "background")))
        th.start()
        t0 = time.time()
        while not generating(sp, 5):
            assert time.time() - t0 < 300, "the background request never started generating"
            time.sleep(0.05)
        co = [complete(sp, SHORT, SHORT_N) for _ in range(CO_RUNS)]
        bg_live = th.is_alive()
        th.join()
        metrics = sp.make_request("GET", "/metrics").body
        return dict(solo=solo, co=co, bg=out["bg"], metrics=metrics, bg_live=bg_live)
    finally:
        sp.stop()


def max_diff(a: dict, b: dict) -> float:
    """largest top-k logprob difference; a different candidate set is a failure of its own"""
    pa, pb = a["completion_probabilities"], b["completion_probabilities"]
    assert len(pa) == len(pb)
    m = 0.0
    for i, (x, y) in enumerate(zip(pa, pb)):
        ix = [t["id"] for t in x["top_logprobs"]]
        iy = [t["id"] for t in y["top_logprobs"]]
        assert ix[0] == iy[0], f"position {i}: greedy pick {ix[0]} != {iy[0]}"
        for u, v in zip(x["top_logprobs"], y["top_logprobs"]):
            if u["id"] == v["id"]:
                m = max(m, abs(u["logprob"] - v["logprob"]))
    return m


def ms_per_token(r) -> float:
    if isinstance(r, list):
        return sorted(ms_per_token(x) for x in r)[len(r) // 2]
    return r["timings"]["predicted_per_token_ms"]


def metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[-1])
    raise KeyError(name)


@pytest.mark.parametrize("name", list(CASES))
def test_interactive_runs_near_solo_beside_a_deep_background_with_the_same_tokens(tmp_path, name):
    case = CASES[name]
    off = scenario(mk(case, str(tmp_path / "off.log"), rt=False))
    on = scenario(mk(case, str(tmp_path / "on.log"), rt=True))

    # tokens: the scheduler decides who steps, never what is sampled
    assert on["solo"]["content"] == off["solo"]["content"]
    for co in off["co"] + on["co"]:
        assert co["content"] == off["solo"]["content"]
    assert on["bg"]["content"] == off["bg"]["content"]

    # logprobs: exact where the build gives the same bits at any batch composition, noise-bounded elsewhere
    control = max(max_diff(off["solo"], co) for co in off["co"])
    d_short = max(max_diff(off["solo"], co) for co in on["co"])
    d_bg = max_diff(off["bg"], on["bg"])
    assert max_diff(off["solo"], on["solo"]) == 0.0, "the flag changed a request that ran alone"
    print(f"[{name}] logprob diff: control {control:.2e}, short {d_short:.2e}, background {d_bg:.2e}")
    if control == 0.0:
        assert d_short == 0.0
    # a build whose kernels change with the row count (llamafile sgemm) drifts ~1e-3 over a reply either way
    assert d_short <= 5e-3 and d_bg <= 5e-3

    steps = {k: metric(on["metrics"], f'llamacpp:rt_steps_total{{kind="{k}"}}') for k in ("fast", "full", "merged")}
    print(f"[{name}] steps: {steps}")
    assert off["bg_live"] and on["bg_live"], "the background finished before the short requests did"

    # step times: the premise first - the deep sequence must cost the short one something on this box
    solo, co_off, co_on = ms_per_token(off["solo"]), ms_per_token(off["co"]), ms_per_token(on["co"])
    print(f"[{name}] short ms/token: solo {solo:.2f}, beside deep {co_off:.2f} off, {co_on:.2f} on; "
          f"background {ms_per_token(off['bg']):.2f} off, {ms_per_token(on['bg']):.2f} on")
    assert co_off >= 1.5 * solo, f"no differential to schedule around: solo {solo:.2f}, co-run {co_off:.2f}"
    assert co_on <= 0.7 * co_off
    assert co_on <= 2.0 * solo

    # the split happened, and the background kept stepping: it is never starved
    assert metric(on["metrics"], 'llamacpp:rt_steps_total{kind="fast"}') > 0
    assert metric(on["metrics"], 'llamacpp:rt_steps_total{kind="full"}') > 0
    assert metric(off["metrics"], 'llamacpp:rt_steps_total{kind="fast"}') == 0
    assert metric(on["metrics"], 'llamacpp:rt_tokens_total{priority="background"}') >= BG_N - 1
    assert metric(on["metrics"], 'llamacpp:rt_tokens_total{priority="interactive"}') >= (1 + CO_RUNS) * (SHORT_N - 1)
