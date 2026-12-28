import os
import re

import pytest
from utils import *

# [spec-policy] wiring of the default-off draft policies on a CPU server with the tiny qwen4exp as its own draft:
# greedy text never moves, each flag does what its log line says, and the controller and the adapt switch act on
# low acceptance (synthetic, since a model drafting for itself accepts everything)

MODEL = os.environ.get("SPEC_POLICY_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

OVERRIDE_KV = "qwen4exp.context_length=int:4096"

PROMPTS = [
    "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick",
    "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n",
    "one two three four five six seven eight nine ten one two three four five six seven",
]


def make_server(tmp_path, tag: str, env: dict | None = None, spec_type: str | None = "draft-simple",
                extra: list | None = None) -> ServerProcess:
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
    sp.n_ctx = 2048
    sp.override_kv = OVERRIDE_KV
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 256
    sp.log_path = str(tmp_path / f"{tag}.log")
    if spec_type == "draft-simple":
        sp.model_draft = MODEL
    sp.spec_type = spec_type if spec_type else "none"
    if spec_type is not None:
        sp.spec_draft_n_max = 4
    sp.extra_args = ["--spec-draft-p-min", "0"] + (extra or []) if spec_type == "draft-simple" else (extra or [])
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_ARG_THREADS_BATCH": "4"}
    sp.env.update(env or {})
    return sp


def complete(sp: ServerProcess, prompt: str, n: int, **kw) -> dict:
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False, **kw,
    })
    assert res.status_code == 200, res.body
    return res.body


def run(sp: ServerProcess, n: int = 64, **kw) -> list[dict]:
    sp.start()
    try:
        return [complete(sp, p, n, **kw) for p in PROMPTS]
    finally:
        sp.stop()


def log_of(sp: ServerProcess) -> str:
    with open(sp.log_path, errors="replace") as f:
        return f.read()


def mean_draft(bodies: list[dict]) -> float:
    """drafted tokens per verify round: a round emits its accepted tokens plus one"""
    drafted = sum(b["timings"].get("draft_n", 0) for b in bodies)
    rounds = sum(b["timings"]["predicted_n"] - b["timings"].get("draft_n_accepted", 0) for b in bodies)
    return drafted / max(1, rounds)


@pytest.fixture(scope="module")
def plain_texts(tmp_path_factory):
    sp = make_server(tmp_path_factory.mktemp("plain"), "plain", spec_type=None)
    return [b["content"] for b in run(sp)]


@pytest.mark.parametrize("env,tag,line", [
    ({"LLAMA_SPEC_CTRL": "1"}, "ctrl", r"\[spec-ctrl\] on"),
    ({"LLAMA_SPEC_ADAPT": "4,0.5,8"}, "adapt", r"\[spec-adapt\] on: window 4"),
    ({"LLAMA_SPEC_CTRL": "1", "LLAMA_SPEC_ADAPT": "1"}, "both", r"\[spec-adapt\] on: window 32"),
])
def test_flags_keep_greedy_text(tmp_path, plain_texts, env, tag, line):
    sp = make_server(tmp_path, tag, env)
    bodies = run(sp)
    assert [b["content"] for b in bodies] == plain_texts
    assert sum(b["timings"].get("draft_n", 0) for b in bodies) > 0
    assert re.search(line, log_of(sp))


SYNTH_LOW = [0.05, 0.01, 0.001, 0.0001]


def test_adapt_goes_serial_under_low_acceptance(tmp_path):
    off = make_server(tmp_path, "synth-off", {}, extra=["--spec-synth-rates", ",".join(map(str, SYNTH_LOW))])
    on = make_server(tmp_path, "synth-adapt", {"LLAMA_SPEC_ADAPT": "4,0.5,16"},
                     extra=["--spec-synth-rates", ",".join(map(str, SYNTH_LOW))])
    b_off = run(off, n=128)
    b_on = run(on, n=128)
    assert re.search(r"\[spec-adapt\] window under 0\.50 accepted, decoding serially for 16 tokens", log_of(on))
    d_off = sum(b["timings"].get("draft_n", 0) for b in b_off)
    d_on = sum(b["timings"].get("draft_n", 0) for b in b_on)
    assert d_on < d_off / 2, (d_on, d_off)


def test_ctrl_drafts_shorter_under_low_acceptance(tmp_path):
    rates = ",".join(map(str, SYNTH_LOW))
    off = make_server(tmp_path, "ctrl-off", {}, extra=["--spec-synth-rates", rates])
    on = make_server(tmp_path, "ctrl-on", {"LLAMA_SPEC_CTRL": "1"}, extra=["--spec-synth-rates", rates])
    # a rejected round is replayed, so per-round means mix in replays: compare the drafted totals instead
    d_off = sum(b["timings"].get("draft_n", 0) for b in run(off, n=200))
    d_on = sum(b["timings"].get("draft_n", 0) for b in run(on, n=200))
    assert d_on < d_off / 2, (d_on, d_off)


# a CPU verify costs about its rows, where no draft pays: the GPU-shaped prior is pinned for these cases
GPU_PRIOR = "40,5.5,1.9,1"


def test_ctrl_keeps_full_depth_when_everything_is_accepted(tmp_path):
    on = make_server(tmp_path, "ctrl-full", {"LLAMA_SPEC_CTRL": "1", "LLAMA_SPEC_CTRL_COST": GPU_PRIOR})
    assert mean_draft(run(on, n=128)) > 3.0


def test_ctrl_measured_cpu_cost_drafts_shallower(tmp_path):
    pinned = make_server(tmp_path, "ctrl-pinned", {"LLAMA_SPEC_CTRL": "1", "LLAMA_SPEC_CTRL_COST": GPU_PRIOR})
    measured = make_server(tmp_path, "ctrl-measured", {"LLAMA_SPEC_CTRL": "1"})
    assert mean_draft(run(measured, n=128)) < mean_draft(run(pinned, n=128))


def test_copy_agree_fires_and_keeps_text(tmp_path, plain_texts):
    sp = make_server(tmp_path, "agree", {"LLAMA_SPEC_COPY_AGREE": "3"}, extra=["--spec-copy"])
    bodies = run(sp)
    assert [b["content"] for b in bodies] == plain_texts
    log = log_of(sp)
    assert "agree match 3" in log
    assert re.search(r"\[spec-copy-agree\] \d+ agreement copies so far", log), "no agreement copy was taken"


def test_copy_wide_widens_on_a_looping_reply(tmp_path):
    # the tiny model's replies loop, so a context copy finds long matches in its own reply
    base = make_server(tmp_path, "wide-plain", spec_type=None)
    base.start()
    try:
        ref = complete(base, PROMPTS[1], 400)["content"]
    finally:
        base.stop()

    narrow = make_server(tmp_path, "wide-off", {}, spec_type=None, extra=["--spec-copy", "--spec-copy-prompt"])
    wide = make_server(tmp_path, "wide-on", {"LLAMA_SPEC_COPY_WIDE": "127", "LLAMA_SPEC_CTRL_COST": "56,1.5,1.9,1"},
                       spec_type=None, extra=["--spec-copy", "--spec-copy-prompt", "--spec-copy-n-max", "128"])
    out = {}
    for tag, sp in (("narrow", narrow), ("wide", wide)):
        sp.start()
        try:
            out[tag] = complete(sp, PROMPTS[1], 400)
        finally:
            sp.stop()
    assert out["narrow"]["content"] == ref
    assert out["wide"]["content"] == ref
    assert re.search(r"\[spec-copy-wide\] copy verify widened to \d+ tokens", log_of(wide))
    assert mean_draft([out["wide"]]) > mean_draft([out["narrow"]]), (mean_draft([out["wide"]]), mean_draft([out["narrow"]]))


def test_copy_resume_keeps_text_and_resumes(tmp_path):
    # [spec-copy-resume] the looping reply again: after a kept context copy a short match near where it left off is
    # copied too. Greedy text must not move, and the gate must fire
    base = make_server(tmp_path, "resume-plain", spec_type=None)
    base.start()
    try:
        ref = complete(base, PROMPTS[1], 400)["content"]
    finally:
        base.stop()

    out = {}
    servers = {}
    for tag, env in (("off", {}), ("on", {"LLAMA_SPEC_COPY_RESUME": "5"})):
        sp = make_server(tmp_path, f"resume-{tag}", env, spec_type=None, extra=["--spec-copy", "--spec-copy-prompt"])
        servers[tag] = sp
        sp.start()
        try:
            out[tag] = complete(sp, PROMPTS[1], 400)
        finally:
            sp.stop()
    assert out["off"]["content"] == ref
    assert out["on"]["content"] == ref
    assert "[spec-copy-resume]" not in log_of(servers["off"])
    assert re.search(r"\[spec-copy-resume\] \d+ resumed copies so far", log_of(servers["on"])), "no copy was resumed"
    assert out["on"]["timings"].get("draft_n", 0) >= out["off"]["timings"].get("draft_n", 0)
