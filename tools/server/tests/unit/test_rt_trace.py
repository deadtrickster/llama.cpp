import json
import os
import subprocess
import sys
import threading
import time

import pytest
from utils import *

# [rt-trace] LLAMA_RT_TRACE writes numbers only: a record per step for every live sequence, lifecycle records per
# request, and nothing of the prompt or the reply

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIRS = [d for d in (os.environ.get("RT_SCHED_MODEL_DIR"),
                          os.path.normpath(os.path.join(_HERE, "..", "..", "..", "..", ".test-models")),
                          "/build/tmp/hostram-models/test-models",
                          "/build/tmp/rel38perf/testmodels") if d]
SUMMARY = os.path.normpath(os.path.join(_HERE, "..", "..", "bench", "rt_trace_summary.py"))

DEEP = "The quick brown fox jumps over the lazy dog near the river bank. " * 300
SHORT = ["Once upon a time there was a little cat who lived by the sea. ",
         "A tall green giraffe walked slowly across the dusty plain at noon. "]
SALT = "test-salt"


def find_model(name: str) -> str:
    for d in MODEL_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    pytest.skip(f"test model not available: {name}")


def mk(tmp_path, trace: str | None, draft: bool) -> ServerProcess:
    sp = ServerProcess()
    sp.model_file = find_model("stories15M_MOE-F16.gguf")
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.override_kv = "llama.context_length=int:65536"
    sp.n_slots = 3
    sp.n_ctx = 3 * 8192
    sp.kv_unified = True
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.n_predict = -1
    sp.server_slots = True
    sp.log_path = str(tmp_path / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if trace:
        sp.env.update({"LLAMA_RT_TRACE": trace, "LLAMA_RT_TRACE_SALT": SALT})
    if draft:
        sp.model_draft = sp.model_file
    sp.extra_args = ["--rt-sched", "--rt-itl-ms", "1", "--rt-deep-min", "1024"]
    if draft:
        sp.extra_args += ["--spec-type", "draft-simple"]
    return sp


def complete(sp, prompt, n, headers=None):
    r = sp.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "temperature": 0.0,
                                                     "cache_prompt": False, "ignore_eos": True},
                        headers=headers, timeout=600)
    assert r.status_code == 200, r.body
    return r.body


def scenario(sp) -> list:
    """a deep background request, and two short interactive ones while it generates"""
    sp.start()
    try:
        out = {}
        th = threading.Thread(target=lambda: out.update(bg=complete(
            sp, DEEP, 600, {"X-Llama-Priority": "background", "X-Session-Id": "session-deep"})))
        th.start()
        t0 = time.time()
        while True:
            body = sp.make_request("GET", "/slots").body
            slots = body["slots"] if isinstance(body, dict) else body
            if any(s.get("is_processing") and (s.get("next_token") or [{}])[0].get("n_decoded", 0) > 5 for s in slots):
                break
            assert time.time() - t0 < 300, "the background request never started generating"
            time.sleep(0.05)
        replies = []
        ths = [threading.Thread(target=lambda p=p, i=i: replies.append(complete(
            sp, p, 64, {"X-Session-Id": f"session-short-{i}"}))) for i, p in enumerate(SHORT)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        th.join()
        return [out["bg"]] + replies
    finally:
        sp.stop()


@pytest.mark.parametrize("draft", [False, True])
def test_trace_records_every_sequence_and_no_text(tmp_path, draft):
    prefix = str(tmp_path / "trace")
    replies = scenario(mk(tmp_path, prefix, draft))
    path = prefix + ".jsonl"
    raw = open(path).read()

    # numbers only: no prompt, no reply, no raw session id, no token ids
    for text in [DEEP[:40]] + SHORT + [r["content"][:24] for r in replies if len(r["content"]) >= 24]:
        assert text.strip()[:24] not in raw
    assert "session-deep" not in raw and "session-short" not in raw
    recs = [json.loads(l) for l in raw.splitlines()]
    for r in recs:
        assert not ({"tokens", "token", "prompt", "content", "ids"} & set(r))
        for s in r.get("s", []):
            assert set(s) <= {"id", "tk", "c", "st", "d", "rem", "n", "dp", "da", "e", "cr", "ag", "so", "x", "key"}

    hdr = recs[0]
    assert hdr["r"] == "hdr" and hdr["host"] and hdr["build"] and hdr["seats"] == 3 and hdr["salted"]
    steps = [r for r in recs if r["r"] == "s"]
    reqs = [r for r in recs if r["r"] == "rq"]
    assert len(steps) > 100

    # every request has a start, a first token and an end, and a step record that carried it
    tasks = {r["tk"] for r in reqs if r["ev"] == "end"}
    assert len(tasks) == 3
    for tk in tasks:
        evs = [r["ev"] for r in reqs if r["tk"] == tk]
        assert evs.count("start") >= 1 and evs.count("ft") == 1 and evs.count("end") == 1
        assert any(s["tk"] == tk and s["n"] > 0 for r in steps for s in r["s"])
    keys = {r.get("key") for r in reqs}
    assert None not in keys and len(keys) == 3, keys
    ends = {r["c"]: r for r in reqs if r["ev"] == "end"}
    assert ends[1]["g"] == 600 and ends[1]["p"] > 3000 and ends[1]["ttft"] > 0
    assert ends[0]["g"] == 64 and ends[0]["tps"] > 0

    # step accounting: rows add up to the batch, emissions to the generations
    for r in steps:
        assert sum(s["n"] for s in r["s"]) == r["n"]
        assert r["ms"] >= sum(v["dec"] for v in r["v"])
    emitted = {}
    for r in steps:
        for s in r["s"]:
            emitted[s["tk"]] = emitted.get(s["tk"], 0) + s["e"]
    for r in reqs:
        if r["ev"] == "end":
            assert emitted[r["tk"]] == r["g"], (r, emitted[r["tk"]])

    # the deep background sat out fast steps while the short ones decoded
    assert any(s.get("so") == "slow" for r in steps for s in r["s"])
    if draft:
        assert sum(s["dp"] for r in steps for s in r["s"]) > 0
        assert sum(s["da"] for r in steps for s in r["s"]) > 0

    res = subprocess.run([sys.executable, SUMMARY, prefix, "--json", "--features", str(tmp_path / "f.csv")],
                         capture_output=True, text=True, check=True)
    summ = json.loads(res.stdout)
    assert summ["steps"] == len(steps) and summ["dropped"] == 0
    assert summ["classes"]["interactive"]["requests"] == 2 and summ["classes"]["background"]["requests"] == 1
    assert summ["sit_out"]["background"]["slow"] > 0
    assert sum(1 for _ in open(tmp_path / "f.csv")) == len(steps) + 1
    print(json.dumps(summ["classes"]), f"{len(raw) / len(steps):.0f} B/step")


def test_trace_rotates(tmp_path):
    prefix = str(tmp_path / "rot")
    sp = mk(tmp_path, prefix, False)
    sp.env.update({"LLAMA_RT_TRACE_MAX_MB": "1", "LLAMA_RT_TRACE_KEEP": "3"})
    sp.start()
    try:
        for _ in range(3):
            complete(sp, SHORT[0], 2000)
    finally:
        sp.stop()
    files = sorted(os.listdir(tmp_path))
    assert "rot.jsonl" in files and "rot.1.jsonl" in files
    assert "rot.3.jsonl" not in files
    for f in files:
        if f.startswith("rot"):
            assert open(tmp_path / f).readline().startswith('{"r":"hdr"')
            assert os.path.getsize(tmp_path / f) <= (1 << 20) + 4096
