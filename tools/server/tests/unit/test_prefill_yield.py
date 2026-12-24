import glob
import json
import os
import threading
import time

import pytest
import requests
from utils import *

# --prefill-yield-layers: while a slot generates, a prompt's ubatch stops after every N layers and the generating
# slot takes a decode step inside the pause. The steps run on the context's lane scheduler with their own compute
# buffers, so neither side may change: the decoder's text must match a decoder running alone, and the prompt's
# answer must match the prompt running alone (temperature 0, ignore_eos).
#
# The trace (LLAMA_RT_TRACE) shows the mechanism: each step inside a pause is a record of its own with "yd":1,
# and the prefill step that held it counts them in "yp".

PREFILL_TOKENS = 3000
DECODER_TOKENS = 1500
SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
DECODER_PROMPT = "Tell me a story about a lighthouse keeper."


def _mk(yield_layers: int, trace: str | None, mode: str) -> ServerProcess:
    sp = ServerPreset.stories15m_moe()
    sp.kv_unified = mode == "unified"
    if mode == "spec":
        # the target drafts for itself: the steps inside a pause draft and verify like any other step
        sp.model_draft = sp.model_file or _model_path()
        sp.spec_type = "draft-simple"
        sp.spec_draft_n_min = 4
        sp.spec_draft_n_max = 8
    sp.n_slots = 2
    sp.n_ctx = 16384
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.cache_ram = 0
    sp.n_predict = DECODER_TOKENS
    sp.temperature = 0.0
    # stories15M is trained at 256 tokens and the server caps a slot there
    sp.extra_args = ["--prefill-yield-layers", str(yield_layers), "--prefill-yield-min", "64",
                     "--override-kv", "llama.context_length=int:16384"]
    if mode == "bs":
        # production runs with backend sampling: every slot keeps a sampler chain bound to the context
        sp.extra_args.append("--backend-sampling")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if trace:
        sp.env["LLAMA_RT_TRACE"] = trace
    return sp


def _model_path() -> str:
    cache = os.environ.get("LLAMA_CACHE", "tmp")
    paths = glob.glob(os.path.join(cache, "models--ggml-org-dev--stories15M_MOE", "snapshots", "*", "stories15M_MOE-F16.gguf"))
    if not paths:
        pytest.skip("stories15M_MOE is not in LLAMA_CACHE")
    return paths[0]


def _wait_ready(sp: ServerProcess, timeout_s: int = 180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _stream(sp: ServerProcess, prompt: str, n_predict: int, out: dict, id_slot: int):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
            "ignore_eos": True, "stream": True, "cache_prompt": False, "id_slot": id_slot}
    out["t"] = []
    out["text"] = ""
    with requests.post(sp.make_url("/completion"), json=body, stream=True, timeout=600) as r:
        assert r.status_code == 200, r.text
        for line in r.iter_lines():
            if not line:
                continue
            s = line.decode("utf-8")
            if not s.startswith("data: "):
                continue
            if "[DONE]" in s:
                break
            ev = json.loads(s[6:])
            text = ev.get("content")
            if text:
                out["t"].append(time.perf_counter())
                out["text"] += text


def _complete(sp: ServerProcess, prompt: str, n_predict: int, id_slot: int) -> dict:
    t0 = time.perf_counter()
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "cache_prompt": False, "id_slot": id_slot}, timeout=600)
    assert r.status_code == 200, r.body
    return {"t0": t0, "t1": time.perf_counter(), "text": r.body["content"]}


def _run(yield_layers: int, concurrent: bool, mode: str, trace: str | None = None) -> dict:
    sp = _mk(yield_layers, trace, mode)
    sp.start()
    try:
        _wait_ready(sp)
        prompt = _prompt_of(sp, PREFILL_TOKENS)
        res = {}
        if not concurrent:
            res["dec"] = {}
            _stream(sp, DECODER_PROMPT, DECODER_TOKENS, res["dec"], 0)
            res["pre"] = _complete(sp, prompt, 8, 1)
            return res

        res["dec"] = {}
        th = threading.Thread(target=_stream, args=(sp, DECODER_PROMPT, DECODER_TOKENS, res["dec"], 0))
        th.start()
        deadline = time.time() + 60
        while len(res["dec"].get("t", [])) < 16 and time.time() < deadline:
            time.sleep(0.01)
        assert len(res["dec"].get("t", [])) >= 16, "the decoder never started"
        res["pre"] = _complete(sp, prompt, 8, 1)
        th.join(timeout=600)
        return res
    finally:
        sp.stop()


def _trace_records(prefix: str) -> list[dict]:
    recs = []
    for path in sorted(glob.glob(prefix + "*")):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    return recs


@pytest.mark.parametrize("mode", ["seq", "unified", "spec", "bs"])
def test_prefill_yield_steps_decoders_inside_the_prefill(tmp_path, mode):
    solo = _run(0, concurrent=False, mode=mode)
    assert len(solo["dec"]["t"]) >= DECODER_TOKENS - 1

    trace = str(tmp_path / "rt-trace")
    got = _run(1, concurrent=True, mode=mode, trace=trace)

    # the paused prefill and the decode steps inside its pauses change nothing at temperature 0
    assert got["dec"]["text"] == solo["dec"]["text"], "the decoder's text changed"
    assert got["pre"]["text"] == solo["pre"]["text"], "the prompt's answer changed"

    # the decoder emitted while the prompt was prefilling
    t0, t1 = got["pre"]["t0"], got["pre"]["t1"]
    inside = [t for t in got["dec"]["t"] if t0 < t < t1]
    assert len(inside) >= 8, f"only {len(inside)} decoder tokens during the {1000 * (t1 - t0):.0f} ms prefill"

    recs = sorted((r for r in _trace_records(trace) if r.get("r") == "s"), key=lambda r: r["t"])

    # the server's own record: the decoder (slot 0) emits between the first and the last step that prefills the
    # prompt (slot 1) while it generates. The client side timing above is loose on CPU, where the prefill is ~100 ms
    def _seq(r, sid):
        return next((q for q in r.get("s", []) if q.get("id") == sid), None)

    pre = [i for i, r in enumerate(recs)
           if (_seq(r, 1) or {}).get("st") == "p" and (_seq(r, 1) or {}).get("n", 0) > 0 and (_seq(r, 0) or {}).get("st") == "d"]
    assert len(pre) >= 2, "the prompt was not prefilled over several steps beside the decoder"
    emitted = sum((_seq(r, 0) or {}).get("e", 0) for r in recs[pre[0]:pre[-1]])
    assert emitted > 0, f"the decoder emitted nothing during the {len(pre)} steps of the prompt"

    nested = [r for r in recs if r.get("yd") == 1]
    holders = [r for r in recs if r.get("yp", 0) > 0]
    print(f"prefill {1000 * (t1 - t0):.0f} ms, {len(inside)} decoder tokens inside it, {len(nested)} steps in pauses, "
          f"{len(holders)} hold steps")
    assert nested, "no decode step ran inside a pause"
    assert holders, "no prefill step counted its pauses"
    # a hold step carries the prompt alone: the decoder sits it out and steps inside its pauses
    for r in holders:
        assert r["n"] == r["np"], f"a hold step carried {r['n'] - r['np']} decoder rows"
    for r in nested:
        assert r["np"] == 0, "a step inside a pause carried prompt rows"

