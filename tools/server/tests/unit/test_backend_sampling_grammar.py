from utils import *

import pytest

import glob
import json
import os
import re

# --backend-sampling-lazy keeps --backend-sampling for a request that carries a lazy grammar or a reasoning budget.
# Until the trigger is accepted (and while the budget is not forcing) neither masks anything, so the device chain
# picks what the host chain would. The server drops the binding before the decode that needs the mask, and a
# speculative round ends at the row whose accept turned the mask on.
#
# Every test compares against a server with neither flag, and reads backend_sampled_steps_total so that an arm
# that silently fell back to the host cannot pass the equality on its own.

PROMPT = ("The history of the lighthouse keepers on the northern coast begins with a storm, "
          "and every account of it starts with the same mistake")

# keeps generating under a grammar, where the history prompt ends after one token
LIST_PROMPT = ("Lighthouse keepers of the northern coast kept a log. Three things a lighthouse needs to keep "
               "working through a winter storm are:\n1.")

LAZY_GBNF = 'root ::= [\\x00-\\uFFFF]*\n'

# never appears in this model's output, so the grammar awaits for the whole reply
NEVER_TRIGGER = [{"type": 2, "value": "ZQXJQZX"}]

# ~95M Qwen3.5 with an MTP head, the preset above, cached by the suite
SMALL_TEST_REPO = "models--ggml-org-dev--small-test"

AGENT_FIXTURE = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "agent_conversations.json"))


def _small_test_model() -> str | None:
    cache = os.environ.get("LLAMA_CACHE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "tmp")
    hits = sorted(glob.glob(os.path.join(cache, SMALL_TEST_REPO, "snapshots", "*", "*.gguf")))
    hits = [h for h in hits if "mmproj" not in os.path.basename(h)]
    return hits[0] if hits else None


# serial: no drafts. mtp: the model's own MTP head, recurrent rollback (no checkpoints). self: the model drafts for
# itself, so drafts are accepted far into a round (a trigger lands mid-round) and a partial accept restores a
# checkpoint and replays
SPEC = [pytest.param(None, id="serial"), pytest.param("mtp", id="mtp"), pytest.param("self", id="self")]


def _lazy_grammar(triggers, grammar=LAZY_GBNF):
    return {"grammar": grammar, "grammar_lazy": True, "grammar_triggers": triggers}


def _mk(tmp_path, spec: str | None, **flags) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 2
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.seed = 42
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.server_metrics = True
    sp.slot_save_path = str(tmp_path)
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}   # CPU only: an equivalence test
    if spec == "mtp":
        sp.spec_type = "draft-mtp"
        sp.spec_draft_n_max = 4
        sp.spec_draft_n_min = 4
    elif spec == "self":
        model = _small_test_model()
        if model is None:
            pytest.skip(f"{SMALL_TEST_REPO} is not in the test cache")
        sp.spec_type = "draft-simple"
        sp.model_draft = model
        sp.spec_draft_n_max = 6
    for name, value in flags.items():
        setattr(sp, name, value)
    return sp


def _host(tmp_path, spec):
    return _mk(tmp_path, spec)


def _strict(tmp_path, spec):
    return _mk(tmp_path, spec, backend_sampling=True)


def _lazy(tmp_path, spec, **flags):
    return _mk(tmp_path, spec, backend_sampling=True, backend_sampling_lazy=True, **flags)


def _completion(sp, prompt: str, n_predict: int = 32, extra: dict | None = None,
                temperature: float = 0.0) -> dict:
    data = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
        "id_slot": 0,
    }
    if extra:
        data.update(extra)
    res = sp.make_request("POST", "/completion", data=data, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def _steps(sp) -> float:
    res = sp.make_request("GET", "/metrics", timeout=60)
    assert res.status_code == 200, res.body
    for line in res.body.splitlines():
        if line.startswith("llamacpp:backend_sampled_steps_total"):
            return float(line.split()[-1])
    raise AssertionError("backend_sampled_steps_total missing from /metrics")


def _run(sp, fn):
    sp.start(timeout_seconds=300)
    try:
        before = _steps(sp)
        out = fn(sp)
        return out, _steps(sp) - before
    finally:
        sp.stop()


@pytest.mark.parametrize("spec", SPEC)
def test_a_lazy_grammar_that_never_fires_samples_on_the_device(tmp_path, spec):
    req = _lazy_grammar(NEVER_TRIGGER)
    ask = lambda sp: _completion(sp, LIST_PROMPT, extra=req)

    base, host_steps = _run(_host(tmp_path, spec), ask)
    assert host_steps == 0
    if spec:
        assert base["timings"]["draft_n"] > 0, f"no draft, the round never ran: {base['timings']}"

    got, strict_steps = _run(_strict(tmp_path, spec), ask)
    assert got["tokens"] == base["tokens"]
    assert strict_steps == 0, "--backend-sampling alone kept the device beside a grammar"

    got, lazy_steps = _run(_lazy(tmp_path, spec), ask)
    assert got["tokens"] == base["tokens"], f"the lazy binding moved the reply: {got['content']!r} vs {base['content']!r}"
    assert lazy_steps > 0, "a lazy grammar awaiting its trigger still sampled every step on the host"


@pytest.mark.parametrize("spec", SPEC)
def test_a_waiting_lazy_grammar_changes_nothing_at_temperature(tmp_path, spec):
    """temp > 0 with a seed: the same server answers a request with a never-firing lazy grammar exactly as the
    request without one, so the grammar's presence moves neither the picks nor the RNG stream."""
    def ask(sp):
        plain = _completion(sp, PROMPT, temperature=0.8)
        lazy = _completion(sp, PROMPT, temperature=0.8, extra=_lazy_grammar(NEVER_TRIGGER))
        return plain, lazy

    (plain, lazy), steps = _run(_lazy(tmp_path, spec), ask)
    n = min(len(plain["tokens"]), len(lazy["tokens"]))
    assert n > 8
    assert lazy["tokens"][:n] == plain["tokens"][:n], f"{lazy['content']!r} vs {plain['content']!r}"
    assert steps > 0


@pytest.mark.parametrize("spec", SPEC)
def test_a_grammar_that_fires_mid_reply_is_respected(tmp_path, spec):
    """The trigger is a token from the reply itself; after it the grammar allows three digits and a full stop,
    which the model would not write unconstrained. The reply has to be the host's, digits included, with the
    steps before the trigger sampled on the device. Several trigger positions, so that some land inside a round."""
    ref = _host(tmp_path, spec)
    ref.start(timeout_seconds=300)
    try:
        free = _completion(ref, LIST_PROMPT, extra=_lazy_grammar(NEVER_TRIGGER))
        tokens = free["tokens"]
        assert len(tokens) > 12, free
        picks, seen = [], set()
        for i in range(3, len(tokens) - 2):
            if tokens[i] not in seen:
                picks.append(i)
            seen.add(tokens[i])
        picks = picks[::max(1, len(picks) // 6)][:6]
        requests = []
        for i in picks:
            tok = tokens[i]
            res = ref.make_request("POST", "/detokenize", data={"tokens": [tok]})
            assert res.status_code == 200, res.body
            piece = res.body["content"]
            if not piece:
                continue
            grammar = f'root ::= {json.dumps(piece)} [0-9] [0-9] [0-9] "."\n'
            requests.append(_lazy_grammar([{"type": 0, "value": piece, "token": tok}], grammar))
        assert len(requests) >= 3, picks
        before = _steps(ref)
        base = [_completion(ref, LIST_PROMPT, n_predict=64, extra=r) for r in requests]
        assert _steps(ref) == before
    finally:
        ref.stop()

    for b in base:
        assert re.search(r"[0-9]{3}\.$", b["content"]), f"the host did not apply the grammar: {b['content']!r}"

    got, steps = _run(_lazy(tmp_path, spec),
                      lambda sp: [_completion(sp, LIST_PROMPT, n_predict=64, extra=r) for r in requests])
    for g, b in zip(got, base):
        assert g["content"] == b["content"], f"{g['content']!r} vs {b['content']!r}"
        assert g["tokens"] == b["tokens"]
    assert steps > 0, "nothing before the trigger was sampled on the device"


@pytest.mark.parametrize("spec", SPEC)
def test_a_json_schema_request_stays_on_the_host(tmp_path, spec):
    schema = {
        "type": "object",
        "properties": {"keeper": {"type": "string", "maxLength": 12}, "years": {"type": "integer"}},
        "required": ["keeper", "years"],
        "additionalProperties": False,
    }
    ask = lambda sp: _completion(sp, "A lighthouse keeper record as JSON:", n_predict=48,
                                 extra={"json_schema": schema})

    base, _ = _run(_host(tmp_path, spec), ask)
    got, steps = _run(_lazy(tmp_path, spec), ask)

    assert got["tokens"] == base["tokens"]
    obj = json.loads(got["content"])
    assert set(obj) == {"keeper", "years"} and isinstance(obj["years"], int)
    assert steps == 0, "a grammar that masks from the first token was sampled on the device"


TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "the city name"}},
            "required": ["city"],
        },
    },
}]


def _ask_tools(sp, messages, tools) -> dict | None:
    data = {
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 96,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
    }
    res = sp.make_request("POST", "/v1/chat/completions", data=data, timeout=600)
    if res.status_code != 200 and "No user query found" in json.dumps(res.body):
        return None
    assert res.status_code == 200, res.body
    msg = res.body["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "calls": [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []],
    }


@pytest.mark.parametrize("spec", SPEC)
def test_tool_requests_match_the_host_with_the_chain_on_the_device(tmp_path, spec):
    """Tools requests under --tool-grammar-lazy carry a lazy grammar (and, on a thinking template, a reasoning
    budget sampler beside it). Same reply, parsed calls included, whoever samples."""
    model = _small_test_model()
    if model is None:
        pytest.skip(f"{SMALL_TEST_REPO} is not in the test cache")

    convs = [[{"role": "user", "content": "What is the weather in Paris right now? Use the weather tool."}]]
    convs_tools = [TOOLS]
    if os.path.exists(AGENT_FIXTURE):
        with open(AGENT_FIXTURE) as f:
            fixture = json.load(f)
        for c in fixture["conversations"]:
            messages = [dict(m) for m in c]
            # this template refuses a system role, so the system text rides in the first user turn
            messages[0] = {"role": "user", "content": fixture["system"].rstrip() + "\n\n" + messages[0]["content"]}
            convs.append(messages)
            convs_tools.append(fixture["tools"])

    def ask(sp):
        return [_ask_tools(sp, m, t) for m, t in zip(convs, convs_tools)]

    def mk(fn):
        sp = fn(tmp_path, spec)
        sp.tool_grammar_lazy = True
        sp.model_file = model
        sp.model_hf_repo = None
        return sp

    base, _ = _run(mk(_host), ask)
    kept = [i for i, b in enumerate(base) if b is not None]
    assert len(kept) >= 2, f"only {kept} conversations ran on the reference"

    got, steps = _run(mk(_lazy), ask)
    for i in kept:
        assert got[i] == base[i], f"conversation {i} moved: {got[i]} vs {base[i]}"
    assert steps > 0, "no step of a tools request was sampled on the device"
    print(f"tools: {len(kept)} conversations, {sum(1 for i in kept if base[i]['calls'])} with calls, "
          f"{steps:.0f} device steps")
