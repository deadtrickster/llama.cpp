import pytest
from utils import *

# LLAMA_SPEC_GRAMMAR drafts what the grammar forces. Verification decides every token, so the output must not
# change, and a grammar with long literals must take fewer decode steps

# repeated objects, so a run is long enough to count steps on
GRAMMAR = r'''root ::= item+
item ::= "{\"answer\": \"" [a-z ]{1,12} "\", \"confidence\": \"high\", \"source\": \"" [a-z]{1,8} "\"}\n"'''

ITEM = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 12},
        "arguments": {
            "type": "object",
            "properties": {"location": {"type": "string", "maxLength": 12}, "unit": {"enum": ["celsius", "fahrenheit"]}},
            "required": ["location", "unit"],
            "additionalProperties": False,
        },
    },
    "required": ["name", "arguments"],
    "additionalProperties": False,
}
SCHEMA = {"type": "array", "items": ITEM, "minItems": 64}


def make_server(grammar_draft: bool) -> ServerProcess:
    sp = ServerPreset.stories15m_moe()
    sp.n_ctx = 512
    sp.n_batch = 64
    sp.n_predict = 96
    sp.spec_type = "ngram-simple"
    sp.spec_draft_n_max = 16
    sp.spec_draft_n_min = 0
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SPEC_GRAMMAR": "1" if grammar_draft else "0"}
    return sp


def run(grammar_draft: bool, data: dict) -> dict:
    server = make_server(grammar_draft)
    server.start()
    try:
        res = server.make_request("POST", "/completion", data={"n_predict": 96, "temperature": 0.0, **data})
        assert res.status_code == 200, res.body
        return res.body
    finally:
        server.stop()


def steps(body: dict) -> int:
    t = body["timings"]
    return t["predicted_n"] - t.get("draft_n_accepted", 0)


@pytest.mark.parametrize("data", [
    {"prompt": "Answer in JSON: what colour is the sky?", "grammar": GRAMMAR},
    {"prompt": "Call a tool for the weather in Paris:", "json_schema": SCHEMA},
], ids=["gbnf", "json_schema"])
def test_grammar_draft_same_output_fewer_steps(data):
    off = run(False, data)
    on = run(True, data)

    assert on["content"] == off["content"], f"output changed: {on['content']!r} != {off['content']!r}"
    assert on["timings"].get("draft_n_grammar", 0) > 0, f"nothing was forced: {on['timings']}"
    assert "draft_n_grammar" not in off["timings"]
    assert steps(on) < steps(off), f"no fewer decode steps: {steps(on)} vs {steps(off)}: {on['timings']} {off['timings']}"


def test_grammar_draft_sampled():
    # rejection sampling reads a one-hot candidate list for a forced token; the run must finish inside the grammar
    on = run(True, {"prompt": "Answer in JSON:", "grammar": GRAMMAR, "temperature": 0.8, "seed": 7})
    assert on["timings"].get("draft_n_grammar", 0) > 0, on["timings"]
    for line in on["content"].splitlines():
        assert line.startswith('{"answer": "'), on["content"]
