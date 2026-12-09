from utils import *

import pytest

# --tool-grammar-lazy hands the Qwen3-Coder tool grammar to the sampler lazily: the sampler waits for a trigger
# (the reply's own tool-call start) before it masks anything, so a tools request that answers in prose is sampled
# like an ungrammared one and --spec-device-round can decide its rounds on the device. Today the handler sets
# grammar_lazy=false on purpose - the grammar scans for its own triggers, and the sampler runs it strictly from
# token 1 - and that strict state vetoes the device round of every tools request (measured on prod-shaped traffic:
# tools requests device 0 / grammar-fallback 114 per run).
#
# The flag must not move an answer: the device runs the chain the host would, so the assertions are the same
# reply at temp 0 (test 1) and the same parsed tool_calls whether the call was steered by the lazy grammar or by
# today's strict one (tests 2-4). The counters say whether the flag bought anything; equality alone would also
# pass on a silent fallback.

TURN = "Name three things a lighthouse needs to keep working through a winter storm."

TURN_WEATHER = "What is the weather in Paris right now? Use the weather tool."


def _tok(name: str) -> str:
    # the template's own tags are the Qwen chat markers; assembled from parts so nothing downstream of here
    # rewrites them on the way to disk
    return "<" + "|" + name + "|" + ">"


IM_START = _tok("im_start")
IM_END = _tok("im_end")

# enough of a Qwen3-Coder template to reach the specialized handler (its dispatch reads for the tool-call tag,
# <function= and <parameter=) and to make it treat the model as a thinking one, which is what puts <think> into
# the generation prompt and the parser. Darwin's own template has this same shape.
DARWINISH = (
    "{% for message in messages %}" + IM_START + "{{ message['role'] }}\n"
    "{% if message.get('reasoning_content') %}<think>\n{{ message['reasoning_content'] }}\n</think>\n\n{% endif %}"
    "{% if message.get('tool_calls') %}"
    "{% for call in message['tool_calls'] %}<tool_call>\n<function={{ call['function']['name'] }}>\n"
    "{% for name, value in call['function']['arguments'] | items %}<parameter={{ name }}>\n{{ value }}\n"
    "</parameter>\n{% endfor %}</function>\n</tool_call>\n{% endfor %}"
    "{% else %}{{ message['content'] or '' }}{% endif %}" + IM_END + "\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}" + IM_START + "assistant\n{% endif %}"
)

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


def _mk(tmp_path, template: str | None = None, **flags) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 4
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.seed = 42
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.spec_draft_n_min = 4
    sp.server_metrics = True
    sp.slot_save_path = str(tmp_path)
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}   # CPU only: this is an equivalence test, not a speed test
    if template:
        path = tmp_path / "template.jinja"
        path.write_text(template)
        sp.chat_template_file = str(path)
    for name, value in flags.items():
        setattr(sp, name, value)
    return sp


def _chat(sp, content: str, id_slot: int, extra: dict | None = None) -> dict:
    data = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 24,
        "temperature": 0.0,
        "seed": 42,
        "id_slot": id_slot,
    }
    if extra:
        data.update(extra)
    res = sp.make_request("POST", "/v1/chat/completions", data=data, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def _metrics(sp) -> dict:
    res = sp.make_request("GET", "/metrics", timeout=60)
    assert res.status_code == 200, res.body
    out = {}
    for line in res.body.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, _, value = line.partition(" ")
        if name.startswith("llamacpp:"):
            name = name[len("llamacpp:"):]
        try:
            out[name.split("{", 1)[0]] = float(value)
        except ValueError:
            pass
    return out


def _round_counters(sp) -> dict:
    m = _metrics(sp)
    return {"device": m.get("spec_rounds_device_total", 0.0),
            "grammar": m.get("spec_rounds_fallback_grammar_total", 0.0)}


def _calls(body: dict):
    # the call's id is minted per request, so what has to match is the parsed call itself: the name and the
    # arguments the model wrote, not the id the server handed out
    msg = body["choices"][0]["message"]
    return [(c["function"].get("name"), c["function"].get("arguments")) for c in msg.get("tool_calls") or []]


def test_a_tools_reply_with_no_call_is_decided_on_the_device(tmp_path):
    """The flag's point: a tools request whose reply makes no tool call. Today the grammar the handler builds is
    strict from token 1, so every round is declined as grammar-bound although nothing in the reply is masked;
    with the flag the sampler waits for the tool-call trigger and the device decides the rounds of the prose."""
    off = _mk(tmp_path, template=DARWINISH, spec_device_round=True, spec_device_round_lazy=True)
    off.start(timeout_seconds=300)
    try:
        before = _round_counters(off)
        base = _chat(off, TURN, id_slot=0, extra={"tools": TOOLS})
        after = _round_counters(off)
        assert not base["choices"][0]["message"].get("tool_calls"), (
            f"the reference reply makes a tool call, so this shape is not the prose reply the flag is for: "
            f"{base['choices'][0]['message']}")
        assert after["device"] - before["device"] == 0, (
            f"without the flag the tools grammar already let device rounds through, so this test measures "
            f"nothing: {before} -> {after}")
        assert after["grammar"] - before["grammar"] > 0, (
            f"the strict tools grammar did not fall back a single round: {before} -> {after}")
    finally:
        off.stop()

    on = _mk(tmp_path, template=DARWINISH, spec_device_round=True, spec_device_round_lazy=True,
             tool_grammar_lazy=True)
    on.start(timeout_seconds=300)
    try:
        before = _round_counters(on)
        got = _chat(on, TURN, id_slot=0, extra={"tools": TOOLS})
        after = _round_counters(on)
        assert got["choices"][0]["message"]["content"] == base["choices"][0]["message"]["content"], (
            f"--tool-grammar-lazy moved the tools reply at temp 0: "
            f"{got['choices'][0]['message']!r} vs {base['choices'][0]['message']!r}")
        assert after["device"] - before["device"] > 0, (
            f"a prose tools reply with the flag on was still not decided on the device, so the flag buys "
            f"nothing: {before} -> {after}")
    finally:
        on.stop()


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_a_tool_call_parses_the_same_lazy_or_strict(tmp_path, tool_choice):
    """The call itself is steered by the grammar - strictly from token 1 today, from the trigger with the flag -
    so the one thing the flag must not move is the parsed call: same name, same arguments, and the same reasoning
    block ahead of it."""
    off = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    off.start(timeout_seconds=300)
    try:
        base = _chat(off, TURN_WEATHER, id_slot=0, extra={"tools": TOOLS, "tool_choice": tool_choice})
        assert _calls(base), f"the strict path produced no tool call on this fixture either: {base}"
    finally:
        off.stop()

    on = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True, tool_grammar_lazy=True)
    on.start(timeout_seconds=300)
    try:
        got = _chat(on, TURN_WEATHER, id_slot=0, extra={"tools": TOOLS, "tool_choice": tool_choice})
        assert _calls(got) == _calls(base), (
            f"--tool-grammar-lazy moved the parsed call (tool_choice={tool_choice}): "
            f"{_calls(got)} vs {_calls(base)}")
        assert got["choices"][0]["message"].get("content") == base["choices"][0]["message"].get("content")
        assert got["choices"][0]["message"].get("reasoning_content") == \
               base["choices"][0]["message"].get("reasoning_content")
    finally:
        on.stop()


def test_a_tool_call_after_a_think_block_parses_the_same(tmp_path):
    """The reasoning half of the same promise: with a thinking template the reply carries a think block before
    the call, so the lazy sampler must let that block through unconstrained and still steer the call that
    follows the trigger, exactly as the strict grammar steers it today."""
    def ask(sp):
        # the think block is put in the prompt as a continuation, so the reply that follows it is the case under
        # test at a fixed prefix: what the model does after its think block closes is decided by the grammar,
        # not by chance
        messages = [{"role": "user", "content": TURN_WEATHER},
                    {"role": "assistant", "content": None,
                     "reasoning_content": "The user wants the weather in Paris, so I should call get_weather."}]
        data = {"messages": messages, "max_tokens": 32, "temperature": 0.0, "seed": 42, "id_slot": 0,
                "tools": TOOLS, "continue_final_message": True, "add_generation_prompt": False}
        res = sp.make_request("POST", "/v1/chat/completions", data=data, timeout=600)
        assert res.status_code == 200, res.body
        return res.body

    off = _mk(tmp_path, template=DARWINISH, spec_device_round=True, spec_device_round_lazy=True)
    off.start(timeout_seconds=300)
    try:
        base = ask(off)
        assert base["choices"][0]["message"].get("reasoning_content"), (
            f"the returned message carries no reasoning block, so this fixture never reaches the case: {base}")
    finally:
        off.stop()

    on = _mk(tmp_path, template=DARWINISH, spec_device_round=True, spec_device_round_lazy=True,
             tool_grammar_lazy=True)
    on.start(timeout_seconds=300)
    try:
        got = ask(on)
        assert got["choices"][0]["message"] == base["choices"][0]["message"], (
            f"the lazy grammar moved the reply after a think block: {got['choices'][0]['message']} vs "
            f"{base['choices'][0]['message']}")
    finally:
        on.stop()


def test_a_bare_function_opener_still_parses(tmp_path):
    """Qwen3-Coder models sometimes open the call with <function=NAME> and no tool-call tag, which is why the
    handler triggers on the full per-tool opener as well (and not on bare <function - that string occurs in
    prose, e.g. #include <functional>). With the flag that opener is a sampler trigger too, so the shape has to
    arrive as the same parsed call."""
    off = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    off.start(timeout_seconds=300)
    try:
        base = _chat(off, TURN_WEATHER, id_slot=0, extra={"tools": TOOLS, "tool_choice": "required"})
        assert _calls(base), f"the fixture produced no call on the reference: {base}"
    finally:
        off.stop()

    on = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True, tool_grammar_lazy=True)
    on.start(timeout_seconds=300)
    try:
        got = _chat(on, TURN_WEATHER, id_slot=0, extra={"tools": TOOLS, "tool_choice": "required"})
        assert _calls(got) == _calls(base), (
            f"the required-call path moved under the flag: {_calls(got)} vs {_calls(base)}")
    finally:
        on.stop()

    # and the auto half on small-test's own template: the non-thinking Qwen3-Coder shape, the one whose handler
    # adds the per-tool opener trigger. Whatever this reply opens with, both arms see the same grammar text, so
    # the parsed answer must not move - and a reply whose text carries an opener has to arrive as a parsed call
    # on both arms, or the opener stopped being a start.
    def auto(sp):
        return _chat(sp, TURN_WEATHER, id_slot=0, extra={"tools": TOOLS, "tool_choice": "auto"})

    off2 = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    off2.start(timeout_seconds=300)
    try:
        base2 = auto(off2)
    finally:
        off2.stop()

    on2 = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True, tool_grammar_lazy=True)
    on2.start(timeout_seconds=300)
    try:
        got2 = auto(on2)
    finally:
        on2.stop()

    opener = "<" + "function="
    for body, tag in ((base2, "flag off"), (got2, "flag on")):
        content = body["choices"][0]["message"].get("content") or ""
        if opener in content:
            assert _calls(body), f"{tag}: the reply carries an opener but parsed no call: {content!r}"
    assert _calls(got2) == _calls(base2) and \
           got2["choices"][0]["message"].get("content") == base2["choices"][0]["message"].get("content"), (
        f"the auto tools reply on the non-thinking Qwen3-Coder shape moved under the flag: "
        f"{got2['choices'][0]['message']} vs {base2['choices'][0]['message']}")
