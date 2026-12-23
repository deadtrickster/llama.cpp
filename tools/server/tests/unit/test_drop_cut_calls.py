import json

import pytest
from utils import *

server: ServerProcess

TEMPLATE = "../../../models/templates/deepseek-ai-DeepSeek-V4.jinja"

TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "time in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

# a reply cut by max_tokens inside a string argument: the prefill opens the call, the model adds one token
CUT_PREFILL = (
    "<｜DSML｜tool_calls>\n"
    "<｜DSML｜invoke name=\"get_time\">\n"
    "<｜DSML｜parameter name=\"city\" string=\"true\">Tok"
)


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.chat_template_file = TEMPLATE
    server.n_ctx = 4096
    server.n_slots = 1


def _ask(prefill: str, max_tokens: int, stream: bool = False):
    data = {
        "max_tokens": max_tokens,
        "tools": [TOOL],
        "continue_final_message": True,
        "add_generation_prompt": False,
        "chat_template_kwargs": {"thinking": False},
        "messages": [
            {"role": "user", "content": "What time is it in Tokyo?"},
            {"role": "assistant", "content": prefill},
        ],
    }
    if stream:
        data["stream"] = True
        return list(server.make_stream_request("POST", "/chat/completions", data=data))
    return server.make_request("POST", "/chat/completions", data=data)


@pytest.mark.parametrize("drop", [False, True])
def test_cut_call_arguments(drop: bool):
    global server
    if drop:
        server.extra_args = ["--drop-cut-calls"]
    server.start()
    res = _ask(CUT_PREFILL, 1)
    assert res.status_code == 200, res.body
    choice = res.body["choices"][0]
    assert choice["finish_reason"] == "length"
    calls = choice["message"].get("tool_calls") or []
    if drop:
        assert calls == []
    else:
        # the default keeps the call with its arguments as they stood when the reply was cut
        assert len(calls) == 1
        with pytest.raises(json.JSONDecodeError):
            json.loads(calls[0]["function"]["arguments"])


def test_plain_reply_unchanged():
    # a reply without a cut call is the same with and without the flag
    global server
    replies = []
    for extra in ([], ["--drop-cut-calls"]):
        server.extra_args = extra
        server.start()
        res = server.make_request("POST", "/chat/completions", data={
            "max_tokens": 16,
            "temperature": 0,
            "tools": [TOOL],
            "messages": [{"role": "user", "content": "What time is it in Tokyo?"}],
        })
        assert res.status_code == 200, res.body
        replies.append(res.body["choices"][0]["message"])
        server.stop()
    assert replies[0] == replies[1]


def test_stream_unchanged():
    global server
    server.extra_args = ["--drop-cut-calls"]
    server.start()
    chunks = _ask(CUT_PREFILL, 1, stream=True)
    names = [
        tc["function"].get("name")
        for c in chunks for ch in c.get("choices", [])
        for tc in (ch.get("delta", {}).get("tool_calls") or [])
    ]
    assert "get_time" in names
