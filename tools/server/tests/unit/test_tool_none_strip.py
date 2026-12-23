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

# the model writes a call block although tool_choice is none: the prefill holds it, the model adds a token
PREFILL = (
    "Sure.\n\n"
    "<｜DSML｜tool_calls>\n"
    "<｜DSML｜invoke name=\"get_time\">\n"
    "<｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n"
    "</｜DSML｜tool_calls>"
)


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.chat_template_file = TEMPLATE
    server.n_ctx = 4096
    server.n_slots = 1


def _ask(messages, stream=False):
    data = {
        "max_tokens": 1,
        "temperature": 0,
        "tools": [TOOL],
        "tool_choice": "none",
        "chat_template_kwargs": {"thinking": False},
        "messages": messages,
    }
    if messages[-1]["role"] == "assistant":
        data["continue_final_message"] = True
        data["add_generation_prompt"] = False
    if stream:
        data["stream"] = True
        content = ""
        for c in server.make_stream_request("POST", "/chat/completions", data=data):
            for ch in c.get("choices", []):
                content += ch.get("delta", {}).get("content") or ""
        return content
    res = server.make_request("POST", "/chat/completions", data=data)
    assert res.status_code == 200, res.body
    msg = res.body["choices"][0]["message"]
    assert not msg.get("tool_calls")
    return msg.get("content") or ""


@pytest.mark.parametrize("strip", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_tool_none_block(strip: bool, stream: bool):
    global server
    if strip:
        server.extra_args = ["--tool-none-strip"]
    server.start()
    content = _ask([
        {"role": "user", "content": "What time is it in Tokyo?"},
        {"role": "assistant", "content": PREFILL},
    ], stream)
    if strip:
        assert "DSML" not in content
    elif not stream:
        # a stream sends only the generated tokens, the prefilled block is not in it
        assert "<｜DSML｜tool_calls>" in content


def test_plain_reply_unchanged():
    global server
    replies = []
    for extra in ([], ["--tool-none-strip"]):
        server.extra_args = extra
        server.start()
        replies.append(_ask([{"role": "user", "content": "What time is it in Tokyo?"}]))
        server.stop()
    assert replies[0] == replies[1]
