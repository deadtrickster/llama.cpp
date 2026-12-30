import pytest
from utils import *

server: ServerProcess

# a DeepSeek V4.1 stand-in that renders latest_reminder as the GGUF template does: the turn after the last user
# message opens first, the reminder follows inside it
TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if m.role == 'system' -%}<｜System｜>{{ m.content }}"
    "{%- elif m.role == 'user' -%}<｜User｜>{{ m.content }}"
    "{%- if (loop.last and add_generation_prompt) or (not loop.last and messages[loop.index0 + 1].role == 'latest_reminder') -%}"
    "<｜Assistant｜>{%- if enable_thinking -%}<think>{%- else -%}</think>{%- endif -%}{%- endif -%}"
    "{%- elif m.role == 'latest_reminder' -%}<｜latest_reminder｜>{{ m.content }}"
    "{%- elif m.role == 'assistant' -%}<｜Assistant｜></think>{{ m.content }}"
    "{%- for tc in m.tool_calls or [] -%}<｜DSML｜ calls></｜DSML｜ calls>{%- endfor -%}"
    "<｜end▁of▁sentence｜>"
    "{%- endif -%}"
    "{%- endfor -%}"
)

REMINDER = "<｜latest_reminder｜>Tool calls are disabled for this reply."

TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    path = tmp_path / "ds41-reminder.jinja"
    path.write_text(TEMPLATE, encoding="utf-8")
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.chat_template_file = str(path)
    server.n_ctx = 2048
    server.n_slots = 1


def _body(messages, tool_choice="none", **extra):
    body = {
        "max_tokens": 8,
        "temperature": 0,
        "tools": [TOOL],
        "tool_choice": tool_choice,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": messages,
    }
    body.update(extra)
    return body


def _prompt(messages, tool_choice="none") -> str:
    res = server.make_request("POST", "/apply-template", data=_body(messages, tool_choice))
    assert res.status_code == 200, res.body
    return res.body["prompt"]


def _ask(messages):
    res = server.make_request("POST", "/chat/completions", data=_body(messages))
    assert res.status_code == 200, res.body
    msg = res.body["choices"][0]["message"]
    assert not msg.get("tool_calls")
    return msg.get("content") or "", res.body["timings"]


def _n_tokens(text: str) -> int:
    res = server.make_request("POST", "/tokenize", data={"content": text, "parse_special": True})
    assert res.status_code == 200, res.body
    return len(res.body["tokens"])


USER1 = [{"role": "user", "content": "What time is it in Tokyo? Tell me a long story about the time."}]


@pytest.mark.parametrize("on", [False, True])
def test_reminder_only_under_tool_choice_none(on: bool):
    server.extra_args = ["--tool-none-reminder"] if on else []
    server.start()
    none = _prompt(USER1, "none")
    assert (REMINDER in none) == on
    if on:
        # appended after the prompt it would be without the flag
        assert none.endswith("answer in plain text.")
        assert none[:none.index(REMINDER)].endswith("<｜Assistant｜></think>")
    assert REMINDER not in _prompt(USER1, "auto")


def test_plain_reply_parses():
    server.extra_args = ["--tool-none-reminder"]
    server.start()
    content, _ = _ask(USER1)
    assert "latest_reminder" not in content


def test_prefix_before_reminder_is_reused():
    server.extra_args = ["--tool-none-reminder"]
    server.start()
    first = _prompt(USER1)
    n_prefix = _n_tokens(first[:first.index(REMINDER)])
    reply, t1 = _ask(USER1)
    assert t1["cache_n"] == 0
    turn2 = USER1 + [{"role": "assistant", "content": reply}, {"role": "user", "content": "And in Paris?"}]
    _, t2 = _ask(turn2)
    # everything before the reminder comes from the cache (less a token or two the seam may merge), the reminder
    # and the reply after it do not
    assert t2["cache_n"] >= n_prefix - 3, (t2, n_prefix)
