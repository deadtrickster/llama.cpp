import re

import pytest
from utils import *

server: ServerProcess

# a DeepSeek V4.1 stand-in: the dialect is picked by the DSML block tag, the thinking turn opens with <think>
TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if m.role == 'user' -%}<｜User｜>{{ m.content }}"
    "{%- elif m.role == 'assistant' -%}<｜Assistant｜></think>{{ m.content }}<｜end▁of▁sentence｜>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if reasoning_effort is defined and reasoning_effort is not none -%}<｜effort={{ reasoning_effort }}｜>{%- endif -%}"
    "{%- if false -%}<｜DSML｜ calls>{%- endif -%}"
    "{%- if add_generation_prompt -%}<｜Assistant｜>{%- if enable_thinking -%}<think>{%- else -%}</think>{%- endif -%}{%- endif -%}"
)

# the budget a request runs with, from the server's debug line
BUDGET_LINE = re.compile(r"reasoning budget: tokens=(-?\d+)")


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    path = tmp_path / "ds41-min.jinja"
    path.write_text(TEMPLATE, encoding="utf-8")
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.chat_template_file = str(path)
    server.n_slots = 1
    server.debug = True
    server.log_path = server_log_path()
    server.extra_args = []


def _budget(**body) -> int:
    """the reasoning budget the server gave one request"""
    data = {
        "max_tokens": 4,
        "temperature": 0,
        "messages": [{"role": "user", "content": "Once upon a time"}],
        "chat_template_kwargs": {"enable_thinking": True},
    }
    data.update(body)
    res = server.make_request("POST", "/chat/completions", data=data)
    assert res.status_code == 200, res.body
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        found = BUDGET_LINE.findall(f.read())
    assert found, "no reasoning budget line in the server log"
    return int(found[-1])


def test_off_by_default():
    server.start()
    assert _budget(reasoning_effort="low") == -1
    assert _budget(reasoning_effort="medium") == -1
    assert _budget(reasoning_effort="low", thinking_budget_tokens=5) == 5


@pytest.mark.parametrize("effort,expect", [
    ("low", 16),
    ("minimal", 16),
    ("LOW", 16),
    ("medium", 64),
    ("high", -1),
    ("max", -1),
    ("none", -1),
])
def test_effort_picks_budget(effort: str, expect: int):
    server.extra_args = ["--reasoning-budget-low", "16", "--reasoning-budget-medium", "64"]
    server.start()
    assert _budget(reasoning_effort=effort) == expect
    assert _budget() == -1


def test_unset_effort_level_keeps_server_budget():
    server.extra_args = ["--reasoning-budget-low", "16", "--reasoning-budget", "100"]
    server.start()
    assert _budget(reasoning_effort="low") == 16
    assert _budget(reasoning_effort="medium") == 100
    assert _budget() == 100


def test_server_default_effort():
    server.extra_args = ["--reasoning-budget-low", "16", "--reasoning-effort", "low"]
    server.start()
    assert _budget() == 16
    assert _budget(reasoning_effort="high") == -1


def test_anthropic_effort():
    server.extra_args = ["--reasoning-budget-medium", "64"]
    server.start()
    res = server.make_request("POST", "/v1/messages", data={
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "Once upon a time"}],
        "output_config": {"effort": "medium"},
    })
    assert res.status_code == 200, res.body
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        assert int(BUDGET_LINE.findall(f.read())[-1]) == 64


@pytest.mark.parametrize("key", ["reasoning_budget_tokens", "thinking_budget_tokens"])
@pytest.mark.parametrize("value", [0, 8])
def test_explicit_budget_wins(key: str, value: int):
    server.extra_args = ["--reasoning-budget-low", "16"]
    server.start()
    assert _budget(reasoning_effort="low", **{key: value}) == value
    # -1 is no budget of its own: the effort's applies
    assert _budget(reasoning_effort="low", **{key: -1}) == 16
