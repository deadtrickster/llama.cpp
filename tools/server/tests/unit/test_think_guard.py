import pytest
from utils import *

server: ServerProcess

TOOLS = [{
    "type": "function",
    "function": {"name": "ls", "description": "list files", "parameters": {"type": "object", "properties": {}}},
}]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 2048
    server.n_slots = 1
    server.jinja = True
    server.chat_template_file = '../../../models/templates/Qwen4-35B-A3B.jinja'
    server.server_slots = True


def call(i, reasoning=None):
    m = {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return m


def tool(i):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": "a.txt"}


def chat(messages, **extra):
    res = server.make_request("POST", "/chat/completions", data={
        "messages": messages, "tools": TOOLS, "max_tokens": 4, "temperature": 0.0, "top_k": 1, **extra,
    })
    assert res.status_code == 200, res.body
    return res.body


def ban_of(_body):
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return res.body["slots"][0]["params"]["think_guard_ban"]


def streak(n, reasoned=-1):
    ms = [{"role": "user", "content": "list the files"}]
    for i in range(n):
        ms += [call(i, "look first" if i == reasoned else None), tool(i)]
    return ms


def test_think_guard_off_by_default():
    server.start()
    assert ban_of(chat(streak(3))) == -1


def test_think_guard_arms_on_a_streak_of_three():
    server.env = {"LLAMA_SERVER_THINK_GUARD": "1"}
    server.start()
    assert ban_of(chat(streak(2))) == -1
    assert ban_of(chat(streak(3))) >= 0
    # a reasoned turn ends the streak, thinking off disarms it
    assert ban_of(chat(streak(3, reasoned=1))) == -1
    assert ban_of(chat(streak(3), chat_template_kwargs={"enable_thinking": False})) == -1
    assert ban_of(chat(streak(3), reasoning_effort="none")) == -1


def test_think_guard_ban_moves_only_the_first_token():
    server.start()
    req = {"prompt": "Once upon a time", "n_predict": 8, "temperature": 0.0, "top_k": 1,
           "return_tokens": True}
    ref = server.make_request("POST", "/completion", data=req).body
    first = ref["tokens"][0]
    res = server.make_request("POST", "/completion", data={**req, "think_guard_ban": first}).body
    assert res["generation_settings"]["think_guard_ban"] == ref["tokens"][0]
    assert res["tokens"][0] != ref["tokens"][0]
    # the rest of the reply is ordinary greedy decoding from the new first token
    assert len(res["tokens"]) == 8
