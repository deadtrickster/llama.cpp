import pytest
from utils import *

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.jinja = True
    server.chat_template_file = '../../../models/templates/Qwen4-35B-A3B.jinja'
    server.server_slots = True


def params(**extra):
    res = server.make_request("POST", "/chat/completions", data={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, **extra,
    })
    assert res.status_code == 200, res.body
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    p = res.body["slots"][0]["params"]
    return round(p["temperature"], 3), round(p["top_p"], 3), p["top_k"], round(p["presence_penalty"], 3)


def test_mode_defaults_off_keeps_server_defaults():
    server.start()
    assert params() == params(chat_template_kwargs={"enable_thinking": False})


def test_mode_defaults_follow_the_thinking_mode():
    server.env = {"LLAMA_SERVER_MODE_DEFAULTS": "1"}
    server.start()
    assert params() == (1.0, 0.95, 20, 0.0)
    assert params(chat_template_kwargs={"enable_thinking": False}) == (0.7, 0.8, 20, 1.5)
    assert params(reasoning_effort="none") == (0.7, 0.8, 20, 1.5)
    # a value the client sets wins
    assert params(reasoning_effort="none", temperature=0.2, presence_penalty=0.0) == (0.2, 0.8, 20, 0.0)
