import pytest
from utils import *

server: ServerProcess

# stories260K under greedy sampling retells one story of about 250 tokens forever
PROMPT = "Once upon a time"
N_PREDICT = 2000


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 4096
    server.n_slots = 1
    server.n_predict = N_PREDICT


def complete():
    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT,
        "n_predict": N_PREDICT,
        "temperature": 0.0,
        "top_k": 1,
    })
    assert res.status_code == 200
    return res.body


def test_loop_guard_off_runs_to_the_limit():
    server.start()
    body = complete()
    assert body["tokens_predicted"] == N_PREDICT
    assert body["stop_type"] == "limit"


def test_loop_guard_stops_an_exact_loop():
    server.env = {"LLAMA_SERVER_LOOP_GUARD": "32"}
    server.start()
    full = complete()
    assert full["stop_type"] == "limit"
    assert 48 <= full["tokens_predicted"] < N_PREDICT
    # the text before the cut is the unguarded text: the guard only ends the generation
    server.stop()
    server.env = None
    server.start()
    ref = complete()
    assert ref["content"].startswith(full["content"])
