import pytest
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 4
    server.n_ctx = 256
    server.n_batch = 256  # the whole prompt is in one batch
    server.n_predict = 128
    server.kv_unified = True
    server.temperature = 0.0
    yield


# a request with n_cmpl > 1 while another one holds most of the cells: the children get the parent's state only
# once its last prompt token is decoded
def test_n_cmpl_split_batch():
    server.start()
    prompt = [300 + i % 200 for i in range(100)]
    params = {"n_predict": 8, "ignore_eos": True}
    ref = server.make_request("POST", "/completion", {"prompt": prompt, "cache_prompt": False, **params})
    assert ref.status_code == 200

    # leaves less than 100 free cells until it ends
    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": [10 + i % 200 for i in range(160)],
        "n_predict": 80,
        "ignore_eos": True,
        "stream": True,
    })
    next(stream)

    res = server.make_request("POST", "/completion", {"prompt": prompt, "n_cmpl": 2, **params})
    assert res.status_code == 200
    assert [r["content"] for r in res.body] == [ref.body["content"]] * 2

    assert list(stream)[-1]["timings"]["predicted_n"] == 80
