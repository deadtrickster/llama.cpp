import pytest
from utils import *

# What the server's own limits mean, as opposed to what a request asks for: a client is not the authority on how
# much work the server does for it.

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server

    server = ServerPreset.tinyllama2()


def test_the_servers_n_predict_is_a_cap():
    """-n is the server's own limit, not a default a client overrides: a request may ask for fewer tokens, never
    for more, and one that asks for no limit of its own gets the server's. A client that asked for everything
    used to generate until the context was full."""
    global server
    server.n_predict = 16
    server.start()

    for asked in (64, -1):
        res = server.make_request("POST", "/completion", data={
            "prompt": "The meaning of life is",
            "n_predict": asked,
        })
        assert res.status_code == 200, res.body

        predicted = res.body["timings"]["predicted_n"]
        assert predicted <= 16, \
            f"a request asking for {asked} generated {predicted} tokens on a server started with -n 16: {res.body['timings']}"
        assert res.body["stop_type"] == "limit", \
            f"the generation ended as {res.body['stop_type']!r}, not at the server's limit"
