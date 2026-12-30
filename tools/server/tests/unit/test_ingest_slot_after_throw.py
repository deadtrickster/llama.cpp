import pytest
import requests

from utils import *

# [ingest] the ring slot and the conversation lock are RAII: a throw in the receive path, after a request took
# its slot and the X-Session-Id's lock, must give both back. LLAMA_SERVER_TEST_INGEST_THROW=N throws N times
# from there, once per request (off by default). On the base the slot stays taken and the conversation stays
# locked: the next request blocks in ingest_acquire_slot, and one with the same key blocks forever on the
# conversation mutex, so these tests time out there. The hook does not exist on the base either, which makes
# the first assertion (a throw that kills the connection without a response) fail there as well.

FILLER = "the caravan crossed the desert counting wells and arguing about maps; water was rationed\n"


def _server(rings, throw):
    s = ServerPreset.tinyllama2()
    s.n_slots = 1
    s.n_ctx = 4096
    s.n_batch = 512
    s.n_predict = 1
    s.jinja = True
    s.chat_template_file = "../../../models/templates/Qwen4-35B-A3B.jinja"
    s.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_INGEST": "1",
        "LLAMA_SERVER_INGEST_RINGS": str(rings),
        "LLAMA_SERVER_TEST_INGEST_THROW": str(throw),
    }
    return s


def _post(s, seed, key=None, timeout=10):
    body = json.dumps(
        {"model": "x", "messages": [{"role": "user", "content": f"hi {seed}\n" + FILLER}],
         "temperature": 0, "max_tokens": 1},
        separators=(",", ":"), ensure_ascii=False).encode()
    h = {"Content-Type": "application/json"}
    if key is not None:
        h["X-Session-Id"] = key
    return requests.post(s.make_url("/v1/chat/completions"), data=body, headers=h, timeout=timeout)


def _assert_threw(r):
    # the throw unwinds to httplib, which drops the connection; a 5xx answer counts the same way. What must
    # not happen on a server with the hook is a normal 200: that means nothing threw
    assert r is not None and r.status_code >= 500, f"expected the throw, got {r.status_code}"


def test_ingest_slot_returns_after_a_throw():
    # one ring only: if the throw keeps it, every later request waits for it forever
    s = _server(rings=1, throw=1)
    s.start()
    try:
        try:
            _assert_threw(_post(s, 1, "k1"))
        except requests.exceptions.ConnectionError:
            pass  # the connection was dropped by the throw: as expected
        r = _post(s, 2, "k2")
        assert r.status_code == 200, r.text
    finally:
        s.stop()


def test_ingest_conversation_lock_released_after_a_throw():
    # plenty of rings: the wedge to show here is the conversation mutex the throw left held
    s = _server(rings=4, throw=1)
    s.start()
    try:
        try:
            _assert_threw(_post(s, 1, "same"))
        except requests.exceptions.ConnectionError:
            pass
        # the same X-Session-Id: on the base this blocks in ingest_find_conv for as long as the test waits
        r = _post(s, 2, "same")
        assert r.status_code == 200, r.text
    finally:
        s.stop()
