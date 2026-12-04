import os
import threading
import time

import pytest
from utils import *

# --sleep-idle-seconds tears the llama_context down and rebuilds it on the next
# request. These tests are about what a single conversation - one that lives
# only in a slot, never pushed into the prompt cache by a second one - goes
# through on that path. test_cache_persist.py covers the two-conversation shape
# where the first is already in the cache before the sleep.

PROMPT_A = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers."
)


def make_server(cache_dir: str) -> ServerProcess:
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = 512
    server.n_predict = 4
    server.temperature = 0.0
    server.cache_ram = 100
    server.slot_save_path = cache_dir
    server.sleep_idle_seconds = 1
    return server


def complete(server: ServerProcess, prompt: str) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"{res.status_code}: {res.body}"
    return res.body["timings"]


def complete_when_ready(server: ServerProcess, prompt: str, timeout: float = 60.0) -> dict:
    # start() returns once /health answers, which is before the model is loaded;
    # completions answer 503 "Loading model" until then
    start = time.time()
    while True:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "id_slot": 0,
            "cache_prompt": True,
        })
        if res.status_code == 200:
            return res.body["timings"]
        assert res.status_code == 503, f"{res.status_code}: {res.body}"
        assert time.time() - start < timeout, "model never finished loading"
        time.sleep(0.1)


def wait_for_sleep(server: ServerProcess, timeout: float = 30.0) -> None:
    start = time.time()
    while time.time() - start < timeout:
        res = server.make_request("GET", "/props")
        assert res.status_code == 200
        if res.body["is_sleeping"]:
            return
        time.sleep(0.1)
    pytest.fail("server did not go to sleep")


def test_single_conversation_survives_sleep_wake(tmp_path):
    # T1.2: a conversation reaches the prompt cache lazily, when a later task
    # pushes it out of its slot. With one conversation nothing ever pushes it, so
    # it is still only in the slot when the server sleeps. Sleep must save the
    # slots before it frees the context, the way exit already does.
    server = make_server(str(tmp_path))
    server.start()
    try:
        t_a = complete_when_ready(server, PROMPT_A)
        n_prompt_a = t_a["prompt_n"] + t_a["cache_n"]
        assert t_a["cache_n"] == 0

        wait_for_sleep(server)

        # this request wakes the model back up; the slot was rebuilt empty on
        # reload, so a cache hit here can only have come from the sleep flush
        t_a2 = complete(server, PROMPT_A)
    finally:
        server.stop()

    # the final token is always reprocessed
    assert t_a2["cache_n"] == n_prompt_a - 1, f"conversation lost on sleep: {t_a2}"
    assert t_a2["prompt_n"] == 1


def test_shutdown_while_sleeping_exits_cleanly(tmp_path):
    # T1.3: sleep frees the llama_context but leaves the slots populated, and
    # shutdown flushes the slots into the prompt cache. Flushing a slot that
    # still holds tokens against the freed context is a use-after-free. The
    # assertion is that the process survived its own shutdown, not that a
    # request failed.
    server = make_server(str(tmp_path))
    server.start()
    try:
        t_a = complete_when_ready(server, PROMPT_A)
        assert t_a["prompt_n"] > 0

        wait_for_sleep(server)

        # SIGTERM, the same thing stop() sends, but we want the exit status
        server.process.terminate()
        rc = server.process.wait(timeout=30)
    finally:
        server.stop()

    assert rc == 0, f"server exited with {rc} when terminated while sleeping"


def test_a_probe_during_shutdown_does_not_wake_the_sleeping_model(tmp_path):
    """Production: a stop of a sleeping replica logged "exiting sleeping state" and then loaded the model, and the
    supervisor killed it at its timeout. The wake was a request - a health probe - arriving while the process was
    already stopping. A sleep has nothing to wake for on the way out: the conversation is spilled."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "sleep.log")

    server = make_server(cache_dir)
    server.log_path = log
    server.start()

    res = server.make_request("POST", "/completion", data={"prompt": PROMPT_A, "cache_prompt": True})
    assert res.status_code == 200

    deadline = time.time() + 30.0
    while time.time() < deadline:
        if "entering sleeping state" in open(log).read():
            break
        time.sleep(0.1)
    else:
        server.stop()
        pytest.fail("the server never slept")

    # a probe and the stop, in that order and at once: this is the race production lost
    def probe():
        try:
            server.make_request("GET", "/health", timeout=5)
        except Exception:
            pass    # the process may be gone already, which is the outcome this test wants

    th = threading.Thread(target=probe)
    t0 = time.time()
    th.start()
    server.process.terminate()
    try:
        server.process.wait(timeout=20)
    except Exception:
        server.process.kill()
        pytest.fail("a sleeping server did not exit within 20 s of SIGTERM while a probe raced it")
    th.join(timeout=5)
    took = time.time() - t0

    with open(log) as f:
        text = f.read()

    after = text.split("cleaning up before exit")[-1]
    assert "loading model" not in after, \
        f"the stop woke the model for a probe and loaded it again: {[l for l in after.splitlines() if 'load' in l][:4]}"
    assert took < 15.0, f"the stop took {took:.1f} s"


def test_a_request_arriving_during_the_sleep_teardown_still_wakes_the_server(tmp_path):
    """The sleep callbacks tear the context down without the queue's lock (a shutdown needs that lock). The wake
    flag was cleared after them, so a request that asked for the wake while the teardown ran had its wake erased
    and waited for a server that slept on. The request has to land inside the teardown, which is why this one is
    fired the moment the log says the server is entering sleep."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "sleep.log")

    server = make_server(cache_dir)
    server.log_path = log
    server.start()

    res = server.make_request("POST", "/completion", data={"prompt": PROMPT_A, "cache_prompt": True})
    assert res.status_code == 200

    deadline = time.time() + 30.0
    while time.time() < deadline:
        with open(log) as f:
            if "entering sleeping state" in f.read():
                break
        time.sleep(0.005)
    else:
        server.stop()
        pytest.fail("the server never slept")

    t0 = time.time()
    res = server.make_request("POST", "/completion", data={"prompt": PROMPT_A, "cache_prompt": True}, timeout=60)
    took = time.time() - t0
    server.stop()

    assert res.status_code == 200, f"the wake request failed after {took:.1f} s: {res.body}"
    assert took < 30.0, f"a request that arrived during the sleep teardown took {took:.1f} s to be answered"
    assert res.body["timings"]["cache_n"] > 0, f"the conversation was not kept across the wake: {res.body['timings']}"
