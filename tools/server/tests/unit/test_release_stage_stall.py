import os
import re
import threading
import time

import requests

from utils import *
from unit.test_cache_release_reprefill import ARENA, FOX, SNOW, SYSTEM, deep_server, kill, make_server

# [release] a resident whose record can never be staged must not hold the requests that pick it. A record is cut
# from whole windows, so a state under one window of positions (an image turn spans fewer than its tokens) has none
# at all: a newcomer sharing its preamble was seated on it again every pass and waited for a write that could not
# start. A drain that stages nothing for its bound gives the write up, and a newcomer that discards part of a
# resident never takes its seat while that seat's write is owed.

WAITED = re.compile(r"tokens that are not on disk yet: the task waits while they are written")
NOT_NOW = re.compile(r"are not on disk yet and [^\n]*: written in pieces")
SELECTED = re.compile(r"selected sequence (\d+) by LCP similarity[^\n]*on its seat")
NO_WINDOW = re.compile(r"under one window of (\d+): no record can hold them")
PURGED = re.compile(r"purging (?:slot|sequence) \d+ with (\d+) tokens \((no whole window of rows to record|its write was given up)")
STALLED = re.compile(r"nothing of its record could be staged for (\d+) s")
GIVEN_UP = re.compile(r"nothing of its record could be staged for \d+ s[^\n]*The write is given up[^\n]*")

OTHER_SYSTEM = "Completely unrelated rules about gardening, soil, and the watering of tomatoes. " * 4


def _wide_server(cache_dir: str, log: str, *args: str, env: dict | None = None, **kw) -> ServerProcess:
    """one window as wide as the context and no RAM tier: every conversation here is under it, so no record of one
    can be staged, and a state is on disk as a grouped record or nowhere"""
    kw = {"n_ctx": 8192, "override_kv": "qwen4exp.context_length=int:8192", "cache_ram": 0, "cache_wt_tokens": 0,
          "cache_group_tokens": 4096, **kw}
    return make_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", *args, env=env, **kw)


def _stuck_writer(cache_dir: str, log: str, *args: str, drop_ms: int = 600000) -> ServerProcess:
    """The first conversation's pieces cannot be staged: one piece in flight fills the permit and the writer sits on
    it. A launch that would discard part of that conversation waits for its write"""
    env = {**ARENA, "LLAMA_SERVER_L2_WRITE_DELAY_MS": "300000", "LLAMA_SERVER_RELEASE_STALL_MS": "1500",
           "LLAMA_SERVER_RELEASE_DROP_MAX_MS": str(drop_ms)}
    return deep_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", "--cache-tier-wt-permit-mib", "1",
                       *args, env=env)


def _post(sp: ServerProcess, messages: list[dict], timeout: float = 60) -> requests.Response:
    return sp.make_request("POST", "/v1/chat/completions", timeout=timeout, data={
        "messages": messages, "n_predict": 8, "cache_prompt": True})


def _deep_turn() -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 36}]


def _taker(sp: ServerProcess, messages: list[dict], out: list) -> None:
    out.append(_post(sp, messages, timeout=120))


def test_a_state_under_one_window_does_not_hold_a_newcomer_on_its_preamble(tmp_path):
    """One conversation ends and nothing of it is on disk. A second one keeps most of it and takes its sequence by
    LCP: it must run on what the two share and re-prefill the rest, not wait for a record no shape can hold"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = _wide_server(cache_dir, log)
    server.start()
    try:
        r = _post(server, _deep_turn())
        assert r.status_code == 200, r.body
        r = _post(server, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 20 + SNOW * 6}])
    finally:
        server.stop()

    text = open(log, errors="replace").read()
    assert r.status_code == 200, f"the newcomer was not served: {r.body}"
    n_first = int(re.search(r"stop processing: n_tokens = (\d+)", text).group(1))
    assert n_first < 4096, f"precondition: the first conversation spans a window ({n_first} tokens)"
    assert SELECTED.search(text), "precondition: the newcomer did not take the first conversation's sequence"
    assert WAITED.search(text) is None and STALLED.search(text) is None, "a request waited for a record that cannot exist"
    assert NO_WINDOW.search(text), "the launch did not say why it re-prefilled instead of waiting"


def test_a_state_under_one_window_gives_up_its_id_to_an_unrelated_newcomer(tmp_path):
    """One sequence id. The newcomer shares nothing with the conversation on it, so the id is the only way in: the
    eviction hands it over instead of answering not now for good"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = _wide_server(cache_dir, log, "--seq-max", "1", n_slots=1, parallel_max=1)
    server.start()
    try:
        r = _post(server, _deep_turn())
        assert r.status_code == 200, r.body
        r = _post(server, [{"role": "system", "content": OTHER_SYSTEM}, {"role": "user", "content": "Q. " + SNOW * 20}])
    finally:
        server.stop()

    text = open(log, errors="replace").read()
    assert r.status_code == 200, f"the newcomer never got the sequence id: {r.body}"
    m = PURGED.search(text)
    assert m and m.group(2) == "no whole window of rows to record", f"the state was not handed over as unrecordable: {m}"
    assert NOT_NOW.search(text) is None and WAITED.search(text) is None, text[-3000:]


def test_a_drain_that_stages_nothing_for_its_bound_drops_a_cheap_state_to_a_reprefill(tmp_path):
    """One sequence id for two conversations. The first one's write stalls and its stall is reported. Its re-prefill
    costs less than the wait already paid, so the write is given up: nothing waits for it and the second one is
    served on the id"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = _stuck_writer(cache_dir, log, "--seq-max", "1")
    server.start()
    out: list = []
    try:
        r = _post(server, _deep_turn())
        assert r.status_code == 200, r.body
        taker = threading.Thread(target=lambda: _taker(server, [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": "Another topic. " + SNOW * 30}], out),
            daemon=True)
        taker.start()
        deadline = time.time() + 45
        while time.time() < deadline and not GIVEN_UP.search(open(log, errors="replace").read()):
            time.sleep(0.25)
        taker.join(timeout=30)
        time.sleep(1)
    finally:
        kill(server)

    text = open(log, errors="replace").read()
    assert WAITED.search(text), "precondition: nothing waited for the first conversation's cells"
    assert GIVEN_UP.search(text), "the stalled drain was never given up"
    assert text.index(WAITED.search(text).group(0)) < text.index(GIVEN_UP.search(text).group(0))
    assert out and out[0].status_code == 200, f"the second conversation was not served: {out}"
    assert "conversation lost" not in text and "the cells are let go" not in text, "the state was dropped without a word"
    assert PURGED.search(text), "the given-up state was not handed over as such"


def test_a_newcomer_that_discards_part_of_a_resident_does_not_take_its_seat_while_its_write_is_owed(tmp_path):
    """The first conversation's write stalls and is owed. A newcomer that keeps most of it but not as a continuation
    would wait on that write from its seat: it takes a free id and re-prefills the shared part instead"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = _stuck_writer(cache_dir, log, drop_ms=0)
    server.start()
    out: list = []
    try:
        r = _post(server, _deep_turn())
        assert r.status_code == 200, r.body
        taker = threading.Thread(target=lambda: _taker(server, [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 30 + SNOW * 4}], out),
            daemon=True)
        taker.start()
        taker.join(timeout=45)
        time.sleep(1)
    finally:
        kill(server)

    text = open(log, errors="replace").read()
    assert out and out[0].status_code == 200, f"the newcomer waited on the owed resident: {out}"
    assert len(WAITED.findall(text)) == 1, f"the newcomer was launched on the owed resident again: {len(WAITED.findall(text))}"
    assert len(SELECTED.findall(text)) == 1, "the resident was picked by LCP again while its write was owed"
    t = out[0].body["timings"]
    assert t["cache_n"] < 0.9 * (t["cache_n"] + t["prompt_n"]), f"the newcomer ran on the resident's state: {t}"
