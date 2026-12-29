"""
A stop and the work in flight: --drain-mode (LLAMA_ARG_DRAIN_MODE).

'off': SIGTERM ends the loop after the pass in progress. The answers still streaming are cut, the prompt cache is flushed and the process exits.
'shadow' (the default): the same stop, and one [drain-shadow] line per request that says what a drain would have done.
'live': new work is refused (503 "server is shutting down", /health says draining) and the requests already running finish, for at most --drain-ms (LLAMA_ARG_DRAIN_MS).

Every server here answers slowly on purpose: LLAMA_SERVER_TEST_STEP_DELAY_US pauses each decode pass, so a 300-token answer takes 6 s and the signal lands mid-answer.
"""

import json
import re
import signal
import threading
import time

import pytest
import requests

from utils import *

from test_delta_turns import SYSTEM, make_server, state_of
from test_delta_zero import plain_body, post_body

STEP = {"LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"}
LIVE = {"LLAMA_ARG_DRAIN_MODE": "live"}
HOLD_TIP = ["--cache-tier-hold-tip"]  # turn 1 stays in the seat: only the stop's flush puts it on disk
N_TOKENS = 300
SHADOW_SUMMARY = r"\[drain-shadow\] would finish (\d+) of (\d+) within (\d+) ms, cut (\d+), reject (\d+)"


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def completion(n_predict: int = N_TOKENS, **extra) -> bytes:
    return json.dumps({"prompt": "Once upon a time, in a server that is stopped mid-sentence,", "n_predict": n_predict,
                       "ignore_eos": True, "temperature": 0.0, **extra}).encode()


def read_stream(sp: ServerProcess, path: str, body: bytes, events: list, done: threading.Event) -> None:
    try:
        with requests.post(sp.make_url(path), data=body, stream=True, timeout=120,
                           headers={"Content-Type": "application/json"}) as res:
            if res.status_code != 200:
                events.append({"error": {"status": res.status_code, "body": res.text[:300]}})
                return
            for line in res.iter_lines():
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    events.append(json.loads(line[6:]))
    except (requests.RequestException, ValueError):
        pass
    finally:
        done.set()


class Stream:
    """a streaming request read in the background: `/completion` or chat completions"""

    def __init__(self, sp: ServerProcess, body: bytes, chat: bool = False):
        self.events, self.done = [], threading.Event()
        path = "/v1/chat/completions" if chat else "/completion"
        self.thread = threading.Thread(target=read_stream, args=(sp, path, body, self.events, self.done), daemon=True)

    def start(self) -> "Stream":
        self.thread.start()
        return self

    def wait_events(self, n: int = 5, timeout: float = 60.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline and len(self.events) < n and not self.done.is_set():
            time.sleep(0.02)
        assert len(self.events) >= n, f"precondition: the answer never started streaming ({self.events[:2]})"

    def finished(self) -> bool:
        """the stream carried its last event: `stop` on /completion, a finish_reason on chat"""
        for e in self.events:
            if e.get("stop") is True:
                return True
            if any(c.get("finish_reason") for c in e.get("choices", [])):
                return True
        return False

    def errors(self) -> list:
        return [e for e in self.events if "error" in e]


class Later:
    """a request sent in the background: `.res` and `.t` once it was answered"""

    def __init__(self, fn):
        self.fn, self.res, self.t = fn, None, 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            self.res = self.fn()
        except requests.RequestException as e:
            self.res = e
        self.t = time.time()

    def start(self) -> "Later":
        self.thread.start()
        return self

    def join(self, timeout: float = 60.0):
        self.thread.join(timeout)
        return self.res


def ids_in(events: list) -> list:
    """the response ids a stream handed out, in its delta_state chunks"""
    return [(e.get("delta_state") or {}).get("response_id") for e in events if "delta_state" in e]


def one_seat(sp: ServerProcess, *more: str) -> ServerProcess:
    """one seat only, so a second request waits for it instead of taking a new one"""
    sp.extra_args += ["--parallel-max", "1", *more]
    return sp


def drain_server(tmp_path, **kw) -> ServerProcess:
    """the delta-test server without --n-predict: that flag caps what a request may ask for, and the answers here are long"""
    sp = make_server(tmp_path, **kw)
    sp.n_predict = None
    return sp


def long_answer(sp: ServerProcess) -> Stream:
    return Stream(sp, completion(stream=True)).start()


def short_ask(sp: ServerProcess):
    return requests.post(sp.make_url("/completion"), data=completion(n_predict=8), timeout=60,
                         headers={"Content-Type": "application/json"})


def wait_exit(sp: ServerProcess, timeout: float) -> int:
    """the exit code. The process is reaped here"""
    rc = sp.process.wait(timeout=timeout)
    sp.process = None
    return rc


def sigterm_and_wait(sp: ServerProcess, timeout: float) -> tuple[float, int]:
    """seconds from SIGTERM to the exit, and the exit code"""
    t0 = time.time()
    sp.process.send_signal(signal.SIGTERM)
    rc = wait_exit(sp, timeout)
    return time.time() - t0, rc


def wait_draining(sp: ServerProcess, since: float, timeout: float = 10.0) -> None:
    """until /health says draining; fails if the server stopped the old way"""
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            last = requests.get(sp.make_url("/health"), timeout=2)
        except requests.RequestException as e:
            pytest.fail(f"the server is gone {time.time() - since:.1f} s after SIGTERM: {e!r}")
        if last.status_code == 503:
            assert time.time() - since < 3.0, f"/health said draining {time.time() - since:.1f} s after SIGTERM"
            assert last.json() == {"status": "draining"}, last.text[:200]
            return
        time.sleep(0.02)
    pytest.fail(f"/health still answered {last.status_code} {last.text[:100]} {timeout:.0f} s after SIGTERM")


def log_of(sp: ServerProcess) -> str:
    with open(sp.log_path, errors="replace") as f:
        return f.read()


def is_shutting_down(res) -> bool:
    return res is not None and not isinstance(res, Exception) and res.status_code == 503 and "shutting down" in res.text


def test_off_is_the_old_stop_with_no_drain_log(tmp_path):
    sp = one_seat(drain_server(tmp_path, extra_env=STEP), "--drain-mode", "off")
    sp.start()
    try:
        s = long_answer(sp)
        s.wait_events()
        second = Later(lambda: short_ask(sp)).start()
        time.sleep(1.0)
        assert second.res is None, "precondition: the second request did not wait for the seat"
        took, rc = sigterm_and_wait(sp, 20)
    finally:
        sp.stop()
    assert rc == 0
    assert took < 4.0, f"the stop waited for the answer: {took:.1f} s"
    s.done.wait(timeout=30)
    assert not s.finished(), "the answer in flight was not cut"
    assert is_shutting_down(second.join()), f"{second.res}"
    text = log_of(sp)
    assert "[drain-shadow]" not in text and "[drain]" not in text, text[-3000:]


def test_shadow_the_default_stop_is_unchanged_and_logs_what_a_drain_would_do(tmp_path):
    """no flag: shadow. The answer in flight is cut where it always was and the process exits at once; the log
    says for each request what a drain would have done"""
    sp = one_seat(drain_server(tmp_path, extra_env=STEP))
    sp.start()
    try:
        s = long_answer(sp)
        s.wait_events()
        second = Later(lambda: short_ask(sp)).start()
        time.sleep(1.0)
        assert second.res is None, "precondition: the second request did not wait for the seat"
        took, rc = sigterm_and_wait(sp, 20)
    finally:
        sp.stop()
    assert rc == 0
    assert took < 4.0, f"the default stop waited for the answer: {took:.1f} s"
    s.done.wait(timeout=30)
    assert not s.finished(), "the answer in flight was not cut: the default stop drains"
    assert is_shutting_down(second.join()), f"{second.res}"
    text = log_of(sp)
    m = re.search(SHADOW_SUMMARY, text)
    assert m, text[-4000:]
    assert m.groups() == ("1", "1", "120000", "0", "1"), m.groups()
    assert re.search(rf"\[drain-shadow\] slot \d+ task \d+: decoding, \d+ of {N_TOKENS} tokens left at [0-9.]+ tok/s, "
                     r"about \d+ ms, within the bound", text), text[-4000:]
    assert re.search(r"\[drain-shadow\] would answer 503: deferred task \d+", text), text[-4000:]


def test_the_drain_flags_are_read(tmp_path):
    sp = drain_server(tmp_path)
    sp.extra_args += ["--drain-mode", "live", "--drain-ms", "1500"]
    sp.start()
    try:
        assert sp.make_request("GET", "/health").status_code == 200
    finally:
        sp.stop()


def test_live_the_answer_in_flight_streams_to_its_end_then_the_process_exits(tmp_path):
    sp = drain_server(tmp_path, extra_env={**STEP, **LIVE})
    sp.start()
    try:
        s = long_answer(sp)
        s.wait_events()
        took, rc = sigterm_and_wait(sp, 60)
    finally:
        sp.stop()
    assert rc == 0
    assert s.done.wait(timeout=30), "the stream outlived its server"
    assert not s.errors(), s.errors()[:2]
    assert s.finished(), f"the answer was cut after {len(s.events)} events"
    # 295 tokens were left, 20 ms each at least
    assert took >= 3.0, f"the server exited before the answer ended: {took:.1f} s"
    text = log_of(sp)
    assert re.search(r"\[drain\] draining: running 1, waiting 0, bound 120000 ms", text), text[-4000:]
    assert re.search(r"\[drain\] done: finished 1, cut 0, all running work ended after \d+ ms, flush \d+ ms", text), text[-4000:]


def test_live_new_work_is_answered_503_at_once_while_the_answer_in_flight_finishes(tmp_path):
    sp = drain_server(tmp_path, extra_env={**STEP, **LIVE})
    sp.start()
    try:
        history = [SYSTEM, user("Tell me a story about a router.")]
        b1, h1 = plain_body(history)
        r1 = post_body(sp, b1)
        id1 = state_of(r1)["response_id"]
        reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}
        s = long_answer(sp)
        s.wait_events()

        sp.process.send_signal(signal.SIGTERM)
        wait_draining(sp, time.time())
        asks = {
            "chat": lambda: post_body(sp, plain_body([SYSTEM, user("A fresh one.")])[0]),
            "completion": lambda: short_ask(sp),
            "delta turn": lambda: post_body(sp, plain_body([reply1, user("Elsewhere?")], previous_response_id=id1,
                                                           conversation_hash=h1)[0]),
        }
        got = {}
        for name, ask in asks.items():
            t = time.time()
            try:
                res = ask()
            except requests.RequestException as e:
                pytest.fail(f"the {name} request was not answered while the server drains: {e!r}")
            got[name] = (res, time.time() - t)
        rc = wait_exit(sp, 60)
    finally:
        sp.stop()
    for name, (res, dt) in got.items():
        assert is_shutting_down(res), f"{name}: {res.status_code} {res.text[:200]}"
        assert dt < 3.0, f"{name} took {dt:.1f} s"
    assert rc == 0
    assert s.done.wait(timeout=30) and s.finished() and not s.errors(), "the answer in flight was cut"


def test_live_a_request_waiting_for_a_seat_gets_503_and_the_one_running_finishes(tmp_path):
    sp = one_seat(drain_server(tmp_path, extra_env={**STEP, **LIVE}))
    sp.start()
    try:
        s = long_answer(sp)
        s.wait_events()
        second = Later(lambda: short_ask(sp)).start()
        time.sleep(1.0)
        assert second.res is None, "precondition: the second request did not wait for the seat"
        t0 = time.time()
        sp.process.send_signal(signal.SIGTERM)
        res = second.join()
        answered_in = second.t - t0 if not isinstance(res, Exception) else -1.0
        rc = wait_exit(sp, 60)
    finally:
        sp.stop()
    assert is_shutting_down(res), f"{res}"
    assert 0.0 <= answered_in < 3.0, f"the waiting request was answered {answered_in:.1f} s after SIGTERM"
    assert rc == 0
    assert s.done.wait(timeout=30) and s.finished() and not s.errors(), "the answer in flight was cut"
    text = log_of(sp)
    assert re.search(r"\[drain\] draining: running 1, waiting 1, bound 120000 ms", text), text[-4000:]
    assert re.search(r"\[drain\] task \d+: 503 server is shutting down", text), text[-4000:]
    assert re.search(r"\[drain\] done: finished 1, cut 0, all running work ended", text), text[-4000:]


def test_live_at_the_bound_the_answer_is_cut_flushed_and_its_id_resolves_elsewhere(tmp_path):
    """--drain-ms 1500 against an answer that needs 6 s: the bound cuts it, the flush runs first, and a second
    server on the same cache dir resolves the id the cut turn continues"""
    x = drain_server(tmp_path / "x", disk=True, extra_env={**STEP, **LIVE, "LLAMA_ARG_DRAIN_MS": "1500"})
    x.extra_args += HOLD_TIP  # turn 1 is in the seat only: its id is resolvable after the stop through the flush alone
    x.start()
    try:
        history = [SYSTEM, user("Tell me a story about a bound.")]
        b1, h1 = plain_body(history)
        r1 = post_body(x, b1)
        id1 = state_of(r1)["response_id"]
        reply1 = {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]}
        tail = [reply1, user("Go on, at length.")]
        b2, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1, max_tokens=N_TOKENS, ignore_eos=True,
                           stream=True)
        s = Stream(x, b2, chat=True).start()
        s.wait_events()
        took, rc = sigterm_and_wait(x, 30)
    finally:
        x.stop()
    assert rc == 0
    assert took >= 1.0, f"the server did not wait for the bound: {took:.1f} s"
    assert took < 5.5, f"the bound did not cut the answer: {took:.1f} s"
    s.done.wait(timeout=30)
    assert not s.finished(), "the answer ran to its end although the bound had passed"
    assert not [i for i in ids_in(s.events) if i], "the cut answer handed out an id"
    text = log_of(x)
    assert re.search(r"\[drain\] done: finished 0, cut 1, bound of 1500 ms reached after \d+ ms, flush \d+ ms", text), text[-4000:]

    y = drain_server(tmp_path / "y", disk=True, extra_env=STEP)
    y.slot_save_path = x.slot_save_path
    y.start()
    try:
        b2r, _ = plain_body(tail, previous_response_id=id1, conversation_hash=h1)
        st = state_of(post_body(y, b2r))
    finally:
        y.stop()
    assert st["reused"] > st["prefilled"], st


def test_live_a_second_sigterm_ends_the_drain_at_once(tmp_path):
    sp = drain_server(tmp_path, extra_env={**STEP, **LIVE})
    sp.start()
    try:
        s = long_answer(sp)
        s.wait_events()
        sp.process.send_signal(signal.SIGTERM)
        wait_draining(sp, time.time())
        sp.process.send_signal(signal.SIGTERM)
        rc = wait_exit(sp, 10)
    finally:
        sp.stop()
    assert rc == 1, "the second signal did not force the exit"
