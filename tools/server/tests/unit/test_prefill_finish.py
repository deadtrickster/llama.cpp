import json
import re
import socket
import threading
import time

import requests
from utils import *

# --prefill-finish-on-disconnect: a client that goes away mid-prefill used to cost the server its work. The task
# is cancelled, the seat is released, and a retry of the same prompt starts from zero - seen on the lubuntu lanes
# as three retries of a 5-10 minute prompt with no progress at all between them. With the flag the seat keeps
# prefilling to the end of the prompt with no client attached, at the back of every queue (it never takes a capped
# pass while a live prompt waits), and the conversation lands in the cache the way a finished reply's does, so the
# retry restores instead of starting over.
#
# The disconnect is a real one, not a control endpoint: a raw socket closed while the server is prefilling. The
# server notices on its reader's next poll (HTTP_POLLING_SECONDS = 1) and posts the CANCEL, which is the path this
# file is about - so every wait here is in seconds, not milliseconds.
#
# stories15M_MOE ships context_length=256, so override_kv is what lets a deep prompt exist at all; it changes no
# arithmetic, only the depth a seat may hold. Prompts are one sentence repeated, so their token count is what
# /tokenize says it is and every assertion is a fraction of that.

MODEL_REPO = "ggml-org-dev/stories15M_MOE"
MODEL_FILE = "stories15M_MOE-F16.gguf"

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

DEEP_TOKENS = 12000   # a prompt that crosses the default --prefill-finish-min-tokens and takes seconds to prefill
SHORT_TOKENS = 512    # one capped pass, so a newcomer of this size is answered in its own pass

CHUNK = 512

# A handler notices a hang-up only when its wait for the next result runs out: server_response_reader::next()
# consults should_stop() on a timeout alone (server-queue.cpp:702-706), and any result inside the window sends it
# back to waiting. The wait is HTTP_POLLING_SECONDS = 1 second (server-context.cpp:60), so the chunks of a prompt
# have to be further apart than that or the hang-up is never noticed at all - which is what a 400 ms delay gave:
# results every 450 ms, no timeout, and no cancel for the whole of a 20-second prefill. Past a second the timeout
# lands on every wait and the cancel is posted the moment the socket goes away. The delay also stretches the
# prompt, which is the other thing these two tests need: room to act while it is still being prefilled.
CHUNK_SLOW = 256
PREFILL_DELAY_MS = "1500"

ORPHAN_DONE = "__TEST_TAG_PREFILL_ORPHAN_DONE__"
ORPHAN_PREEMPT = "__TEST_TAG_PREFILL_ORPHAN_PREEMPT__"

RE_ORPHAN = re.compile(r"id\s+(\d+) \| task \d+ \| cancel: the client went away at (\d+) of (\d+) prompt tokens")

# the orphan's own pass line, the way the priority scan spells it
RE_HOLDER_ORPHAN = r"prefill pass goes to seat %d of class -2"

RE_SECOND = re.compile(r"an orphan of the same prefix is already finishing")
RE_BELOW_MIN = re.compile(r"below --prefill-finish-min-tokens")
RE_BELOW_DONE = re.compile(r"below --prefill-finish-min-done")
RE_DONE = re.compile(r"the orphaned prefill of \d+ tokens is in the cache")


class LogReader:
    """the server's log, read the way every other log-reading test in this tree reads it: open, seek, read

    The position is kept, so a drain returns only what the server wrote since the last one. A server that is
    stopped mid-test loses whatever it had not flushed; every wait here is on text the server has already written
    and flushed, so the loss does not reach an assertion.
    """

    def __init__(self, path):
        self.path = path
        self.pos = 0

    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content


def _log_path():
    """where the server's log goes: conftest removes the dir after the test and fails it if a log ran past
    SERVER_LOG_CAP, which is the check that keeps a spinning server from filling this box's tmp"""
    return server_log_path()


def _mk(log_path, **kw):
    sp = ServerProcess()
    sp.offline = True
    sp.server_continuous_batching = True
    sp.model_hf_repo = MODEL_REPO
    sp.model_hf_file = MODEL_FILE
    sp.model_alias = "stories"
    sp.n_ctx = kw.get("n_ctx", 16384)
    # the shipped context_length is 256, so a deep prompt needs the override; it changes no arithmetic
    sp.override_kv = "llama.context_length=int:%d" % sp.n_ctx
    sp.n_slots = kw.get("n_slots", 2)
    sp.n_batch = kw.get("n_batch", CHUNK)
    sp.n_ubatch = CHUNK
    sp.kv_unified = True
    sp.cache_ram = kw.get("cache_ram", 512)
    sp.n_predict = kw.get("n_predict", 1)
    sp.temperature = 0.0
    sp.seed = 42
    sp.server_slots = True
    sp.n_threads = 4
    sp.debug = True
    sp.log_path = log_path
    for field, key in (("prefill_chunk", "prefill_chunk"), ("prefill_fair", "prefill_fair"),
                       ("prefill_order", "prefill_order"), ("decode_per_prefill", "decode_per_prefill"),
                       ("prefill_priority", "prefill_priority"), ("pool_min_ctx", "pool_min_ctx"),
                       ("pool_static", "pool_static"), ("prefill_finish_on_disconnect", "finish"),
                       ("prefill_finish_min_tokens", "finish_min_tokens"),
                       ("prefill_finish_min_done", "finish_min_done")):
        if kw.get(key) is not None:
            setattr(sp, field, kw[key])
    return sp


def _tokenize(sp, prompt):
    r = sp.make_request("POST", "/tokenize", data={"content": prompt})
    assert r.status_code == 200, r.body
    return len(r.body["tokens"])


def _repeats_for(sp, target):
    """how many copies of SENTENCE make a prompt of about `target` tokens"""
    per = _tokenize(sp, SENTENCE)
    return max(1, int(target / max(per, 1)))


def _prompt(sp, target):
    return SENTENCE * _repeats_for(sp, target)


def _slots(sp):
    """the seat list, as dicts. A body that did not parse is a string, and a test that cannot read the seats has
    nothing to assert on - say so rather than fail on an attribute of a str"""
    body = sp.make_request("GET", "/slots").body
    # the answer is {"slots": [...], "pool_size": ...} unless something else answered the port
    seats = body.get("slots") if isinstance(body, dict) else body
    assert isinstance(seats, list), f"/slots did not answer with seats: {str(body)[:200]}"
    return seats


def _seat(sp, seat):
    for s in _slots(sp):
        if s.get("id") == seat:
            return s
    return None


def _disconnect(sp, prompt, frac, seat=None):
    """send the prompt, wait until the server has prefilled `frac` of it, then close the socket.

    `seat` pins the request to one seat; None takes whichever seat the server gives it. Returns the prompt's token
    count and how far the server had got when the socket went away.
    """
    n_total = _tokenize(sp, prompt)

    data = {"prompt": prompt, "cache_prompt": True, "n_predict": 1}
    if seat is not None:
        data["id_slot"] = seat
    body = json.dumps(data).encode()

    sock = socket.create_connection((sp.server_host, sp.server_port), timeout=30)
    sock.sendall(
        b"POST /completion HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )

    want = int(n_total * frac)
    seen = 0
    deadline = time.time() + 180
    while time.time() < deadline:
        for s in _slots(sp):
            if not s.get("is_processing") or (seat is not None and s.get("id") != seat):
                continue
            seen = s.get("n_prompt_tokens_processed", 0)
        if seen >= want:
            break
        time.sleep(0.02)

    sock.close()
    return n_total, seen


def _disconnect_at(sp, log_path, prompt, frac, seat):
    """send the prompt, wait until the server has prefilled `frac` of it, then close the socket.

    The progress is read from the server's own log rather than from the seats: while the server is prefilling a
    poll of /slots can come back most of a second late, and a 12000-token prompt is over in two seconds, so by
    the time the poll answers the task it meant to cancel has often already finished and there is nothing to do.
    """
    n_total = _tokenize(sp, prompt)

    data = {"prompt": prompt, "cache_prompt": True, "n_predict": 1, "id_slot": seat}
    body = json.dumps(data).encode()

    sock = socket.create_connection((sp.server_host, sp.server_port), timeout=30)
    sock.sendall(
        b"POST /completion HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )

    # the server writes one of these per prefill chunk, as it goes: "id  0 | task 1 | cached n_tokens = 8192"
    pat = re.compile(r"id\s+%d \| task \d+ \| cached n_tokens = (\d+)" % seat)
    # ... and one when it seats the task: "launch_slot_: id  1 | task 5 | processing task, is_child = 0". The seat is
    # not idle from that line (the state is set before it is written), so a cancel posted after it lands on a slot
    # that is processing. Waiting for the first CHUNK instead can mean waiting a long time: a seat that arrives while
    # another is prefilling gets seated at once and its cells only when the pool grows far enough to hold them, which
    # was 73 s in one measured run - by which time the task the test meant to observe had long since finished.
    pat_seated = re.compile(r"id\s+%d \| task \d+ \| processing task" % seat)
    want = int(n_total * frac)
    deadline = time.time() + 180
    seen = 0
    pos = 0
    while time.time() < deadline:
        with open(log_path, errors="replace") as f:
            f.seek(pos)
            text = f.read()
            pos = f.tell()
        matched = 0
        for m in pat.finditer(text):
            matched += 1
            seen = max(seen, int(m.group(1)))
        # a fraction of 0 wants the request merely in flight: as early as a disconnect can be and still be a
        # disconnect of a task the server has taken on
        if (matched and seen >= want) or (want <= 0 and pat_seated.search(text)):
            break
        time.sleep(0.02)

    sock.close()
    return n_total, seen


def _wait_for(sp, log, pattern, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        m = re.search(pattern, log.drain())
        if m is not None:
            return m
        time.sleep(0.05)
    return None


def _idle(sp, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not any(s.get("is_processing") for s in _slots(sp)):
            return True
        time.sleep(0.05)
    return False


def test_a_cancelled_prefill_finishes_and_its_retry_restores():
    """the claim itself: the retry restores at least what was already in the KV when the client left"""
    log_path = _log_path()
    server = _mk(log_path, finish=True)
    server.start()
    log = LogReader(log_path)
    try:
        prompt = _prompt(server, DEEP_TOKENS)
        n_total, n_seen = _disconnect(server, prompt, 0.5)
        assert n_seen >= n_total // 4, f"the disconnect never reached a quarter of the prompt: {n_seen} of {n_total}"

        m = _wait_for(server, log, RE_ORPHAN)
        assert m is not None, "the cancelled prefill did not become an orphan"
        n_done, n_asked = int(m.group(2)), int(m.group(3))
        assert n_asked >= n_total - 8, f"the orphan's prompt is not the one we sent: {n_asked} != {n_total}"
        assert n_done * 100 >= n_asked * 25, f"precondition: {n_done} of {n_asked} is under the 25% bound"
        assert n_asked >= 8192, f"precondition: the prompt is {n_asked} tokens, under the default minimum"

        assert _wait_for(server, log, RE_DONE) is not None, "the orphan never reached the end of its prompt"
        # the tag and the line _wait_for above matched are written together for one event, and that read runs past
        # the tag, so read the whole file rather than the tail since the last drain
        assert ORPHAN_DONE in open(log_path, errors="replace").read(), "the orphan did not say it was finished"
        assert _idle(server), "the seat was not given back after the orphan finished"

        r = server.make_request("POST", "/completion", data={
            "prompt": prompt, "cache_prompt": True, "n_predict": 1,
        }, timeout=300)
        assert r.status_code == 200, r.body
        cache_n = r.body["timings"]["cache_n"]

        assert cache_n >= n_done, (
            f"the retry reused {cache_n} tokens, below the {n_done} already in the KV when the client left: "
            f"{r.body['timings']}")
        assert cache_n >= n_asked - CHUNK, (
            f"the retry reused {cache_n} of {n_asked} tokens: the orphan did not finish the prompt "
            f"({r.body['timings']})")
    finally:
        server.stop()


def test_a_cancelled_prefill_is_dropped_with_the_flag_off():
    """today's behaviour, kept: with the flag off the cancelled work is dropped and the retry starts over"""
    log_path = _log_path()
    server = _mk(log_path, finish=False)
    server.start()
    log = LogReader(log_path)
    try:
        prompt = _prompt(server, DEEP_TOKENS)
        n_total, _ = _disconnect(server, prompt, 0.5)

        assert _wait_for(server, log, r"stop processing", timeout=60) is not None, \
            "the cancelled task was not released"

        r = server.make_request("POST", "/completion", data={
            "prompt": prompt, "cache_prompt": True, "n_predict": 1,
        }, timeout=300)
        assert r.status_code == 200, r.body
        cache_n = r.body["timings"]["cache_n"]

        # the seat's own cache kept the prompt across the cancelled task, so the retry reuses part of it either
        # way; what the drop costs is the tail the orphan would have finished, and that is what is gone
        assert cache_n < n_total - CHUNK, (
            f"with the flag off the retry reused {cache_n} of {n_total} tokens: the tail was not dropped")
        assert RE_ORPHAN.search(log.drain()) is None, "an orphan ran with the flag off"
    finally:
        server.stop()


def test_the_minimum_bound_refuses_a_prompt_under_it():
    """--prefill-finish-min-tokens: a prompt shorter than the bound is dropped as today, however deep it got"""
    log_path = _log_path()
    server = _mk(log_path, finish=True, finish_min_tokens=20000)
    server.start()
    log = LogReader(log_path)
    try:
        prompt = _prompt(server, DEEP_TOKENS)
        _disconnect(server, prompt, 0.6)

        assert _wait_for(server, log, RE_BELOW_MIN, timeout=60) is not None, \
            "the prompt was not refused by --prefill-finish-min-tokens"
        assert RE_ORPHAN.search(log.drain()) is None, "an orphan ran under the minimum bound"
        assert _idle(server), "the seat was not given back"
    finally:
        server.stop()


def test_a_second_orphan_for_the_same_prefix_does_not_start():
    """one conversation is finished once: a second disconnect of the same prompt does not pay for its tail twice"""
    log_path = _log_path()
    # min-done 0 so the second seat may leave after a couple of chunks
    server = _mk(log_path, finish=True, n_slots=3, finish_min_done=0,
                 prefill_priority=True, prefill_chunk=CHUNK_SLOW)
    # n_batch several ubatches wide, not one: a chunk's room comes out of the batch, so a batch exactly one ubatch
    # wide leaves a second prefilling seat nothing to take and it waits in silence for the first to finish - the
    # line that says so is only written when the POOL refused, and the pool was not what was short. Measured: the
    # second seat was seated at 0.05 s and did not print its first chunk until 1.18 s, the orphan's finish time.
    server.n_batch = CHUNK_SLOW * 4
    server.n_ubatch = CHUNK_SLOW
    server.env = {"LLAMA_SERVER_TEST_PREFILL_DELAY_MS": PREFILL_DELAY_MS}
    server.start()
    log = LogReader(log_path)
    try:
        prompt = _prompt(server, DEEP_TOKENS)
        # the first seat leaves after its first chunk, so the orphan has nearly the whole prompt to finish: an
        # orphan that had already run most of it is done before the second seat's cancel is due, and then there is
        # nothing left to refuse
        _disconnect_at(server, log_path, prompt, 0.02, 0)

        m = _wait_for(server, log, RE_ORPHAN)
        assert m is not None, "the first orphan did not start"

        # the same conversation arrives again, on another seat, and is cancelled the same way while the orphan runs.
        # It leaves as soon as its first line appears: waiting for a fraction of the prompt means waiting behind an
        # orphan that is prefilling on the same threads, and the orphan is finished by the time the wait ends
        _disconnect_at(server, log_path, prompt, 0.0, 1)

        # the CANCEL is posted on the server's next poll, up to a second after the socket goes away, so wait for
        # the refusal rather than reading the tail once
        deadline = time.time() + 60
        text = ""
        while time.time() < deadline:
            text += log.drain()
            if RE_SECOND.search(text) is not None:
                break
            time.sleep(0.1)
        assert RE_SECOND.search(text) is not None, "a second orphan for the same prefix was not refused"
        # and none started: the refusal is the whole claim, and the first orphan's own "the client went away" line
        # is already behind us - the wait above began after it was read - so what must not appear here is a second
        # one, not exactly one
        assert RE_ORPHAN.findall(text) == [], f"a second orphan started anyway: {RE_ORPHAN.findall(text)}"
        assert _wait_for(server, log, RE_DONE) is not None, "the first orphan never finished"
    finally:
        server.stop()


def _live_prompt_waiters(sp, orphan_seat):
    """how many live prompts still want a chunk, which is what decides whether the orphan may hold a pass"""
    return sum(1 for s in _slots(sp)
               if s.get("is_processing") and s.get("n_prompt_tokens", 0) > 0
               and s.get("n_prompt_tokens_processed", 0) < s.get("n_prompt_tokens", 0)
               and s.get("id") != orphan_seat)


def _orphan_may_hold(sp, log, orphan_seat, frac, timeout=60):
    """the pass the orphan takes while a live prompt still waits is the one that breaks the rule.

    The window is bounded by the orphan's own progress: once it has prefilled `frac` of its prompt it holds the
    server alone, and passing it over then is not a claim it lost. Polling /slots is what keeps the window exact
    where polling the log would not.
    """
    window_end = time.time() + timeout
    while time.time() < window_end:
        seat = _seat(sp, orphan_seat)
        if seat is None or not seat.get("is_processing"):
            return True   # it finished while we looked
        n_prog = seat.get("n_prompt_tokens_processed", 0)
        live = _live_prompt_waiters(sp, orphan_seat)
        if not live and n_prog >= int(DEEP_TOKENS * frac):
            return True   # the window closed with the orphan alone in the server
        # a capped pass it took while the live prompt still waited is the claim it lost
        if re.search(r"prefill pass goes to seat %d of class" % orphan_seat, log.drain()):
            return False
    return True


def test_a_live_request_is_answered_ahead_of_the_orphan():
    """lowest priority: a capped pass goes to the orphan only while no live prompt waits for one"""
    log_path = _log_path()
    server = _mk(log_path, finish=True, n_slots=3, prefill_chunk=CHUNK, prefill_priority=True,
                 decode_per_prefill=4)
    server.start()
    log = LogReader(log_path)
    try:
        # something generating, or --prefill-chunk caps no pass at all and the ordering never comes into it
        threading.Thread(target=_decoder, args=(server,), daemon=True).start()
        time.sleep(1.0)

        prompt = _prompt(server, DEEP_TOKENS)
        _disconnect(server, prompt, 0.3, seat=0)

        m = _wait_for(server, log, RE_ORPHAN)
        assert m is not None, "the orphan did not start"
        orphan_seat = int(m.group(1))

        # the rule this test is about, before any newcomer: while the orphan is the only prompt waiting it is
        # served, which is what a capped pass is for
        assert _wait_for(server, log, RE_HOLDER_ORPHAN % orphan_seat, timeout=120) is not None, \
            "the orphan never held a capped pass while it was the only prompt waiting"

        # now a live prompt, and the window is the orphan's own first third: a pass it takes in there while the
        # live prompt still waits is the claim it lost
        log.drain()
        short = _prompt(server, SHORT_TOKENS)
        r = server.make_request("POST", "/completion", data={
            "prompt": short, "cache_prompt": False, "n_predict": 1, "id_slot": 1,
        }, timeout=300)
        assert r.status_code == 200, r.body

        assert _orphan_may_hold(server, log, orphan_seat, 0.3), \
            "the orphan took capped passes while a live prompt waited for one"

        assert _wait_for(server, log, RE_DONE, timeout=300) is not None, "the orphan never finished"
    finally:
        server.stop()


def _decoder(server, tokens=512, seat=2):
    try:
        server.make_request("POST", "/completion", data={
            "prompt": _prompt(server, tokens), "cache_prompt": False, "n_predict": 20000, "id_slot": seat,
        }, timeout=600)
    except Exception:
        pass


def test_pool_pressure_preempts_the_orphan():
    """the orphan is not a tenant: a live request that needs its cells takes them, and the orphan goes first"""
    log_path = _log_path()
    # A resident generation is what makes this test possible, and it is worth being straight about why. Two prompts
    # prefilling side by side do not do it: with nothing generating, `watching` is false (server-context.cpp:10964)
    # so no pass is capped and n_chunk_max is the whole of what the batch has left, which means the first seat takes
    # all of it and the second waits in silence - measured three times, the newcomer's first chunk landing on the
    # orphan's finish time, so the room was always made by evicting a sequence that had already gone. A slot that is
    # GENERATING caps every pass instead, so the orphan is served a chunk at a time, and a resident prompt beside it
    # leaves the pool too small for the orphan to finish in: its next chunk is the admission that gets refused, and
    # the orphan is the first thing the ladder gives up.
    server = _mk(log_path, finish=True, n_slots=3, pool_static=True, n_ctx=12288, finish_min_done=0,
                 prefill_priority=True, prefill_chunk=CHUNK_SLOW)
    server.n_batch = CHUNK_SLOW * 4
    server.n_ubatch = CHUNK_SLOW
    server.env = {"LLAMA_SERVER_TEST_PREFILL_DELAY_MS": PREFILL_DELAY_MS}
    server.start()
    log = LogReader(log_path)
    try:
        # resident first, so it holds its cells before the orphan asks for any: 4096 of 12288 leaves the orphan's
        # 11720 nowhere to finish, and --pool-static is what stops the pool growing to fit them both
        threading.Thread(target=_decoder, args=(server, 4096), daemon=True).start()
        time.sleep(2.0)

        prompt = _prompt(server, DEEP_TOKENS)
        # a third of the prompt: enough that the orphan is worth finishing under any bound, little enough that it
        # still has most of it to go when the resident conversation is what the pool cannot hold
        _disconnect_at(server, log_path, prompt, 0.3, 0)

        m = _wait_for(server, log, RE_ORPHAN)
        assert m is not None, "the orphan did not start"

        deadline = time.time() + 300
        text = ""
        while time.time() < deadline:
            text += log.drain()
            if ORPHAN_PREEMPT in text:
                break
            time.sleep(0.1)
        assert ORPHAN_PREEMPT in text, \
            "the orphan was not preempted for the live request's cells"
    finally:
        server.stop()