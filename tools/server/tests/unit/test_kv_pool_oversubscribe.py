import os
import shutil
import re
import tempfile
import threading
import time

import pytest
from utils import *

# --kv-unified puts every slot on ONE fixed pool and entitles each of them to
# all of it (n_ctx_seq == n_ctx). N slots can therefore hold more than the pool
# between them, and the pool has no eviction of its own: when llama_decode()
# cannot place a batch it returns 1 and the server has to make room itself.
#
# Production runs -c 327680 --parallel 2 --kv-unified-per-slot 262144, i.e. 1.6x
# oversubscribed. These tests reproduce the same shape at a fraction of the
# scale and are about what happens to the CONVERSATIONS when the pool is full.
#
# NOTE: run this file with PORT set to something free, e.g.
#   PORT=51810 pytest unit/test_kv_pool_oversubscribe.py
# ServerProcess defaults to 8080, which the production server holds.

POOL = 1024

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0

    def drain(self):
        with open(self.path, errors="replace") as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content


def _join_guarded(threads, sp: ServerProcess, log_path: str, timeout: float):
    """join the request threads, failing early if the server log explodes (a spinning update loop)"""
    deadline = time.time() + timeout
    while any(th.is_alive() for th in threads) and time.time() < deadline:
        for th in threads:
            th.join(timeout=1)
        try:
            size = os.path.getsize(log_path)
        except OSError:
            size = 0
        if size > SERVER_LOG_CAP:
            sp.stop()
            raise AssertionError(f"server log passed {SERVER_LOG_CAP >> 20} MiB while requests ran: the server is spinning")


def _mk(log_path: str, n_ctx: int = POOL, n_predict: int = 4) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2
    sp.n_ctx = n_ctx
    sp.n_batch = 256
    sp.kv_unified = True
    # [pool] these tests are about what happens to the CONVERSATIONS when the pool is full, and on CPU the
    # elastic pool would grow instead (the device never says no): pin it, which is what --pool-static is for
    sp.pool_static = True
    # [pool-admit] and they are about the policy that takes a running generation for room. The server's default
    # (wait) makes the newcomer wait instead, and is pinned by unit/test_pool_admission.py
    sp.pool_admit = "quantum"
    sp.n_predict = n_predict
    sp.temperature = 0.0
    sp.cache_ram = 100
    sp.log_path = log_path
    return sp


def _wait_ready(sp: ServerProcess, timeout_s: int = 180):
    """start() returns once the HTTP server binds, but the model may still be
    loading - requests then get 503 {"message": "Loading model"}. Poll until the
    server actually answers a completion."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    """A prompt of roughly n_tokens tokens, built from SENTENCE."""
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _complete(sp: ServerProcess, prompt: str, id_slot: int, n_predict: int = 4) -> dict:
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": True,
    })
    assert res.status_code == 200, res.body
    return res.body["timings"]


def test_pressure_purge_spills_the_idle_conversation():
    """T0.1. Slot 0 holds a finished conversation A. A prompt B on slot 1 that
    does not fit next to it makes llama_decode() fail, and the server purges the
    idle slot to make room (try_clear_idle_slots). The purged conversation must
    land in the prompt cache, not vanish: sending A again afterwards has to be
    served from the cache.

    --no-cache-idle-slots is set so the launch-time save/clear in
    get_available_slot() cannot save A first and mask the purge path."""
    log_path = server_log_path()
    sp = _mk(log_path)
    sp.no_cache_idle_slots = True
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        log = LogReader(log_path)
        log.drain()

        prompt_a = _prompt_of(sp, 300)
        prompt_b = _prompt_of(sp, 800)

        t_a = _complete(sp, prompt_a, id_slot=0)
        n_a = t_a["prompt_n"] + t_a["cache_n"]
        assert t_a["cache_n"] == 0

        t_b = _complete(sp, prompt_b, id_slot=1)
        n_b = t_b["prompt_n"] + t_b["cache_n"]

        # PRECONDITIONS: the two conversations do not fit together, and the
        # server actually purged slot 0 to make room for B. Without the purge
        # the test proves nothing.
        assert n_a + n_b > POOL, f"no pressure: {n_a} + {n_b} <= {POOL}"
        purge = log.drain()
        assert "purging slot 0 with" in purge, "slot 0 was never purged under pressure"

        # a tiny request on slot 1 pushes B out of the pool, so A has room to
        # come back. It does not touch slot 0.
        _complete(sp, "Hello", id_slot=1)

        t_a2 = _complete(sp, prompt_a, id_slot=0)
    finally:
        sp.stop()

    # A was idle, complete, and purged only for lack of room. That is a spill
    # to the prompt cache, not a deletion: the resend must hit the cache. The
    # final token is always reprocessed.
    assert t_a2["cache_n"] == n_a - 1, (
        f"the purged conversation is gone: cache_n={t_a2['cache_n']}, expected {n_a - 1}")
    assert t_a2["prompt_n"] == 1


def _gen(sp: ServerProcess, id_slot: int, n_predict: int, out: list):
    try:
        out.append(sp.make_request("POST", "/completion", data={
            "prompt": "Once upon a time in a land far away there lived a brave knight who",
            "id_slot": id_slot,
            "n_predict": n_predict,
            "ignore_eos": True,
            "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": True,
        }))
    except Exception as e:                      # a died server shows up here
        out.append(e)


def test_pool_exhaustion_fails_the_stuck_sequence_and_spills_it():
    """T0.3, the ladder's terminal rung. Two generating slots on a 2048 pool,
    each asked for 1400 tokens. No slot is idle, so nothing can be purged; the
    batch-halving ladder bottoms out at n_batch == 1 and llama_decode() still
    cannot place a token. The server used to answer that by erroring,
    releasing and CLEARING every processing slot - both conversations gone,
    the innocent one included.

    Under admission-before-decode (POOL-SCHEDULER.md stage 2) nothing is halved:
    a slot refused admission with an EMPTY batch behind it can never be admitted
    (nothing runs, so nothing finishes and frees cells), so it fails and spills.

    Required: exactly one request fails, the other completes in full, and the
    failed one is spilled to the prompt cache rather than destroyed.

    Since T2.5 this shape is handled one rung earlier: the larger running
    sequence is suspended with a copy and both complete (the tests below). With
    two or more live sequences every exhaustion has such a move, so the
    terminal rung is only reachable by switching that one off -
    LLAMA_SERVER_POOL_NO_SUSPEND, a test hook - which is what keeps this test
    testing what it says."""
    log_path = server_log_path()
    sp = _mk(log_path, n_ctx=2048, n_predict=4096)
    sp.debug = True                              # the spill tag is a DBG line
    saved = dict(os.environ)
    os.environ["LLAMA_SERVER_POOL_NO_SUSPEND"] = "1"
    try:
        sp.start(timeout_seconds=120)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    try:
        _wait_ready(sp)
        log = LogReader(log_path)
        log.drain()

        a, b = [], []
        ta = threading.Thread(target=_gen, args=(sp, 0, 1400, a))
        tb = threading.Thread(target=_gen, args=(sp, 1, 1400, b))
        ta.start(); tb.start()
        _join_guarded([ta, tb], sp, log_path, 300)

        assert sp.process is None or sp.process.poll() is None, "server died under pool exhaustion"
        for name, out in (("A", a), ("B", b)):
            assert out, f"{name}: no response"
            assert not isinstance(out[0], Exception), f"{name}: {out[0]!r}"

        text = log.drain()
    finally:
        sp.stop()

    # PRECONDITION: the pool really ran short. Under admission-before-decode (POOL-SCHEDULER.md stage 2)
    # a sequence that does not fit is not batched this tick, so the signal is the admit-wait, not a
    # decode failure. Without this line the two requests simply fit and nothing below is being tested.
    assert "__TEST_TAG_POOL_ADMIT_WAIT__" in text, "the pool was never short: nothing waited"

    # the wait is logged once per episode, not per tick: the per-tick line filled a 93 GB tmpfs (2026-09-18)
    assert text.count("__TEST_TAG_POOL_ADMIT_WAIT__") <= 4, (
        f"the admission wait was logged {text.count('__TEST_TAG_POOL_ADMIT_WAIT__')} times: once per tick")

    results = {"A": a[0], "B": b[0]}
    report = {n: (r.status_code, r.body.get("timings", {}).get("predicted_n") if r.status_code == 200 else r.body)
              for n, r in results.items()}
    survivors = [n for n, r in results.items() if r.status_code == 200]
    failed    = [n for n, r in results.items() if r.status_code != 200]
    # exactly one sequence could not be placed; the other one is innocent
    assert len(survivors) == 1 and len(failed) == 1, f"expected exactly one survivor, got {report}"
    assert results[survivors[0]].body["timings"]["predicted_n"] == 1400, (
        f"the surviving request was cut short: {results[survivors[0]].body['timings']}")
    # the failed one was spilled, not destroyed
    assert "Context size has been exceeded" in text, f"the stuck sequence was not failed ({report})"
    assert "__TEST_TAG_POOL_EXHAUSTED_SPILL__" in text, (
        "the failed sequence was cleared without being saved to the prompt cache")


# T2.5 - the pressure ladder, checked per BATCH. Sequences grow after admission,
# so the pool can exhaust with two RUNNING sequences and nothing resident to
# evict (production: two seats, both deep). Rungs, in rising order of cost:
#   1  evict the LRU finished conversation      (to the prompt cache)
#   2  suspend the largest RUNNING generation   (state copied to RAM, restored
#                                                when there is room again)
#   3  fail ONE sequence and spill it (T0.3)    (only when 1 and 2 cannot help)
#
# The scenario below is the production shape at 1/160 scale: two generations
# that together need ~3100 cells on a 2048 pool.

TWO_DEEP_N_PREDICT = 1400
SUSPEND_LINE = re.compile(r"id\s+0 \| task \d+ \| KV pool full: suspending")


def _tokens(sp: ServerProcess, text: str) -> list:
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    return r.body["tokens"]


def _gen_tokens(sp: ServerProcess, prompt, id_slot: int, n_predict: int, out: list, done: dict, name: str):
    try:
        out.append(sp.make_request("POST", "/completion", data={
            "prompt": prompt,
            "id_slot": id_slot,
            "n_predict": n_predict,
            "ignore_eos": True,
            "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": True,
        }, timeout=300))
    except Exception as e:                      # a died server shows up here
        out.append(e)
    done[name] = time.time()


def _two_deep(log_path: str, extra_b: int = 0, env: dict | None = None):
    """A on slot 0 with a ~300-token prompt, B on slot 1 with a ~20-token one,
    both generating TWO_DEEP_N_PREDICT tokens with EOS ignored on a 2048 pool.
    A is the larger sequence throughout.

    extra_b adds tokens to B's prompt. Whether the batch that hits the wall has
    placed A's token before it fails (n_batch halves down to 1, so the last free
    cells go to whichever slot was batched first - A) depends on the parity of
    the free count at that moment, and that is what decides which sequence is
    the only one still pending. Both parities must give the same answer.

    Returns (a, b, log text, b finished before a)."""
    sp = _mk(log_path, n_ctx=2048, n_predict=4096)
    sp.debug = True                              # the ladder's tags are DBG lines
    saved = dict(os.environ)
    if env:
        os.environ.update(env)
    try:
        sp.start(timeout_seconds=120)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    try:
        _wait_ready(sp)
        log = LogReader(log_path)
        log.drain()

        prompt_a = _prompt_of(sp, 300)
        toks_b = _tokens(sp, SENTENCE * 3)[:20 + extra_b]
        assert len(toks_b) == 20 + extra_b

        a, b, done = [], [], {}
        ta = threading.Thread(target=_gen_tokens, args=(sp, prompt_a, 0, TWO_DEEP_N_PREDICT, a, done, "A"))
        tb = threading.Thread(target=_gen_tokens, args=(sp, toks_b, 1, TWO_DEEP_N_PREDICT, b, done, "B"))
        ta.start(); tb.start()
        _join_guarded([ta, tb], sp, log_path, 300)

        assert sp.process is None or sp.process.poll() is None, "server died under pool exhaustion"
        for name, out in (("A", a), ("B", b)):
            assert out, f"{name}: no response"
            assert not isinstance(out[0], Exception), f"{name}: {out[0]!r}"

        text = log.drain()
    finally:
        sp.stop()

    # PRECONDITION: the pool really ran out. Without this line the two requests
    # simply fit and nothing below is being tested.
    assert re.search(r"__TEST_TAG_POOL_(ADMIT_WAIT|SUSPEND)__", text), "the pool was never short: nothing waited or was suspended"

    return a[0], b[0], text, done["B"] < done["A"]


@pytest.mark.parametrize("extra_b", [0, 1])
def test_pool_exhaustion_suspends_the_largest_running_sequence(extra_b):
    """Rung 2. Two running sequences, nothing resident, the pool is full. The
    ladder must suspend the LARGEST running one (A, slot 0) with a copy and let
    the other keep decoding - not fail either of them. B, never interrupted,
    completes in full."""
    log_path = server_log_path()
    a, b, text, _ = _two_deep(log_path, extra_b=extra_b)

    report = f"A: HTTP {a.status_code}, B: HTTP {b.status_code}"
    assert "__TEST_TAG_POOL_EXHAUSTED_SPILL__" not in text, (
        f"rung 3 fired: a sequence was failed although a running one could have been suspended ({report})")
    assert SUSPEND_LINE.search(text), (
        f"the largest running sequence (A, slot 0) was not the one suspended ({report})")
    assert "offloaded sequence" in text, "the suspended sequence was not copied out of the pool"

    assert b.status_code == 200, f"the sequence that was kept running failed: {report}"
    assert b.body["timings"]["predicted_n"] == TWO_DEEP_N_PREDICT, (
        f"the surviving request was cut short: {b.body['timings']}")


@pytest.mark.parametrize("n_b", [2016, 2030])
def test_pool_exhaustion_suspends_a_generation_beside_a_deferred_prefill(n_b):
    """Rung 2 with the company outside the batch. A generates on slot 0 with a
    small prompt; while it runs, B arrives on slot 1 with a prompt that needs
    most of the pool. B's prefill chunks are batched with A's decode token; the
    chunk that no longer fits is deferred out of the batch (rung 0), and the
    retry finds A's single token alone in it and still unplaceable.

    Measured 2026-09-17 on the production server: an 86k generation alone in the
    batch next to a 242k prefill. Rung 2 used to refuse for lack of company in
    the batch, the prefill could be neither suspended (half in the KV) nor
    evicted (running), and the terminal rung answered the generation with a 500.
    The prefill IS the company: it is waiting for exactly the cells the
    generation holds. Required: A is suspended with a copy, B's prompt
    completes, nobody gets a 500, and A comes back and finishes.

    n_b sets where the wall lands relative to B's 256-token chunks; both
    parities must give the same answer. Which sequence is suspended depends on
    which is larger when the wall is hit (B once its prompt is in), so the test
    asks for a suspension, not for a particular victim."""
    log_path = server_log_path()
    sp = _mk(log_path, n_ctx=2048, n_predict=4096)
    sp.debug = True
    # production interleaves decode-only batches between prefill chunks; after the deferral those batches
    # carry the generation alone, with the prefill processing outside them - the shape rung 2 refused
    sp.decode_per_prefill = 8
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        log = LogReader(log_path)
        log.drain()

        # B's prompt needs more of the 2048 pool than A leaves (20 in, generating): its prefill is what
        # hits the wall, in its last chunk, while it still fits its own slot with the 8 tokens it asks for
        prompt_b = _tokens(sp, SENTENCE * 80)[:n_b]
        assert len(prompt_b) == n_b
        toks_a = _tokens(sp, SENTENCE * 3)[:20]

        a, b, done = [], [], {}
        ta = threading.Thread(target=_gen_tokens, args=(sp, toks_a, 0, TWO_DEEP_N_PREDICT, a, done, "A"))
        tb = threading.Thread(target=_gen_tokens, args=(sp, prompt_b, 1, 8, b, done, "B"))
        ta.start(); tb.start()                   # A's 20-token prompt is in and generating before B's 1900 are batched
        _join_guarded([ta, tb], sp, log_path, 300)

        assert sp.process is None or sp.process.poll() is None, "server died under pool exhaustion"
        for name, out in (("A", a), ("B", b)):
            assert out, f"{name}: no response"
            assert not isinstance(out[0], Exception), f"{name}: {out[0]!r}"

        text = log.drain()
    finally:
        sp.stop()

    assert re.search(r"__TEST_TAG_POOL_(ADMIT_WAIT|SUSPEND)__", text), "the pool was never short: nothing waited or was suspended"

    report = f"A: HTTP {a[0].status_code}, B: HTTP {b[0].status_code}"
    assert "__TEST_TAG_POOL_EXHAUSTED_SPILL__" not in text, (
        f"rung 3 fired: the generation was failed although it could have been suspended for the prefill ({report})")
    assert "KV pool full: suspending" in text, f"no running generation was suspended ({report})"
    assert "offloaded sequence" in text, "the suspended sequence was not copied out of the pool"

    assert b[0].status_code == 200, f"the prefill that was waiting for the cells failed: {report}"
    assert a[0].status_code == 200, f"the suspended generation did not come back: {report}"
    assert a[0].body["timings"]["predicted_n"] == TWO_DEEP_N_PREDICT, f"the suspended generation was cut short: {a[0].body['timings']}"


def test_pool_exhaustion_restores_the_suspended_sequence():
    """The restore side of the ladder. A was suspended for B; when B finishes,
    its finished conversation is all that stands between A's state and the
    room it needs. The resume must evict it (rung 1, to the prompt cache) and
    bring A back, so A completes in full too, after B: nobody errors."""
    log_path = server_log_path()
    a, b, text, b_first = _two_deep(log_path)

    report = f"A: HTTP {a.status_code}, B: HTTP {b.status_code}"
    assert "offloaded sequence" in text, f"precondition: nothing was suspended ({report})"

    assert a.status_code == 200 and b.status_code == 200, f"a request errored under pool pressure: {report}"
    assert "restored task" in text, "the suspended state never came back"
    assert "resumed at" in text, "the suspended generation never resumed"
    for name, r in (("A", a), ("B", b)):
        assert r.body["timings"]["predicted_n"] == TWO_DEEP_N_PREDICT, (
            f"{name} was cut short: {r.body['timings']}")
    assert b_first, "A came back before B was done with the pool"


def _wait_log(log: "LogReader", pattern: str, timeout_s: float, acc: list) -> bool:
    """Drains the log into acc until pattern appears in what was read."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        acc.append(log.drain())
        if re.search(pattern, "".join(acc)):
            return True
        time.sleep(0.05)
    return False


def test_cached_conversation_comes_back_beside_a_running_generation():
    """The restore side of the ladder, rung 3. C is a finished conversation in
    the prompt cache; A is generating a long reply and holds most of the pool
    with it. C's next turn arrives. Its cached state does not fit in what is
    free, nothing idle is left to evict, and the pool cannot grow. Prefilling
    C instead does not fit either: the prefill fills the pool and the batch
    ladder suspends A THEN, after most of C has been prefilled for nothing.

    Measured 2026-09-17 on GLM: a 115k-token conversation with a perfect cache
    hit was refused room, prefilled at 210 t/s, and 61k tokens and 5 minutes in
    the batch ladder suspended the 200k-token generation whose cells the
    restore had needed all along.

    So the restore ladder must take that suspension itself: A is suspended
    with a copy, C's state comes back (prompt_n is the new turn, not the whole
    conversation), and A resumes and completes in full once C is done."""
    log_path = server_log_path()
    sp = _mk(log_path, n_ctx=2048, n_predict=4096)
    sp.debug = True
    sp.n_gpu_layer = 0        # A has to still be generating when C's turn arrives: on a GPU it is done in 100 ms
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        log = LogReader(log_path)

        # three conversations that share no prefix: the cache must not match across them
        prompt_c = "Charlie. " + _prompt_of(sp, 900)
        prompt_d = "Delta. " + _prompt_of(sp, 60)
        prompt_a = "Alpha. " + _prompt_of(sp, 1200)

        n_c = len(_tokens(sp, prompt_c))

        # C: a finished conversation on slot 1 ...
        t_c1 = _complete(sp, prompt_c, id_slot=1)
        assert t_c1["prompt_n"] >= 900

        # ... pushed out of its sequence into the prompt cache by a newcomer on the same seat
        _complete(sp, prompt_d, id_slot=1)

        log.drain()
        acc = []

        # A: a long generation on slot 0, holding 1200+ cells while it runs
        n_predict_a = 300
        a, done = [], {}
        ta = threading.Thread(target=_gen_tokens, args=(sp, prompt_a, 0, n_predict_a, a, done, "A"))
        ta.start()
        assert _wait_log(log, r"id\s+0 \| task \d+ \| n_gen = \d+, n_remaining", 60, acc), "A never started generating"

        # C's next turn: 900 cached tokens that do not fit beside A and D
        t_c2 = _complete(sp, prompt_c + " And then the knight", id_slot=1)
        ta.join(timeout=300)
        acc.append(log.drain())
        text = "".join(acc)
    finally:
        sp.stop()

    assert a and not isinstance(a[0], Exception), f"A: {a!r}"

    # PRECONDITION: C's cached state was found and did not fit the free cells (else nothing below is exercised)
    assert "found better prompt" in text, "precondition: C's cached state was not found"
    assert re.search(r"failed to find \d+ available cells|more cells than the pool has free", text), (
        "precondition: the cached state fit without the ladder")

    assert t_c2["cache_n"] >= n_c - 1, (
        f"C was prefilled from scratch instead of restored: prompt_n={t_c2['prompt_n']}, cache_n={t_c2['cache_n']}")
    assert "__TEST_TAG_POOL_SUSPEND_FOR_ROOM__" in text, (
        "the restore was refused instead of suspending the running generation for it")

    assert a[0].status_code == 200, f"A failed: {a[0].body}"
    assert a[0].body["timings"]["predicted_n"] == n_predict_a, f"A was cut short: {a[0].body['timings']}"
    assert "resumed at" in text, "the suspended generation never resumed"


def test_cached_conversation_comes_back_beside_yielded_generations():
    """The restore ladder, rung 1b. Production shape: ONE slot, generations
    take turns on it by --slot-quantum, and a generation that yields "stays
    resident, zero copy" - mid-flight, unseated, holding every cell it has.
    C is a finished conversation in the prompt cache; A and B are two long
    generations alternating on the slot. C's next turn arrives while both are
    waiting resident. Its cached state does not fit in what is free, nothing
    finished is left to evict, nothing is SEATED for rung 3 to suspend, and the
    pool cannot grow.

    Measured 2026-10-07 on GLM: three conversations of 115k-190k tokens from
    one client; every turn of the one that had just been pushed to the cache
    was refused room ("333824 cells, 307999 held, 25825 free, 25825 reachable;
    it will be prefilled") while the two others sat resident, yielded, and was
    prefilled from scratch for 11-13 minutes - 152k tokens at 225 t/s - with a
    3.1 GB restore from RAM a copy away. pool_cells_reclaimable skipped every
    mid_flight() sequence and pool_suspend_for_room looked only at seated
    slots, so the ladder never saw the cells the batch ladder's
    pool_offload_waiting gives up every day.

    So the restore ladder must offload a waiting resident for the state coming
    back: C is restored (cache_n covers the conversation), the offloaded
    generation resumes, and A and B both complete in full."""
    log_path = server_log_path()
    sp = _mk(log_path, n_ctx=2048, n_predict=4096)
    sp.n_slots = 1
    sp.parallel_max = 1       # production pins the seats too: nothing else is ever SEATED when a turn comes back
    sp.slot_quantum = 32      # short turns: both generations are waiting resident most of the time
    sp.n_threads = 1          # keep the 260K model slow enough that A and B are still mid-flight when C returns
    sp.debug = True
    sp.n_gpu_layer = 0
    sp.start(timeout_seconds=120)
    try:
        _wait_ready(sp)
        log = LogReader(log_path)

        # four conversations that share no prefix: the cache must not match across them
        prompt_c = "Charlie. " + _prompt_of(sp, 1200)
        prompt_d = "Delta. " + _prompt_of(sp, 60)
        prompt_a = "Alpha. " + _prompt_of(sp, 500)
        prompt_b = "Bravo. " + _prompt_of(sp, 500)

        n_c = len(_tokens(sp, prompt_c))

        # C: a finished conversation on the one seat ...
        t_c1 = _complete(sp, prompt_c, id_slot=0)
        assert t_c1["prompt_n"] >= 1200

        # ... pushed out of its sequence into the prompt cache by a newcomer on the same seat
        _complete(sp, prompt_d, id_slot=0)

        log.drain()
        acc = []

        # A and B: two long generations on the single slot, taking turns by quantum
        n_predict = 400
        a, b, done = [], [], {}
        ta = threading.Thread(target=_gen_tokens, args=(sp, prompt_a, 0, n_predict, a, done, "A"))
        ta.start()
        assert _wait_log(log, r"n_gen = \d+, n_remaining", 60, acc), "A never started generating"
        tb = threading.Thread(target=_gen_tokens, args=(sp, prompt_b, 0, n_predict, b, done, "B"))
        tb.start()
        assert _wait_log(log, r"yielded the slot after \d+ tokens", 60, acc), (
            "A never yielded the slot to B: no generation is waiting resident")

        # C's next turn: 1200 cached tokens that do not fit beside two resident generations and D
        t_c2 = _complete(sp, prompt_c + " And then the knight", id_slot=0)
        ta.join(timeout=300)
        tb.join(timeout=300)
        acc.append(log.drain())
        text = "".join(acc)
    finally:
        sp.stop()

    for name, out in (("A", a), ("B", b)):
        assert out and not isinstance(out[0], Exception), f"{name}: {out!r}"

    # PRECONDITIONS: C's cached state was found, did not fit the free cells, and both generations were
    # waiting resident at the time (else nothing below is exercised)
    assert "found better prompt" in text, "precondition: C's cached state was not found"
    assert "a cached conversation coming back" in text, "precondition: the cached state fit without the ladder"
    assert "stays resident, zero copy" in text, "precondition: no generation ever yielded resident"

    assert t_c2["cache_n"] >= n_c - 1, (
        f"C was prefilled from scratch instead of restored: prompt_n={t_c2['prompt_n']}, cache_n={t_c2['cache_n']}")
    assert "__TEST_TAG_POOL_OFFLOAD_WAITING_FOR_ROOM__" in text, (
        "the restore was refused instead of offloading a waiting resident generation for it")
    assert "it will be prefilled" not in text, "the restore ladder gave up on a state it could have made room for"

    for name, out in (("A", a), ("B", b)):
        assert out[0].status_code == 200, f"{name} failed: {out[0].body}"
        assert out[0].body["timings"]["predicted_n"] == n_predict, f"{name} was cut short: {out[0].body['timings']}"
    assert "resumed at" in text, "the offloaded generation never resumed"


def test_pool_exhaustion_parks_a_prefill_when_no_generation_can_yield():
    """Rung 2b. A generates on slot 0 (the test hook keeps rung 2 from
    suspending it, as a prefill-shaped slot cannot be); B arrives with a
    1500-token prompt and is still prefilling when the 2048 pool is full.
    Nothing is finished, nothing is waiting, no generation may be suspended:
    on the old code rung 3 answered the prefill 500 ("Context size has been
    exceeded").

    Measured 2026-09-17 on GLM: three prefills (129k, 163k, 48k tokens) on a
    340k pool, and the 163k one - a 208k conversation 78% of the way in - got
    the 500.

    Now the prefill is parked: its prefix leaves with a copy, A goes on, and
    B resumes through the prompt loop from where it stopped (not from zero)
    once the pool has room. Both complete."""
    log_path = server_log_path()
    sp = _mk(log_path, n_ctx=2048, n_predict=4096)
    sp.n_gpu_layer = 0
    sp.debug = True
    saved = dict(os.environ)
    os.environ["LLAMA_SERVER_POOL_NO_SUSPEND"] = "1"
    try:
        sp.start(timeout_seconds=120)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    try:
        _wait_ready(sp)
        log = LogReader(log_path)
        log.drain()

        prompt_a = "Alpha. " + _prompt_of(sp, 600)
        prompt_b = "Bravo. " + _prompt_of(sp, 1500)

        out, done = {}, {}
        ta = threading.Thread(target=_gen_tokens, args=(sp, prompt_a, 0, 600, out.setdefault("A", []), done, "A"))
        ta.start()
        acc = []
        assert _wait_log(log, r"id\s+0 \| task \d+ \| n_gen = \d+, n_remaining", 60, acc), "A never started generating"

        tb = threading.Thread(target=_gen_tokens, args=(sp, prompt_b, 1, 4, out.setdefault("B", []), done, "B"))
        tb.start()
        for t in (ta, tb):
            t.join(timeout=300)

        assert sp.process is None or sp.process.poll() is None, "server died under pool exhaustion"
        acc.append(log.drain())
        text = "".join(acc)
    finally:
        sp.stop()

    for name in "AB":
        assert out[name], f"{name}: no response"
        assert not isinstance(out[name][0], Exception), f"{name}: {out[name][0]!r}"
    report = {name: out[name][0].status_code for name in "AB"}

    # PRECONDITION: the pool really ran out with the prefill in it
    assert re.search(r"__TEST_TAG_POOL_(ADMIT_WAIT|PARK_PREFILL)__", text), f"the pool was never short ({report})"

    assert "__TEST_TAG_POOL_EXHAUSTED_SPILL__" not in text, f"rung 3 fired: the prefill was failed instead of parked ({report})"
    assert "__TEST_TAG_POOL_PARK_PREFILL__" in text, f"no prefill was parked ({report})"
    assert re.search(r"parked at \d+ of \d+ prompt tokens", text), "the parked prefill did not leave its seat"
    m = re.search(r"resumed prefill at (\d+) of (\d+) prompt tokens", text)
    assert m, "the parked prefill never resumed"
    assert 0 < int(m.group(1)) < int(m.group(2)), f"the resume did not continue from the parked prefix: {m.group(0)}"

    for name in "AB":
        assert report[name] == 200, f"{name} failed: {out[name][0].body}"
    for name, n in (("B", 4), ("A", 600)):
        assert out[name][0].body["timings"]["predicted_n"] == n, f"{name} was cut short: {out[name][0].body['timings']}"
