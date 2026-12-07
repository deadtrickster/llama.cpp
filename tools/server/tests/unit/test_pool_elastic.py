import os
import re
import tempfile
import threading

from utils import *

# [pool] The KV cell count is no longer fixed by -c. Under --kv-unified the pool
# STARTS at -c and moves at runtime: it grows when a conversation needs cells
# the pool does not have (its prompt at admission, a batch that found no room,
# a suspended state coming back) and shrinks when a sequence id is needed and
# the device has no memory for it (the id trade cannot be driven on CPU, where
# the device reports no memory; that path is covered by the CUDA run in the
# report, not here). One constant remains: --pool-min-ctx cells plus one id's
# fixed cost are held back on every device, so one conversation can always
# make progress. --pool-static pins the pool for anyone who wants that.
#
# What this file proves on CPU, against a 512-cell start:
#   - a prompt larger than the pool is admitted and completes: the pool grew for it
#     (before: "input (N tokens) is larger than the max context size (512 tokens)")
#   - two conversations that together exceed the pool are both served
#   - --pool-static keeps the old refusal: -c is exactly what it was
#
# NOTE: run with PORT set to something free below 32768, e.g.
#   PORT=51920 pytest unit/test_pool_elastic.py

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

START = 512      # -c: the ceiling the pool may grow to
FLOOR = 256      # where it starts: --pool-min-ctx, derived from -b 256 here


def _mk(log_path: str, n_slots: int = 1, pool_static: bool = False) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = n_slots
    sp.n_ctx = START            # where the pool starts; n_ctx_train of tinyllama2 is 2048
    sp.n_batch = 256
    sp.kv_unified = True
    sp.n_predict = 8
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.spec_type = "none"
    sp.pool_static = pool_static
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _complete(sp: ServerProcess, prompt: str):
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 8, "temperature": 0.0, "cache_prompt": True})


def _grow_lines(log: str):
    return re.findall(r"\[pool\] (\d+) -> (\d+) cells", log)


def test_prompt_larger_than_the_pool_grows_it():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "server.log")
        sp = _mk(log)
        sp.start(timeout_seconds=180)
        try:
            assert f"[pool] elastic: starts at {FLOOR} cells" in _log(log)

            prompt = _prompt_of(sp, 700)
            r = _complete(sp, prompt)
            assert r.status_code == 200, r.body
            assert r.body["tokens_evaluated"] >= 700

            # the first resize is the start (-c down to the floor); the grows follow, a quarter at a time
            grows = [(int(a), int(b)) for a, b in _grow_lines(_log(log)) if int(b) > int(a)]
            assert grows, "no [pool] resize line: the pool did not grow for a 700-token prompt"
            assert grows[0][0] == FLOOR
            assert grows[-1][1] >= 768, f"grew to {grows[-1][1]}, which does not hold 700 tokens"
            assert all(n_to % 256 == 0 for _, n_to in grows)
        finally:
            sp.stop()


def test_two_conversations_beyond_the_pool_are_both_served():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "server.log")
        sp = _mk(log, n_slots=2)
        sp.start(timeout_seconds=180)
        try:
            prompt = _prompt_of(sp, 400)
            results = [None, None]

            def go(i):
                results[i] = _complete(sp, prompt + ("A" if i == 0 else "B"))

            ts = [threading.Thread(target=go, args=(i,)) for i in range(2)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()

            for i in range(2):
                assert results[i].status_code == 200, results[i].body
                assert results[i].body["tokens_evaluated"] >= 400

            text = _log(log)
            grows = _grow_lines(text)
            assert grows, "two 400-token conversations on a 512-cell pool: nothing grew"
            assert int(grows[-1][1]) >= 1024, f"pool ended at {grows[-1][1]} cells, which does not hold both"
            assert "is larger than the max context size" not in text
        finally:
            sp.stop()


def test_pool_static_keeps_the_old_refusal():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "server.log")
        sp = _mk(log, pool_static=True)
        sp.start(timeout_seconds=180)
        try:
            assert "[pool] static: 512 cells" in _log(log)

            prompt = _prompt_of(sp, 700)
            r = _complete(sp, prompt)
            assert r.status_code == 400, r.body
            assert "context size" in str(r.body)
            assert not _grow_lines(_log(log))
        finally:
            sp.stop()


# ---------------------------------------------------------------------------------------------------------
# [pool-restore] The other direction of the trade, and the conversation that has to come BACK.
#
# From the production log of 2026-09-07 night (GLM-5.3-Flash, glm-all @ 9de4a257f), verbatim:
#
#   pool_resize: [pool] 327680 -> 204544 cells (79333 held, 4 ids of 4): one more sequence id
#   prompt cache: save = 0, load = 1, ... 157 entries / 7584.7 MiB
#   E state_read_meta: failed to find 140667 available cells in kv cache
#   E state_seq_set_data: error loading state: failed to restore kv cache
#   W slot prompt_load: id 0 | task -1 | failed to load prompt from cache
#   launch_slot_: id 0 | task 14997        <- full 141k prefill, 8.4 minutes
#
# The pool shrank to buy a sequence id. One second later a cached conversation needing 140,667 cells tried
# to restore into ~125,000 free ones, failed - a restore is all-or-nothing - and was prefilled from scratch:
# 506 s at 278 t/s, past the client's 300 s timeout, so the client retried and the whole thing looped.
#
# Two defects, two tests:
#   (a) the shrink counted unheld cells as idle. They are the capacity a cached conversation needs to come
#       back. The floor a shrink leaves is now the larger of --pool-min-ctx and the largest entry the prompt
#       cache could hand back (its RAM tier: what --cache-ram says is hot), plus the batch margin.
#   (b) the restore was not a pool-grow hook. A cached conversation that finds too few cells now asks the
#       pool for them - grown from the device, idle ids given back, finished residents evicted - and is
#       prefilled only when none of that can be had.
#
# The id trade cannot be driven on CPU (the CPU buffer type has no device to say no, and a plain-KV model
# prices an id at nothing), so these run under LLAMA_SERVER_POOL_SELFTEST=<budget_mib>:<id_mib>, which
# prices the device-less buffer type as a device of that size with that much per id - inert on CUDA. The
# numbers below are worked from stories260K's 640 bytes per cell, padding of 256 and --pool-min-ctx 256
# (derived from -b 256). llama_n_ctx_cost prices a cell at 1,152 bytes here (640 of KV plus the compute
# buffer's share). The pool starts at the floor and grows with A to 2304 cells, 2.6 MiB; one id 1.25 MiB;
# a raise needs the id plus one more in reserve, 2.4 MiB, and the fake device of 5.75 MiB has 1.9 MiB free,
# so B's raise is refused, the shrink gives back the 364 idle cells (to 2048) and A is evicted for the id.
# C's raise is refused the same way, and the shrink then has A in the cache to leave room for: 2048 cells
# hold 1943 plus the margin and B, nothing is idle beyond that floor, and the seat goes to C when B is done.
#
# What is asserted is the LOG LINE (the state_read_meta error must not appear) and the TOKEN COUNTS
# (prompt_n 1, cache_n the conversation): a silent full prefill answers correctly, and a test that only
# checks the answer passes on the defect.
# ---------------------------------------------------------------------------------------------------------

import time

PROMPT_B = "In a small village by the sea an old fisherman mended his nets every morning"
PROMPT_C = "The mountain pass was closed by snow and the travellers waited in the inn"

POOL_R    = 3072
SELFTEST  = "5.75:1.25"
N_A       = 1900       # tokens in the cached conversation; n_ctx_train of tinyllama2 is 2048


def _mk_r(log_path: str, cache_dir: str, selftest: bool) -> ServerProcess:
    # LLAMA_TESTS_KEEP_LOGS=<dir>: keep the server logs there instead of the temp dir, to read after a run
    keep = os.environ.get("LLAMA_TESTS_KEEP_LOGS")
    if keep:
        log_path = os.path.join(keep, f"{os.getpid()}-{os.path.basename(os.path.dirname(log_path))}-{os.path.basename(log_path)}")
    sp = _mk(log_path)
    sp.n_ctx = POOL_R
    sp.n_threads = 1               # slow enough that B is still generating when C arrives
    sp.cache_ram = 100
    sp.slot_save_path = cache_dir  # the disk tier: test (b) hands the entry across a restart
    sp.debug = True
    # the fake device prices buffer types WITHOUT a device: on a CUDA build the cells would sit on a real
    # card and nothing here would bite, so these run with no card in sight, at the CPU buffer's price
    sp.n_gpu_layer = 0
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if selftest:
        sp.env["LLAMA_SERVER_POOL_SELFTEST"] = SELFTEST
    return sp


def _gen(sp: ServerProcess, prompt: str, n_predict: int):
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": True,
        "ignore_eos": True}, timeout=120)


def _shrink_lines(log: str):
    """(from, to, held) of every shrink the pool made for an id"""
    res = []
    for m in re.finditer(r"\[pool\] (\d+) -> (\d+) cells \((\d+) held, .*\): one more sequence id", log):
        n_from, n_to, held = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if n_to < n_from:
            res.append((n_from, n_to, held))
    return res


def _pressure(sp: ServerProcess):
    """B holds the only seat with a long generation and C arrives while it runs: C needs an id, the fake
    device cannot pay for it without cells, and the pool is asked to shrink - the trade the production
    log shows. Whoever is in the prompt cache at that moment is what the shrink has to leave room for."""
    res = {}

    def go(k, prompt, n):
        res[k] = _gen(sp, prompt, n)

    tb = threading.Thread(target=go, args=("B", PROMPT_B, 1000))
    tb.start()
    time.sleep(0.05)
    tc = threading.Thread(target=go, args=("C", PROMPT_C, 600))
    tc.start()
    for t in (tb, tc):
        t.join()
    for k in "BC":
        assert res[k].status_code == 200, (k, res[k].body)


def _cache_a_then_pressure(sp: ServerProcess, prompt_a: str):
    """A is served in full on the one id there is and stays resident. B arrives and needs that id: the raise
    is asked first - the pool gives back what is idle beyond A's HELD cells, the id still does not fit -
    and A is evicted into the prompt cache for it. Then the pressure phase, with A in the cache. No request
    may precede A here: a sequence left by one would hold the id and make A's arrival the raise.
    Returns A's token count."""
    r = _gen(sp, prompt_a, 4)
    assert r.status_code == 200, r.body
    n_a = r.body["tokens_evaluated"]
    assert n_a >= N_A

    _pressure(sp)

    return n_a


def _after_a_is_cached(log: str, n_a: int) -> str:
    """the log from the moment A entered the prompt cache. Before it A is resident and its cells are HELD,
    so a shrink there is judged against --pool-min-ctx, correctly; the floor is about entries in the cache"""
    for m in re.finditer(r"purging (?:slot|sequence) \d+ with (\d+) tokens \(saved to the prompt cache", log):
        if int(m.group(1)) >= n_a:
            return log[m.start():]
    raise AssertionError(f"the {n_a}-token conversation never entered the prompt cache: nothing is proven")


def _return_of_a(sp: ServerProcess, prompt_a: str):
    r = _gen(sp, prompt_a, 4)
    assert r.status_code == 200, r.body
    return r.body["timings"]


def test_shrink_keeps_room_for_the_largest_cached_conversation():
    """(a) A shrink for an id may not take the cells the largest entry in the prompt cache's RAM tier
    needs to come back. Every shrink line must leave held + that entry + the batch margin, and A must
    return from its cells."""
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "server.log")
        cache_dir = os.path.join(d, "cache")
        os.mkdir(cache_dir)
        sp = _mk_r(log, cache_dir, selftest=True)
        sp.start(timeout_seconds=180)
        try:
            prompt_a = _prompt_of(sp, N_A)
            n_a = _cache_a_then_pressure(sp, prompt_a)

            text = _after_a_is_cached(_log(sp.log_path), n_a)
            shrinks = _shrink_lines(text)
            refused = "idle beyond the floor" in text
            assert shrinks or refused, \
                "the id trade never ran (no shrink, no refusal): the self-test hook did not bite, nothing is proven"
            for n_from, n_to, held in shrinks:
                assert n_to >= held + n_a + 2, \
                    f"[pool] {n_from} -> {n_to} with {held} held leaves no room for the {n_a}-token cached conversation"

            t = _return_of_a(sp, prompt_a)
            text = _log(sp.log_path)
            assert "available cells in kv cache" not in text, "state_read_meta could not place the cached conversation"
            assert "failed to load prompt from cache" not in text
            assert t["prompt_n"] == 1 and t["cache_n"] == n_a - 1, \
                f"A was prefilled again instead of restored: prompt_n={t['prompt_n']}, cache_n={t['cache_n']}"
        finally:
            sp.stop()


def test_cached_conversation_larger_than_the_pool_grows_it_back():
    """(b) The entry is on DISK - handed across a restart, which is how production's index looks - so the
    floor (RAM tier) does not cover it and the shrink goes below it: that is the incident. The restore must
    then grow the pool back rather than prefill 1,900 tokens."""
    with tempfile.TemporaryDirectory() as d:
        cache_dir = os.path.join(d, "cache")
        os.mkdir(cache_dir)

        log1 = os.path.join(d, "server1.log")
        sp = _mk_r(log1, cache_dir, selftest=False)
        sp.start(timeout_seconds=180)
        try:
            prompt_a = _prompt_of(sp, N_A)
            r = _gen(sp, prompt_a, 4)
            assert r.status_code == 200, r.body
            n_a = r.body["tokens_evaluated"]
            r = _gen(sp, PROMPT_B, 4)          # pushes A into the prompt cache
            assert r.status_code == 200, r.body
        finally:
            sp.stop()                          # a clean shutdown spills the cache to disk

        log2 = os.path.join(d, "server2.log")
        sp = _mk_r(log2, cache_dir, selftest=True)
        sp.start(timeout_seconds=180)
        try:
            _pressure(sp)              # A stays on disk: nothing here touches it before the shrink

            # the pool of the new server started at the floor and grew only for B and C: it is below the
            # entry on disk, which the floor (RAM tier) never covered. (Before the pool started minimal
            # the situation came from a shrink for an id; the fact is the same: too few cells for A.)
            text = _log(sp.log_path)
            sizes = [int(b) for _, b in _grow_lines(text)]
            assert sizes and sizes[-1] < n_a + 2, \
                f"the pool holds the {n_a}-token entry already ({sizes}): the situation was not created, nothing is proven"

            t = _return_of_a(sp, prompt_a)
            text = _log(sp.log_path)
            assert "available cells in kv cache" not in text, "state_read_meta could not place the cached conversation"
            assert "failed to load prompt from cache" not in text
            assert t["prompt_n"] == 1 and t["cache_n"] == n_a - 1, \
                f"A was prefilled again instead of restored: prompt_n={t['prompt_n']}, cache_n={t['cache_n']}"
            assert re.search(r"\[pool\] \d+ -> \d+ cells .*: a cached conversation coming back", text), \
                "the pool did not grow for the restore"
        finally:
            sp.stop()


# ---------------------------------------------------------------------------------------------------------
# [seq] the id a resume is handed lives nowhere until the restore lands. Measured 2026-09-17 on GLM: the
# resume of a suspended 200k-token generation acquired id 3 by raising the ceiling to 4, asked the pool to
# grow for its cells, and the grow's own shrink rung - "cells short, ids idle: give the idle ids back" -
# saw no record holding 3 and lowered the ceiling to 3 again. The restore into id 3 failed, its clean-up
# seq_rm(3) hit common_memory's abort, and the server dumped core with three conversations on it.
#
# Driven here with the fake device: ids cost nothing (every raise succeeds) and the pool has a budget it
# reaches with A and B on it. A is suspended for B; D takes A's id while A waits; A's resume then has to
# raise for an id and cannot grow for its cells.
# ---------------------------------------------------------------------------------------------------------

def _wait_for(path: str, pattern: str, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if re.search(pattern, _log(path)):
            return True
        time.sleep(0.05)
    return False


def test_resume_keeps_the_id_it_was_handed_when_the_pool_cannot_grow():
    log = server_log_path()
    sp = _mk(log)
    sp.n_ctx = 4096           # the budget is the wall, not -c; a seat still holds at most n_ctx_train (2048)
    sp.n_threads = 1
    sp.n_gpu_layer = 0
    sp.debug = True
    # no CUDA device at all (a CUDA build otherwise puts the host copies on CUDA_Host, at another price):
    # 1.2 KiB per cell on the CPU buffer, 2048 cells (2.4 MiB) fit the 2.5 MiB and 2304 do not; an id is free
    sp.env = {"LLAMA_SERVER_POOL_SELFTEST": "2.5:0", "CUDA_VISIBLE_DEVICES": ""}
    sp.start(timeout_seconds=120)
    try:
        prompt_a = "Alpha. " + _prompt_of(sp, 1500)
        prompt_b = "Bravo. " + _prompt_of(sp, 20)
        prompt_d = "Delta. " + _prompt_of(sp, 1000)

        res = {}

        def go(k, prompt, n):
            try:
                res[k] = _gen(sp, prompt, n)
            except Exception as e:      # a died server shows up here
                res[k] = e

        # A ends under a seat's 2048; A and B together do not fit the budget, so A is suspended for B
        ta = threading.Thread(target=go, args=("A", prompt_a, 500))
        ta.start()
        assert _wait_for(log, r"id\s+0 \| task \d+ \| n_gen = \d+, n_remaining", 60), "A never started generating"
        tb = threading.Thread(target=go, args=("B", prompt_b, 600))
        tb.start()

        assert _wait_for(log, r"offloaded sequence \d+ mid-flight", 120), "the pool never suspended anyone"

        # D takes the id A gave up and stays resident on it: A's resume has to raise for an id
        r = _gen(sp, prompt_d, 4)
        assert r.status_code == 200, r.body

        ta.join(timeout=300)
        tb.join(timeout=300)
        text = _log(log)
    finally:
        sp.stop()

    for k in "AB":
        assert k in res, f"{k}: no response"
        assert not isinstance(res[k], Exception), f"{k}: the server died: {res[k]!r}"

    # PRECONDITIONS: A's resume raised the ceiling for its id, and the pool could not grow for its cells
    assert text.find("raised the sequence ceiling to 3") >= 0, "the resume never needed a raise: nothing is proven"
    assert re.search(r"more do not fit \(resuming a suspended generation\)", text), "the pool grew for the resume: nothing is proven"

    # the crash this guards: the id the resume was handed must not be taken back WHILE THE RESTORE IS IN
    # FLIGHT. seq_id_reserved holds it across seq_restore_with_room, so the shrink rung inside a grow there
    # cannot lower the ceiling below it (the original abort: "invalid seq_id (3) - larger than n_seq_max (3)"
    # then seq_rm(3) -> GGML_ASSERT). Between resume ATTEMPTS the id is genuinely free and the ceiling may
    # drop and re-raise - that is fine, and with the resume hysteresis (a batch of growth) the resume waits
    # across several passes, so a lowering between the first raise and the eventual restore is expected. The
    # invariant is the absence of the crash, and that the state comes back and completes
    assert "larger than n_seq_max" not in text, "the resume's id was taken back mid-restore"
    assert "failed to restore target KV state" not in text
    assert "restored task" in text, "the suspended generation never came back"
    assert "resumed at" in text, "the suspended generation never resumed"

    assert res["A"].status_code == 200, f"A: {res['A'].body}"
    assert res["A"].body["timings"]["predicted_n"] == 500, f"A was cut short: {res['A'].body['timings']}"
    assert "resumed at" in text, "the suspended generation never resumed"


# ---------------------------------------------------------------------------------------------------------
# [pool] the wall. Measured 2026-09-17 15:32-15:47 on GLM, a 208k prefill and a 128k generation on a pool at
# its VRAM ceiling: every ~6 s the generation was suspended (2.5 GB out), the pool grew by the 256 cells
# that still fit - re-staging all 199k live cells through host RAM, 1.6 s - the generation was restored
# into exactly that room (2.5 GB back), decoded 16 tokens, and was suspended again. 2.5 s of every 6 s
# inside a copy, and the third conversation on the server decoding at 3 t/s through it.
#
# The rule these two tests hold, after the 2026-12-06 measurement on darwin-0 (3 conversations of ~150k
# tokens, a 460032-cell pool fully held): a grow is geometric - a quarter of the pool, then half of that,
# ... - and never adds fewer cells than the floor while another sequence holds cells the ladder could move.
# The floor is --pool-min-grow, derived as one batch and never less than a 64th of the pool. On the base the
# quarter step was refused at the wall and the padded exact need still fit, so the pool grew by 256 cells -
# one step's worth - every ~5 s, each a 3.2 s re-staging of every live cell: 300 resizes, 668 s, ~60% of
# decode stalled. When no step worth a resize fits, the ladder moves a sequence instead.
# ---------------------------------------------------------------------------------------------------------

def _crumb_grows(log: str, n_batch: int):
    """grows taken from a pool size a larger target was refused for, under the floor of that size, while more
    than one sequence held cells - a crumb whose resize re-stages every live cell for a step's worth of cells"""
    refused = set(int(m.group(1)) for m in re.finditer(r"\[pool\] (\d+) -> \d+ cells does not fit", log))
    res = []
    for m in re.finditer(r"pool_resize: \[pool\] (\d+) -> (\d+) cells \(\d+ held, (\d+) ids of", log):
        a, b, ids = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if b > a and a in refused and ids >= 2 and b - a < max(n_batch, a // 64):
            res.append((a, b, b - a))
    return res


def _two_generations(sp: ServerProcess, n_a: int, n_b: int, gen: int):
    """A then B, both generating `gen` tokens with EOS ignored; B starts once A generates."""
    log = sp.log_path
    res = {}

    def go(k, prompt, n):
        try:
            res[k] = _gen(sp, prompt, n)
        except Exception as e:      # a died server shows up here
            res[k] = e

    prompt_a = "Alpha. " + _prompt_of(sp, n_a)
    prompt_b = "Bravo. " + _prompt_of(sp, n_b)
    ta = threading.Thread(target=go, args=("A", prompt_a, gen))
    ta.start()
    assert _wait_for(log, r"id\s+\d+ \| task \d+ \| n_gen = \d+, n_remaining", 60), "A never started generating"
    tb = threading.Thread(target=go, args=("B", prompt_b, gen))
    tb.start()
    ta.join(timeout=300)
    tb.join(timeout=300)
    for k in "AB":
        assert k in res, f"{k}: no response"
        assert not isinstance(res[k], Exception), f"{k}: the server died: {res[k]!r}"
    return res


def _n_generations(sp: ServerProcess, convs, gen: int):
    """conversations (name, prompt tokens) generating `gen` tokens each with EOS ignored, started one
    after another once the previous one generates"""
    log = sp.log_path
    res = {}

    def go(k, prompt, n):
        try:
            res[k] = _gen(sp, prompt, n)
        except Exception as e:      # a died server shows up here
            res[k] = e

    threads = []
    for k, n_prompt in convs:
        t = threading.Thread(target=go, args=(k, f"{k}. " + _prompt_of(sp, n_prompt), gen))
        t.start()
        threads.append(t)
        _wait_for(log, rf"task \d+ \| n_gen = 1,", 30)
        time.sleep(0.05)
    for t in threads:
        t.join(timeout=300)
    for k, _ in convs:
        assert k in res, f"{k}: no response"
        assert not isinstance(res[k], Exception), f"{k}: the server died: {res[k]!r}"
    return res


# NOTE the crumb test reproduces the same two crumbs at the wall in every run of this shape on the base
# (measured 4 runs), and the production log is the primary evidence (2026-12-06 on darwin-0: 300 resizes,
# 668 s, ~60% of decode stalled). The second test is a guard: what a refused grow must not do is strand the
# batch, and that half of the story was fixed before this change.
WALL_BUDGET = "6.0"    # MiB of fake device; the shape below reaches the wall with all three on it
WALL_BATCH  = 512      # n_batch: the derived floor here, which a 256-cell crumb is under
WALL_GEN    = 700      # what each conversation generates (--n-predict is a CAP on the request's n_predict)
def test_a_grow_at_the_wall_is_geometric_not_a_crumb():
    log = server_log_path()
    sp = _mk(log, n_slots=3)
    sp.n_ctx = 2048
    sp.n_batch = WALL_BATCH
    sp.n_predict = WALL_GEN
    sp.n_threads = 1
    sp.n_gpu_layer = 0
    sp.debug = True
    # measured on this fixture: 1.1-1.6 KiB per cell, so 6 MiB holds ~3600 cells - three conversations of 1000
    # prompt tokens fit, their generation does not: the quarter step is refused at the wall and the padded
    # exact need (256 cells for a step that wanted 1) fit on the base, every step, for a full re-staging of
    # every live cell each time
    sp.env = {"LLAMA_SERVER_POOL_SELFTEST": WALL_BUDGET + ":0", "CUDA_VISIBLE_DEVICES": ""}
    sp.start(timeout_seconds=120)
    try:
        res = _n_generations(sp, [("A", 1000), ("B", 1000), ("C", 1000)], WALL_GEN)
        text = _log(sp.log_path)
    finally:
        sp.stop()

    for k in "ABC":
        assert res[k].status_code == 200, f"{k}: {res[k].body}"

    # PRECONDITION: the pool met the wall with more than one sequence holding cells. Either the grow was
    # refused (base: "stays at ... do not fit") or a crumb was turned down for the ladder (fixed)
    crumbs_refused = re.search(r"\[pool\] stays at \d+ cells: a crumb under --pool-min-grow (\d+) with (\d+) sequences", text)
    assert re.search(r"\[pool\] stays at \d+ cells: \d+ more do not fit", text) or crumbs_refused, (
        "the pool never met the fake device's wall: nothing is proven: "
        f"{[l for l in text.splitlines() if '[pool]' in l][-6:]}")

    crumbs = _crumb_grows(text, WALL_BATCH)
    assert not crumbs, (
        "the pool grew by crumbs at the wall - each one re-stages every live cell for a step's worth of cells: "
        f"{crumbs}; the ladder had a move ({[l for l in text.splitlines() if 'purge' in l or 'suspend' in l][-3:]})")


def test_a_resize_copies_a_layer_in_one_batch_not_a_row_at_a_time():
    """A cache without flash attention keeps V transposed, so a resize moves one slice per embedding row per
    layer. Each of those used to be its own synchronize (ggml_backend_cuda_buffer_cpy_tensor syncs the stream
    after every copy): 28,700 copies of 37 KiB, 226 ms for 1 GiB on card 2, and 2.85 s for the 10 GiB grow on
    darwin@1. The copies of a layer go to the backend in one batch now, which it synchronizes once.

    At the server's DEFAULT verbosity, and read off the server's own [pool] line: libllama logs at INFO, which
    common/log.cpp drops below --verbose, and the resize on darwin@1 that needed this was logged without it."""
    log = server_log_path()
    sp = _mk(log, n_slots=1)
    sp.n_ctx = 2048
    sp.n_batch = 256
    sp.fa = "off"              # no flash attention: a transposed V, one copy per embedding row
    sp.n_threads = 1
    sp.n_gpu_layer = 0
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.start(timeout_seconds=120)
    try:
        r = _gen(sp, "Alpha. " + _prompt_of(sp, 1500), 4)
        assert r.status_code == 200, r.body
        text = _log(sp.log_path)
    finally:
        sp.stop()

    # every phase line in the log must be the server's own: if libllama's INFO were reaching the log (it is
    # dropped below --verbose) the test would be proving the library's verbosity, not the server's report
    reported = [l for l in text.splitlines() if "packed=" in l]
    assert reported, f"nothing reported the resize phases: {[l for l in text.splitlines() if '[pool]' in l][-4:]}"
    assert all("[pool]" in l for l in reported), f"a phase line came from libllama's INFO, not the server: {reported[:2]}"

    line = [l for l in reported if re.search(r"\[pool\] \d+ -> \d+ cells .* resize \d+->\d+ ", l)]
    assert line, f"the server's [pool] line carried no resize phases: {reported[:2]}"

    phases = dict(re.findall(r"(\w+)=(-?[\d.]+)(?:ms|MiB)?", line[-1].split(" resize ", 1)[1]))
    for key in ("wall", "sync", "sched", "total", "plan", "probe", "ctx", "alloc", "clear",
                "move", "fence", "stage", "unstage", "drop", "install", "free", "other"):
        assert key in phases, f"phases are missing {key}=: {line[-1]}"

    copies, batches, vrows = int(phases["copies"]), int(phases["batches"]), int(phases["vrows"])
    assert float(phases["moved"]) > 0 and copies > 0, phases
    assert vrows > 0, f"this fixture did not produce a transposed V move: {phases}"
    assert 0 < batches < copies // 2, (
        f"{copies} copies went to the backend in {batches} batch(es): a batch is one synchronize, so this is a "
        "synchronize per copy again - at 28,700 rows that is seconds per resize")


def test_a_refused_grow_hands_the_turn_to_the_ladder_and_never_strands_the_decode():
    """--pool-min-grow 8192 refuses every fallback grow at this wall. What a refused grow must not do is strand
    the batch: on 2026-09-18 it drove the n_batch halving retry, a slot's logit row fell outside the decoded
    sub-batch, and sampling aborted the server - "get_logits_ith: invalid logits id", then a GGML_ASSERT, with
    the process hung on its port (tools/server/POOL-SCHEDULER.md). Admission now happens before the batch is
    built and ret = 1 fails one slot; the ladder moves a sequence and the server keeps answering."""
    log = server_log_path()
    sp = _mk(log, n_slots=3)
    sp.n_ctx = 2048
    sp.n_batch = WALL_BATCH
    sp.n_predict = WALL_GEN
    sp.pool_min_grow = 8192
    sp.n_threads = 1
    sp.n_gpu_layer = 0
    sp.debug = True
    sp.env = {"LLAMA_SERVER_POOL_SELFTEST": WALL_BUDGET + ":0", "CUDA_VISIBLE_DEVICES": ""}
    sp.start(timeout_seconds=120)
    try:
        res = _n_generations(sp, [("A", 1000), ("B", 1000), ("C", 1000)], WALL_GEN)
        # the server still serves after the wall: a refused grow that stranded the decode would leave the
        # process spinning on its port with nothing in flight (the 2026-09-18 shape)
        after = _gen(sp, "Delta. " + _prompt_of(sp, 200), 8)
        text = _log(sp.log_path)
    finally:
        sp.stop()

    for k in "ABC":
        assert not isinstance(res[k], Exception), f"{k}: the server died: {res[k]!r}"
        assert res[k].status_code == 200, f"{k}: {res[k].body}"
    assert after.status_code == 200, f"the server stopped answering after the wall: {after.status_code} {after.body}"

    # PRECONDITION: grows really were refused at the wall, and the ladder answered for them
    assert re.search(r"\[pool\] stays at \d+ cells: .*a crumb under --pool-min-grow 8192 with \d+ sequences", text), \
        f"nothing was refused, nothing is proven: {[l for l in text.splitlines() if '[pool]' in l][-6:]}"
    assert re.search(r"(purging (slot|sequence)|offloaded sequence|suspending)", text), \
        f"the ladder never moved a sequence for a refused grow: {[l for l in text.splitlines() if '[pool]' in l][-6:]}"

    for bad in ("invalid logits id", "get_logits_ith", "GGML_ASSERT", "fatal error", "terminate called"):
        assert bad not in text, f"a refused grow aborted the server: {bad!r} in the log"


def test_suspended_generation_waits_for_a_batch_of_room():
    log = server_log_path()
    sp = _mk(log, n_slots=3)
    sp.n_ctx = 8192
    sp.n_batch = 512
    sp.pool_min_grow = 256      # crumbs allowed: this test is about the resume, not the grow
    sp.n_threads = 1
    sp.n_gpu_layer = 0
    sp.debug = True
    # 1.6 KiB per cell, 0.8 MiB used at 768: free(N) = 8.4 - 0.8 - (N - 768) / 640. A batch's grow at the wall
    # asks for 256 cells plus the --pool-min-ctx reserve (512 cells, 0.8): the last one it takes leaves
    # 0.8..1.2 free. The resume of a suspended generation asks without the reserve - its own cells are
    # free - and at this pool size the quarter step (2+ MiB) never fits, so it asks for exactly what it
    # needs: 256 cells, 0.4, fits. The old code restored the generation into that and took it out again
    # a few tokens later; now it needs an eighth of the pool of growth and waits for a generation to end
    sp.env = {"LLAMA_SERVER_POOL_SELFTEST": "7.4:0", "CUDA_VISIBLE_DEVICES": ""}
    sp.start(timeout_seconds=120)
    try:
        # three conversations of ~1721 cells on a wall near 4500 (7.4 MiB: with the KV counting its own free cells - stage 1 - the old 8.4 put the wall at the last 40 tokens and nothing had to be suspended): the third's growth fills it
        res = _n_generations(sp, [("A", 1000), ("B", 1000), ("C", 1000)], 700)
        text = _log(log)
    finally:
        sp.stop()

    # every resume must be worth its two copies: the sequence generates at least a quarter of the batch
    # (the room is shared with the other generations) before it is suspended again
    events = re.findall(r"(resumed at|offloaded sequence \d+ mid-flight \(task \d+,) (\d+) (generated tokens|tokens in)", text)
    assert any(e[0] == "resumed at" for e in events), "precondition: nothing was suspended and resumed, nothing is proven"
    last_resume = None
    for kind, n, _ in events:
        n = int(n)
        if kind == "resumed at":
            last_resume = n
        elif last_resume is not None:
            assert n - last_resume >= 128, (
                f"the suspended generation flip-flopped: resumed at {last_resume} tokens and suspended again at {n}")
            last_resume = None
    for k in "ABC":
        assert res[k].status_code == 200, f"{k}: {res[k].body}"
