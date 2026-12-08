import json
import os
import re
import threading
import time

import requests
from utils import *

# --prefill-order picks which waiting prompt spends a capped prefill pass (the pass --prefill-chunk cuts).
# 'rotate' (default) is today's rule: with --prefill-fair the prompt that has gone longest without a chunk,
# without it the first slot in slot order. 'srf' gives the pass to the prompt with the fewest tokens left, so a
# short prompt arriving behind a deep one is answered in its own passes; the starvation that causes is bounded
# by ageing a prompt with how long it has gone without a chunk - --prefill-max-wait-ms in wall time, or
# --prefill-max-wait-passes in capped passes, which rules when both are set because a pass can outlast any ms
# bound and the wall ageing then collapses to oldest-first (see the four tests about that at the bound).
#
# Two claims, tested apart. The ORDER changes: the first-token tests. The CONTENT does not: the equivalence tests
# run the same concurrent requests under both orders and compare tokens and logprobs. Who goes first may change;
# what any of them answers may not. On a recurrent model, where a prefill leaves state behind in the seat, that
# is the whole question -- hence the draft-mtp arm and the parked-prefill arm.
#
# stories15M_MOE ships context_length=256 and a seat is capped at the model's training context (n_ctx_slot), so
# the override_kv below is what lets a deep prompt exist at all. It changes no arithmetic, only the depth a seat
# is allowed to hold.
#
# The two prompts share their text on purpose and every request says cache_prompt False: with prefix reuse the
# shallow one would be served from the deep one's cache and the test would measure the cache, not the pass.

MODEL = os.environ.get("PREFILL_ORDER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "stories15M_MOE-F16.gguf"))
# a qwen35 hybrid with an MTP head: recurrent state plus drafting, the shape darwin runs
HYBRID_MODEL = os.environ.get("PREFILL_ORDER_HYBRID_MODEL") or \
    "/build/tmp/mtp-round/models/Qwen3.5-4B-MTP-Q4_K_M.gguf"

DEEP_TOKENS = 6000
NEWCOMER_TOKENS = 1200
# the decoder must still be generating for the whole race: --prefill-chunk only caps a pass while a conversation
# is being read (watching), and with nothing generating the cap - and with it every ordering - is not in force at
# all. No test waits for it: the server stops with the run, so a long generation costs no wall time.
DECODER_TOKENS = 20000
CHUNK = 512
# the deep prompt's own passes; with no bound it is served last, so its first token is late by this much of its
# own work past the last arrival
DEEP_PASSES = DEEP_TOKENS // CHUNK + 1
# enough one-pass arrivals that shortest-first keeps the deep prompt off the pass for the whole drain
SHORT_TOKENS = CHUNK
SHORT_COUNT = 36
# a bound a pass cannot outlast: the deep prompt takes a pass at least once per this interval
MAX_WAIT_MS = 60

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
SHORT_SENTENCE = (
    "A grey owl watched from the barn roof as the last light went out of the sky "
    "and the river turned to silver under the first stars of the evening. "
)

_ORDER_SUPPORT: list | None = None


def _mk(log_path: str, **kw) -> ServerProcess:
    """the stories15M fixture at the scale the pass matters: 512-token chunks while a slot generates"""
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_alias = "stories"
    sp.offline = True
    sp.override_kv = "llama.context_length=int:8192"
    sp.n_slots = kw.get("n_slots", 5)
    sp.n_ctx = kw.get("n_ctx", 16384)
    sp.n_batch = CHUNK
    sp.n_ubatch = CHUNK
    sp.kv_unified = True
    sp.cache_ram = 0
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.prefill_chunk = CHUNK
    sp.decode_per_prefill = kw.get("decode_per_prefill", 8)
    sp.prefill_fair = kw.get("fair")
    sp.prefill_order = kw.get("order")
    sp.prefill_max_wait_ms = kw.get("max_wait_ms")
    sp.prefill_max_wait_passes = kw.get("max_wait_passes")
    sp.n_threads = kw.get("n_threads")
    if kw.get("spec_type"):
        sp.spec_type = kw["spec_type"]
    if kw.get("pool_static"):
        sp.pool_static = True
    sp.log_path = log_path
    return sp


def _wait_ready(sp: ServerProcess, timeout_s: int = 180):
    """start() returns once the HTTP server binds, but the model may still be loading - requests then get 503."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _order_supported() -> bool:
    """whether the binary under test knows --prefill-order. The ordering tests want a hard failure without it;
    the equivalence tests compare two arms and run the same policy twice instead, so they stay green on a base
    build that has no flag to set."""
    global _ORDER_SUPPORT
    if _ORDER_SUPPORT is None:
        sp = _mk("/dev/null", n_slots=1, n_ctx=1024, decode_per_prefill=0)
        sp.prefill_order = "srf"
        try:
            sp.start()
            _wait_ready(sp, timeout_s=60)
            _ORDER_SUPPORT = [True]
        except Exception:
            _ORDER_SUPPORT = [False]
        finally:
            try:
                sp.stop()
            except Exception:
                pass
    return _ORDER_SUPPORT[0]


def _ord(order: str | None) -> str | None:
    """the flag, or nothing at all on a binary that has none: a build without --prefill-order cannot even start
    with it, so the tests that compare two arms fall back to today's rule on both sides and stay green, while
    the tests about the ordering assert _order_supported() and fail loudly instead"""
    return order if _order_supported() else None


_PASSES_SUPPORT: list | None = None


def _passes_supported() -> bool:
    """whether the binary knows --prefill-max-wait-passes. The pass-bound tests assert this and fail loudly
    without it; everything else in the file never sets the flag and is unaffected"""
    global _PASSES_SUPPORT
    if _PASSES_SUPPORT is None:
        sp = _mk("/dev/null", n_slots=1, n_ctx=1024, decode_per_prefill=0)
        sp.prefill_order = "srf"
        sp.prefill_max_wait_passes = 4
        try:
            sp.start()
            _wait_ready(sp, timeout_s=60)
            _PASSES_SUPPORT = [True]
        except Exception:
            _PASSES_SUPPORT = [False]
        finally:
            try:
                sp.stop()
            except Exception:
                pass
    return _PASSES_SUPPORT[0]


def _prompt_of(sp: ServerProcess, sentence: str, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": sentence})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return sentence * (n_tokens // per + 1)


def _stream(sp: ServerProcess, prompt: str, n_predict: int, out: dict, id_slot: int,
            delay_s: float = 0.0, t_zero: float | None = None):
    """POST a streaming completion and record when the first token arrived, on one shared clock."""
    if delay_s:
        time.sleep(delay_s)
    t0 = time.perf_counter()
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
            "ignore_eos": True, "stream": True, "cache_prompt": False, "id_slot": id_slot}
    with requests.post(sp.make_url("/completion"), json=body, stream=True, timeout=600) as r:
        assert r.status_code == 200, r.text
        for line in r.iter_lines():
            if not line:
                continue
            s = line.decode("utf-8")
            if not s.startswith("data: "):
                continue
            if "[DONE]" in s:
                break
            ev = json.loads(s[6:])
            if ev.get("content") and "first_ms" not in out:
                now = time.perf_counter()
                out["first_ms"] = 1000 * (now - t0)
                if t_zero is not None:
                    out["first_abs_ms"] = 1000 * (now - t_zero)
    out["done_ms"] = 1000 * (time.perf_counter() - t0)


def _complete(sp: ServerProcess, prompt: str, n_predict: int, id_slot: int) -> dict:
    """a non-streaming completion with its per-token logprobs: the content an order may not change"""
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "cache_prompt": False, "id_slot": id_slot, "n_probs": 1})
    assert r.status_code == 200, str(r.body)[:400]
    return r.body


def _run_two_prompts(log_path: str, *, order: str | None, fair: bool | None = None,
                     max_wait_ms: int | None = None, max_wait_passes: int | None = None) -> dict:
    """one decoder generating, a deep prefill on seat 1, a short newcomer on seat 2, both on one clock"""
    passes = max_wait_passes if _passes_supported() else None   # dropped on a binary that has no such flag,
    # so the pass-bound tests fail there on the wall-bound collapse itself, with real timings
    sp = _mk(log_path, order=_ord(order), fair=fair, max_wait_ms=max_wait_ms,
             max_wait_passes=passes, n_slots=3)
    sp.start()
    try:
        _wait_ready(sp)
        deep = _prompt_of(sp, SENTENCE, DEEP_TOKENS)
        newcomer = _prompt_of(sp, SENTENCE, NEWCOMER_TOKENS)
        outs = {"dec": {}, "deep": {}, "new": {}}
        dec = threading.Thread(target=_stream, args=(sp, "Tell me a story about a lighthouse keeper.",
                                                     DECODER_TOKENS, outs["dec"]), kwargs={"id_slot": 0})
        dec.start()
        time.sleep(0.8)   # the decoder is generating before any prompt arrives, so the cap is in force
        t_zero = time.perf_counter()
        t_deep = threading.Thread(target=_stream, args=(sp, deep, 4, outs["deep"]),
                                  kwargs={"id_slot": 1, "t_zero": t_zero})
        t_deep.start()
        time.sleep(0.3)
        _stream(sp, newcomer, 4, outs["new"], id_slot=2, t_zero=t_zero)
        t_deep.join(timeout=600)
        assert outs["deep"].get("first_abs_ms") is not None, "the deep prompt never produced a token"
        assert outs["new"].get("first_abs_ms") is not None, "the newcomer never produced a token"
        return {"deep_first_ms": outs["deep"]["first_abs_ms"], "newcomer_first_ms": outs["new"]["first_abs_ms"],
                "deep_total_ms": outs["deep"].get("done_ms"), "newcomer_total_ms": outs["new"].get("done_ms"),
                "decoder_tokens": outs["dec"].get("tokens")}
    finally:
        sp.stop()


def _run_arrivals(log_path: str, *, order: str, max_wait_ms: int, fair: bool | None = None,
                  max_wait_passes: int | None = None) -> dict:
    """a deep prefill behind a drain of one-pass arrivals: what shortest-first does to it, bound or not"""
    bound = max_wait_ms if _order_supported() else None   # a binary with no --prefill-order has no bound either
    passes = max_wait_passes if _passes_supported() else None
    sp = _mk(log_path, order=_ord(order), max_wait_ms=bound, max_wait_passes=passes, fair=fair, n_slots=5)
    sp.start()
    try:
        _wait_ready(sp)
        deep = _prompt_of(sp, SENTENCE, DEEP_TOKENS)
        short = _prompt_of(sp, SHORT_SENTENCE, SHORT_TOKENS)
        outs = {"dec": {}, "deep": {}}
        dec = threading.Thread(target=_stream, args=(sp, "Tell me a story about a lighthouse keeper.",
                                                     DECODER_TOKENS, outs["dec"]), kwargs={"id_slot": 0})
        dec.start()
        time.sleep(0.5)
        t_zero = time.perf_counter()
        t_deep = threading.Thread(target=_stream, args=(sp, deep, 4, outs["deep"]),
                                  kwargs={"id_slot": 1, "t_zero": t_zero})
        t_deep.start()

        firsts: list = []
        firsts_lock = threading.Lock()

        def arrival_loop(slot: int):
            for _ in range(SHORT_COUNT // 3):
                out: dict = {}
                _stream(sp, short, 1, out, id_slot=slot, t_zero=t_zero)
                if "first_abs_ms" in out:
                    with firsts_lock:
                        firsts.append(out["first_abs_ms"])

        loops = [threading.Thread(target=arrival_loop, args=(slot,)) for slot in (2, 3, 4)]
        for t in loops:
            t.start()
        t_deep.join(timeout=600)
        for t in loops:
            t.join(timeout=600)

        assert outs["deep"].get("first_abs_ms") is not None, "the deep prompt never produced a token"
        assert len(firsts) == SHORT_COUNT, f"{len(firsts)} of {SHORT_COUNT} arrivals produced a token"
        return {"deep_first_ms": outs["deep"]["first_abs_ms"],
                "last_short_first_ms": max(firsts),
                "deep_total_ms": outs["deep"].get("done_ms")}
    finally:
        sp.stop()


def _run_concurrent(log_path: str, *, order: str | None, model: str = MODEL, **kw) -> dict:
    """one deep prompt, one short newcomer and two decoders, all fired at once; the answers, not the clock"""
    sp = _mk(log_path, order=_ord(order), **kw)
    if model != MODEL:
        sp.override_kv = None
    sp.model_file = model
    sp.start()
    try:
        _wait_ready(sp)
        deep = _prompt_of(sp, SENTENCE, kw.get("deep_tokens", DEEP_TOKENS))
        newcomer = _prompt_of(sp, SENTENCE, kw.get("newcomer_tokens", NEWCOMER_TOKENS))
        bodies: dict = {}
        lock = threading.Lock()

        def ask(name: str, prompt: str, n_predict: int, slot: int, delay: float):
            if delay:
                time.sleep(delay)
            body = _complete(sp, prompt, n_predict, slot)
            with lock:
                bodies[name] = body

        # the newcomer lands while the deep prompt is mid-prefill; the decoders are running under both orders
        dec1 = "Tell me a story about a lighthouse keeper."
        dec2 = "List three colours you can mix from sand and seawater."
        ndec = kw.get("decoder_tokens", DECODER_TOKENS)
        reqs = [("deep", deep, 8, 1, 0.0), ("new", newcomer, 8, 2, 0.25),
                ("dec1", dec1, ndec, 3, 0.0), ("dec2", dec2, ndec, 4, 0.0)]
        threads = [threading.Thread(target=ask, args=r) for r in reqs]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=600)
        assert set(bodies) == {"deep", "new", "dec1", "dec2"}, f"requests missing: {sorted(bodies)}"
        return bodies
    finally:
        sp.stop()


# The server is not bit-reproducible between two runs of the SAME configuration: who shares a batch with whom
# depends on arrival, and the float reduction follows the batch shape. Measured on stories15M with these very
# requests and the cap in force: two rotate runs came out bit-identical, two srf runs differed by 9.2e-4, and
# rotate vs srf by 1.1e-3 to 1.3e-3 - all of it deep inside a decoder's 20000-token answer, never in the first 32
# tokens. So 1e-4 (the bar one would naively ask for) is below the server's own noise, and the comparison below
# is bounded to the first tokens of each answer, where 1e-3 held in every pair measured.
LOGPROB_TOL = 1e-3


def _diff_answers(base: dict, other: dict, base_order: str, other_order: str, names=None,
                  tol: float = LOGPROB_TOL, max_tokens: int = 32) -> str:
    """an empty string means the two runs answered identically; anything else says which request and where.

    Only the first `max_tokens` scored tokens of each answer are compared, and `tol=None` compares tokens only.
    The generating slots run long on purpose (the pass is only capped while something is being read), and a long
    generation is many chances for the server's own wiggle to land on a near-tie and flip a token - which is the
    noise, not the order. The first tokens are the answer; they are what the two runs are asked to agree on."""
    for name in sorted(base):
        if names is not None and name not in names:
            continue
        a, b = base[name], other[name]
        pa = [(t["token"], t["logprob"]) for t in a["completion_probabilities"]][:max_tokens]
        pb = [(t["token"], t["logprob"]) for t in b["completion_probabilities"]][:max_tokens]
        if [t for t, _ in pa] != [t for t, _ in pb]:
            first = next(i for i, (x, y) in enumerate(zip(pa, pb)) if x[0] != y[0])
            return (f"{name}: token {first} is {pa[first][0]!r} under {base_order} and {pb[first][0]!r} under "
                    f"{other_order} ({a['content'][:80]!r} vs {b['content'][:80]!r})")
        for i, ((ta, la), (tb, lb)) in enumerate(zip(pa, pb)):
            if tol is not None and abs(la - lb) > tol:
                return f"{name}: token {i} ({ta!r}) logprob {la} vs {lb}, over {tol:g}"
    return ""


def test_srf_gives_the_pass_to_the_short_newcomer(tmp_path):
    assert _order_supported(), "this binary has no --prefill-order: the ordering it tests cannot be asked of it"
    r = _run_two_prompts(str(tmp_path / "srf.log"), order="srf")
    # shortest-first answers the shallow prompt in its own passes, so it is speaking while the deep one is still
    # prefilling; under today's rule the deep prompt holds the pass until it is done
    assert r["newcomer_first_ms"] < r["deep_first_ms"], \
        f"under --prefill-order srf the newcomer still waited behind the deep prompt: {r}"


def test_rotate_keeps_the_pass_with_the_first_slot(tmp_path):
    assert _order_supported(), "this binary has no --prefill-order: the ordering it tests cannot be asked of it"
    r = _run_two_prompts(str(tmp_path / "rotate.log"), order="rotate")
    # this is the behaviour of a server started without the flag at all: the deep prompt spends every pass and
    # the newcomer's first token follows it
    assert r["deep_first_ms"] < r["newcomer_first_ms"], \
        f"--prefill-order rotate changed the order of the pass: {r}"


def test_rotate_with_the_rotation_still_rotates(tmp_path):
    assert _order_supported(), "this binary has no --prefill-order: the ordering it tests cannot be asked of it"
    r = _run_two_prompts(str(tmp_path / "rotate-fair.log"), order="rotate", fair=True)
    # --prefill-fair is unchanged by the new default: the pass still goes to whoever waited longest, so the
    # newcomer is answered while the deep prompt has most of its prefill left
    assert r["newcomer_first_ms"] < r["deep_first_ms"], \
        f"--prefill-order rotate with --prefill-fair stopped rotating the pass: {r}"


def test_srf_without_the_bound_starves_the_deep_prompt(tmp_path):
    assert _order_supported(), "this binary has no --prefill-order: the ordering it tests cannot be asked of it"
    r = _run_arrivals(str(tmp_path / "srf-unbound.log"), order="srf", max_wait_ms=0)
    # the control the bound exists for: every arrival is shorter than what is left of the deep prompt, so with
    # --prefill-max-wait-ms 0 it is served after the last of them
    assert r["deep_first_ms"] > r["last_short_first_ms"], \
        f"with no bound the deep prompt was still served before the arrivals ran out: {r}"


def test_srf_wins_the_holder_when_prefill_fair_is_also_set(tmp_path):
    assert _order_supported(), "this binary has no --prefill-order: the ordering it tests cannot be asked of it"
    # darwin runs --prefill-fair, and the two flags choose the holder by different rules: the server has to say
    # which one it obeyed rather than let them argue silently
    log = str(tmp_path / "both-flags.log")
    sp = _mk(log, order="srf", fair=True, n_slots=1, n_ctx=1024, decode_per_prefill=0)
    sp.start()
    try:
        _wait_ready(sp)
    finally:
        sp.stop()
    text = open(log, errors="replace").read()
    assert "--prefill-order srf picks the holder" in text, \
        f"with --prefill-fair and --prefill-order srf both set the server said nothing about which rule won:\n" \
        f"{[l for l in text.splitlines() if 'prefill' in l][:12]}"

    # and the notice means it: the aged remaining-work key replaces the rotation, so the deep prompt is starved by
    # the arrivals as under srf alone, instead of earning a pass every time it has waited longest. Measured here:
    # --prefill-fair alone answers the deep prompt at 2454 ms with the last arrival at 2827 ms, so the two rules do
    # disagree on this shape; only the srf side is asserted, that margin is too small to hang a test on.
    r = _run_arrivals(str(tmp_path / "fair-srf.log"), order="srf", max_wait_ms=0, fair=True)
    assert r["deep_first_ms"] > r["last_short_first_ms"], \
        f"--prefill-fair kept picking the holder with --prefill-order srf set, the deep prompt was answered " \
        f"inside the drain: {r}"


def test_srf_aging_serves_the_deep_prompt_within_the_max_wait(tmp_path):
    assert _order_supported(), "this binary has no --prefill-order: the ordering it tests cannot be asked of it"
    r = _run_arrivals(str(tmp_path / "srf-bound.log"), order="srf", max_wait_ms=MAX_WAIT_MS)
    # with the bound the deep prompt takes a pass at least once per MAX_WAIT_MS, so it is answered while the
    # arrivals are still being served - and by a margin of its own prefill, not of luck
    assert r["deep_first_ms"] < r["last_short_first_ms"], \
        f"--prefill-max-wait-ms {MAX_WAIT_MS} did not bring the deep prompt forward: {r}"
    starved = _run_arrivals(str(tmp_path / "srf-unbound2.log"), order="srf", max_wait_ms=0)
    assert r["deep_first_ms"] < 0.6 * starved["deep_first_ms"], \
        f"the bound did not change the deep prompt's wait: bounded {r}, unbound {starved}"


# The four tests below are the darwin failure: on a loaded box a capped prefill pass runs longer than any
# wall-time bound (--prefill-max-wait-ms 2000 against a multi-second pass), so after one pass every waiting
# prompt is past the bound, every aged key is 0, and the tie-break makes srf serve oldest-first. The bound
# has to count capped passes, which is --prefill-max-wait-passes; the ms flag stays accepted and loses when
# both are set. A 1 ms bound stands in for that regime on this box: every prompt is past it after one pass.


def test_srf_wall_bound_collapses_when_a_pass_outlasts_it(tmp_path):
    assert _order_supported(), "this binary has no --prefill-order: the ordering it tests cannot be asked of it"
    r = _run_two_prompts(str(tmp_path / "srf-ms1.log"), order="srf", max_wait_ms=1)
    # the collapse itself: every prompt is aged out after a single pass, all keys sit at 0, and the tie-break
    # (arrival order) decides - so srf runs oldest-first and the newcomer waits behind the deep prompt, the
    # opposite of what shortest-first promises. Green on every build: this is the bug being fixed, not a
    # behaviour the fix changes - the ms bound alone still ages by wall time
    assert r["deep_first_ms"] < r["newcomer_first_ms"], \
        f"a 1 ms wall bound did not collapse srf to oldest-first on this box: {r}"


def test_srf_pass_bound_keeps_the_newcomer_ahead_of_a_slow_pass(tmp_path):
    # the same collapsed shape with the bound re-expressed in passes: the pass count rules, so the newcomer
    # (three passes of work) is answered in its own passes while the deep prompt waits - and it is answered
    # before the deep prompt is passed over eight times, which is what the bound promises it will not. On a
    # build with no pass flag the helper drops it, and this assertion fails on the oldest-first collapse
    r = _run_two_prompts(str(tmp_path / "srf-passes.log"), order="srf", max_wait_ms=1, max_wait_passes=8)
    assert r["newcomer_first_ms"] < r["deep_first_ms"], \
        (f"--prefill-max-wait-passes 8 did not rule with --prefill-max-wait-ms 1 set (on a build without the "
         f"flag this is the wall-bound collapse: the newcomer waits behind the deep prompt): {r}")


def test_srf_pass_bound_zero_ages_nothing_even_with_a_wall_bound(tmp_path):
    # 0 means no bound in passes, and passes rule: the 1 ms wall bound is superseded, so this is unbound
    # shortest-first and the deep prompt waits out the whole drain of arrivals. On a build with no pass flag
    # the helper drops it, the 1 ms collapses to oldest-first, and the deep prompt is served inside the drain
    r = _run_arrivals(str(tmp_path / "srf-passes0.log"), order="srf", max_wait_ms=1, max_wait_passes=0)
    assert r["deep_first_ms"] > r["last_short_first_ms"], \
        f"--prefill-max-wait-passes 0 did not supersede --prefill-max-wait-ms 1: the deep prompt was served " \
        f"inside the drain: {r}"


def test_srf_pass_bound_gates_the_deep_prompt_by_pass_count(tmp_path):
    # the bound has to actually count: behind the same drain, a prompt let through after 1 passed-over pass
    # is served in the first part of the drain, while one let through only after 6 is held back until it is
    # nearly over. Both arms are measured against their OWN drain (the ratio of the two waits is capped by
    # the drain's end, so comparing them directly leaves no margin). On a build with no pass flag both arms
    # are the same 1 ms oldest-first collapse and the deep prompt is served at the very start
    loose = _run_arrivals(str(tmp_path / "srf-gate1.log"), order="srf", max_wait_ms=1, max_wait_passes=1)
    tight = _run_arrivals(str(tmp_path / "srf-gate6.log"), order="srf", max_wait_ms=1, max_wait_passes=6)
    assert loose["deep_first_ms"] < 0.7 * loose["last_short_first_ms"], \
        f"bound 1 did not let the deep prompt in early in the drain: {loose}"
    assert tight["deep_first_ms"] > 0.7 * tight["last_short_first_ms"], \
        f"bound 6 did not hold the deep prompt back until the drain was nearly over: {tight}"


def test_both_orders_answer_the_same_tokens(tmp_path):
    order = "srf" if _order_supported() else "rotate"
    rotate = _run_concurrent(str(tmp_path / "eq-rotate.log"), order="rotate")
    other = _run_concurrent(str(tmp_path / f"eq-{order}.log"), order=order)
    if order == "rotate":
        # the binary has no --prefill-order: both arms ran today's rule, so this says the fixture answers the
        # same twice over, and nothing more
        assert not _diff_answers(rotate, other, "rotate", "rotate")
        return
    diff = _diff_answers(rotate, other, "rotate", "srf")
    assert not diff, f"shortest-first changed what a request answers:\n{diff}"


def test_both_orders_answer_the_same_on_the_recurrent_mtp_model(tmp_path):
    if not os.path.exists(HYBRID_MODEL):
        raise AssertionError(f"no qwen35 hybrid with an MTP head at {HYBRID_MODEL}")
    order = "srf" if _order_supported() else "rotate"
    # smaller and shorter than the stories15M shape: a 4B model at four CPU threads prefills an order of magnitude
    # slower, and the decoders only have to outlive the race to keep the cap in force
    kw = {"n_slots": 5, "n_ctx": 8192, "deep_tokens": 800, "newcomer_tokens": 120, "decoder_tokens": 400}
    base = _run_concurrent(str(tmp_path / "mtp-rotate.log"), order="rotate", model=HYBRID_MODEL,
                           spec_type="draft-mtp", **kw)
    other = _run_concurrent(str(tmp_path / "mtp-srf.log"), order=order, model=HYBRID_MODEL,
                            spec_type="draft-mtp", **kw)
    # the two prompts whose pass is being reordered must answer with the same tokens. No logprob bar, and no
    # comparison of the GENERATING slots, because on this model neither is available: with the cap in force, two
    # runs under the SAME order already diverged - rotate vs rotate differed in a decoder's text from token 22 in
    # one of three pairs, and two srf runs differed at all - so a numeric claim cannot be stated here at all. The
    # reordered prompts themselves answered with the same tokens in every pair measured, which is the thing this
    # order has to preserve; their logprobs moved by 1.4e-3, less than the same-order spread. Mechanism: a
    # recurrent state is written by the chunk that computed it, so its value depends on the batch it landed in,
    # and drafting folds that into the sampled token. A transformer's KV is per position and does not do this -
    # see the stories15M test, where every request matched under both orders.
    diff = _diff_answers(base, other, "rotate", order, names=("deep", "new"), tol=None)
    assert not diff, (f"reordering the pass changed what a reordered prompt answers on the recurrent model "
                      f"with drafting:\n{diff}")


PARKED = re.compile(r"parked at (\d+) of (\d+) prompt tokens")
RESUMED = re.compile(r"resumed prefill at (\d+) of (\d+) prompt tokens after (\d+) ms parked")


def _run_long_prefills(log_path: str, *, order: str, n_ctx: int, pool_static: bool) -> dict:
    """three prompts prefilling at once plus one generating slot; on a pool too small for the three, the largest
    prefill is parked mid-prompt (pool_make_room takes the cells from a prefill before it touches a generation
    under the wait policy) and resumes when room appears"""
    # the pass must be SHARED for this to park: with one prompt spending every pass they serialize, each finishing
    # and being evicted before the next starts, so the pool is never full while a prefill is mid-flight. --prefill-fair
    # (what darwin runs) alternates the chunk, the partial prefills fill the pool, and one of them gets parked. Without
    # it this assertion was a coin flip on both builds.
    sp = _mk(log_path, order=_ord(order), fair=True, n_slots=4, n_ctx=n_ctx)
    if pool_static:
        sp.pool_static = True
    sp.start()
    try:
        _wait_ready(sp)
        texts = {name: _prompt_of(sp, SENTENCE, toks) for name, toks in (("a", 1400), ("b", 900), ("c", 600))}
        bodies: dict = {}
        lock = threading.Lock()

        def ask(name: str, prompt: str, n_predict: int, slot: int):
            body = _complete(sp, prompt, n_predict, slot)
            with lock:
                bodies[name] = body

        ths = [threading.Thread(target=ask, args=(name, texts[name], 8, i)) for i, name in enumerate(texts)]
        for t in ths:
            t.start()
        time.sleep(0.3)
        # a short generation: this arm is about pool pressure, not about the pass cap, and a 20000-token answer
        # would not fit the 1600-cell pool it is meant to overflow
        ask("dec", "Tell me a story about a lighthouse keeper.", 8, 3)
        for t in ths:
            t.join(timeout=600)
        assert set(bodies) == {"a", "b", "c", "dec"}, f"requests missing: {sorted(bodies)}"
        return bodies
    finally:
        sp.stop()


def test_a_parked_prefill_answers_the_same_as_an_uninterrupted_one(tmp_path):
    order = "srf" if _order_supported() else "rotate"
    log = str(tmp_path / "park.log")
    parked_run = _run_long_prefills(log, order=order, n_ctx=1600, pool_static=True)
    text = open(log, errors="replace").read()
    parked, resumed = PARKED.findall(text), RESUMED.findall(text)
    assert parked, "the pool never parked a prefill - the shape stopped testing what it claims"
    assert resumed, f"a prefill was parked at {parked} and never resumed"

    plain_log = str(tmp_path / "nopark.log")
    plain = _run_long_prefills(plain_log, order=order, n_ctx=16384, pool_static=False)
    assert not PARKED.findall(open(plain_log, errors="replace").read()), \
        "the comparison arm parked too, so it is not an uninterrupted run"
    diff = _diff_answers(plain, parked_run, "uninterrupted", f"parked at {parked}, resumed at {resumed}")
    assert not diff, f"a prefill that left its seat mid-prompt and came back answered differently:\n{diff}"
