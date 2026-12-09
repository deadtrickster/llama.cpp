import json
import os
import threading
import time

import requests
from utils import *

# --prefill-priority classifies every task from the X-Llama-Priority header (the body field "priority" is
# also accepted; absent = interactive, so only work demoted on purpose loses anything). The holder of a
# capped prefill pass (the pass --prefill-chunk cuts) is the lowest (class, key): interactive before batch,
# today's key inside a class. A batch prompt passed over --prefill-priority-max-passes (default 16) capped
# passes ranks at the head of the interactive class for its next pass, then its base resets, so batch keeps
# at least 1 pass in 17 (spec: /build/tmp/sched-lead/DESIGN.md, "Priority rule").
#
# Two claims, tested apart. The ORDER: a later interactive prompt takes the pass from a batch prompt that
# arrived first. The BOUND: each arm is measured against its own drain, not the other arm's wait (the shape
# of 5ebeb7e45) - behind one drain of arrivals a batch prompt with bound 1 is answered in the front half of
# its drain, with bound 16 only in the back half, and with the bound off (0: no ageing) only after the drain
# has run: that control arm is what makes the bound test falsifiable. With the flag off the holder rule is
# not in force and the first slot in slot order spends the budget, so the control arm of the order test
# asserts the old direction and is green on every build.
#
# stories15M_MOE ships context_length=256 and a seat is capped at the model's training context, so the
# override_kv below is what lets a deep prompt exist at all. Every request says cache_prompt False: with
# prefix reuse the arrivals would be served from each other's cache and the test would measure the cache,
# not the pass.

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = (os.environ.get("PREFILL_PRIORITY_MODEL") or os.environ.get("PREFILL_ORDER_MODEL")
         or next((p for p in (os.path.normpath(os.path.join(_HERE, "..", "tmp", "stories15M_MOE-F16.gguf")),
                              "/build/tmp/rel38perf/testmodels/stories15M_MOE-F16.gguf")
                  if os.path.exists(p)),
                 os.path.normpath(os.path.join(_HERE, "..", "tmp", "stories15M_MOE-F16.gguf"))))

BATCH_TOKENS = 6000        # the demoted prompt: twelve 512-token passes of its own
INTER_TOKENS = 1200        # the interactive prompt: three passes, answered while the batch one still waits
DECODER_TOKENS = 20000     # must still be generating for the whole race: --prefill-chunk only caps a pass
                           # while somebody is being read. No test waits for it: the server stops with the
                           # run, so a long generation costs no wall time
CHUNK = 512
DRAIN_BATCH_TOKENS = 5120  # ten passes. The batch prompt is alone for the first 0.15 s and lands a few chunks
                           # in that gap on a fast model; ten are enough that however many the gap takes, bound
                           # 16 still owes it more passes than its drain holds (16 x remaining > 72 arrivals x 2)
                           # and its first token falls behind the drain, while bound 1 weaves it through the front
SHORT_COUNT = 36           # one-pass arrivals, twelve per seat over seats 2, 3 and 4

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
SHORT_SENTENCE = (
    "A grey owl watched from the barn roof as the last light went out of the sky "
    "and the river turned to silver under the first stars of the evening. "
)

_PRIORITY_SUPPORT: list | None = None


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
    sp.prefill_priority = kw.get("priority")
    sp.prefill_priority_max_passes = kw.get("priority_max_passes")
    sp.n_threads = kw.get("n_threads")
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


def _priority_supported() -> bool:
    """whether the binary under test knows --prefill-priority. Both tests assert this and fail loudly
    without it; the control arm of the order test never sets the flag and is unaffected"""
    global _PRIORITY_SUPPORT
    if _PRIORITY_SUPPORT is None:
        sp = _mk("/dev/null", n_slots=1, n_ctx=1024, decode_per_prefill=0,
                 priority=True, priority_max_passes=4)
        try:
            sp.start()
            _wait_ready(sp, timeout_s=60)
            _PRIORITY_SUPPORT = [True]
        except Exception:
            _PRIORITY_SUPPORT = [False]
        finally:
            try:
                sp.stop()
            except Exception:
                pass
    return _PRIORITY_SUPPORT[0]


def _prompt_of(sp: ServerProcess, sentence: str, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": sentence})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return sentence * (n_tokens // per + 1)


def _stream(sp: ServerProcess, prompt: str, n_predict: int, out: dict, id_slot: int,
            t_zero: float | None = None, headers: dict | None = None, body_extra: dict | None = None):
    """POST a streaming completion and record when the first token arrived, on one shared clock."""
    t0 = time.perf_counter()
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
            "ignore_eos": True, "stream": True, "cache_prompt": False, "id_slot": id_slot}
    if body_extra:
        body.update(body_extra)
    with requests.post(sp.make_url("/completion"), json=body, headers=headers, stream=True, timeout=600) as r:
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


def _run_order(log_path: str, *, priority: bool | None) -> dict:
    """a batch prompt on seat 1, an interactive one on seat 2 arriving 0.3 s later, one decoder generating"""
    sp = _mk(log_path, priority=priority, n_slots=3)
    sp.start()
    try:
        _wait_ready(sp)
        batch = _prompt_of(sp, SENTENCE, BATCH_TOKENS)
        inter = _prompt_of(sp, SENTENCE, INTER_TOKENS)
        outs = {"dec": {}, "batch": {}, "inter": {}}
        dec = threading.Thread(target=_stream, args=(sp, "Tell me a story about a lighthouse keeper.",
                                                     DECODER_TOKENS, outs["dec"]), kwargs={"id_slot": 0})
        dec.start()
        time.sleep(0.8)   # the decoder generates before any prompt arrives, so the cap is in force
        t_zero = time.perf_counter()
        t_batch = threading.Thread(target=_stream, args=(sp, batch, 4, outs["batch"]),
                                   kwargs={"id_slot": 1, "t_zero": t_zero,
                                           "headers": {"X-Llama-Priority": "batch"}})
        t_batch.start()
        time.sleep(0.3)
        _stream(sp, inter, 4, outs["inter"], id_slot=2, t_zero=t_zero)
        t_batch.join(timeout=600)
        assert outs["batch"].get("first_abs_ms") is not None, "the batch prompt never produced a token"
        assert outs["inter"].get("first_abs_ms") is not None, "the interactive prompt never produced a token"
        return {"batch_first_ms": outs["batch"]["first_abs_ms"],
                "interactive_first_ms": outs["inter"]["first_abs_ms"]}
    finally:
        sp.stop()


def _run_drain(log_path: str, *, priority_max_passes: int | None) -> dict:
    """a batch prompt (body field, seat 1) behind a drain of one-pass interactive arrivals on seats 2-4"""
    sp = _mk(log_path, priority=True if _priority_supported() else None,
             priority_max_passes=priority_max_passes if _priority_supported() else None, n_slots=5)
    sp.start()
    try:
        _wait_ready(sp)
        batch = _prompt_of(sp, SENTENCE, DRAIN_BATCH_TOKENS)
        short = _prompt_of(sp, SHORT_SENTENCE, CHUNK)
        outs = {"dec": {}, "batch": {}}
        dec = threading.Thread(target=_stream, args=(sp, "Tell me a story about a lighthouse keeper.",
                                                     DECODER_TOKENS, outs["dec"]), kwargs={"id_slot": 0})
        dec.start()
        time.sleep(0.5)
        t_zero = time.perf_counter()
        t_batch = threading.Thread(target=_stream, args=(sp, batch, 4, outs["batch"]),
                                   kwargs={"id_slot": 1, "t_zero": t_zero,
                                           "body_extra": {"priority": "batch"}})
        t_batch.start()
        time.sleep(0.15)   # the batch prompt's first chunk lands before the arrivals start queueing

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
        t_batch.join(timeout=600)
        for t in loops:
            t.join(timeout=600)
        assert outs["batch"].get("first_abs_ms") is not None, "the batch prompt never produced a token"
        assert len(firsts) == SHORT_COUNT, f"{len(firsts)} of {SHORT_COUNT} arrivals produced a token"
        return {"batch_first_ms": outs["batch"]["first_abs_ms"], "last_arrival_ms": max(firsts)}
    finally:
        sp.stop()


def test_an_interactive_prompt_takes_the_capped_pass_from_a_batch_one_that_arrived_first(tmp_path):
    assert _priority_supported(), \
        "this binary has no --prefill-priority: the class rule it tests cannot be asked of it"
    off = _run_order(str(tmp_path / "prio-off.log"), priority=None)
    # the control: with the flag off the first slot in slot order spends the pass, and the batch prompt
    # arrived first - today's direction, green on every build
    assert off["batch_first_ms"] < off["interactive_first_ms"], \
        f"with the flag off the batch prompt did not keep today's direction: {off}"
    on = _run_order(str(tmp_path / "prio-on.log"), priority=True)
    assert on["interactive_first_ms"] < on["batch_first_ms"], \
        f"--prefill-priority did not give the pass to the interactive prompt: {on}"


def test_a_batch_prompt_passed_over_its_bound_is_served_within_its_bound(tmp_path):
    assert _priority_supported(), \
        "this binary has no --prefill-priority: the pass bound it tests cannot be asked of it"
    lo = _run_drain(str(tmp_path / "prio-drain-lo.log"), priority_max_passes=1)
    hi = _run_drain(str(tmp_path / "prio-drain-hi.log"), priority_max_passes=16)
    ctl = _run_drain(str(tmp_path / "prio-drain-ctl.log"), priority_max_passes=0)
    # each arm against its own drain, not the other arm's wait: how fast a pass is and how many chunks the
    # batch prompt lands in the 0.15 s before the arrivals queue are machine speed, the bound's effect is the
    # position of the batch prompt's first token inside the drain it races
    # bound 1: the batch prompt ranks interactive again after a single passed-over pass, so its chunks weave
    # through the drain and its first token lands in the front half
    assert lo["batch_first_ms"] < 0.5 * lo["last_arrival_ms"], \
        f"a batch prompt with bound 1 was not answered in the front of its own drain: {lo}"
    # bound 16: every chunk still owed costs sixteen passed-over passes, and ten chunks are more than the
    # drain can pay, so its first token lands only after the drain it raced has run its back half
    assert hi["batch_first_ms"] > 0.5 * hi["last_arrival_ms"], \
        f"bound 16 did not hold the batch prompt to the back of its own drain: {hi}"
    # the control that makes the two asserts above falsifiable: bound 0 ages nothing, so the batch prompt is
    # served only where the drain leaves a gap - the back of it, always. If ageing ever broke into "the batch
    # prompt is served whenever it asks", the hi arm would go front-half with this one
    assert ctl["batch_first_ms"] > 0.5 * ctl["last_arrival_ms"], \
        f"with ageing off the batch prompt was served in the front of its own drain: {ctl}"
