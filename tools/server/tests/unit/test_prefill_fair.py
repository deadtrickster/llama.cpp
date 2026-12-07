import json
import threading
import time

import requests
from utils import *

# --prefill-fair decides who spends a capped prefill pass.
#
# While another slot is generating, --prefill-chunk caps the pass at max(chunk, n_ubatch) tokens and the budget is
# shared by every slot that still has prompt left. The pass is spent by the first waiting slot in slot order, and a
# slot that finds the budget gone returns - so a deep prefill beside a shallow one leaves the shallow one nothing
# until the deep one finishes. Measured on darwin-1 (task 12915): a 2696-token prompt beside an 88k prefill got 6 of
# 46 passes and ran at 149 tokens/s against 1400 alone; here, on CPU, the starvation is total.
#
# --prefill-fair rotates the pass to whichever waiting prompt has gone longest without a chunk. The pass stays the
# same size, so the slots that are generating wait no longer for a batch; only the order inside it changes.
#
# The two prompts share their text on purpose and both ask cache_prompt False: with prefix reuse the shallow one
# would be served from the deep one's cache and the test would measure the cache, not the pass.

INCUMBENT_TOKENS = 6000
NEWCOMER_TOKENS = 1200
DECODER_TOKENS = 6000
SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def _mk(log_path: str, fair: bool) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = 3
    sp.n_ctx = 8192
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.kv_unified = True
    sp.cache_ram = 0
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.prefill_chunk = 512
    sp.decode_per_prefill = 8
    sp.prefill_fair = fair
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


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _stream(sp: ServerProcess, prompt: str, n_predict: int, out: dict, delay_s: float = 0.0,
            id_slot: int | None = None, t_zero: float | None = None):
    """POST a streaming completion and record when the first token arrived.

    /completion here yields {content, tokens, stop} events with timings on the last one. A reader that watches
    the wrong key sees no arrivals, so every stall looks like a clean run.
    """
    if delay_s:
        time.sleep(delay_s)
    t0 = time.perf_counter()
    tokens = 0
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
            "ignore_eos": True, "stream": True, "cache_prompt": False}
    if id_slot is not None:
        # the slots are handed out by LRU, so an unpinned newcomer lands on a LOWER index than the incumbent and
        # wins the pass by ordering alone. Pin them: the pass is spent in slot order.
        body["id_slot"] = id_slot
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
            text = ev.get("content")
            if not text:
                # the shapes of the other routes, kept so the reader is never the reason a stall goes unseen
                for ch in ev.get("choices") or []:
                    text = ch.get("text") or (ch.get("delta") or {}).get("content")
                    if text:
                        break
            if not text:
                text = (ev.get("token") or {}).get("text")
            if text:
                tokens += 1
                if "first_ms" not in out:
                    now = time.perf_counter()
                    out["first_ms"] = 1000 * (now - t0)
                    if t_zero is not None:
                        out["first_abs_ms"] = 1000 * (now - t_zero)
    out["tokens"] = tokens
    out["done_ms"] = 1000 * (time.perf_counter() - t0)


def _run(log_path: str, fair: bool) -> dict:
    sp = _mk(log_path, fair)
    sp.start()
    try:
        _wait_ready(sp)
        p_inc = _prompt_of(sp, INCUMBENT_TOKENS)
        p_new = _prompt_of(sp, NEWCOMER_TOKENS)

        outs = {"dec": {}, "inc": {}, "new": {}}
        dec = threading.Thread(target=_stream, args=(sp, "Tell me a story about a lighthouse keeper.",
                                                     DECODER_TOKENS, outs["dec"]), kwargs={"id_slot": 0})
        dec.start()
        time.sleep(0.8)   # the decoder is generating before any prompt arrives, so the cap is in force
        # one clock for both prompts: the question is whether the newcomer answers WHILE the deep prompt is
        # still prefilling, and a per-request clock starts the newcomer 0.3 s late and hides exactly that
        t_zero = time.perf_counter()
        t_inc = threading.Thread(target=_stream, args=(sp, p_inc, 4, outs["inc"]),
                                 kwargs={"id_slot": 1, "t_zero": t_zero})
        t_inc.start()
        time.sleep(0.3)
        _stream(sp, p_new, 4, outs["new"], id_slot=2, t_zero=t_zero)
        t_inc.join(timeout=600)
        dec.join(timeout=600)

        assert outs["inc"].get("first_abs_ms") is not None, "the incumbent never produced a token"
        assert outs["new"].get("first_abs_ms") is not None, "the newcomer never produced a token"
        return {"incumbent_first_ms": outs["inc"]["first_ms"], "newcomer_first_ms": outs["new"]["first_ms"],
                "incumbent_first_abs_ms": outs["inc"]["first_abs_ms"],
                "newcomer_first_abs_ms": outs["new"]["first_abs_ms"],
                "incumbent_total_ms": outs["inc"].get("done_ms"), "newcomer_total_ms": outs["new"].get("done_ms"),
                "decoder_tokens": outs["dec"].get("tokens"), "fair": fair}
    finally:
        sp.stop()


def test_the_capped_pass_rotates_to_the_prompt_that_waited_longest(tmp_path):
    r = _run(str(tmp_path / "fair.log"), True)
    # the shallow prompt arrives second and needs a fraction of the deep one's passes: with the rotation it is
    # answering while the deep prompt still has most of its prefill left
    assert r["newcomer_first_abs_ms"] < r["incumbent_first_abs_ms"], \
        f"with --prefill-fair the newcomer still waited behind the incumbent: {r}"


def test_without_the_rotation_the_first_prompt_spends_the_whole_pass(tmp_path):
    r = _run(str(tmp_path / "unfair.log"), False)
    # the deep prompt takes every pass until it is done, so on one clock the newcomer's first token follows the
    # incumbent's. This is the behaviour --prefill-fair exists to change; if it stops holding, the flag is doing
    # something other than rotating the pass and the fair test above proves nothing.
    assert r["newcomer_first_abs_ms"] > r["incumbent_first_abs_ms"], \
        f"without --prefill-fair the newcomer got a pass before the incumbent finished: {r}"
