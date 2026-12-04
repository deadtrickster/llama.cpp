import json
import re
import threading
import time

import requests
from utils import *

# Perceived concurrency: what ONE conversation sees while the server is busy with another.
#
# Every other test in this suite asks whether the right tokens came back. These ask how long a
# streaming conversation waited for its next one, and how long a returning conversation waited for
# its first, split by where its state lived (in the KV under its own sequence id, in the RAM tier,
# or in a record on NVMe). Those are the two numbers the goal is stated in, and they are the only
# ones a scheduler change can be judged by.
#
# The instrument is per-token arrival time: `_stream()` stamps every chunk as it lands, so a gap is
# measured where the client feels it, not inferred from server timings. Every arm also proves its
# own mechanism from the log - a test that claims "restored from NVMe" while the entry was still in
# RAM measures nothing.

PROMPT_A = "Once upon a time in a land far away there lived a brave knight who"
PROMPT_B = "In a small village by the sea an old fisherman mended his nets every morning"

# today's measurement on the CPU build: a conversation whose neighbour is prefilling stalls for about
# one prefill batch. This bound catches a stall of a different order, not a percentage.
GAP_BOUND_S = 3.0


def _mk(log, n_slots=1, n_ctx=4096, n_batch=None, cache_ram=0, disk=None, cache_disk=None,
        decode_per_prefill=None, group_tokens=None, env=None, model="tinyllama2"):
    # two models, for two reasons: the gap needs one slow enough on a CPU that a prefill batch spans
    # hundreds of milliseconds (mamba-130m), and the restore arms need an attention model, whose state
    # resumes at any depth (a recurrent one only resumes at a checkpoint)
    if model == "mamba":
        sp = ServerProcess()
        sp.model_hf_repo = "Felladrin/gguf-mamba-130m-hf"
        sp.model_hf_file = "mamba-130m-hf.Q8_0.gguf"
        sp.model_alias = "mamba-130m"
    else:
        sp = ServerPreset.tinyllama2()
    sp.n_slots = n_slots
    sp.n_ctx = n_ctx
    sp.n_batch = n_batch
    sp.n_predict = None            # the preset's --n-predict 64 is not a cap we want
    sp.temperature = 0.0
    sp.kv_unified = True           # one pool: a conversation's cells outlive its seat
    sp.cache_ram = cache_ram
    sp.no_cache_idle_slots = cache_ram == 0
    sp.spec_type = "none"          # the server default drafts, which changes token counts
    sp.decode_per_prefill = decode_per_prefill
    sp.n_threads = 4
    if disk is not None:
        sp.slot_save_path = disk
        sp.cache_disk = cache_disk if cache_disk is not None else 256
    if group_tokens is not None:
        sp.cache_group_tokens = group_tokens
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if env:
        sp.env.update(env)
    sp.log_path = log
    return sp


def _wait_ready(sp, timeout_s=180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _log_text(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def _tokens(sp, text):
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    return r.body["tokens"]


def _long_prompt(sp, n_tokens):
    """A distinct, tokenizer-stable prompt of about n_tokens tokens: a conversation, not a repeat of
    another test's prompt, so the cache cannot serve it."""
    unit = "The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "
    text, tokens = "", 0
    while tokens < n_tokens:
        text += unit
        tokens = len(_tokens(sp, text))
    return text


def _stream(sp, prompt, n_predict, out, tag, timeout=600):
    """One streamed completion. Stamps every chunk's arrival, so a stall is measured where a client
    feels it, and keeps the text (a resumed generation must still be the same one)."""
    url = f"http://{sp.server_host}:{sp.server_port}/completion"
    r = requests.post(url, json={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                                 "top_k": 1, "seed": 42, "cache_prompt": True, "stream": True,
                                 "ignore_eos": True}, stream=True, timeout=timeout)
    assert r.status_code == 200, (tag, r.status_code)
    stamps, text, timings = [], "", {}
    for raw in r.iter_lines():
        if not raw or not raw.startswith(b"data: "):
            continue
        d = json.loads(raw[6:])
        stamps.append(time.time())
        text += d.get("content", "")
        if d.get("timings"):
            timings = d["timings"]
        if d.get("stop"):
            break
    out[tag] = {"stamps": stamps, "text": text, "t_first": stamps[0] if stamps else None,
                "timings": timings}
    assert stamps, (tag, "the stream ended without a token")


def _gaps(stamps):
    return [b - a for a, b in zip(stamps, stamps[1:])]


def _pct(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(q * (len(s) - 1)))]


def _stats(stamps):
    g = _gaps(stamps)
    return {"p50": _pct(g, 0.50), "p99": _pct(g, 0.99), "max": max(g) if g else 0.0, "n": len(stamps)}


def _stream_against_a_prefill(n_batch, chunk=None, prompt_tokens=1400, a_tokens=400):
    """A streams while B prefills, and what A saw is measured per token. Merged batching
    (--decode-per-prefill 0) gives A exactly one token per prefill batch, so the tokens A gets while B
    prefills count B's batches, and its worst gap in that window is one batch long."""
    log = server_log_path()
    sp = _mk(log, model="mamba", n_slots=2, n_ctx=8192, n_batch=n_batch, decode_per_prefill=0)
    sp.prefill_chunk = chunk
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        long_prompt = _long_prompt(sp, prompt_tokens)
        n_b = len(_tokens(sp, long_prompt))
        assert n_b >= 0.7 * prompt_tokens, n_b

        out = {}
        th = threading.Thread(target=_stream, args=(sp, PROMPT_A, a_tokens, out, "a"))
        th.start()
        time.sleep(0.5)

        t_sent = time.time()
        b = {}
        _stream(sp, long_prompt, 1, b, "b")
        th.join(timeout=600)
    finally:
        sp.stop()

    a = out["a"]
    during = [t for t in a["stamps"] if t_sent <= t <= b["b"]["t_first"]]
    assert a["text"], "A's stream came back empty"
    # the chunk a prefill actually gets: the batch has room for n_batch, and the cap narrows it
    eff_chunk = min(n_batch, chunk) if chunk else n_batch
    return {"during": len(during), "gaps": _gaps(during), "whole": _stats(a["stamps"]),
            "n_prompt": n_b, "batches": -(-n_b // eff_chunk), "chunk": eff_chunk}


def _report(label, r):
    g = r["gaps"]
    print(f"{label}: A streamed {r['whole']['n']} tokens; while B prefilled {r['n_prompt']} tokens in "
          f"{r['batches']} batches: {r['during']} tokens arrived, gaps p50 {_pct(g, 0.5) * 1000:.0f} ms "
          f"p99 {_pct(g, 0.99) * 1000:.0f} ms max {(max(g) if g else 0) * 1000:.0f} ms; whole-stream "
          f"p99 {r['whole']['p99'] * 1000:.0f} ms max {r['whole']['max'] * 1000:.0f} ms")


def test_a_streaming_conversation_keeps_moving_while_another_prefills():
    """Two conversations, one GPU: A streams while B prefills a long prompt. What A sees is
    measured per token - how many tokens arrived between B's send and B's first token, and the worst
    gap between two of A's tokens in that window. The number of prefill batches B takes is the unit:
    every token A gets during B's prefill costs one batch position, so a scheduler that gives decode
    its own clock shows up here as tokens delivered, not as a promise."""
    r = _stream_against_a_prefill(n_batch=128)
    _report("default", r)

    # the instrument: A must have produced tokens while B was prefilling, or there is nothing to measure
    assert r["during"] >= 2, (
        f"A produced {r['during']} tokens during B's {r['n_prompt']}-token prefill "
        f"({r['batches']} batches): its stream was {r['whole']['n']} tokens in total, "
        f"{r['whole']['max']:.2f} s worst gap")
    # and nobody sees a stall of the wrong order while another conversation is served
    assert r["whole"]["max"] <= GAP_BOUND_S, (
        f"A's worst inter-token gap was {r['whole']['max']:.2f} s while B prefilled {r['n_prompt']} "
        f"tokens (bound {GAP_BOUND_S} s)")


def test_the_prefill_chunk_bounds_the_gap_of_a_neighbour():
    """--prefill-chunk N caps the prompt tokens one conversation puts in a batch while another slot is
    generating. That batch is what a streaming conversation waits behind, so halving the chunk halves
    its worst gap and doubles the tokens it gets during the prefill. Both arms run on the same binary
    and the same box, back to back: without the cap the gap is the whole n_batch, with it a quarter."""
    off = _stream_against_a_prefill(n_batch=512)
    on = _stream_against_a_prefill(n_batch=512, chunk=128)
    _report("chunk off", off)
    _report("chunk 128", on)

    assert off["batches"] == 3, off
    assert on["batches"] >= 3 * off["batches"], on

    # tokens delivered during the prefill go with the number of batches, i.e. with 1/chunk
    assert on["during"] >= 2.0 * off["during"], (
        f"with --prefill-chunk 128 A got {on['during']} tokens during B's prefill against "
        f"{off['during']} without it, over {on['batches']} batches against {off['batches']}")

    # and the gap itself goes with the chunk: one prefill batch is what A waits behind
    assert _pct(on["gaps"], 0.99) <= 0.6 * _pct(off["gaps"], 0.99), (
        f"the worst prefill-window gap was {_pct(on['gaps'], 0.99) * 1000:.0f} ms with the cap against "
        f"{_pct(off['gaps'], 0.99) * 1000:.0f} ms without it")
    assert on["whole"]["max"] <= off["whole"]["max"], (
        f"the cap made A's whole-stream worst gap worse: {on['whole']['max']:.2f} s against "
        f"{off['whole']['max']:.2f} s")


def _ttft_arm(log, prompt, *, cache_ram, disk, cache_disk, env, n_neighbours=1):
    """Time to first token for one conversation whose state had to leave its seat, plus the log the arm
    has to prove its mechanism from: the conversation runs, neighbours take the seat and (with a disk
    tier) push its record out of RAM, and the next turn asks for it again."""
    sp = _mk(log, n_slots=1, n_ctx=4096, cache_ram=cache_ram, disk=disk, cache_disk=cache_disk,
             group_tokens=0 if disk else None, env=env)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        _stream(sp, prompt, 8, {}, "warm")            # the conversation exists
        for i in range(n_neighbours):                # and loses its seat, and its place in the tier
            _stream(sp, f"Neighbour {i}. " + _long_prompt(sp, 300), 8, {}, f"neighbour{i}")
        t0 = time.time()
        out = {}
        _stream(sp, prompt, 8, out, "again")
        ttft = out["again"]["t_first"] - t0
        return ttft, _log_text(log), out["again"]["timings"]
    finally:
        sp.stop()


def test_time_to_first_token_by_where_the_state_lives():
    """A conversation that comes back is served from one of three places, and each costs a different
    thing: its own cells in the KV (zero copy), a state in the RAM tier (a copy), or a record read
    from NVMe (a copy plus a read). TTFT is measured per arm and each arm proves its own location
    from the log, so a "restore" that never left RAM cannot be reported as a cold one."""
    prompt = None

    # resident: nothing else runs on the only seat, so the prompt is still in the KV under its id
    log = server_log_path()
    sp = _mk(log, n_slots=1, n_ctx=4096, cache_ram=0)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt = _long_prompt(sp, 400)
        n_prompt = len(_tokens(sp, prompt))
        _stream(sp, prompt, 8, {}, "warm")
        t0 = time.time()
        out = {}
        _stream(sp, prompt, 8, out, "again")
        out["again"]["ttft"] = out["again"]["t_first"] - t0
        resident_ttft = out["again"]["ttft"]
        resident_cache_n = out["again"]["timings"].get("cache_n")
        resident_log = _log_text(log)
    finally:
        sp.stop()

    # RAM tier: a neighbour takes the seat, so the state is saved and its cells dropped; the next
    # turn restores it from the tier without reading a file
    log_ram = server_log_path()
    ram_ttft, ram_log, ram_timings = _ttft_arm(
        log_ram, prompt, cache_ram=4096, disk=None, cache_disk=None, env={})

    # NVMe: a tier too small to keep several conversations spills the older record to disk, so the next
    # turn has to read it back. The delay hook makes the read visible instead of hoping the test machine
    # is slow that second
    log_disk = server_log_path()
    disk_dir = take_tmpdir("llama-perceived-")
    nvme_ttft, nvme_log, nvme_timings = _ttft_arm(
        log_disk, prompt, cache_ram=8, disk=disk_dir, cache_disk=256, n_neighbours=10,
        env={"LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768", "LLAMA_SERVER_RESTORE_DELAY_MS": "100"})

    # the read is the only thing that can explain a TTFT this long, so it is named and sized
    unspill = re.search(r"unspill:.*restored\s+(\d+) tokens \([\d.]+ MiB\) in (\d+) ms", nvme_log)
    print(f"TTFT: resident {resident_ttft * 1000:.0f} ms (cache_n {resident_cache_n}), "
          f"RAM tier {ram_ttft * 1000:.0f} ms, NVMe {nvme_ttft * 1000:.0f} ms "
          f"(read {unspill.group(2) if unspill else '?'} ms for {unspill.group(1) if unspill else '?'} tokens)")

    # each arm is what it says it is: a restore that took no read is the RAM tier, a record read is
    # NVMe, and neither is a re-prefill (prompt_n is what was actually evaluated, at INFO)
    assert resident_cache_n >= n_prompt - 1, (
        f"the resident arm did not reuse its own cells: cache_n {resident_cache_n}")
    assert "unspill: restored" not in resident_log
    assert ram_timings.get("prompt_n") == 1, (
        f"the RAM arm re-prefilled {ram_timings.get('prompt_n')} of {n_prompt} tokens instead of "
        f"restoring:\n{_evidence(ram_log, 'prompt cache', 're-seated', 'restore', 'unspill')}")
    assert ram_timings.get("cache_n", 0) >= n_prompt - 1, ram_timings
    assert "unspill: restored" not in ram_log, (
        "the RAM arm read a file, so the entry was not in RAM:\n" + _evidence(ram_log, "L2:", "unspill"))
    assert unspill, ("the NVMe arm never read a record back:\n"
                     + _evidence(nvme_log, "L2:", "unspill", "prompt cache", "restored"))
    assert nvme_timings.get("prompt_n") == 1, nvme_timings
    assert int(unspill.group(1)) >= 400, (
        f"the NVMe arm read {unspill.group(1)} tokens back, not the conversation")
    assert int(unspill.group(2)) >= 100, f"the delay hook did not apply (read took {unspill.group(2)} ms)"

    # and the ordering the copies imply: a cold read cannot be free
    assert nvme_ttft > ram_ttft, (
        f"NVMe TTFT {nvme_ttft * 1000:.0f} ms was not worse than the RAM tier's {ram_ttft * 1000:.0f} ms")


def _evidence(text, *needles):
    lines = [line for line in text.splitlines() if any(n in line for n in needles)]
    return "\n".join(lines[-20:])
