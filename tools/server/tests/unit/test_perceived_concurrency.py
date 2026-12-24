import json
import re
import threading
import time

import requests
import pytest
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


def _mk(log, n_slots=1, n_ctx=4096, n_batch=None, cache_ram=0, disk=None, cache_tier_disk_mib=None,
        decode_per_prefill=None, group_tokens=None, env=None, model="tinyllama2", spill_seconds=0):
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
        sp.cache_tier_disk_mib = cache_tier_disk_mib if cache_tier_disk_mib is not None else 256
    if group_tokens is not None:
        sp.cache_group_tokens = group_tokens
    if spill_seconds:
        sp.cache_spill_seconds = spill_seconds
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


def _stream(sp, prompt, n_predict, out, tag, timeout=600, hint=None):
    """One streamed completion. Stamps every chunk's arrival, so a stall is measured where a client
    feels it, and keeps the text (a resumed generation must still be the same one). `hint` is the
    harness's private x_hint object (docs/HARNESS-HINTS.md)"""
    url = f"http://{sp.server_host}:{sp.server_port}/completion"
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
            "top_k": 1, "seed": 42, "cache_prompt": True, "stream": True,
            "ignore_eos": True}
    if hint is not None:
        body["x_hint"] = hint
    r = requests.post(url, json=body, stream=True, timeout=timeout)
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


def _stream_against_a_prefill(n_batch, chunk=None, prompt_tokens=1400, a_tokens=400, hint=None, n_ubatch=None):
    """A streams while B prefills, and what A saw is measured per token. Merged batching
    (--decode-per-prefill 0) gives A exactly one token per prefill batch, so the tokens A gets while B
    prefills count B's batches, and its worst gap in that window is one batch long."""
    log = server_log_path()
    sp = _mk(log, model="mamba", n_slots=2, n_ctx=8192, n_batch=n_batch, decode_per_prefill=0)
    sp.prefill_chunk = chunk
    # the cap is clamped to the micro-batch (a chunk that can never reach the near-end checkpoint offsets takes a
    # checkpoint on every pass), so a cap below -ub is a no-op by design: an arm that means to test a small chunk
    # has to make the micro-batch small with it
    if n_ubatch:
        sp.n_ubatch = n_ubatch
    elif chunk:
        sp.n_ubatch = min(n_batch, chunk)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        long_prompt = _long_prompt(sp, prompt_tokens)
        n_b = len(_tokens(sp, long_prompt))
        assert n_b >= 0.7 * prompt_tokens, n_b

        out = {}
        th = threading.Thread(target=_stream, args=(sp, PROMPT_A, a_tokens, out, "a"),
                              kwargs={"hint": hint})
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

    # the gap itself goes with the chunk: one prefill batch is what A waits behind. This is the assertion that
    # holds regardless of how fast the box is - the token count in the window depends on wall clock (a faster
    # machine fits more tokens into the same prefill), the gap does not
    assert _pct(on["gaps"], 0.99) <= 0.6 * _pct(off["gaps"], 0.99), (
        f"the worst prefill-window gap was {_pct(on['gaps'], 0.99) * 1000:.0f} ms with the cap against "
        f"{_pct(off['gaps'], 0.99) * 1000:.0f} ms without it")
    assert on["whole"]["max"] <= off["whole"]["max"], (
        f"the cap made A's whole-stream worst gap worse: {on['whole']['max']:.2f} s against "
        f"{off['whole']['max']:.2f} s")

    # a cap below -ub is clamped to it: the near-end checkpoint offsets are 4 + n_ubatch tokens from the tip,
    # and a chunk that can never reach them takes a checkpoint on every pass. So 256 with -ub 512 must behave
    # like 512, not like 256
    tiny = _stream_against_a_prefill(n_batch=512, chunk=256, n_ubatch=512)
    same = _stream_against_a_prefill(n_batch=512, chunk=512, n_ubatch=512)
    _report("chunk 256, -ub 512 (clamped)", tiny)
    _report("chunk 512, -ub 512", same)
    assert _pct(tiny["gaps"], 0.99) >= 0.65 * _pct(same["gaps"], 0.99), (
        f"a cap of 256 with -ub 512 produced a {_pct(tiny['gaps'], 0.99) * 1000:.0f} ms gap against "
        f"{_pct(same['gaps'], 0.99) * 1000:.0f} ms for 512: the clamp did not hold")


def _ttft_arm(log, prompt, *, cache_ram, disk, cache_tier_disk_mib, env, n_neighbours=1, spill_seconds=0):
    """Time to first token for one conversation whose state had to leave its seat, plus the log the arm
    has to prove its mechanism from: the conversation runs, neighbours take the seat and (with a disk
    tier) push its record out of RAM, and the next turn asks for it again."""
    sp = _mk(log, n_slots=1, n_ctx=4096, cache_ram=cache_ram, disk=disk, cache_tier_disk_mib=cache_tier_disk_mib,
             group_tokens=0 if disk else None, env=env, spill_seconds=spill_seconds)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        _stream(sp, prompt, 8, {}, "warm")            # the conversation exists
        for i in range(n_neighbours):                # and loses its seat, and its place in the tier
            _stream(sp, f"Neighbour {i}. " + _long_prompt(sp, 300), 8, {}, f"neighbour{i}")
        if spill_seconds:
            # the mirror pass runs on the loop's cadence, and the loop only ticks on a task: wait out the
            # interval, then give it one to run, so the entry is on disk AND in RAM before the next turn
            time.sleep(spill_seconds + 0.3)
            _stream(sp, f"Neighbour 0 again. " + _long_prompt(sp, 300), 1, {}, "tick")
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

    # RAM tier, mirrored: a neighbour takes the seat, so the state is saved and its cells dropped, and the
    # periodic mirror puts a copy on disk too - the entry is then `spilled()` AND resident. The next turn must
    # still be served from RAM, inside the loop: gating the mover on spilled() alone would read the file back,
    # hand the seat over and defer, turning a RAM hit into a disk restore
    log_ram = server_log_path()
    ram_dir = take_tmpdir("llama-mirror-")
    # 40 neighbours, not 10: the mirror pass runs on the loop's own cadence once a second, and the arm has to
    # live long enough for one to happen - the entry is only "on disk AND in RAM" after it
    ram_ttft, ram_log, ram_timings = _ttft_arm(
        log_ram, prompt, cache_ram=4096, disk=ram_dir, cache_tier_disk_mib=256, env={}, spill_seconds=1,
        n_neighbours=40)

    # NVMe: a tier too small to keep the conversations spills the older record to disk, so the next turn has
    # to read it back. 2 MiB holds two of these ~0.3 MiB entries, so the eleventh neighbour is long past the
    # point where the first one had to go. The delay hook makes the read visible instead of hoping the test
    # machine is slow that second
    log_disk = server_log_path()
    disk_dir = take_tmpdir("llama-perceived-")
    nvme_ttft, nvme_log, nvme_timings = _ttft_arm(
        log_disk, prompt, cache_ram=2, disk=disk_dir, cache_tier_disk_mib=256, n_neighbours=10,
        env={"LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768", "LLAMA_SERVER_RESTORE_DELAY_MS": "100"})

    # the read is the only thing that can explain a TTFT this long, so it is named and sized
    unspill = re.search(r"L2: restored\s+(\d+) tokens \([\d.]+ MiB\) in (\d+) ms", nvme_log)
    print(f"TTFT: resident {resident_ttft * 1000:.0f} ms (cache_n {resident_cache_n}), "
          f"RAM tier {ram_ttft * 1000:.0f} ms, NVMe {nvme_ttft * 1000:.0f} ms "
          f"(read {unspill.group(2) if unspill else '?'} ms for {unspill.group(1) if unspill else '?'} tokens)")

    # each arm is what it says it is: a restore that took no read is the RAM tier, a record read is
    # NVMe, and neither is a re-prefill (prompt_n is what was actually evaluated, at INFO)
    assert resident_cache_n >= n_prompt - 1, (
        f"the resident arm did not reuse its own cells: cache_n {resident_cache_n}")
    assert "L2: restored" not in resident_log
    assert ram_timings.get("prompt_n") == 1, (
        f"the RAM arm re-prefilled {ram_timings.get('prompt_n')} of {n_prompt} tokens instead of "
        f"restoring:\n{_evidence(ram_log, 'prompt cache', 're-seated', 'restore', 'restored')}")
    assert ram_timings.get("cache_n", 0) >= n_prompt - 1, ram_timings
    assert "L2: restored" not in ram_log, (
        "the RAM arm read a file, so the entry was not in RAM:\n" + _evidence(ram_log, "L2:", "unspill"))
    assert "mirroring" in ram_log, (
        "precondition: nothing was mirrored, so the entry was not on disk and a RAM hit was the only path:\n"
        + _evidence(ram_log, "L2:"))
    assert "off the loop" not in ram_log, (
        "a RAM hit went through the mover (a disk read, a seat hand-back and a defer) because the entry was "
        "mirrored:\n" + _evidence(ram_log, "off the loop", "reading"))
    assert unspill, ("the NVMe arm never read a record back:\n"
                     + _evidence(nvme_log, "L2:", "unspill", "prompt cache", "restored"))
    assert nvme_timings.get("prompt_n") == 1, nvme_timings
    assert int(unspill.group(1)) >= 400, (
        f"the NVMe arm read {unspill.group(1)} tokens back, not the conversation")
    assert int(unspill.group(2)) >= 100, f"the delay hook did not apply (read took {unspill.group(2)} ms)"

    # and the ordering the copies imply: a cold read cannot be free
    assert nvme_ttft > ram_ttft, (
        f"NVMe TTFT {nvme_ttft * 1000:.0f} ms was not worse than the RAM tier's {ram_ttft * 1000:.0f} ms")


def _admission_server(log, aging=None, n_ctx=16384, debug=False, env=None):
    """One seat, one pool, a RAM tier and a disk: enough conversations to spill the oldest record, and no
    quantum so the conversation holding the seat keeps it until it is done. --parallel-max 1 is what makes a
    second arrival wait instead of taking a new seat."""
    disk = take_tmpdir("llama-admit-")
    sp = _mk(log, n_slots=1, n_ctx=n_ctx, n_batch=128, cache_ram=8, disk=disk, cache_tier_disk_mib=256,
             group_tokens=0)
    sp.parallel_max = 1
    sp.slot_quantum = None
    sp.slot_defer_aging = aging
    sp.debug = debug          # the tests that read the queue order need the pop line, which is DBG
    if env:
        sp.env.update(env)
    return sp


def _deferred_pop_order(text):
    """The ids the deferred queue popped, in order, and which of them was the spilled conversation: the one
    whose admission logs the fetch. A client can no longer see the queue order - a waiter whose state is on
    NVMe hands the seat back while its bytes are read, so it is served after a resident one either way - so the
    order is read where it is decided."""
    pops = [(m.start(), int(m.group(1))) for m in re.finditer(r"pop deferred task, id_task = (\d+)", text)]
    read_at = text.find("off the loop")
    assert pops, "nothing was deferred, so there is no order to read"
    assert read_at >= 0, "no waiter needed a read, so the two cannot be told apart"
    spilled = [n for pos, n in pops if pos < read_at]
    assert spilled, "the reading task was not popped at all"
    return [n for _, n in pops], spilled[-1]


def _spill_conversation(sp, prompt, n_neighbours=10, n_prompt=400):
    """Run a conversation, then enough others to push its record out of the RAM tier onto NVMe. Returns
    its prompt."""
    _stream(sp, prompt, 8, {}, "spill-warm")
    for i in range(n_neighbours):
        _stream(sp, f"Neighbour {i}. " + _long_prompt(sp, 300), 8, {}, f"n{i}")
    return prompt


def test_a_slow_restore_does_not_stall_another_conversation():
    """Two seats: one conversation streams while the other's record is read back from NVMe with the read
    slowed down. The reader's first token is allowed to wait for its own bytes; the streaming
    conversation's inter-token gap is not - a read that holds the server loop is a stall every other
    conversation pays for, and the gap across the restore is where it shows (docs/PERCEIVED-CONCURRENCY.md,
    section B)."""
    log = server_log_path()
    disk = take_tmpdir("llama-mover-")
    sp = _mk(log, n_slots=2, n_ctx=8192, n_batch=128, cache_ram=8, disk=disk, cache_tier_disk_mib=256,
             group_tokens=0,
             env={"LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768", "LLAMA_SERVER_RESTORE_DELAY_MS": "60"})
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        a_prompt = "Streaming. " + _long_prompt(sp, 300)
        b_prompt = _spill_conversation(sp, "Coming back. " + _long_prompt(sp, 400))

        # A streams until the test says stop: the model is fast enough on this box that one completion of a
        # few thousand tokens can finish before a slowed read does, and then there is no window to measure
        stop = threading.Event()
        stamps = []

        def stream_a():
            while not stop.is_set():
                out = {}
                _stream(sp, a_prompt, 2000, out, "a")
                stamps.extend(out["a"]["stamps"])

        th = threading.Thread(target=stream_a)
        th.start()
        time.sleep(0.3)                       # A is streaming before B asks for its bytes
        t0 = time.time()
        b = {}
        _stream(sp, b_prompt, 8, b, "b")       # this one pays the read
        stop.set()
        th.join(timeout=60)
        text = _log_text(log)
    finally:
        sp.stop()

    b_ttft = b["b"]["t_first"] - t0
    during = [t for t in stamps if t0 <= t <= b["b"]["t_first"]]
    # what A experienced: the one gap that spans the restore - from the last token it got before B asked for
    # its bytes to the first it got after they arrived. A window with tokens in it hides a stall between
    # them; this does not
    before = [t for t in stamps if t <= t0]
    after  = [t for t in stamps if t >= b["b"]["t_first"]]
    assert before and after, "A's stream did not span B's restore"
    # the worst gap inside that window, boundary to boundary: the window's own length is not a stall, the
    # longest silence between two of A's tokens is
    window = [before[-1]] + [t for t in stamps if t0 <= t <= b["b"]["t_first"]] + [after[0]]
    stood_still = max(_gaps(window))
    read = re.search(r"L2: restored\s+\d+ tokens \([\d.]+ MiB\) in (\d+) ms", text)
    print(f"mover: B's first token came {b_ttft * 1000:.0f} ms after its send (read "
          f"{read.group(1) if read else '?'} ms); A stood still for {stood_still * 1000:.0f} ms "
          f"and produced {len(during)} tokens in that window")

    # the premise: the read really was slow enough to be felt
    assert read and int(read.group(1)) >= 200, (read.group(1) if read else None, _evidence(text, "restored"))
    assert b_ttft > 0.25, f"B's restore was not slow enough to measure against ({b_ttft * 1000:.0f} ms)"
    # and A kept streaming through it: no stall of the order of the read
    assert stood_still <= 0.25 * b_ttft, (
        f"A stood still for {stood_still * 1000:.0f} ms while B's record was read back "
        f"({b_ttft * 1000:.0f} ms of which {read.group(1)} ms was the read): the read is on the loop")


def _prepare_two_waiters(sp, n_prompt=400, n_neighbours=10):
    """S's conversation ends up on NVMe (older, pushed out by the neighbours) and R's in the RAM tier (it
    ran last). Returns the two prompts."""
    s_prompt = _long_prompt(sp, n_prompt)
    _stream(sp, s_prompt, 8, {}, "s-warm")
    for i in range(n_neighbours):
        _stream(sp, f"Neighbour {i}. " + _long_prompt(sp, 300), 8, {}, f"n{i}")
    r_prompt = "Second conversation. " + _long_prompt(sp, n_prompt)
    _stream(sp, r_prompt, 8, {}, "r-warm")
    return s_prompt, r_prompt


def _two_waiters_behind_a_generation(sp, s_prompt, r_prompt, r_delay_s=0.06, holder_tokens=3000, hint=None):
    """G holds the only seat; S and R arrive behind it and are both deferred. Each one's wait is measured
    from the instant the seat could have been handed over - G's last token - because a wait measured from
    each request's own send is dominated by the 60 ms between them, not by who was admitted first. The
    waiters generate 400 tokens each, so the one that gets the seat holds it long enough to tell."""
    out = {}

    def send(tag, prompt):
        # 2000 tokens, not 400: a waiter whose state is on NVMe now pays its read before its first token, so
        # the seat it then holds is what separates the two orders - a short run makes them arrive together
        _stream(sp, prompt, 2000, out, tag, hint=hint)

    g = threading.Thread(target=_stream, args=(sp, "Holder. " + _long_prompt(sp, 300), holder_tokens, out, "g"))
    g.start()
    time.sleep(0.1)                       # G owns the seat before anybody queues behind it

    ts = threading.Thread(target=send, args=("s", s_prompt))
    tr = threading.Thread(target=send, args=("r", r_prompt))
    ts.start()
    time.sleep(r_delay_s)
    tr.start()
    for t in (ts, tr, g):
        t.join(timeout=600)

    t_free = out["g"]["stamps"][-1]
    return {tag: out[tag]["t_first"] - t_free for tag in ("s", "r")}


def test_the_conversation_whose_state_is_in_ram_gets_the_seat_first():
    """Two requests wait behind a generation. One conversation's record is on NVMe, the other's is in the
    RAM tier. The seat that frees up goes to the one that costs a copy, not a read and a copy: the order is
    what the request costs to serve, not when it arrived. Both were deferred (--parallel-max 1, the seat
    busy) or the comparison would not exist."""
    log = server_log_path()
    # a slow read, so the spilled task's bytes are certainly not here when the seat frees: what decides then is
    # the ranking (RAM before NVMe), not whose read happened to finish first
    sp = _admission_server(log, debug=True,
                           env={"LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768",
                                "LLAMA_SERVER_RESTORE_DELAY_MS": "400"})
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        s_prompt, r_prompt = _prepare_two_waiters(sp)
        ttft = _two_waiters_behind_a_generation(sp, s_prompt, r_prompt, hint=HINT_INTERACTIVE)
        text = _log_text(log)
    finally:
        sp.stop()

    order, spilled = _deferred_pop_order(text)
    print(f"admission: the queue popped {order} (the spilled conversation is {spilled}); "
          f"first tokens, measured from the seat freeing: NVMe {ttft['s'] * 1000:.0f} ms, "
          f"RAM {ttft['r'] * 1000:.0f} ms")

    # the ranking is the pop order: the cheap state goes before the one that needs the disk
    assert order[0] != spilled, (
        f"the spilled conversation was popped first ({order}): the RAM-tier one should have been")


def test_ranking_is_off_until_a_request_asks_for_it():
    """Admission ranking changes when requests are served, so it is off unless a request carries a hint or
    --slot-defer-rank is given: the same two waiters as the test above, unhinted, are served in the order
    they arrived. A server that nobody is telling anything about behaves exactly as it did before."""
    log = server_log_path()
    sp = _admission_server(log, debug=True)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        s_prompt, r_prompt = _prepare_two_waiters(sp)
        ttft = _two_waiters_behind_a_generation(sp, s_prompt, r_prompt)
        text = _log_text(log)
    finally:
        sp.stop()

    order, spilled = _deferred_pop_order(text)
    print(f"no hint: the queue popped {order} (the spilled conversation is {spilled})")
    assert order[0] == spilled, (
        f"without a hint the spilled conversation sent first should have kept its place, and the queue "
        f"popped {order} (spilled = {spilled})")


def test_aging_bounds_the_wait_of_a_costly_conversation():
    """The rank is a preference, not a policy: past --slot-defer-aging a task outranks every state, so a
    costly conversation that has waited its bound is not overtaken by a cheaper one. Same shape as the
    test above - the spilled conversation sent first, the RAM one 60 ms later - and the only thing that
    differs is the aging bound: at 0 every deferred task is aged, so the order is arrival again and the
    spilled conversation wins, where the test above has the RAM one winning at 2000 ms."""
    log = server_log_path()
    sp = _admission_server(log, aging=0, debug=True)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        s_prompt, r_prompt = _prepare_two_waiters(sp)
        ttft = _two_waiters_behind_a_generation(sp, s_prompt, r_prompt, hint=HINT_INTERACTIVE)
        text = _log_text(log)
    finally:
        sp.stop()

    order, spilled = _deferred_pop_order(text)
    print(f"aging 0: the queue popped {order} (the spilled conversation is {spilled})")
    assert order[0] == spilled, (
        f"with --slot-defer-aging 0 the order was not arrival again: the queue popped {order} "
        f"(spilled = {spilled})")


def _evidence(text, *needles):
    lines = [line for line in text.splitlines() if any(n in line for n in needles)]
    return "\n".join(lines[-20:])


# [hint] the private request hint, as the harness would send it (docs/HARNESS-HINTS.md)
HINT_INTERACTIVE = {"v": 1, "lane": "interactive", "human_waiting": True}
HINT_BACKGROUND = {"v": 1, "lane": "background", "human_waiting": False}


def test_an_interactive_request_takes_the_seat_before_a_background_one():
    """Both requests wait behind a generation, in the order background then interactive. The class of
    work outranks the order of arrival: the person waiting on an answer gets the seat first, and the
    background turn takes the next one. The two conversations are in the same state (both in the RAM
    tier), so the lane is the only thing that can order them."""
    log = server_log_path()
    sp = _admission_server(log)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        bg_prompt = "Background fold. " + _long_prompt(sp, 400)
        ui_prompt = "Operator question. " + _long_prompt(sp, 400)
        _stream(sp, bg_prompt, 8, {}, "bg-warm")
        _stream(sp, ui_prompt, 8, {}, "ui-warm")

        out, delays = {}, {}

        def send(tag, prompt, hint):
            delays[tag] = time.time()
            _stream(sp, prompt, 8, out, tag, hint=hint)

        g = threading.Thread(target=_stream, args=(sp, "Holder. " + _long_prompt(sp, 300), 3000, out, "g"))
        g.start()
        time.sleep(0.1)
        tb = threading.Thread(target=send, args=("bg", bg_prompt, HINT_BACKGROUND))
        tu = threading.Thread(target=send, args=("ui", ui_prompt, HINT_INTERACTIVE))
        tb.start()
        time.sleep(0.06)
        tu.start()
        for t in (tb, tu, g):
            t.join(timeout=600)
        ttft = {tag: out[tag]["t_first"] - delays[tag] for tag in ("bg", "ui")}
    finally:
        sp.stop()

    print(f"hint: the background request waited {ttft['bg'] * 1000:.0f} ms, the interactive one "
          f"{ttft['ui'] * 1000:.0f} ms (it arrived second)")
    assert ttft["ui"] < ttft["bg"], (
        f"the interactive request ({ttft['ui'] * 1000:.0f} ms) did not take the seat before the "
        f"background one ({ttft['bg'] * 1000:.0f} ms) that arrived before it")


def test_a_prefill_keeps_its_whole_batch_when_only_background_is_streaming():
    """--prefill-chunk protects a conversation somebody is reading. When every conversation generating
    beside a prefill says it is background, there is no gap to protect and the prefill takes the whole
    n_batch: fewer, longer batches, and the same prefill finishes with less per-batch overhead. Same
    shape as the chunk test, with the one streaming conversation declaring itself background."""
    bg  = _stream_against_a_prefill(n_batch=512, chunk=128, hint=HINT_BACKGROUND)
    ref = _stream_against_a_prefill(n_batch=512, chunk=128)
    _report("chunk 128, background stream", bg)
    _report("chunk 128, unhinted stream", ref)

    # the prefill went in whole batches again: fewer of them, so fewer tokens of the stream landed in
    # the window, and each of them waited behind a longer batch
    assert bg["during"] <= 0.6 * ref["during"], (
        f"the background stream got {bg['during']} tokens during the prefill against the unhinted "
        f"stream's {ref['during']}: the chunk cap was still applied")
    assert _pct(bg["gaps"], 0.99) >= 2.0 * _pct(ref["gaps"], 0.99), (
        f"the gap was {_pct(bg['gaps'], 0.99) * 1000:.0f} ms against {_pct(ref['gaps'], 0.99) * 1000:.0f} ms, "
        f"so the batches were not the whole n_batch")



def test_the_task_whose_read_finished_gets_the_seat():
    """Two spilled conversations wait behind a holder and their reads are different lengths. The one whose bytes
    arrive first must get the seat then. Popping by rank and arrival instead hands the seat to the other task,
    whose read is unfinished: it takes the seat, finds nothing to install, hands it straight back and defers
    again, and the finished one waits for the next seat handover with the seat idle."""
    log = server_log_path()
    disk = take_tmpdir("llama-stranded-")
    sp = _mk(log, n_slots=1, n_ctx=8192, n_batch=128, cache_ram=2, disk=disk, cache_tier_disk_mib=256,
             group_tokens=0,
             env={"LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768", "LLAMA_SERVER_RESTORE_DELAY_MS": "120"})
    sp.parallel_max = 1
    sp.slot_quantum = None
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        # a big record and a small one: the read is charged per unit, so the small one lands first
        big = "Big. " + _long_prompt(sp, 1200)
        _stream(sp, big, 8, {}, "big-warm")
        small = "Small. " + _long_prompt(sp, 200)
        _stream(sp, small, 8, {}, "small-warm")
        for i in range(12):
            _stream(sp, f"Neighbour {i}. " + _long_prompt(sp, 300), 8, {}, f"n{i}")
        assert "off the loop" not in _log_text(log), "precondition: a read started before anybody asked for one"

        out, delays = {}, {}

        def send(tag, prompt):
            delays[tag] = time.time()
            _stream(sp, prompt, 2000, out, tag)

        g = threading.Thread(target=_stream, args=(sp, "Holder. " + _long_prompt(sp, 300), 3000, out, "g"))
        g.start()
        time.sleep(0.1)
        tb = threading.Thread(target=send, args=("big", big))
        ts = threading.Thread(target=send, args=("small", small))
        tb.start()
        time.sleep(0.02)
        ts.start()
        for t in (tb, ts, g):
            t.join(timeout=600)
        text = _log_text(log)
    finally:
        sp.stop()

    waits = {tag: out[tag]["t_first"] - delays[tag] for tag in ("big", "small")}
    print(f"stranded: the small record's conversation started after {waits['small'] * 1000:.0f} ms, "
          f"the big one after {waits['big'] * 1000:.0f} ms")
    reads = re.findall(r"read off the loop in [\d.]+ ms", text)
    assert len(reads) >= 2, ("precondition: the two waiters did not both read:\n"
                             + _evidence(text, "off the loop", "spilled"))
    assert waits["small"] < waits["big"], (
        f"the conversation whose read finished first waited {waits['small'] * 1000:.0f} ms against the other's "
        f"{waits['big'] * 1000:.0f} ms: the seat went to a task whose bytes were not here")


def test_a_deferred_restore_after_a_wake_is_not_dropped_and_reread():
    """load_model() runs again on every wake from sleep and builds a NEW prompt cache. The hook that tells the mover
    whether a deferred task still waits for a read has to be wired there, with the wake: wired only at first init, a
    woken server has none, and the prune drops a read a task is waiting for - the restore is read again at every
    seat handover and can starve."""
    log = server_log_path()
    disk = take_tmpdir("llama-wake-")
    sp = _mk(log, n_slots=2, n_ctx=4096, cache_ram=2, disk=disk, cache_tier_disk_mib=256, group_tokens=0,
             env={"LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768", "LLAMA_SERVER_RESTORE_DELAY_MS": "200"})
    sp.sleep_idle_seconds = 1
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        toks = _tokens(sp, "Coming back. " + _long_prompt(sp, 400))
        _stream(sp, toks, 8, {}, "warm")                      # the conversation exists
        for i in range(10):
            _stream(sp, f"Neighbour {i}. " + _long_prompt(sp, 300), 8, {}, f"n{i}")
        time.sleep(0.5)

        # let it sleep and wake it with a real request: the cache is rebuilt on the way back
        deadline = time.time() + 60
        while time.time() < deadline and not sp.make_request("GET", "/props").body.get("is_sleeping"):
            time.sleep(0.5)
        assert sp.make_request("GET", "/props").body["is_sleeping"] is True, "precondition: it never slept"
        assert sp.make_request("POST", "/completion", data={
            "prompt": "wake", "n_predict": 1, "temperature": 0.0}).status_code == 200

        # a seat is held, the spilled conversation is deferred behind it, and its read takes ~2 s
        out = {}
        g = threading.Thread(target=_stream, args=(sp, "Holder. " + _long_prompt(sp, 300), 3000, out, "g"))
        g.start()
        time.sleep(0.2)
        done = {}
        _stream(sp, toks, 8, done, "back")
        g.join(timeout=120)
        text = _log_text(log)
    finally:
        sp.stop()

    assert "off the loop" in text, ("precondition: the restore was not staged:\n" + _evidence(text, "off the loop"))
    assert "dropped a staged read nobody will install" not in text, (
        "a read a deferred task was waiting for was dropped:\n"
        + _evidence(text, "dropped a staged read", "off the loop", "wake"))


@pytest.mark.parametrize("wake_all", [False, True])
def test_two_requests_sharing_one_read_both_start(wake_all):
    """Two requests whose best record is the same spilled conversation share one disk read. A finished read woke
    one deferred task, so the second stayed deferred with a seat free until a seat was released - a whole
    generation later. --defer-wake-all re-offers every deferred task when a read lands."""
    log = server_log_path()
    disk = take_tmpdir("llama-wakeall-")
    env = {"LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768", "LLAMA_SERVER_RESTORE_DELAY_MS": "5"}
    if wake_all:
        env["LLAMA_ARG_DEFER_WAKE_ALL"] = "1"
    sp = _mk(log, n_slots=2, n_ctx=8192, n_batch=128, cache_ram=2, disk=disk, cache_tier_disk_mib=256, group_tokens=0,
             env=env)
    sp.parallel_max = 2
    sp.slot_quantum = None
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt = _spill_conversation(sp, "Shared. " + _long_prompt(sp, 600), n_neighbours=12)
        out, sent = {}, {}

        def send(tag):
            sent[tag] = time.time()
            _stream(sp, prompt, 7000, out, tag)

        ts = [threading.Thread(target=send, args=(tag,)) for tag in ("a", "b")]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=600)
        text = _log_text(log)
    finally:
        sp.stop()

    assert "off the loop" in text, "precondition: the record was not read from disk:\n" + _evidence(text, "spilled")
    first, second = sorted(("a", "b"), key=lambda t: out[t]["t_first"])
    gen_s = out[first]["stamps"][-1] - out[first]["t_first"]
    wait_s = out[second]["t_first"] - out[first]["t_first"]
    print(f"wake_all={wake_all}: the second request started {wait_s * 1000:.0f} ms after the first, "
          f"the first generated for {gen_s * 1000:.0f} ms")
    if wake_all:
        assert wait_s < 0.5 * gen_s, (
            f"the second request waited {wait_s:.2f} s against a {gen_s:.2f} s generation: it waited for a seat "
            "release with a seat free")
