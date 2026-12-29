import json
import os
import re
import socket
import threading
import time

import pytest
from utils import *

# [restore-slice] A grouped restore was one blocking call on the loop, so while a seat installed a conversation every
# other seat stopped decoding: production (darwin, ~1500 restores a replica) held the loop for 753 ms p50 and 6.5 s
# p99, and the seats that were generating fell to 0.81-0.87 of their own token rate. This case measures exactly that:
# the generated tokens' own stamps, taken from the server's log, while another seat installs a record.
#
# The stamps have to come from the server. A client cannot be trusted with this: at this model's ~4500 tokens a
# second a socket's backlog covers a 300 ms pause, and a client-side gap then reports the client's parse rate. The
# server logs a timestamped line per generated token at debug level, and those are what the assertion reads - with the
# record's own install report (its start, its hold, and the slice count) saying when the loop was busy.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 4096
N_BATCH = 64
# two seats in one 8192-cell pool, so the record, the seat that restores it and the seat that generates all fit
OVERRIDE_KV = "qwen4exp.context_length=int:8192"

GROUP_TOKENS = 32          # a ~1190-token conversation is ~37 row groups: 37 slices, not one call
INSTALL_DELAY_US = 8000    # LLAMA_SERVER_TEST_INSTALL_DELAY_US: 8 ms spent on every group, in both shapes of the
                           # install and in both states of the flag. It puts the machine's own speed out of the
                           # measurement: the question is whether the loop got to decode BETWEEN two groups, not how
                           # fast a group installs here
SLICE_MS = int(os.environ.get("RESTORE_SLICE_MS", "5"))   # --restore-install-slice-ms, passed as LLAMA_ARG_*
MAX_GAP_MS = 60            # the longest the generating seat may wait for its next token while another seat installs:
                           # one group (8 ms here) plus one decode step, with room for a loaded box. As one blocking
                           # call the same wait is the whole install, ~300 ms
SPAN_FRACTION = 0.5        # the generating answer's own span must grow by at least this share of the install's hold,
                           # which is what proves the install sat inside the answer rather than beside it

GEN_N = 3000               # this model samples in ~0.23 ms, so the answer lasts ~0.7 s - longer than the install
GEN_SLOT = 0               # the two requests are pinned to opposite seats: unpinned, the restore waited for the
RESTORE_SLOT = 1           # generating seat to be released and the run measured nothing at all

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
# ~1190 tokens of it: ~37 whole windows at --cache-tier-group-tokens 32
HEAD = FOX * 70
END = " The boat passed the old mill before the light failed."
TAIL = " And in the morning the river was still running."
# the generating seat's conversation: nothing of HEAD, so it matches no record and prefills for itself
GEN_UNIT = "The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "
GEN_HEAD = GEN_UNIT * 16

STAMP    = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
LAUNCH   = re.compile(r"^(\S+) I slot launch_slot_: id\s+(\d+) \| task\s+(\d+) \| processing task")
RELEASE  = re.compile(r"^(\S+) I slot\s+release: id\s+(\d+) \| task\s+(\d+) \| stop processing")
TIMING   = re.compile(r"^(\S+) I slot print_timing: id\s+(\d+) \| task\s+(\d+) \| +eval time = *([\d.]+) ms / +(\d+) token")
TOKEN    = re.compile(r"^(\S+) [DI] slot \S+: id\s+(\d+) \| task\s+(\d+) \| n_gen = +(\d+), n_remaining")
RESTORED = re.compile(r"L2: restored +(\d+) tokens as (\d+) row group.*?in ([\d.]+) ms")
SLICED   = re.compile(r"installed in (\d+) slices of the loop: ([\d.]+) ms of install work inside ([\d.]+) ms")
TASK_OF  = re.compile(r"\| task\s+(\d+) \|")
PROC_TASK = re.compile(r"process_new_: processing task, id = (\d+)")
POST_TASK = re.compile(r"post: new task, id = (\d+)")
DEFER_TASK = re.compile(r"defer: defer task, id = (\d+)")


def make_server(cache_dir: str | None, log: str, slice_ms: int, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 2
    sp.n_ctx = 2 * CTX
    sp.override_kv = OVERRIDE_KV
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = GEN_N + 64   # the server's own -n is a ceiling on every request
    sp.cache_ram = 64
    sp.cache_tier_disk_mib = -1          # [l2-persist] records survive the restart below
    sp.slot_save_path = cache_dir
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.log_path = log
    # the flag goes in through its env name, not through the arg builder, so the same file runs against a release
    # that has neither the flag nor the field: such a release simply cannot slice, and its run is the red
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_DELAY_US),
              "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": str(slice_ms)}
    for k, v in kw.items():
        if not hasattr(sp, k):
            raise KeyError(f"no such server knob: {k}")
        setattr(sp, k, v)
    return sp


def cache_dir_of(tmp_path, tag: str) -> str:
    d = str(tmp_path / tag)
    os.makedirs(d, exist_ok=True)
    return d


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def l2_lines(text: str, tail: int = 3000) -> str:
    return "\n".join(l for l in text.splitlines() if "L2" in l)[-tail:]


def tok(server: ServerProcess, text: str, add_special: bool = False) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def greedy(server: ServerProcess, prompt: list, *, n_predict: int = 8, id_slot: int | None = None) -> dict:
    data = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "ignore_eos": True,
        "return_tokens": True,
        "cache_prompt": True,
    }
    if id_slot is not None:
        data["id_slot"] = id_slot
    r = server.make_request("POST", "/completion", data=data)
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def stream(server: ServerProcess, prompt: list, n_predict: int, id_slot: int | None = None,
           rec: dict | None = None, timeout=600) -> dict:
    """one streamed completion, stamped at the instant each token's bytes arrive on the socket.

    The stamps are the number a client feels; the assertion below does not use them, because a client can be handed a
    socket's worth of tokens at once and a pause then hides. The record is filled as the answer arrives - `rec` is
    passed in by a caller that wants to see its first token - and the answer's own `timings` land in it at the end.
    `identity` is asked for because a compressed stream would hand over scores of tokens in one burst"""
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": True, "stream": True, "ignore_eos": True}
    if id_slot is not None:
        body["id_slot"] = id_slot
    data = json.dumps(body).encode()
    host, port = server.server_host, server.server_port
    req = (f"POST /completion HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
           f"Accept-Encoding: identity\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data

    rec = rec if rec is not None else {"stamps": [], "text": "", "timings": {}, "done": False}
    rec["done"] = False

    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        sock.sendall(req)
        buf   = b""
        carry = b""    # the last five bytes, so a `data: ` split across two reads is counted once
        while True:
            block = sock.recv(65536)
            if not block:
                break
            buf += block
            c = (carry + block).count(b"data: ")
            if c:
                rec["stamps"].extend([time.time()] * c)   # every token that arrived with this read, at its instant
            carry = (carry + block)[-5:]
    finally:
        sock.close()

    # the last data line carries the answer's own figures
    for line in buf.split(b"\n"):
        if not line.startswith(b"data: "):
            continue
        try:
            d = json.loads(line[6:])
        except ValueError:
            continue
        if d.get("content"):
            rec["text"] += d["content"]
        if d.get("timings"):
            rec["timings"] = d["timings"]
    rec["done"] = True
    assert rec["stamps"], "the stream ended without a token"
    return rec


# --- the room the restore grabbed at launch has to still be there when a later slice asks for it ----
#
# Production (darwin @1, 2026-12-10, --restore-install-slice-ms 5): a restore of 191848 tokens as 749 row
# groups died mid-install with `state_read_meta: failed to find 256 available cells in kv cache` ->
# `state_read_meta: failed to restore kv span` (src/llama-kv-cache.cpp:4060) -> a full prefill of the
# conversation, ~1.5 min. 1 in 90 restores, 6 hits in the log. The pool's room is granted at the restore
# launch (`pool_room_for_restore`, server-context.cpp:5808) and is accounting only: pool_cells_free()
# (server-context.cpp:4401) reads physical free cells, and between two slices a seat that decodes takes
# whatever is physically free. The one-call install (flag 0) cannot hit this - it fills the whole span
# inside a single pass of the loop, so nobody gets between its groups.
#
# The shape: a static kv-unified pool, a finished conversation left on a fourth seat as the pressure path's
# answer, two seats generating 1 token (1 cell) per pass, and a restore whose free cells over its claim run
# out mid-install. The install spends a 32-cell span per pass - paced by the 8 ms group delay to ~37 passes -
# and the intruders take their cells at the pass rate, which the deferred install holds to ~15 ms a pass:
# measured ~37 cells over the window. Unreserved, their cumulative take pushes a late span's `find_slot` under
# 32 free cells and the whole install rolls back to a full prefill. Reserved, the generating seats are refused
# early, evict the finished conversation, and the spans never see the pool move under them.

RESERVE_CTX = 3072          # one static pool of 3072 cells (--kv-unified, --pool-static)
RESERVE_DONE = 700          # tokens of the finished conversation on seat 3: the evictable slack
RESERVE_DELAY_US = 32000    # the reserve case's group delay: one delayed span per pass of the loop, so the
                            # generating seats take exactly one cell each per pass and their take across the
                            # install is pinned to (passes in the window) x (seats) - not to the box's speed
RESERVE_HEADROOM = 16       # free cells over the record's claim when the restore launches. The install is 37
                            # spans of 32 and the claim covers them, so the take that matters is the one the
                            # generators slip in alongside: 1-2 cells per seat per pass over ~37 passes. With
                            # 16 (less the few they get out before the probe is sent), the pool goes under a
                            # span's 32 cells at the last spans even at one cell per seat per pass - the
                            # production shape, dying near the end of a long install - while the launch's own
                            # grant (claim + 1 per seat) still lands without the ladder running preemptively
RESERVE_GEN_N = 300         # what each generating seat is asked for, and what it must still deliver
RESERVE_UNITS = "A lighthouse keeper logged the ships each night, wind from the north. "

def make_reserve_server(cache_dir: str | None, log: str, slice_ms: int, **kw) -> ServerProcess:
    sp = make_server(cache_dir, log, slice_ms, **kw)
    sp.n_slots = 4
    sp.n_ctx = RESERVE_CTX
    sp.override_kv = f"qwen4exp.context_length=int:{RESERVE_CTX}"
    sp.kv_unified = True
    sp.pool_static = True
    # the finished conversation must still hold its cells when the restore launches: with cache_idle_slots
    # on (and it is on under --kv-unified), the new conversation's own launch frees the idle seats first,
    # the pool gains their 704 cells, and no seat is ever refused anything - the case passes vacuously
    sp.no_cache_idle_slots = True
    # one 32 ms span per pass paces the whole window: the generators' take is then the passes it contains
    sp.env["LLAMA_SERVER_TEST_INSTALL_DELAY_US"] = str(RESERVE_DELAY_US)
    return sp


def test_a_sliced_restore_keeps_its_cells_against_a_generating_seat(tmp_path):
    cache = cache_dir_of(tmp_path, "reserve")

    # the record, written at the same geometry the reader runs at (the record's key carries the pool shape)
    server = make_reserve_server(cache, str(tmp_path / "write.log"), slice_ms=0)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = head + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()

    # seats 0 and 2 generate, seat 1 restores, seat 3 holds the finished conversation. The generators'
    # prompts are sized so the free cells over the RESTORE'S CLAIM (the record's tokens - not the probe's,
    # whose tail beyond the record the restore does not claim) are RESERVE_HEADROOM when it launches.
    n_gen = (RESERVE_CTX - (RESERVE_DONE + 4) - len(rec) - RESERVE_HEADROOM + 1) // 2
    assert n_gen > 100, f"no room for the shape: each generator's prompt would be {n_gen} tokens"

    log_r = str(tmp_path / "read.log")
    server = make_reserve_server(cache, log_r, slice_ms=SLICE_MS, debug=True,
                                 cache_write_at_reply_end="off")
    server.start()
    out = {}
    try:
        # a finished conversation, left idle on seat 3: it keeps its cells until pressure asks for them.
        # 60 units, sliced: 30 of them is ~420 tokens and the slice to RESERVE_DONE would no-op, leaving the
        # slack a different size than the pool math below prices it at
        done_prompt = tok(server, RESERVE_UNITS * 60)[:RESERVE_DONE]
        greedy(server, done_prompt, n_predict=4, id_slot=3)
        time.sleep(0.5)

        gen = tok(server, GEN_UNIT * 40)[:n_gen]
        streams = [{"stamps": [], "text": "", "timings": {}, "done": False} for _ in range(2)]

        def gen_long(i):
            out[f"gen{i}"] = stream(server, gen, RESERVE_GEN_N, id_slot=2 * i, rec=streams[i])

        threads = [threading.Thread(target=gen_long, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()

        deadline = time.time() + 60
        while not streams[0]["stamps"] and time.time() < deadline:
            time.sleep(0.002)
        assert streams[0]["stamps"], "the generating seats never produced a token"

        # the restore launches while the seats are generating: from here every pass of the loop takes cells
        got = greedy(server, probe, n_predict=8, id_slot=1)

        for t in threads:
            t.join(timeout=300)
        assert all(f"gen{i}" in out and out[f"gen{i}"]["done"] for i in range(2)), \
            "a generating seat's answer never returned"
    finally:
        server.stop()

    text = read(log_r)
    # first the production signature: a span that finds no cells rolls the install back, and a rolled-back
    # install never reaches its report line - checking the report first would bury the failure under
    # "the restore never ran", which is true here but is not the thing this case is about
    assert not re.search(r"failed to find \d+ available cells", text), (
        "a span of the install found no cells: what the launch granted was taken physically between slices "
        "- the production failure:\n" + l2_lines(text))
    install = install_report(text)
    assert install, (
        "the restore never ran as a restore - not one install of the record reached its report (the shape "
        "never formed, so this run proves nothing):\n" + l2_lines(text))
    assert install["tokens"] >= len(rec) - 16, (
        f"the install covered {install['tokens']} of {len(rec)} record tokens:\n" + l2_lines(text))
    assert install["slices"] >= 10, (
        f"precondition: the install took {install['slices']} slice(s) - it has to cross passes for the "
        "question to be the right one:\n" + l2_lines(text))

    assert got["timings"]["cache_n"] >= len(rec) - 16, (
        f"the restoring seat kept {got['timings']['cache_n']} cached tokens of {len(rec)}: the install fell "
        "back to a full prefill:\n" + l2_lines(text))
    for i in range(2):
        assert len(streams[i]["stamps"]) >= RESERVE_GEN_N - 2, (
            f"generating seat {2 * i} stopped at {len(streams[i]['stamps'])} tokens of {RESERVE_GEN_N}")
    assert "purging slot 3 with" in text, (
        "precondition: the finished conversation was never purged for its cells - no seat ever went through "
        "the pressure path, so nothing here proves the install's cells survived it:\n" + l2_lines(text))


def stats_of(stamps: list) -> dict:
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]))
    return {
        "n":    len(stamps),
        "p50":  gaps[len(gaps) // 2] if gaps else 0.0,
        "p99":  gaps[max(0, int(0.99 * (len(gaps) - 1)))] if gaps else 0.0,
        "max":  gaps[-1] if gaps else 0.0,
    }


def install_report(text: str) -> dict | None:
    """where the record's install ended, how long the loop was busy in it, and how many passes it took"""
    for line in text.splitlines():
        m = RESTORED.search(line)
        if not m:
            continue
        t = stamp_of(line)
        if t is None:
            continue
        slices = SLICED.search(text)
        return {
            "end":    t,
            "tokens": int(m.group(1)),
            "groups": int(m.group(2)),
            "window": float(m.group(3)),                                   # the install's own span
            "held":   float(slices.group(2)) if slices else float(m.group(3)),   # the loop's time inside it
            "slices": int(slices.group(1)) if slices else 1,
        }
    return None


def stamp_of(line: str) -> float | None:
    """the server's own clock, as every log line carries it: minutes.seconds.milliseconds.microseconds"""
    m = STAMP.match(line)
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1e3 + int(m.group(4)) / 1e6


def slot_tokens(text: str, slot: int, task: int) -> list:
    """(t, n_gen) for every token the server generated on that seat, in its own clock. A token's text can carry a
    newline, so only a line with the full prefix is taken and a continuation line is skipped"""
    out = []
    for line in text.splitlines():
        m = TOKEN.match(line)
        if m and int(m.group(2)) == slot and int(m.group(3)) == task:
            t = stamp_of(line)
            if t is not None:
                out.append((t, int(m.group(4))))
    return out


def tasks_on(text: str, slot: int) -> dict:
    """task id -> its launch, its last-token time and its release, from the server's log"""
    out: dict = {}
    for line in text.splitlines():
        t = stamp_of(line)
        if t is None:
            continue
        m = LAUNCH.match(line)
        if m and int(m.group(2)) == slot:
            out.setdefault(int(m.group(3)), {})["launch"] = t
            continue
        m = TIMING.match(line)
        if m and int(m.group(2)) == slot:
            out.setdefault(int(m.group(3)), {})["eval_ms"] = float(m.group(4))
            out[int(m.group(3))]["n_gen"] = int(m.group(5))
            out[int(m.group(3))]["last"] = t
            continue
        m = RELEASE.match(line)
        if m and int(m.group(2)) == slot:
            out.setdefault(int(m.group(3)), {})["release"] = t
    return out


def test_a_restore_does_not_stall_the_other_seats_decode(tmp_path):
    """One seat decodes a 3000-token answer while another installs a ~1190-token conversation from its record in 37 row
    groups, each made to cost 8 ms. The generating seat's longest wait between two tokens, taken from the server's own
    log, must stay within one group plus one decode step. With RESTORE_SLICE_MS=0 the install is one blocking call and
    the same wait is the whole install - the red, and the shape production measured at 753 ms p50 / 6.5 s p99.

    Both ways must restore the conversation; test_restore_equivalence.py is what proves they install the same state."""
    cache = cache_dir_of(tmp_path, "slice")

    # the conversation and its record: a grouped snapshot at the end of the reply, then a restart so the record is
    # read through the disk path the production shape uses
    server = make_server(cache, str(tmp_path / "write.log"), slice_ms=0)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = head + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)   # the record is written after the reply returns
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = make_server(cache, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off")
    server.start()
    out: dict = {}
    try:
        gen = tok(server, GEN_HEAD)

        # the control: the same answer on the same seat with nothing else running, so the install's share of the
        # answer's own span can be told apart from the answer's own length
        control = stream(server, gen, GEN_N, id_slot=GEN_SLOT)
        assert len(control["stamps"]) >= GEN_N // 2, (
            f"precondition: the control answer produced {len(control['stamps'])} tokens: {control['timings']}")

        # the record is filled as the answer arrives, so the restore is issued on the FIRST token, not on the last
        rec = {"stamps": [], "text": "", "timings": {}, "done": False}

        def gen_long():
            out["gen"] = stream(server, gen, GEN_N, id_slot=GEN_SLOT, rec=rec)

        t = threading.Thread(target=gen_long)
        t.start()

        # the restore starts while the generating seat is mid-answer, so the two overlap however fast this model is
        deadline = time.time() + 60
        while not rec["stamps"] and time.time() < deadline:
            time.sleep(0.002)
        assert rec["stamps"], "the generating seat never produced a token"

        t_restore = time.time()
        got = greedy(server, probe, n_predict=8, id_slot=RESTORE_SLOT)
        restore_s = time.time() - t_restore

        t.join(timeout=300)
        assert "gen" in out and out["gen"]["done"], "the generation on the generating seat never returned"

        # the same answer again on the same seat once the install is over. A box that is merely busy lengthens a
        # span, it cannot shorten one, so the fastest alone leg is the tightest estimate of the answer's own
        # length available here: with a single leg, a load spike during THAT leg inverts the comparison below and
        # the case fails on the box rather than on the code
        control_after = stream(server, gen, GEN_N, id_slot=GEN_SLOT)
        assert len(control_after["stamps"]) >= GEN_N // 2, (
            f"precondition: the second control answer produced {len(control_after['stamps'])} tokens: "
            f"{control_after['timings']}")
    finally:
        server.stop()

    text = read(log_r)
    gen_run = out["gen"]
    client = stats_of(gen_run["stamps"])

    install = install_report(text)
    assert install, f"precondition: nothing was restored from the record:\n{l2_lines(text)}"
    assert install["groups"] >= 20, (
        f"precondition: the record installed as {install['groups']} row groups, too few to slice")
    assert got["timings"]["cache_n"] > 0, (
        f"the restoring seat prefilled its prompt instead of coming back from the record: {got['timings']}")

    install_end = install["end"]
    install_beg = install_end - install["window"] / 1000.0
    held_ms     = install["held"]

    # which seat and which task was generating through it: the one whose own span contains the install's end
    spans = {task: v for task, v in tasks_on(text, GEN_SLOT).items() if "launch" in v and "last" in v}
    over = [task for task, v in spans.items() if v["launch"] <= install_end <= v.get("release", v["last"])]
    assert over, (
        f"precondition: no generating task on seat {GEN_SLOT} was still running when the install ended at "
        f"{install_end:.3f} s, so the two never overlapped. Tasks on that seat: {spans}\n{l2_lines(text)}")
    task = max(over, key=lambda k: spans[k]["launch"])
    span = spans[task]

    assert install_beg >= span["launch"], (
        f"precondition: the install began at {install_beg:.3f} s, before the generating task {task} launched at "
        f"{span['launch']:.3f} s")
    assert install_end <= span.get("release", span["last"]), (
        f"precondition: the install ended at {install_end:.3f} s, after the generating task {task} was released at "
        f"{span.get('release', span['last']):.3f} s")

    # the generating seat's own stamps, as the server wrote them
    tokens = slot_tokens(text, GEN_SLOT, task)
    assert len(tokens) >= GEN_N // 2, (
        f"precondition: the server logged {len(tokens)} of the generating seat's tokens, so the log is not telling "
        f"the answer apart")
    n_gen = [n for _, n in tokens]
    assert n_gen == list(range(n_gen[0], n_gen[0] + len(n_gen))), "precondition: a token of the answer is missing"
    server_gaps = stats_of([t for t, _ in tokens])

    # the same answer's own span, first token to last, on the server's clock and then as the response reports it.
    # the baseline is the FASTER of the two alone legs, for the reason above
    span_c_before = control["timings"]["predicted_ms"]
    span_c_after  = control_after["timings"]["predicted_ms"]
    span_c        = min(span_c_before, span_c_after)
    span_o = gen_run["timings"]["predicted_ms"]
    log_span = tokens[-1][0] - tokens[0][0]

    print(f"\n[restore-slice {SLICE_MS} ms] the restore took {restore_s:.3f} s; the install held the loop "
          f"{held_ms:.0f} ms of a {install['window']:.0f} ms window in {install['slices']} slice(s), from "
          f"{install_beg:.3f} to {install_end:.3f} s inside task {task} ({span['launch']:.3f} to "
          f"{span.get('release', span['last']):.3f} s)")
    print(f"[restore-slice {SLICE_MS} ms] the generating seat, server side: {len(tokens)} tokens, gap p50 "
          f"{server_gaps['p50'] * 1000:.1f} ms, p99 {server_gaps['p99'] * 1000:.1f} ms, "
          f"max {server_gaps['max'] * 1000:.1f} ms; its span {log_span:.3f} s against the faster control's "
          f"{span_c:.0f} ms (the two alone legs were {span_c_before:.0f} and {span_c_after:.0f} ms; as the "
          f"response reports the overlapped one {span_o:.0f} ms)")
    print(f"[restore-slice {SLICE_MS} ms] the same answer at the client: gap p50 {client['p50'] * 1000:.1f} ms, "
          f"p99 {client['p99'] * 1000:.1f} ms, max {client['max'] * 1000:.1f} ms")

    # the server's proof that the install sat inside the answer rather than beside it: the answer's own span grew by
    # about the install's hold, which no client-side buffering can produce
    assert span_o - span_c >= SPAN_FRACTION * held_ms, (
        f"the generating answer's span grew by only {span_o - span_c:.0f} ms while another seat held the loop for "
        f"{held_ms:.0f} ms of install work ({install['window']:.0f} ms of window): {span_c:.0f} ms alone (the "
        f"faster of {span_c_before:.0f} before and {span_c_after:.0f} after), {span_o:.0f} ms overlapped. The "
        f"install did not run inside this answer")

    assert server_gaps["max"] * 1000.0 <= MAX_GAP_MS, (
        f"the seat that was generating waited {server_gaps['max'] * 1000:.0f} ms for its next token while another "
        f"seat installed {install['tokens']} tokens as {install['groups']} row groups (budget {MAX_GAP_MS} ms, "
        f"slice {SLICE_MS} ms, {INSTALL_DELAY_US} us a group, {held_ms:.0f} ms of install work). Its gaps: p50 "
        f"{server_gaps['p50'] * 1000:.1f}, p99 {server_gaps['p99'] * 1000:.1f}, max {server_gaps['max'] * 1000:.1f} "
        f"ms. The install held the loop for the whole record:\n{l2_lines(text)}")

    if SLICE_MS > 0:
        assert install["slices"] > 1, (
            f"precondition: the install was not spread over passes of the loop, so this release does not slice it:\n"
            f"{l2_lines(text)}")


# --- a restore whose task is cancelled mid-install has to give its seat back ----
#
# Production (darwin on lu3, 2026-12-26): a client went away while its conversation was installed in slices. The
# loop dropped the install and rolled its rows back, but the seat stayed marked as installing, so no picker chose
# it again. Two such cancels took both seats; 8 requests sat deferred with every seat idle until a restart.
# One seat here, so a single leaked seat is the whole server: without the fix the next request never runs.

CANCEL_DELAY_US = 100000   # 100 ms a group: the ~37-group install lasts ~4 s, and the cancel lands inside it
CANCEL_AFTER_S  = 1.0
AFTER_TIMEOUT_S = 60


def cancelled_restore(tmp_path, env: dict | None = None) -> tuple:
    """a record, then a server whose only seat starts installing it in slices and whose client goes away mid-install.
    Returns the running server, its log and a prompt that matches no record"""
    cache = cache_dir_of(tmp_path, "cancel")
    one_seat = {"n_slots": 1, "parallel_max": 1, "server_metrics": True}

    server = make_server(cache, str(tmp_path / "write.log"), slice_ms=0, **one_seat)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = head + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = make_server(cache, log_r, slice_ms=SLICE_MS, cache_write_at_reply_end="off", **one_seat)
    server.env["LLAMA_SERVER_TEST_INSTALL_DELAY_US"] = str(CANCEL_DELAY_US)
    server.env.update(env or {})
    server.start()
    try:
        other = tok(server, GEN_HEAD)

        body = json.dumps({"prompt": probe, "n_predict": 8, "temperature": 0.0, "top_k": 1,
                           "cache_prompt": True, "stream": True}).encode()
        host, port = server.server_host, server.server_port
        sock = socket.create_connection((host, port), timeout=30)
        sock.sendall((f"POST /completion HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
                      f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body)
        time.sleep(CANCEL_AFTER_S)
        sock.close()

        deadline = time.time() + 30
        while "is dropped: no task is waiting" not in read(log_r) and time.time() < deadline:
            time.sleep(0.1)
        assert "is dropped: no task is waiting" in read(log_r), (
            "precondition: the cancel never dropped an install in flight, so this run proves nothing:\n"
            + l2_lines(read(log_r)))
    except BaseException:
        server.stop()
        raise
    return server, log_r, other


def test_a_cancelled_restore_releases_its_seat(tmp_path):
    server, log_r, other = cancelled_restore(tmp_path)
    try:
        try:
            r = server.make_request("POST", "/completion", data={
                "prompt": other, "n_predict": 4, "temperature": 0.0, "top_k": 1, "cache_prompt": True},
                timeout=AFTER_TIMEOUT_S)
        except requests.exceptions.Timeout:
            pytest.fail(f"the request after the cancelled restore did not run in {AFTER_TIMEOUT_S} s: the seat the "
                        f"dropped install was filling was never released:\n" + l2_lines(read(log_r)))
        assert r.status_code == 200, r.body

        m = server.make_request("GET", "/metrics")
        assert m.status_code == 200
        # [queue-pos] the client went away: a cancel, not a lost restore
        assert re.search(r"^llamacpp:restores_dropped_total 0\b", m.body, re.M), m.body[-2000:]
        assert re.search(r"^llamacpp:restores_cancelled_total 1\b", m.body, re.M), m.body[-2000:]
        assert re.search(r"^llamacpp:stalled 0\b", m.body, re.M), m.body[-2000:]
        assert server.make_request("GET", "/health").status_code == 200
    finally:
        server.stop()


STALL_MS = 3000


def test_health_fails_when_waiting_work_makes_no_progress(tmp_path):
    """the same shape with the seat leaked on purpose (the bug, kept behind a test knob): the next request waits
    forever, and /health has to say so instead of answering ok"""
    server, log_r, other = cancelled_restore(tmp_path, env={
        "LLAMA_SERVER_TEST_LEAK_DROPPED_SEAT": "1", "LLAMA_SERVER_HEALTH_STALL_MS": str(STALL_MS)})
    try:
        def stuck():
            try:
                server.make_request("POST", "/completion", data={
                    "prompt": other, "n_predict": 4, "temperature": 0.0, "top_k": 1, "cache_prompt": True},
                    timeout=AFTER_TIMEOUT_S)
            except Exception:
                pass

        t = threading.Thread(target=stuck, daemon=True)
        t.start()

        h = None
        deadline = time.time() + 30
        while time.time() < deadline:
            h = server.make_request("GET", "/health")
            if h.status_code == 503:
                break
            time.sleep(0.25)
        assert h is not None and h.status_code == 503, (
            f"/health answered {h.status_code if h else None} while a request waited on a leaked seat: {h.body if h else ''}"
            f"\n" + l2_lines(read(log_r)))
        assert "stalled" in json.dumps(h.body), h.body

        m = server.make_request("GET", "/metrics")
        assert re.search(r"^llamacpp:stalled 1\b", m.body, re.M), m.body[-2000:]
        age = float(re.search(r"^llamacpp:progress_age_seconds ([\d.]+)", m.body, re.M).group(1))
        assert age >= STALL_MS / 1000.0, age
    finally:
        server.stop()


# --- [queue-pos] a stream whose conversation installs in slices hears about it before its first token ----
#
# The install holds the seat for seconds while the client sees nothing; a client that cancels on no first byte then
# drops the restore and resends it. The headers go out at once and `: restoring` comments count the install up.

def test_a_restoring_stream_gets_early_headers_and_progress(tmp_path):
    import http.client
    cache = cache_dir_of(tmp_path, "progress")
    one_seat = {"n_slots": 1, "parallel_max": 1, "server_metrics": True}

    server = make_server(cache, str(tmp_path / "write.log"), slice_ms=0, **one_seat)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = head + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = make_server(cache, log_r, slice_ms=SLICE_MS, cache_write_at_reply_end="off", **one_seat)
    server.env["LLAMA_SERVER_TEST_INSTALL_DELAY_US"] = str(CANCEL_DELAY_US)
    server.start()
    try:
        body = json.dumps({"prompt": probe, "n_predict": 8, "temperature": 0.0, "top_k": 1,
                           "cache_prompt": True, "stream": True})
        conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=60)
        t0 = time.time()
        conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        t_headers = time.time() - t0
        lines = []
        stamps = []
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode().rstrip("\r\n")
            if line:
                lines.append(line)
                stamps.append(time.time() - t0)
        conn.close()
        text = read(log_r)
        assert "installed in" in text and re.search(r"installed in (\d+) slices", text), (
            "precondition: the restore was not installed in slices:\n" + l2_lines(text))

        first_data = next(i for i, l in enumerate(lines) if l.startswith("data:"))
        print(f"\n[queue-pos] headers at {t_headers:.3f} s, first data at {stamps[first_data]:.3f} s:")
        for l, t in zip(lines[:first_data + 1], stamps):
            print(f"  {t:7.3f}  {l[:100]}")
        assert resp.status == 200
        assert resp.getheader("X-Llama-Queue-Position") == "0", resp.getheaders()
        assert t_headers < stamps[first_data] - 1.0, (t_headers, stamps[first_data], lines[:6])

        progress = [re.match(r"^: restoring disk (\d+)/(\d+) tokens$", l) for l in lines[:first_data]]
        progress = [(int(m.group(1)), int(m.group(2))) for m in progress if m]
        assert len(progress) >= 2, lines[:first_data + 1]
        done = [d for d, _ in progress]
        assert done == sorted(done) and done[-1] > done[0], progress

        # every restore line keeps the position beside it, and a progress line with an ETA; once the restore has
        # moved the ETA is its own, not unknown
        eta = [re.match(r"^: progress restore (\d+)/(\d+) tokens eta_ms (-?\d+)$", l) for l in lines[:first_data]]
        eta = [(int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in eta if m]
        assert [(d, t) for d, t, _ in eta] == progress, (eta, progress)
        assert all(e >= 0 for d, _, e in eta if d > eta[0][0]), eta
        queued0 = [l for l in lines[:first_data] if re.match(r"^: queued 0/\d+$", l)]
        assert len(queued0) >= len(progress), lines[:first_data]
        assert lines[first_data - 1] == ": seated", lines[:first_data + 1]
        assert "data: null" not in lines, lines[:first_data + 2]
    finally:
        server.stop()


# --- a restore waiting for pool cells runs as soon as a seat frees them ----
#
# The wait for cells was retried only when its 30 min bound passed: a generation that finished and left its cells
# evictable woke nobody, and the restore sat deferred while the loop idled. The case holds the pool with a running
# generation, sends a restore that cannot be admitted beside it, and requires the restore to land promptly after the
# generation is released.

WAIT_GEN_N = 120
WAIT_LAND_MS = 500   # from the generation's release to the restore landing: a couple of loop passes, not the 1 s wake


def test_a_restore_waiting_for_cells_runs_when_a_seat_frees_them(tmp_path):
    cache = cache_dir_of(tmp_path, "wait")

    server = make_reserve_server(cache, str(tmp_path / "write.log"), slice_ms=0)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = head + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = make_reserve_server(cache, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off")
    server.start()
    try:
        # the running generation leaves fewer free cells than the restore's admission asks for
        n_gen = RESERVE_CTX - len(rec) - 64 - WAIT_GEN_N
        gen = tok(server, GEN_UNIT * 120)[:n_gen]
        assert len(gen) == n_gen, f"precondition: the generator prompt is {len(gen)} tokens, wanted {n_gen}"
        rec_gen = {"stamps": [], "text": "", "timings": {}, "done": False}
        out = {}

        def gen_long():
            out["gen"] = stream(server, gen, WAIT_GEN_N, id_slot=0, rec=rec_gen)

        tg = threading.Thread(target=gen_long)
        tg.start()
        deadline = time.time() + 60
        while not rec_gen["stamps"] and time.time() < deadline:
            time.sleep(0.002)
        assert rec_gen["stamps"], "the generating seat never produced a token"

        def restore():
            out["restore"] = greedy(server, probe, n_predict=8, id_slot=1)

        tr = threading.Thread(target=restore, daemon=True)
        tr.start()
        tg.join(timeout=120)
        tr.join(timeout=30)
        assert "restore" in out, (
            "the restore was still waiting 30 s after the generation that held the cells finished:\n"
            + l2_lines(read(log_r)))
    finally:
        server.stop()

    text = read(log_r)
    assert "__TEST_TAG_POOL_RESTORE_WAIT__" in text, (
        "precondition: the restore was admitted at once, so it never waited for cells:\n" + l2_lines(text))
    assert "__TEST_TAG_POOL_RESTORE_WAIT_TIMEOUT__" not in text
    assert "__TEST_TAG_POOL_RESTORE_WAIT_LANDED__" in text, "the restore never landed after its wait:\n" + l2_lines(text)
    assert out["restore"]["timings"]["cache_n"] >= len(rec) - 16, out["restore"]["timings"]

    released = landed = None
    for line in text.splitlines():
        if released is None and re.search(r"slot\s+release: id\s+0 \|", line):
            released = stamp_of(line)
        if released is not None and landed is None and "[pool] restore after waiting" in line:
            landed = stamp_of(line)
    assert released is not None and landed is not None, "precondition: no release or landing line in the log"
    assert (landed - released) * 1000.0 <= WAIT_LAND_MS, (
        f"the restore landed {1000.0 * (landed - released):.0f} ms after the seat holding the cells was released")


# --- later arrivals backfill around a restore waiting for pool cells ----
#
# lu3 12-27 18:21: a restore deferred for pool cells waited 1905 s while later requests took the cells it waited for.
# Holding every later arrival behind it instead left seats idle and a 1-token probe waiting 7 min. The waiting restore
# now holds a reservation, the time its cells are predicted free from measured rates, and a later arrival runs now
# when it does not delay it (EASY backfilling): it fits in cells the restore never needs, it is done before the
# reservation, or it is cheap to move out then. The restore lands as it would have with everyone held.

HOL_GEN_N = 600           # the generation holding the pool, long enough for the later arrivals to come and go
HOL_LATE = 10             # short later arrivals
HOL_LATE_UNIT = "A short note about the harbour and the gulls that wait on the pier for the boats. "
HOL_LAND_MS = 750         # from the release of the cells to the restore starting: one step, with room for a loaded box


def write_record(tmp_path, cache: str) -> tuple:
    server = make_reserve_server(cache, str(tmp_path / "write.log"), slice_ms=0)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = head + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()
    return rec, probe


def head_launch(text: str) -> tuple:
    """(stamp the restore got its cells and started, stamp the generating seat released them, tasks launched while
    the restore waited). The restore's own launch line comes later, after its install"""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if "__TEST_TAG_POOL_RESTORE_WAIT__" in l)
    released = next((stamp_of(l) for l in lines[start:] if (m := RELEASE.match(l)) and int(m.group(2)) == 0), None)
    early = []
    for l in lines[start:]:
        if "[pool] restore after waiting" in l:
            return stamp_of(l), released, early
        m = LAUNCH.match(l)
        if m:
            early.append(int(m.group(3)))
    raise AssertionError("the restore never got its cells")


def run_backfill_case(tmp_path, reader, log_r, gen, probe, late, late_n, before_late=None):
    recs = {k: {"stamps": [], "text": "", "timings": {}, "done": False}
            for k in ["gen", "head"] + [f"late{i}" for i in range(len(late))]}
    threads = []

    def run(key, prompt, n, slot=None):
        def go():
            stream(reader, prompt, n, id_slot=slot, rec=recs[key])
        t = threading.Thread(target=go, daemon=True)
        t.start()
        threads.append(t)

    run("gen", gen, HOL_GEN_N, slot=0)
    deadline = time.time() + 60
    while not recs["gen"]["stamps"] and time.time() < deadline:
        time.sleep(0.002)
    assert recs["gen"]["stamps"], "the generating seat never produced a token"

    run("head", probe, 8, slot=1)
    deadline = time.time() + 30
    while "__TEST_TAG_POOL_RESTORE_WAIT__" not in read(log_r) and time.time() < deadline:
        time.sleep(0.01)
    assert "__TEST_TAG_POOL_RESTORE_WAIT__" in read(log_r), (
        "precondition: the restore was admitted at once, so nothing waited:\n" + l2_lines(read(log_r)))
    assert not recs["gen"]["done"], "precondition: the generation ended before the restore waited"

    if before_late is not None:
        before_late()
    for i in range(len(late)):
        run(f"late{i}", late[i], late_n)
        time.sleep(0.02)

    for t in threads:
        t.join(timeout=240)
    return recs


def test_shorts_backfill_while_a_restore_waits(tmp_path):
    cache = cache_dir_of(tmp_path, "hol")
    rec, probe = write_record(tmp_path, cache)

    log_r = str(tmp_path / "read.log")
    server = make_reserve_server(cache, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off")
    server.start()
    try:
        gen = tok(server, GEN_UNIT * 120)[:RESERVE_CTX - len(rec) - 64 - WAIT_GEN_N]
        late = [tok(server, f"Note {i}. " + HOL_LATE_UNIT * 2) for i in range(HOL_LATE)]
        recs = run_backfill_case(tmp_path, server, log_r, gen, probe, late, 8)
    finally:
        server.stop()

    text = read(log_r)
    for k, r in recs.items():
        assert r["done"] and r["stamps"], f"{k} did not finish:\n" + l2_lines(text)
    assert "__TEST_TAG_POOL_RESTORE_WAIT_TIMEOUT__" not in text

    # the shorts ran while the restore waited, not after it
    gen_end = recs["gen"]["stamps"][-1]
    held = [k for k in recs if k.startswith("late") and recs[k]["stamps"][0] > gen_end]
    assert not held, f"{len(held)} of {HOL_LATE} short arrivals waited for the restore: {held}\n" + l2_lines(text)
    assert "__TEST_TAG_BACKFILL_YES__" in text

    # and the restore launched as it would have with everyone held: within a step of its cells being free
    launched, released, _ = head_launch(text)
    assert released is not None
    assert (launched - released) * 1000.0 <= HOL_LAND_MS, (
        f"the restore started {1000.0 * (launched - released):.0f} ms after its cells were released")


def test_a_long_arrival_that_would_delay_the_restore_waits(tmp_path):
    cache = cache_dir_of(tmp_path, "long")
    rec, probe = write_record(tmp_path, cache)

    log_r = str(tmp_path / "read.log")
    server = make_reserve_server(cache, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off")
    server.start()
    try:
        gen = tok(server, GEN_UNIT * 120)[:RESERVE_CTX - len(rec) - 64 - WAIT_GEN_N]
        late = [tok(server, "A long one. " + HOL_LATE_UNIT * 30)[:600]]
        recs = run_backfill_case(tmp_path, server, log_r, gen, probe, late, 2000)
    finally:
        server.stop()

    text = read(log_r)
    for k, r in recs.items():
        assert r["done"] and r["stamps"], f"{k} did not finish:\n" + l2_lines(text)
    launched, released, early = head_launch(text)
    held = "__TEST_TAG_BACKFILL_NO__" in text
    parked = "__TEST_TAG_BACKFILL_PARKED__" in text
    assert held or parked, "the long arrival was let in and never moved out for the restore:\n" + l2_lines(text)
    if held:
        assert not early, f"the held arrival launched before the restore: tasks {early}"
    assert (launched - released) * 1000.0 <= HOL_LAND_MS + (2000.0 if parked else 0.0), (
        f"the restore started {1000.0 * (launched - released):.0f} ms after its cells were released")


def test_a_backfill_that_overruns_is_moved_out_at_the_reservation(tmp_path):
    """The predictor is made optimistic (a test hook), so the long arrival is backfilled and is still running when the
    restore's cells come back: it leaves the pool then, and the restore starts within a step plus that move"""
    cache = cache_dir_of(tmp_path, "overrun")
    rec, probe = write_record(tmp_path, cache)

    log_r = str(tmp_path / "read.log")
    server = make_reserve_server(cache, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off")
    server.env["LLAMA_SERVER_TEST_BACKFILL_OPTIMISM"] = "100"
    server.start()
    try:
        gen = tok(server, GEN_UNIT * 120)[:RESERVE_CTX - len(rec) - 64 - WAIT_GEN_N]
        late = [tok(server, "A long one. " + HOL_LATE_UNIT * 30)[:600]]
        recs = run_backfill_case(tmp_path, server, log_r, gen, probe, late, 2000)
    finally:
        server.stop()

    text = read(log_r)
    for k, r in recs.items():
        assert r["done"] and r["stamps"], f"{k} did not finish:\n" + l2_lines(text)
    assert "__TEST_TAG_BACKFILL_YES__" in text, "precondition: the long arrival was not backfilled"
    assert "__TEST_TAG_BACKFILL_PARKED__" in text, "the overrunning backfill was not moved out:\n" + l2_lines(text)
    launched, released, _ = head_launch(text)
    assert released is not None
    assert (launched - released) * 1000.0 <= HOL_LAND_MS + 2000.0, (
        f"the restore started {1000.0 * (launched - released):.0f} ms after its cells were released")


def test_a_head_whose_peer_dies_is_not_delayed_by_backfill(tmp_path):
    """The record the waiting restore was priced against is on a peer, and the peer dies while it waits. The wait asks
    again; the later arrivals backfill and the restore still lands within a step of its cells being free"""
    owner_dir = cache_dir_of(tmp_path, "owner")
    reader_dir = cache_dir_of(tmp_path, "reader")
    rec, probe = write_record(tmp_path, owner_dir)

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    owner = make_reserve_server(owner_dir, str(tmp_path / "owner.log"), slice_ms=0)
    owner.extra_args = ["--cache-tier-serve", f"127.0.0.1:{port}"]
    owner.start()

    log_r = str(tmp_path / "read.log")
    reader = make_reserve_server(reader_dir, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off")
    reader.extra_args = ["--cache-tier-peer-url", f"http://127.0.0.1:{port}"]
    reader.start()
    try:
        gen = tok(reader, GEN_UNIT * 120)[:RESERVE_CTX - len(rec) - 64 - WAIT_GEN_N]
        late = [tok(reader, f"Note {i}. " + HOL_LATE_UNIT * 2) for i in range(3)]
        recs = run_backfill_case(tmp_path, reader, log_r, gen, probe, late, 8, before_late=owner.stop)
    finally:
        reader.stop()
        owner.stop()

    text = read(log_r)
    for k, r in recs.items():
        assert r["done"] and r["stamps"], f"{k} did not finish:\n" + l2_lines(text)
    launched, released, _ = head_launch(text)
    assert released is not None
    assert (launched - released) * 1000.0 <= HOL_LAND_MS, (
        f"the restore started {1000.0 * (launched - released):.0f} ms after its cells were released")


# --- a restore waiting for pool cells that lands on a seat owed a write ----
#
# lu1 12-28 06:01: a restore waiting for cells was asked again when the last busy seat was released, took that seat by
# prefix and found its conversation not on disk yet, so it waited for the write. The write landed and the release woke
# the deferred tasks, but a restore wait is not ready for that wake until its bound, so the head of the line slept for
# --pool-restore-wait-ms on an idle server with every later arrival held behind it.

OWED_STEP_DELAY_US = 2000   # LLAMA_SERVER_TEST_STEP_DELAY_US: the generator's pace, so the restore arrives while it runs
OWED_G_TOKENS = 2000        # the generator's prompt: shares HEAD with the record, and leaves the restore short of cells
OWED_G_N = 150
OWED_WAIT_MS = 30000        # the restore's bound: without a wake it launches only then
OWED_LAND_MS = 5000         # from the takeover's wait to the restore's launch: the write and a few passes
OWED_FILL = "A short note about the harbour and the gulls that wait on the pier for the boats. "
OWED = re.compile(r"tokens that are not on disk yet: the task waits while they are written")


def test_a_restore_waiting_on_a_seats_write_runs_when_the_write_lands(tmp_path):
    cache = cache_dir_of(tmp_path, "owed")
    server = make_reserve_server(cache, str(tmp_path / "write.log"), slice_ms=0)
    server.start()
    try:
        rec = tok(server, HEAD, add_special=True) + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    # nothing of a finished conversation reaches the disk on its own, and its save is over the stage cap: a takeover
    # waits while it is written in pieces
    server = make_reserve_server(cache, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off",
                                 cache_wt_stage_mib=1, pool_restore_wait_ms=OWED_WAIT_MS, cache_ram=0)
    server.env["LLAMA_SERVER_TEST_STEP_DELAY_US"] = str(OWED_STEP_DELAY_US)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        gen = (head + tok(server, " " + OWED_FILL * 60))[:OWED_G_TOKENS]
        assert len(gen) == OWED_G_TOKENS, f"precondition: the generator prompt is {len(gen)} tokens"

        recs = {k: {"stamps": [], "text": "", "timings": {}, "done": False} for k in ("gen", "head")}
        threads = []

        def run(key, prompt, n, slot=None):
            def go():
                stream(server, prompt, n, id_slot=slot, rec=recs[key])
            t = threading.Thread(target=go, daemon=True)
            t.start()
            threads.append(t)

        run("gen", gen, OWED_G_N, slot=0)
        deadline = time.time() + 60
        while not recs["gen"]["stamps"] and time.time() < deadline:
            time.sleep(0.002)
        assert recs["gen"]["stamps"] and not recs["gen"]["done"], "precondition: seat 0 was not generating"

        # seat 0 is busy, so the restore takes an empty seat and waits there for the generator's cells
        run("head", probe, 8)
        for t in threads:
            t.join(timeout=OWED_WAIT_MS / 1000.0 + 60)
    finally:
        server.stop()

    text = read(log_r)
    lines = text.splitlines()
    for k, r in recs.items():
        assert r["done"] and r["stamps"], f"{k} did not finish:\n" + l2_lines(text)

    i_wait = next((i for i, l in enumerate(lines) if "__TEST_TAG_POOL_RESTORE_WAIT__" in l), None)
    assert i_wait is not None, "precondition: the restore was admitted at once, so it never waited:\n" + l2_lines(text)
    i_owed = next((i for i in range(i_wait, len(lines)) if OWED.search(lines[i])), None)
    assert i_owed is not None, (
        "precondition: the waiting restore did not land on a seat owed a write:\n" + l2_lines(text))

    owed = stamp_of(lines[i_owed])
    launched = next((stamp_of(l) for l in lines[i_owed:] if LAUNCH.match(l)), None)
    assert launched is not None, "the restore never launched:\n" + l2_lines(text)
    assert "__TEST_TAG_POOL_RESTORE_WAIT_TIMEOUT__" not in text, (
        f"the restore slept to its {OWED_WAIT_MS} ms bound after the write it waited for landed")
    assert (launched - owed) * 1000.0 <= OWED_LAND_MS, (
        f"the restore launched {1000.0 * (launched - owed):.0f} ms after it began waiting for the seat's write")


# --- an I/O wait is a queue state, never the head of the line ----
#
# SGLang skips a queued restore whose bytes are not in RAM and scans on (scheduler.py:5013, 6139-6146); vLLM skips a
# request waiting for its remote KV into `deferred_waiting` and re-queues it at the end of the pass (:1194-1247); TRT
# keeps a loading request out of the batch in a LOADING state (:3312-3363). Here a launch that waits on bytes moving -
# the write it owes the seat it is taking over, or the read of its own record - still counted as the head: cell_head()
# accepts any task with a restore wait armed, and every arrival behind it is held for a reservation it cannot use
# until the bytes are in RAM (lu1 12-28 06:01: 20 min of the queue behind one restore). With
# LLAMA_SERVER_IO_WAIT_SKIP the wait on I/O leaves the head and holds no reservation, so an arrival behind it launches
# at once when the cells are free; only a memory refusal is the EASY head.
#
# The head is made strict (LLAMA_SERVER_BACKFILL_AGING_MS=1) so the later arrival behind it is refused rather than
# backfilled: what is measured is whether the head holds the line at all, not how optimistic the predictor is.

IODW_LATE_UNIT = "A long one. " + HOL_LATE_UNIT * 40
IODW_LATE_TOKENS = 600
IODW_LATE_N = 2000
IODW_LATE_SLOT = 2
IODW_AT_ONCE_MS = 500
IODW_GROUP_DELAY_MS = 20


def _io_wait_skip_case(tmp_path, skip: bool) -> tuple:
    """the lu1 06:01 shape, with one long arrival behind the restore that is waiting on the seat's write"""
    cache = cache_dir_of(tmp_path, "io-wait")
    server = make_reserve_server(cache, str(tmp_path / "write.log"), slice_ms=0)
    server.start()
    try:
        rec = tok(server, HEAD, add_special=True) + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = make_reserve_server(cache, log_r, slice_ms=SLICE_MS, debug=True, cache_write_at_reply_end="off",
                                cache_wt_stage_mib=1, pool_restore_wait_ms=OWED_WAIT_MS, cache_ram=0)
    server.env["LLAMA_SERVER_TEST_STEP_DELAY_US"] = str(OWED_STEP_DELAY_US)
    # a slow device, a group at a time: the drain of the seat's record takes about a second, so the arrival behind the
    # restore reliably lands while the restore is still waiting for it (without this the window is the ~90 ms the drain
    # takes here, and a loaded box closes it before the arrival is even posted)
    server.env["LLAMA_SERVER_L2_GROUP_DELAY_MS"] = str(IODW_GROUP_DELAY_MS)
    server.env["LLAMA_SERVER_BACKFILL_AGING_MS"] = "1"
    if skip:
        server.env["LLAMA_SERVER_IO_WAIT_SKIP"] = "1"
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        gen = (head + tok(server, " " + OWED_FILL * 60))[:OWED_G_TOKENS]
        assert len(gen) == OWED_G_TOKENS, f"precondition: the generator prompt is {len(gen)} tokens"
        late = tok(server, IODW_LATE_UNIT)[:IODW_LATE_TOKENS]
        assert len(late) == IODW_LATE_TOKENS, f"precondition: the late arrival is {len(late)} tokens"

        recs = {k: {"stamps": [], "text": "", "timings": {}, "done": False} for k in ("gen", "head", "late")}
        threads = []

        def run(key, prompt, n, slot=None):
            def go():
                stream(server, prompt, n, id_slot=slot, rec=recs[key])
            t = threading.Thread(target=go, daemon=True)
            t.start()
            threads.append(t)

        run("gen", gen, OWED_G_N, slot=0)
        deadline = time.time() + 60
        while not recs["gen"]["stamps"] and time.time() < deadline:
            time.sleep(0.002)
        assert recs["gen"]["stamps"] and not recs["gen"]["done"], "precondition: seat 0 was not generating"

        # seat 0 is busy, so the restore takes an empty seat and waits there for the generator's cells
        run("head", probe, 8)

        # the restore's turn comes: it takes the seat by prefix, finds the seat's own conversation not on disk yet, and
        # waits for that write. The arrival behind it comes while it waits
        deadline = time.time() + OWED_WAIT_MS / 1000.0 + 30
        while not OWED.search(read(log_r)) and time.time() < deadline:
            time.sleep(0.01)
        assert OWED.search(read(log_r)), (
            "precondition: the waiting restore never landed on a seat owed a write:\n" + l2_lines(read(log_r)))
        run("late", late, IODW_LATE_N, slot=IODW_LATE_SLOT)

        for t in threads:
            t.join(timeout=OWED_WAIT_MS / 1000.0 + 90)
    finally:
        server.stop()

    text = read(log_r)
    for k, r in recs.items():
        assert r["done"] and r["stamps"], f"{k} did not finish:\n" + l2_lines(text)
    return recs, text


def _owed_launches(text: str) -> dict:
    """the restore's task and the late arrival's, and when each of them launched, from the server's own log"""
    lines = text.splitlines()
    i_wait = next((i for i, l in enumerate(lines) if "__TEST_TAG_POOL_RESTORE_WAIT__" in l), None)
    assert i_wait is not None, "precondition: the restore was admitted at once, so it never waited\n" + l2_lines(text)
    i_owed = next((i for i in range(i_wait, len(lines)) if OWED.search(lines[i])), None)
    assert i_owed is not None, (
        "precondition: the waiting restore did not land on a seat owed a write:\n" + l2_lines(text))
    # the owed line is slot-scoped and the seat's task is not attached yet, so the restore is the task the pass was
    # processing when it was asked
    restore_task = next((int(m.group(1)) for l in reversed(lines[:i_owed]) if (m := PROC_TASK.search(l))), None)
    assert restore_task is not None, "precondition: no task was processing when the write was refused"

    restore_launch = late_launch = late_task = None
    for l in lines[i_owed:]:
        m = LAUNCH.match(l)
        if not m:
            continue
        if restore_launch is None and int(m.group(3)) == restore_task:
            restore_launch = stamp_of(l)
        if late_launch is None and int(m.group(2)) == IODW_LATE_SLOT:
            late_launch = stamp_of(l)
            late_task   = int(m.group(3))
    assert restore_launch is not None, "the restore never launched:\n" + l2_lines(text)
    assert late_launch is not None, "the late arrival never launched:\n" + l2_lines(text)

    late_post = next((stamp_of(l) for l in lines[i_owed:] if (m := POST_TASK.search(l)) and int(m.group(1)) == late_task),
                     None)
    deferrals = [int(m.group(1)) for l in lines if (m := DEFER_TASK.search(l))]
    return {
        "restore_task":   restore_task,
        "late_task":      late_task,
        "restore_launch": restore_launch,
        "late_launch":    late_launch,
        "late_post":      late_post,
        "late_deferrals": deferrals.count(late_task),
    }


def test_an_arrival_behind_a_restore_waiting_on_a_write_keeps_the_head(tmp_path):
    """the behaviour before the flag: the restore that waits on the seat's write is the head, so the arrival behind
    it is refused the pool and deferred"""
    _, text = _io_wait_skip_case(tmp_path, skip=False)
    got = _owed_launches(text)
    assert "__TEST_TAG_IO_WAIT_SKIP__" not in text, "the flag is off: nothing may leave the head"
    assert "__TEST_TAG_BACKFILL_NO__" in text, (
        "the arrival behind the waiting restore was not held: nothing is proven\n" + l2_lines(text))
    assert got["late_deferrals"] > 0, (
        f"the arrival behind the restore launched at once (task {got['late_task']} was never deferred): "
        "the head did not hold the line")


def test_an_arrival_behind_a_restore_waiting_on_a_write_launches_at_once(tmp_path):
    """the flag on: the restore waiting for the seat's write leaves the head and holds no reservation, so the arrival
    behind it launches at once, while the restore is still waiting for its bytes"""
    _, text = _io_wait_skip_case(tmp_path, skip=True)
    got = _owed_launches(text)
    assert "__TEST_TAG_IO_WAIT_SKIP__" in text, (
        "the restore waiting on the seat's write never left the head\n" + l2_lines(text))
    assert "__TEST_TAG_BACKFILL_NO__" not in text, (
        "an arrival was held behind a head that waits on bytes moving\n" + l2_lines(text))
    assert got["late_deferrals"] == 0, (
        f"the arrival behind the I/O wait was deferred {got['late_deferrals']} time(s): it did not launch at once")
    assert got["late_post"] is not None, "precondition: the late arrival's own post line is not in the log"
    assert (got["late_launch"] - got["late_post"]) * 1000.0 <= IODW_AT_ONCE_MS, (
        f"the arrival launched {1000.0 * (got['late_launch'] - got['late_post']):.0f} ms after it arrived")
