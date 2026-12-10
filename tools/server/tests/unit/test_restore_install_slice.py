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
# ~1190 tokens of it: ~37 whole windows at --cache-group-tokens 32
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
    sp.cache_disk = -1          # [l2-persist] records survive the restart below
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
