import json
import os
import re
import socket
import threading
import time

import pytest
from utils import *

# [restore-slice] A restore is a seat being filled from a record, and before this it was one blocking call on the
# loop: while a seat installed a conversation, every other seat stopped decoding. Production measured it (darwin,
# ~1500 restores per replica): the restore plus its phases occupied the loop for a p50 of 753 ms and a p99 of 6.5 s,
# and the seats that were generating saw their token rate fall to 0.81-0.87 of their own.
#
# So the case is not "is the restored seat right" - test_restore_equivalence.py asks that, and a sliced install must
# answer exactly as the one-call install does. This asks the other question: WHILE one seat installs a record, does
# the seat that is decoding keep decoding? Every token a streamed answer delivers is stamped on arrival, and the
# worst gap between two of them is what a client waiting on that answer feels.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 4096
N_BATCH = 64
# two seats in one 8192-cell pool, so the record, the seat that restores it and the seat that generates all fit
OVERRIDE_KV = "qwen4exp.context_length=int:8192"

GROUP_TOKENS = 32          # a ~1170-token conversation is ~36 row groups: 36 slices, not one call
INSTALL_DELAY_US = 8000    # LLAMA_SERVER_TEST_INSTALL_DELAY_US: 8 ms spent on every group, in both shapes and in
                           # both states of the flag. It puts the machine's own speed out of the measurement: what
                           # the test asks is whether the loop got to decode BETWEEN two groups, not how fast a
                           # group installs here
SLICE_MS = int(os.environ.get("RESTORE_SLICE_MS", "5"))   # --restore-install-slice-ms
MAX_GAP_MS = 60            # the longest a seat that is generating may wait for a token while another installs.
                           # One slice plus one decode step, with room for a loaded box - against the whole install
                           # (36 groups x 8 ms = ~300 ms) when it is a single call

# tokens the generating seat produces. This model runs at a fraction of a millisecond a token, so the answer has to
# be long enough to still be decoding while the install runs; the restore is issued on the answer's FIRST token, not
# on a timer, so this only bounds how long the measurement can last
GEN_N = 3000

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
# ~1170 tokens of it: ~36 whole windows at --cache-group-tokens 32
HEAD = FOX * 70
END = " The boat passed the old mill before the light failed."
TAIL = " And in the morning the river was still running."
# the generating seat's conversation: nothing of HEAD, so it matches no record and prefills for itself
GEN_UNIT = "The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "
GEN_HEAD = GEN_UNIT * 16

RESTORED = re.compile(r"L2: restored\s+(\d+) tokens as (\d+) row group")
SLICED = re.compile(r"installed in (\d+) slices of the loop")


def needs_field(name: str) -> None:
    """a knob this release's server does not have is not a failure of the gate, it is a release without the path"""
    if not hasattr(ServerProcess, name):
        pytest.skip(f"this release has no {name}")


def make_server(cache_dir: str | None, log: str, **kw) -> ServerProcess:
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
    sp.cache_disk = -1     # [l2-persist] records survive the restart below
    sp.slot_save_path = cache_dir
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_DELAY_US)}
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


def stream(server: ServerProcess, prompt: list, n_predict: int, out: dict, tag: str, timeout=600) -> None:
    """one streamed completion, stamped at the instant each token's bytes ARRIVE ON THE SOCKET.

    Not `requests.iter_lines()`: that hands the caller whole buffers of the response as Python finishes parsing
    them, and this model samples ~4500 tokens a second, which is about what this interpreter can parse. Every stamp
    it produced was therefore the client's own rate (a smooth 0.2 ms) while the server could have been silent for a
    third of a second, the socket's buffer covering the pause - measured here: a 302 ms install left no trace in
    them at all. A raw socket empties as fast as the server fills it, so a `recv` that blocks IS the server not
    producing a token, and the gap between two reads is the gap a client sees. `identity` is asked for because a
    compressed stream would hand over scores of tokens in one burst for the same reason"""
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": True, "stream": True, "ignore_eos": True}
    data = json.dumps(body).encode()
    host, port = server.server_host, server.server_port
    req = (f"POST /completion HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
           f"Accept-Encoding: identity\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data

    rec = {"stamps": [], "text": "", "timings": {}, "done": False}
    out[tag] = rec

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
    assert rec["stamps"], (tag, "the stream ended without a token")


def stats_of(stamps: list) -> dict:
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]))
    return {
        "n":    len(stamps),
        "p50":  gaps[len(gaps) // 2] if gaps else 0.0,
        "p99":  gaps[max(0, int(0.99 * (len(gaps) - 1)))] if gaps else 0.0,
        "max":  gaps[-1] if gaps else 0.0,
    }


def timeline(stamps: list, t0: float, until: float, step: float = 0.1) -> list:
    """tokens received per `step` of wall time from `t0` to `until`. A client that reads faster than the model samples
    can have a socket's worth of tokens in hand, which smears one long stall over its buffer; a count over a window
    cannot be faked that way, and it is what the production figure (tg_3s/tg after a restore) measures"""
    n = max(1, int((until - t0) / step) + 1)
    bins = [0] * n
    for t in stamps:
        i = int((t - t0) / step)
        if 0 <= i < n:
            bins[i] += 1
    return bins


def test_a_restore_does_not_stall_the_other_seats_decode(tmp_path):
    """One seat decodes a long answer while another installs a ~1200-token conversation from its record in 36 row
    groups. The install is deliberately slow (8 ms a group) and the generating seat's worst inter-token gap must stay
    within one slice plus one decode step. With the install as a single call the same measurement is the whole
    install, which is the shape production measured at 753 ms p50 / 6.5 s p99.

    RESTORE_SLICE_MS=0 runs this as the one blocking call the release has always made (the red), and the default 5 ms
    runs it sliced (the green). Both must restore the conversation: this case asks about the other seats only, and
    test_restore_equivalence.py is what proves the two ways install the same state."""
    needs_field("restore_install_slice_ms")

    cache = cache_dir_of(tmp_path, "slice")
    kw = dict(n_slots=2, n_ctx=2 * CTX, restore_install_slice_ms=SLICE_MS)

    # the conversation and its record: a grouped snapshot at the end of the reply, then a restart so the record is
    # read through the disk path the production shape uses
    server = make_server(cache, str(tmp_path / "write.log"), **kw)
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
    server = make_server(cache, log_r, **kw)
    server.start()
    out = {}
    try:
        gen = tok(server, GEN_HEAD)

        def gen_long():
            stream(server, gen, GEN_N, out, "gen")

        t = threading.Thread(target=gen_long)
        t.start()

        # the restore starts while the generating seat is mid-answer: on its first token, not on a timer, so the two
        # overlap however fast this model is
        deadline = time.time() + 60
        while not out.get("gen", {}).get("stamps") and time.time() < deadline:
            time.sleep(0.002)
        assert out.get("gen", {}).get("stamps"), "the generating seat never produced a token"
        n_before = len(out["gen"]["stamps"])

        t_restore = time.time()
        got = greedy(server, probe, n_predict=8, id_slot=1)
        restore_s = time.time() - t_restore
        n_at_restore = len(out["gen"]["stamps"])

        t.join(timeout=300)
        assert "gen" in out and out["gen"]["done"], "the generation on the generating seat never returned"
    finally:
        server.stop()

    text = read(log_r)
    got_gen = out["gen"]
    gaps = stats_of(got_gen["stamps"])
    print(f"\n[restore-slice {SLICE_MS} ms] restore took {restore_s:.3f} s; the generating seat: "
          f"{gaps['n']} tokens, gap p50 {gaps['p50'] * 1000:.1f} ms, p99 {gaps['p99'] * 1000:.1f} ms, "
          f"max {gaps['max'] * 1000:.1f} ms")
    print(f"[restore-slice {SLICE_MS} ms] tokens received per 100 ms, from 0.1 s before the restore to 0.2 s after it: "
          f"{timeline(got_gen['stamps'], t_restore - 0.1, t_restore + restore_s + 0.2)}")

    m = RESTORED.search(text)
    assert m, f"precondition: nothing was restored from the record:\n{l2_lines(text)}"
    assert int(m.group(2)) >= 20, f"precondition: the record installed as {m.group(2)} row groups, too few to slice"
    assert got["timings"]["cache_n"] > 0, (
        f"the restoring seat prefilled its prompt instead of coming back from the record: {got['timings']}")

    if SLICE_MS > 0:
        s = SLICED.search(text)
        assert s and int(s.group(1)) > 1, (
            f"precondition: the install was not spread over passes of the loop:\n{l2_lines(text)}")

    assert len(got_gen["stamps"]) >= GEN_N // 2, (
        f"precondition: the generating seat produced {len(got_gen['stamps'])} tokens, so the restore did not overlap "
        f"more than a token or two of it: {got_gen['timings']}")
    assert n_at_restore - n_before >= 2, (
        f"precondition: the generating seat had produced {n_before} of {n_at_restore} tokens when the restore was "
        f"issued, so there was nothing for it to have overlapped with")
    assert gaps["max"] <= MAX_GAP_MS / 1000.0, (
        f"the seat that was generating waited {gaps['max'] * 1000:.0f} ms for a token while another seat installed "
        f"{m.group(1)} tokens as {m.group(2)} row groups (budget {MAX_GAP_MS} ms, slice {SLICE_MS} ms, "
        f"{INSTALL_DELAY_US} us a group). Its gaps: p50 {gaps['p50'] * 1000:.1f}, p99 {gaps['p99'] * 1000:.1f}, "
        f"max {gaps['max'] * 1000:.1f} ms. The install held the loop for the whole record:\n{l2_lines(text)}")
