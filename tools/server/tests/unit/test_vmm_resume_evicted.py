#!/usr/bin/env python3
"""A resume onto a just-evicted id must not disturb the seats that are decoding (rel-36).

    CACHE_TIER_MODEL=/build/tmp/sched/wt/.test-models/qwen4exp-moe.gguf \
    LLAMA_SERVER_BIN_PATH=/build/tmp/zero-accept/wrap/llama-server \
    ZERO_ACCEPT_GPU=2 pytest -q -s unit/test_vmm_resume_evicted.py

Production (darwin @0, rel-36, 2026-07-09 11:52) put three seats back to decoding at the
same time and one of them never came out of it:

    seq_evict: evicting sequence 3 [id-bound]: 194477 tokens ... pool: 4 ids of 4 ... (resuming a suspended generation)
    seq_restore: restored task 113908 under sequence 3 (6428.5 MiB target + 10.8 MiB draft state)
    seat_acquire: id 4 | task 113908 | resumed at 4096 generated tokens after 74066 ms suspended (sequence 3)

- and from then on, every window on the THIRD seat that kept decoding read
`draft acceptance 0.000`. The pool was at the wall, the sequence ceiling was at 4, and a
suspended conversation was being restored under an id the eviction had just freed, while
other conversations were decoding and the pool was growing under them.

So: several seats decoding, one big conversation admitted, the pool pinned at its ceiling
so that a mid-flight generation is offloaded, and that generation brought back under a
reused id. What has to hold - and what production broke - is that the seats that never
stopped decoding keep producing the tokens they would have produced with no churn at all.

The run is parametrized on `--kv-vmm` because rel-36's own log separates the two shapes:
the seat that collapsed sat next to 78 `path=vmm` grows since cold start, and the same
trigger fired twice on a `--no-kv-vmm` run with no low windows (`eb8b1c8c7`, "a grow keeps
a slot per stream for a tensor a layer does not have", is the family). Both arms therefore
run on the GPU: on the copy path a grow that keeps rows it should not has to write them,
and with VMM it keeps them silently.
"""

import json
import os
import re
import threading
import time
from dataclasses import dataclass

import pytest
import requests

from utils import *  # ServerProcess and the port/log helpers, as the other pool tests do

GPU = os.environ.get("ZERO_ACCEPT_GPU", "2")

IDX_MODEL = "/build/tmp/sched/wt/.test-models/qwen4exp-moe.gguf"
PROMPT_N = 2000          # prompt cells per decoding seat
N_DEC = 11000            # what each of them generates: 2000 + 11000 = 13000 cells, which is
                         # more than the 12288 a seat may hold under --kv-unified-per-slot,
                         # so a seat is offloaded mid-flight exactly as production's were
D_PROMPT_N = 10000       # the conversation that arrives while they decode
D_DEC = 200
FIRE_AT = 1200           # tokens a seat must have generated before D is admitted
CEIL_PRESSURE = 24576    # -c: per-slot slice 12288 < the 13000 a seat grows to -> churn
CEIL_CONTROL = 28672     # -c: per-slot slice 14336 > 13000, and the pool holds every seat, so
                         # nothing is ever suspended - this is what the seats must produce


def _words(n):
    # A distinct prefix per conversation: a seat reading another's rows shows up as a
    # divergence at a known index, not as identical filler.
    return " ".join("w%05d" % i for i in range(n))


def _conv(n_words, tag):
    return " ".join("%s:%05d" % (tag, i) for i in range(n_words))


def _mk(tmp, ceiling, kv_vmm, gpu=True):
    if not os.path.exists(IDX_MODEL):
        pytest.skip(f"test model not available: {IDX_MODEL}")
    sp = ServerProcess()
    sp.model_file = IDX_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_slots = 3
    sp.n_ctx = ceiling
    # the dummy is trained at 256 tokens and the server caps a seat at that
    sp.override_kv = "qwen4exp.context_length=int:%d" % ceiling
    sp.jinja = False
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_gpu_layer = 99 if gpu else 0
    sp.kv_unified = True
    sp.kv_unified_per_slot = ceiling // 2   # like prod: a conversation may hold half the pool
    sp.fa = "on"
    sp.pool_min_ctx = 512               # the elastic floor: every step up is a grow with rows in it
    sp.temperature = 0.0
    sp.n_predict = 0
    sp.seed = 42
    sp.spec_type = "none"
    sp.cache_ram = 0                    # nothing behind the seats: only the pool
    sp.kv_vmm = kv_vmm
    sp.log_path = str(tmp / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": GPU} if gpu else {"CUDA_VISIBLE_DEVICES": ""}
    return sp


PART_RE = re.compile(
    r"\[pool\] (\d+) -> (\d+) cells \((\d+) held.*?attn\[[^\]]*?\][^\n]*?kidx\[[^\]]*?\]")


def _parts(line):
    m = PART_RE.search(line)
    if not m:
        return None
    out = {}
    for part in re.findall(r"(attn|kidx)\[([^\]]*)\]", line):
        kv = dict(re.findall(r"(\w+)=([^\s\]]+)", part[1]))
        out[part[0]] = kv
    return int(m.group(2)), int(m.group(3)), out


def _idx_resizes(path):
    """(to_cells, held, {'attn': {...}, 'kidx': {...}}) for every pool resize logged."""
    out = []
    try:
        with open(path, "r", errors="ignore") as f:
            for line in f:
                p = _parts(line)
                if p:
                    out.append(p)
    except OSError:
        pass
    return out


def _wait_for(path, pattern, timeout):
    rx = re.compile(pattern)
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with open(path, "r", errors="ignore") as f:
                if rx.search(f.read()):
                    return True
        except OSError:
            pass
        time.sleep(0.2)
    return False


def _why(path, *patterns):
    """The lines that say what the server actually did, in place of an assert with no evidence."""
    out = []
    try:
        with open(path, "r", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return "\n  (no server log)"
    for pat in patterns:
        rx = re.compile(pat)
        hit = [l.strip()[:240] for l in lines if rx.search(l)]
        out.append("  %s -> %d line(s)%s" % (pat, len(hit),
                                             ("\n    " + "\n    ".join(hit[-4:])) if hit else ""))
    return "\n" + "\n".join(out)


@dataclass
class Stream:
    """One generation, watched as it arrives, so the test knows the seat is really decoding."""
    text: str = ""
    n_tok: int = 0
    stop: str = ""
    started: threading.Event = None


def _gen(sp, conv, slot, out, n_predict, fire_at=None):
    # Streamed, so the test can tell that this seat is really generating - a non-streaming
    # request only answers when it is over, and "is it decoding yet" is the whole test.
    body = {"prompt": conv, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
            "ignore_eos": True, "cache_prompt": False, "stream": True, "id_slot": slot}
    s = requests.post(sp.make_url("/completion"), json=body, timeout=900, stream=True)
    if s.status_code != 200:
        out.stop = "http %d" % s.status_code
        return
    buf = []
    for line in s.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        try:
            d = json.loads(line[6:])
        except ValueError:
            continue
        if "content" in d:
            buf.append(d.get("content") or "")
            out.n_tok += 1
            if fire_at and out.n_tok == fire_at and out.started is not None:
                out.started.set()
        if d.get("stop"):
            out.stop = d.get("stop_type") or "stop"
            break
    out.text = "".join(buf)


def _run(ceiling, kv_vmm, tmp):
    os.makedirs(tmp, exist_ok=True)      # the harness opens the log path, it does not make it
    sp = _mk(tmp, ceiling, kv_vmm)
    sp.start()                      # start() claims a port and waits for it to answer

    a, b, c = Stream(started=threading.Event()), Stream(started=threading.Event()), \
        Stream(started=threading.Event())
    d, e, f2 = Stream(), Stream(), Stream()
    th = []
    try:
        for conv, slot, out in ((_conv(PROMPT_N, "A"), 0, a), (_conv(PROMPT_N, "B"), 1, b),
                                (_conv(PROMPT_N, "C"), 2, c)):
            t = threading.Thread(target=_gen, args=(sp, conv, slot, out, N_DEC, FIRE_AT))
            t.start()
            th.append(t)
        for k, out in (("A", a), ("B", b), ("C", c)):
            assert out.started.wait(300), \
                f"seat {k} never started generating" + _why(
                    sp.log_path, r"server is listening", r"\[pool\]")
        # All three decoding, ~1200 tokens in: admit a long conversation, exactly as a
        # grouped restore does. Nothing is evicted for it (prod's `admit: ... restore-grouped`
        # line has no eviction next to it) - the ceiling is what it runs into afterwards.
        _gen(sp, _conv(D_PROMPT_N, "D"), None, d, D_DEC)
        # Pull the offloaded one back with a short conversation, then another, so the freed
        # id is handed out twice - the resume-onto-a-reused-id path, more than once.
        _gen(sp, "Reply with OK.", 0, e, 64)
        _gen(sp, "Reply with OK too.", 0, f2, 64)
        for t in th:
            t.join(600)
        assert not any(t.is_alive() for t in th), \
            "a seat's generation never ended (production's seat never resumed)" + _why(
                sp.log_path, r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"giving up the seat")
        return {
            "A": a.text, "B": b.text, "C": c.text,
            "n": (a.n_tok, b.n_tok, c.n_tok),
            "stop": (a.stop, b.stop, c.stop),
            "log": sp.log_path,
        }
    finally:
        sp.stop()


def test_a_resume_onto_a_reused_id_leaves_the_other_seats_alone(tmp_path):
    # Control: the ceiling holds everything, so nothing is ever suspended. This is what the
    # seats must produce; it also proves the test asks for a shape the server can serve.
    ref = _run(CEIL_CONTROL, True, tmp_path / "control")
    # the last SSE event carries both content and stop, so a full generation counts one over
    assert min(ref["n"]) >= N_DEC, f"control seats came up short: {ref['n']}"

    for kv_vmm in (True, False):
        got = _run(CEIL_PRESSURE, kv_vmm, tmp_path / ("press-vmm" if kv_vmm else "press-copy"))
        susp = _wait_for(got["log"], r"offloaded sequence \d+ mid-flight", 10)
        res = _wait_for(got["log"], r"resumed at \d+ generated tokens after \d+ ms suspended", 10)
        assert susp and res, \
            f"kv-vmm={kv_vmm}: no suspension/resume happened (ceiling too big)" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"\[pool\] \d+ -> \d+ cells")
        if kv_vmm:
            # And the pool grew under the held rows, on the VMM path, while rows were live -
            # the state rel-36's collapse was logged in.
            grew = [(to_, held, p) for to_, held, p in _idx_resizes(got["log"])
                    if held > 0 and any(k.get("path") == "vmm" for k in p.values())]
            assert grew, "the pool never grew on the VMM path with rows held" + _why(
                got["log"], r"\[pool\] \d+ -> \d+ cells \(.*held")
        assert min(got["n"]) >= N_DEC, \
            f"kv-vmm={kv_vmm}: seats came up short ({got['n']}, stop {got['stop']})" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"giving up the seat")
        for k in ("A", "B", "C"):
            if got[k] != ref[k]:
                i = next((j for j in range(min(len(got[k]), len(ref[k])))
                         if got[k][j] != ref[k][j]), min(len(got[k]), len(ref[k])))
                pytest.fail(
                    f"kv-vmm={kv_vmm}: seat {k} differs from the no-pressure run at char {i}\n"
                    f"  pressure: {got[k][max(0, i - 40):i + 60]!r}\n"
                    f"  control : {ref[k][max(0, i - 40):i + 60]!r}\n" +
                    _why(got["log"], r"offloaded sequence \d+ mid-flight",
                         r"resumed at \d+ generated tokens", r"purging slot \d+"))
        assert got["A"] and got["B"] and got["C"], f"kv-vmm={kv_vmm}: a seat produced nothing"
