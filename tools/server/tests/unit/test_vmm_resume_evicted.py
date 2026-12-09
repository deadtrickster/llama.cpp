#!/usr/bin/env python3
"""A resume onto a just-freed id must not disturb the seats that are decoding (rel-38.1).

    CACHE_TIER_MODEL=/build/tmp/sched/wt/.test-models/qwen4exp-moe.gguf \
    LLAMA_SERVER_BIN_PATH=/build/tmp/rel39/vmm-ceiling/wrap/llama-server \
    VMM_CEILING_GPU=2 pytest -q -s unit/test_vmm_resume_evicted.py

Production (darwin @0/@1, rel-36/rel-38) put seats back to decoding at the same time and one
of them never came out of it:

    seq_evict: evicting sequence 3 [id-bound]: 194477 tokens ... pool: 4 ids of 4 ...
    seq_restore: restored task 113908 under sequence 3 (6428.5 MiB target + 10.8 MiB draft state)
    seat_acquire: id 4 | task 113908 | resumed at 4096 generated tokens after 74066 ms suspended

- and from then on, every window on a THIRD seat that kept decoding read `draft acceptance
  0.000`. The pool was at the wall and a suspended conversation was being restored under an
  id the pool had just freed, while other conversations were decoding and the pool was
  growing under them.

So: several seats decoding, one big conversation admitted, the pool pinned at a ceiling
(LLAMA_SERVER_POOL_MAX_CELLS, refused exactly like a device refusal) so that a mid-flight
generation is offloaded, and that generation brought back under a reused id. What has to
hold - and what production broke - is that the seats that never stopped decoding keep
producing the tokens they would have produced with no churn at all.

The run is parametrized on `--kv-vmm`: the collapse was logged next to 78 `path=vmm` grows,
and the same trigger fired on a `--no-kv-vmm` run with no low windows. Both arms run on the
GPU: on the copy path a grow that keeps rows it should not has to write them, and with VMM
it keeps them silently.

The qwen4exp dummy has no nextn head, so acceptance is unmeasurable here - this file
asserts greedy text equality against a no-pressure control; the acceptance check lives in
test_vmm_resume_evicted_mtp.py with a model that really drafts.
"""

import json
import os
import re
import threading
from dataclasses import dataclass

import pytest
import requests

from utils import *  # ServerProcess and the port/log helpers, as the other pool tests do

GPU = os.environ.get("VMM_CEILING_GPU", "2")

IDX_MODEL = "/build/tmp/sched/wt/.test-models/qwen4exp-moe.gguf"
PROMPT_N = 2000          # prompt words per decoding seat
N_DEC = 6000             # what each of them generates
D_PROMPT_N = 10000       # the conversation that arrives while they decode
D_DEC = 3000             # long enough that D is still generating when the wall is reached,
                         # so the ladder finds no idle resident and suspends a live one
FIRE_AT = 1200           # tokens a seat must have generated before D is admitted
SEQ_MAX_PRESSURE = 4     # prod's "4 ids of 4": the id ceiling is reached with the seats and
                         # D on it, so a resume has to take an id the pool just freed
CEIL_MARGIN = 2048       # room between what D leaves held and the ceiling, so D itself is
                         # admitted without anything evicted (prod's shape) and the wall is
                         # still reached while the seats run out their generations


def _conv(n_words, tag):
    # A distinct prefix per conversation: a seat reading another's rows shows up as a
    # divergence at a known index, not as identical filler.
    return " ".join("%s:%05d" % (tag, i) for i in range(n_words))


def _mk(tmp, n_ctx, ceiling_cells, kv_vmm, seq_max=None):
    if not os.path.exists(IDX_MODEL):
        pytest.skip(f"test model not available: {IDX_MODEL}")
    os.makedirs(str(tmp), exist_ok=True)
    sp = ServerProcess()
    sp.model_file = IDX_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_slots = 3
    sp.n_ctx = n_ctx
    # the dummy is trained at 256 tokens and the server caps a seat at that
    sp.override_kv = "qwen4exp.context_length=int:%d" % n_ctx
    sp.jinja = False
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_gpu_layer = 99
    sp.kv_unified = True
    sp.kv_unified_per_slot = n_ctx // 2   # like prod: a conversation may hold half the pool
    sp.fa = "on"
    sp.pool_min_ctx = 512               # the elastic floor: every step up is a grow with rows in it
    sp.temperature = 0.0
    sp.n_predict = 0
    sp.seed = 42
    sp.spec_type = "none"
    sp.cache_ram = 0                    # nothing behind the seats: only the pool
    sp.kv_vmm = kv_vmm
    if seq_max is not None:
        sp.seq_max = seq_max
    sp.log_path = str(tmp / "server.log")
    # -c is NOT the wall (a rel-36 run grew the pool straight past it): the env ceiling is,
    # and it refuses every grow above it exactly like a device refusal
    env = {"CUDA_VISIBLE_DEVICES": GPU}
    if ceiling_cells:
        env["LLAMA_SERVER_POOL_MAX_CELLS"] = str(ceiling_cells)
    sp.env = env
    return sp


def _tokenize(sp, text):
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    return len(r.body["tokens"])


POOL_RE = re.compile(r"\[pool\] (\d+) -> (\d+) cells \((\d+) held")
PART_RE = re.compile(r"(\w+)\[([^\]]*)\]")


def _pool_resizes(path):
    """(n_old, n_new, held, {part: {field: value}}) for every pool resize logged."""
    out = []
    try:
        with open(path, "r", errors="ignore") as f:
            for line in f:
                m = POOL_RE.search(line)
                if not m:
                    continue
                parts = {}
                for name, body in PART_RE.findall(line):
                    parts[name] = dict(re.findall(r"(\w+)=([^\s\]]+)", body))
                out.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), parts))
    except OSError:
        pass
    return out


OFFLOAD_RE = re.compile(r"offloaded sequence (\d+) mid-flight")
EVICT_RE = re.compile(r"evicting sequence (\d+) \[")
RESUME_RE = re.compile(r"resumed at (\d+) generated tokens after (\d+) ms suspended \(sequence (\d+)\)")
GROW_RE = re.compile(r"\[pool\] (\d+) -> (\d+) cells \((\d+) held")


def _shape(path):
    """(freed_ids in order, resumes as (tokens, ms, id)) from the server's own lines."""
    freed, resumes = [], []
    try:
        with open(path, "r", errors="ignore") as f:
            for line in f:
                m = OFFLOAD_RE.search(line) or EVICT_RE.search(line)
                if m:
                    freed.append(int(m.group(1)))
                m = RESUME_RE.search(line)
                if m:
                    resumes.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    except OSError:
        pass
    return freed, resumes


def _vmm_grows_with_rows(path):
    """Resizes taken with cells held whose report says `path=vmm` for any cache part."""
    return [(o, n, h) for o, n, h, parts in _pool_resizes(path)
            if h > 0 and any(p.get("path") == "vmm" for p in parts.values())]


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
                                             ("\n    " + "\n    ".join(hit[-6:])) if hit else ""))
    return "\n" + "\n".join(out)


@dataclass
class Stream:
    """One generation, watched as it arrives, so the test knows the seat is really decoding."""
    text: str = ""
    n_evt: int = 0
    n_gen: int = 0
    stop: str = ""
    started: threading.Event = None
    draft_n: int = 0
    draft_ok: int = 0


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
            out.n_evt += 1
            if fire_at and out.n_evt == fire_at and out.started is not None:
                out.started.set()
        # the final event carries empty content (the tokens are in the last partial), so the
        # event count is one high; the counts live under `timings` (server-task.cpp)
        tg = d.get("timings") or {}
        out.n_gen = max(out.n_gen, int(tg.get("predicted_n") or 0))
        out.draft_n = max(out.draft_n, int(tg.get("draft_n") or 0))
        out.draft_ok = max(out.draft_ok, int(tg.get("draft_n_accepted") or 0))
        if d.get("stop"):
            out.stop = d.get("stop_type") or "stop"
            break
    out.text = "".join(buf)


def _run(n_ctx, ceiling_cells, kv_vmm, seq_max, tmp, tokenize=False):
    sp = _mk(tmp, n_ctx, ceiling_cells, kv_vmm, seq_max)
    sp.start()                      # start() claims a port and waits for it to answer

    a, b, c = Stream(started=threading.Event()), Stream(started=threading.Event()), \
        Stream(started=threading.Event())
    d, e, f2 = Stream(), Stream(), Stream()
    th = []
    td = []
    try:
        toks = None
        if tokenize:
            # the ceiling is derived from the REAL token counts, so it works whatever the
            # tokenizer makes of the prompt words
            toks = {
                "P": _tokenize(sp, _conv(PROMPT_N, "A")),
                "D": _tokenize(sp, _conv(D_PROMPT_N, "D")),
            }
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
        # line has no eviction next to it) - the ceiling is what it runs into afterwards. It
        # generates on its own thread: it must still be mid-flight when the wall arrives.
        t = threading.Thread(target=_gen, args=(sp, _conv(D_PROMPT_N, "D"), None, d, D_DEC))
        t.start()
        td.append(t)
        # Pull the offloaded one back with a short conversation, then another, so the freed
        # id is handed out twice - the resume-onto-a-reused-id path, more than once.
        t = threading.Thread(target=_gen, args=(sp, "Reply with OK.", 0, e, 64))
        t.start()
        td.append(t)
        t = threading.Thread(target=_gen, args=(sp, "Reply with OK too.", 0, f2, 64))
        t.start()
        td.append(t)
        for t in th + td:
            t.join(600)
        assert not any(t.is_alive() for t in th), \
            "a seat's generation never ended (production's seat never resumed)" + _why(
                sp.log_path, r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"giving up the seat")
        return {
            "A": a.text, "B": b.text, "C": c.text,
            "n": (a.n_gen, b.n_gen, c.n_gen),
            "stop": (a.stop, b.stop, c.stop),
            "toks": toks,
            "log": sp.log_path,
        }
    finally:
        sp.stop()


def _derive_ceiling(toks):
    """Above what D leaves held (so D is admitted with nothing evicted), below what the
    seats ask for next (so the wall is reached while they still run)."""
    held_after_d = 3 * (toks["P"] + FIRE_AT) + toks["D"] + D_DEC
    demand = held_after_d + 3 * (N_DEC - FIRE_AT)
    ceil = held_after_d + max(CEIL_MARGIN, (demand - held_after_d) // 4)
    assert held_after_d < ceil < demand, \
        f"derived ceiling {ceil} does not sit between held {held_after_d} and demand {demand}"
    return ceil


def _fail_diverged(kv_vmm, k, got, ref, i):
    pytest.fail(
        f"kv-vmm={kv_vmm}: seat {k} differs from the no-pressure run at char {i}\n"
        f"  pressure: {got[k][max(0, i - 40):i + 60]!r}\n"
        f"  control : {ref[k][max(0, i - 40):i + 60]!r}\n" +
        _why(got["log"], r"offloaded sequence \d+ mid-flight",
             r"resumed at \d+ generated tokens",
             r"\[pool\] \d+ -> \d+ cells \(", r"purging slot \d+"))


def test_a_resume_onto_a_reused_id_leaves_the_other_seats_alone(tmp_path):
    # Control: no ceiling, so nothing is ever suspended. This is what the seats must
    # produce; it also proves the test asks for a shape the server can serve.
    ref = _run(3 * (PROMPT_N + N_DEC) + D_PROMPT_N + D_DEC + 4096, None, True, None,
               tmp_path / "control", tokenize=True)
    assert ref["n"] == (N_DEC, N_DEC, N_DEC), f"control seats came up short: {ref['n']}"
    ctrl_freed, _ = _shape(ref["log"])
    assert not ctrl_freed, "the no-ceiling control suspended someone anyway" + _why(
        ref["log"], r"offloaded sequence \d+ mid-flight", r"\[pool\] \d+ -> \d+ cells")
    ceiling = _derive_ceiling(ref["toks"])

    for kv_vmm in (True, False):
        arm = "vmm" if kv_vmm else "copy"
        got = _run(3 * (PROMPT_N + N_DEC) + D_PROMPT_N + D_DEC + 4096,
                   ceiling, kv_vmm, SEQ_MAX_PRESSURE, tmp_path / ("press-" + arm))
        freed, resumes = _shape(got["log"])
        assert freed, \
            f"kv-vmm={kv_vmm}: no suspension happened (ceiling {ceiling} too big)" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight",
                r"\[pool\] \d+ -> \d+ cells")
        assert resumes, \
            f"kv-vmm={kv_vmm}: nobody resumed (a stranded suspension - see pool-resume-strand)" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"giving up the seat")
        reused = [r for r in resumes if r[2] in freed]
        assert reused, \
            f"kv-vmm={kv_vmm}: no resume landed on a just-freed id (freed {freed}, resumed " \
            f"{[r[2] for r in resumes]})" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight", r"evicting sequence \d+",
                r"resumed at \d+ generated tokens")
        grows = _vmm_grows_with_rows(got["log"]) if kv_vmm else []
        if kv_vmm:
            # And the pool grew under the held rows, on the VMM path, while rows were live -
            # the state the production collapse was logged in.
            assert grows, "the pool never grew on the VMM path with rows held" + _why(
                got["log"], r"\[pool\] \d+ -> \d+ cells \(.*held", r"kv-vmm unavailable")
        assert got["n"] == (N_DEC, N_DEC, N_DEC), \
            f"kv-vmm={kv_vmm}: seats came up short ({got['n']}, stop {got['stop']})" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"giving up the seat")
        for k in ("A", "B", "C"):
            if got[k] != ref[k]:
                i = next((j for j in range(min(len(got[k]), len(ref[k])))
                         if got[k][j] != ref[k][j]), min(len(got[k]), len(ref[k])))
                _fail_diverged(kv_vmm, k, got, ref, i)
        assert got["A"] and got["B"] and got["C"], f"kv-vmm={kv_vmm}: a seat produced nothing"
        print("[vmm-ceiling] arm=qwen4exp-%s ceiling=%d susp=%d reused_resumes=%d "
              "vmm_grows_held=%d divergence=none" %
              (arm, ceiling, len(freed), len(reused), len(grows)))
