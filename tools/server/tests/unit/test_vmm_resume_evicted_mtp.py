#!/usr/bin/env python3
"""The resume-onto-a-reused-id shape with a model that really drafts: acceptance must not hit 0.

    LLAMA_SERVER_BIN_PATH=/build/tmp/rel39/vmm-ceiling/wrap/llama-server \
    VMM_CEILING_GPU=2 pytest -q -s unit/test_vmm_resume_evicted_mtp.py

Same choreography as test_vmm_resume_evicted.py (several seats decoding, one big conversation
admitted, the pool pinned at LLAMA_SERVER_POOL_MAX_CELLS so a mid-flight generation is
offloaded, the resume landing on a just-freed id), but on Qwen3.5-4B-MTP, which carries a
nextn head - the qwen4exp dummy has none, so acceptance is unmeasurable there and the
production corruption (`draft acceptance 0.000` windows on a seat that kept decoding) has to
be looked for here.

What has to hold: greedy text equals a no-pressure control, and no seat's draft acceptance
goes to 0.000 while the churn runs. If the ceiling does not produce the shape (suspension,
resume onto a freed id, and in the vmm arm a grow with rows held), the test SKIPS with the
evidence rather than pretending the shape ran.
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

MTP_MODEL = "/build/tmp/mtp-round/models/Qwen3.5-4B-MTP-Q4_K_M.gguf"
PROMPT_N = 700           # prompt words per seat (the Qwen tokenizer makes ~2-3 tokens a word)
N_DEC = 2500             # what each seat generates
D_PROMPT_N = 2000        # the conversation that arrives while they decode
D_DEC = 2500             # still mid-flight when the wall arrives, so the ladder suspends a
                         # live generation instead of evicting an idle one
FIRE_AT = 500            # content events a seat must pass before D is admitted
CEIL_MARGIN = 2048
SEQ_MAX_PRESSURE = 4     # prod's "4 ids of 4": a resume must take an id the pool just freed
N_CTX = 40000            # -c: covers every conversation; the env ceiling is the wall


def _conv(n_words, tag):
    return " ".join("%s:%05d" % (tag, i) for i in range(n_words))


def _mk(tmp, ceiling_cells, kv_vmm, seq_max=None):
    if not os.path.exists(MTP_MODEL):
        pytest.skip(f"test model not available: {MTP_MODEL}")
    os.makedirs(str(tmp), exist_ok=True)
    sp = ServerProcess()
    sp.model_file = MTP_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.offline = True
    sp.n_slots = 3
    sp.n_ctx = N_CTX
    sp.jinja = False
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_gpu_layer = 99
    sp.kv_unified = True
    sp.kv_unified_per_slot = N_CTX // 2
    sp.fa = "on"
    sp.pool_min_ctx = 512
    sp.temperature = 0.0
    sp.n_predict = 0
    sp.seed = 42
    sp.spec_type = "draft-mtp"
    sp.cache_ram = 0
    sp.kv_vmm = kv_vmm
    if seq_max is not None:
        sp.seq_max = seq_max
    sp.log_path = str(tmp / "server.log")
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
OFFLOAD_RE = re.compile(r"offloaded sequence (\d+) mid-flight")
EVICT_RE = re.compile(r"evicting sequence (\d+) \[")
RESUME_RE = re.compile(r"resumed at (\d+) generated tokens after (\d+) ms suspended \(sequence (\d+)\)")
ZERO_WRN = re.compile(r"draft acceptance 0\.000 over the last")


def _pool_resizes(path):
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


def _shape(path):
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
    return [(o, n, h) for o, n, h, parts in _pool_resizes(path)
            if h > 0 and any(p.get("path") == "vmm" for p in parts.values())]


def _why(path, *patterns):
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
    text: str = ""
    n_evt: int = 0
    n_gen: int = 0
    stop: str = ""
    started: threading.Event = None
    draft_n: int = 0
    draft_ok: int = 0


def _gen(sp, conv, slot, out, n_predict, fire_at=None):
    body = {"prompt": conv, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
            "ignore_eos": True, "cache_prompt": False, "stream": True, "id_slot": slot}
    s = requests.post(sp.make_url("/completion"), json=body, timeout=1800, stream=True)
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
        # a drafted round arrives as one event with several tokens: the counts live under
        # `timings` (server-task.cpp), not at the top level
        tg = d.get("timings") or {}
        out.n_gen = max(out.n_gen, int(tg.get("predicted_n") or 0))
        out.draft_n = max(out.draft_n, int(tg.get("draft_n") or 0))
        out.draft_ok = max(out.draft_ok, int(tg.get("draft_n_accepted") or 0))
        if d.get("stop"):
            out.stop = d.get("stop_type") or "stop"
            break
    out.text = "".join(buf)


def _run(ceiling_cells, kv_vmm, tmp, tokenize=False, seq_max=None):
    sp = _mk(tmp, ceiling_cells, kv_vmm, seq_max)
    sp.start()

    a, b, c = Stream(started=threading.Event()), Stream(started=threading.Event()), \
        Stream(started=threading.Event())
    d, e, f2 = Stream(), Stream(), Stream()
    th = []
    td = []
    try:
        toks = None
        if tokenize:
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
            assert out.started.wait(600), \
                f"seat {k} never started generating" + _why(
                    sp.log_path, r"server is listening", r"\[pool\]")
        # D arrives while all three decode and generates on its own thread: it (or a seat)
        # must still be mid-flight when the ceiling's wall arrives
        t = threading.Thread(target=_gen, args=(sp, _conv(D_PROMPT_N, "D"), None, d, D_DEC))
        t.start()
        td.append(t)
        t = threading.Thread(target=_gen, args=(sp, "Reply with OK.", 0, e, 64))
        t.start()
        td.append(t)
        t = threading.Thread(target=_gen, args=(sp, "Reply with OK too.", 0, f2, 64))
        t.start()
        td.append(t)
        for t in th + td:
            t.join(1200)
        assert not any(t.is_alive() for t in th), \
            "a seat's generation never ended (production's seat never resumed)" + _why(
                sp.log_path, r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"giving up the seat")
        return {
            "A": a.text, "B": b.text, "C": c.text,
            "n": (a.n_gen, b.n_gen, c.n_gen),
            "acc": (a.draft_ok, a.draft_n, b.draft_ok, b.draft_n, c.draft_ok, c.draft_n),
            "stop": (a.stop, b.stop, c.stop),
            "toks": toks,
            "log": sp.log_path,
        }
    finally:
        sp.stop()


def _derive_ceiling(toks):
    held_after_d = 3 * (toks["P"] + FIRE_AT) + toks["D"] + D_DEC
    demand = held_after_d + 3 * (N_DEC - FIRE_AT)
    ceil = held_after_d + max(CEIL_MARGIN, (demand - held_after_d) // 4)
    assert held_after_d < ceil < demand, \
        f"derived ceiling {ceil} does not sit between held {held_after_d} and demand {demand}"
    return ceil


def test_mtp_acceptance_survives_a_resume_onto_a_reused_id(tmp_path):
    ref = _run(None, True, tmp_path / "control", tokenize=True)
    assert ref["n"] == (N_DEC, N_DEC, N_DEC), f"control seats came up short: {ref['n']}"
    ok, n = ref["acc"][0], ref["acc"][1]
    assert n > 0 and ok > 0, f"the control seat A never drafted (draft_n {n}): MTP is off"
    ctrl_freed, _ = _shape(ref["log"])
    assert not ctrl_freed, "the no-ceiling control suspended someone anyway" + _why(
        ref["log"], r"offloaded sequence \d+ mid-flight", r"\[pool\] \d+ -> \d+ cells")
    ceiling = _derive_ceiling(ref["toks"])

    for kv_vmm in (True, False):
        arm = "vmm" if kv_vmm else "copy"
        got = _run(ceiling, kv_vmm, tmp_path / ("press-" + arm), seq_max=SEQ_MAX_PRESSURE)
        freed, resumes = _shape(got["log"])
        grows = _vmm_grows_with_rows(got["log"]) if kv_vmm else []
        reused = [r for r in resumes if r[2] in freed]
        shape = "susp=%d resumes=%d reused=%d vmm_grows_held=%d" % (
            len(freed), len(resumes), len(reused), len(grows))

        # correctness FIRST: whatever shape was or was not reached, a seat must not diverge
        assert got["n"] == (N_DEC, N_DEC, N_DEC), \
            f"kv-vmm={kv_vmm}: seats came up short ({got['n']}, stop {got['stop']}, {shape})" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"giving up the seat")
        for k in ("A", "B", "C"):
            if got[k] != ref[k]:
                i = next((j for j in range(min(len(got[k]), len(ref[k])))
                         if got[k][j] != ref[k][j]), min(len(got[k]), len(ref[k])))
                pytest.fail(
                    f"kv-vmm={kv_vmm}: seat {k} differs from the no-pressure run at char {i} "
                    f"({shape})\n"
                    f"  pressure: {got[k][max(0, i - 40):i + 60]!r}\n"
                    f"  control : {ref[k][max(0, i - 40):i + 60]!r}\n" +
                    _why(got["log"], r"offloaded sequence \d+ mid-flight",
                         r"resumed at \d+ generated tokens",
                         r"\[pool\] \d+ -> \d+ cells \(", r"purging slot \d+"))

        # the acceptance corruption is only meaningful if the churn really ran; if the
        # ceiling did not produce the shape, say so instead of passing it off as green
        need_shape = freed and resumes and reused and (grows or not kv_vmm)
        if not need_shape:
            print("[vmm-ceiling] arm=mtp-%s ceiling=%d %s divergence=none SHAPE-NOT-REACHED" %
                  (arm, ceiling, shape))
            pytest.skip(f"kv-vmm={kv_vmm}: shape not reached ({shape})" + _why(
                got["log"], r"offloaded sequence \d+ mid-flight",
                r"resumed at \d+ generated tokens", r"kv-vmm unavailable"))

        accs = []
        for k, (ok, n) in zip(("A", "B", "C"),
                              ((got["acc"][0], got["acc"][1]),
                               (got["acc"][2], got["acc"][3]),
                               (got["acc"][4], got["acc"][5]))):
            assert n > 0, f"kv-vmm={kv_vmm}: seat {k} drafted nothing in the pressure run" + _why(
                got["log"], r"draft acceptance")
            accs.append(ok / n)
        assert min(accs) > 0.0, \
            f"kv-vmm={kv_vmm}: a seat's acceptance is 0.000 (the production corruption): " \
            f"{['%.3f' % a for a in accs]}" + _why(
                got["log"], r"draft acceptance 0\.000 over the last",
                r"offloaded sequence \d+ mid-flight", r"resumed at \d+ generated tokens")
        zero_lines = _why(got["log"], ZERO_WRN.pattern)
        assert "-> 0 line" in zero_lines, \
            f"kv-vmm={kv_vmm}: the server itself logged a 0.000 acceptance window" + zero_lines
        print("[vmm-ceiling] arm=mtp-%s ceiling=%d %s divergence=none min_acc=%.3f" %
              (arm, ceiling, shape, min(accs)))
