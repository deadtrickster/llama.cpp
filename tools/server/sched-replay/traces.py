"""Trace parsers: DeepSeek rt-trace JSONL, darwin router request log + journal -> jobs and rate samples."""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime

DS_BYTES_PER_TOKEN = 3200  # DeepSeek V4.1 per-sequence state, deepseek41-on-darwin-cards
DEPTH_BIN = 65536


@dataclass
class Job:
    jid: int
    arrival: float  # s, trace-relative
    cls: int  # 0 interactive, 1 batch
    prompt: int  # tokens in the request
    cached: int  # tokens reused (resident or restored)
    restored: int  # tokens read back from a record (0 = resident or none)
    gen: int  # generated tokens (the policy is not told this)
    key: str = ""
    # measured
    m_wait: float = -1.0  # s, arrival -> seat
    m_ttft: float = -1.0  # s, arrival -> first token
    m_total: float = -1.0  # s, arrival -> end
    m_restore_s: float = 0.0  # darwin only: measured restore time if known
    prev: int = -1  # the previous turn of the same conversation, -1 for a first turn
    gap: float = 0.0  # s from the end of `prev` to this arrival: the client's think time
    conv: int = -1  # the conversation: the first turn's jid

    @property
    def work(self):
        return max(0, self.prompt - self.cached)


@dataclass
class Trace:
    name: str
    kind: str  # "ds" or "darwin"
    meta: dict
    jobs: list
    t0_ms: int = 0
    span_s: float = 0.0
    # rate samples, filled by the parsers; rates.py turns them into tables
    pf_samples: list = field(default_factory=list)  # (k_dec, depth, tokens, ms)
    dec_samples: list = field(default_factory=list)  # (k_dec, prefill_pending, depth, tokens_emitted_per_stream, ms)
    restore_samples: list = field(default_factory=list)  # (bytes, s)
    launch_samples: list = field(default_factory=list)  # s of launch overhead for a resident turn
    journal: dict = field(default_factory=dict)
    measured: dict = field(default_factory=dict)


def set_conv(jobs):
    by = {j.jid: j for j in jobs}
    for j in jobs:
        j.conv = by[j.prev].conv if j.prev >= 0 and j.prev in by else j.jid


def chain_by_key(jobs):
    """link each turn to the previous turn of its conversation (same key)"""
    last = {}
    for j in jobs:
        if j.key:
            p = last.get(j.key)
            if p is not None:
                end = p.arrival + p.m_total
                if j.arrival >= end - 0.5:
                    j.prev = p.jid
                    j.gap = max(0.0, j.arrival - end)
            last[j.key] = j


def chain_by_prefix(jobs):
    """no conversation key (router log): a turn continues the latest finished turn whose whole prompt it holds in
    its cache, and that is not already continued"""
    taken = set()
    for i, b in enumerate(jobs):
        best = None
        for a in reversed(jobs[:i]):
            end = a.arrival + a.m_total
            if end > b.arrival + 0.5 or a.jid in taken:
                continue
            if b.arrival - end > 600:
                break
            if b.prompt >= a.prompt and b.cached >= 0.9 * a.prompt and a.prompt > 0:
                best = a
                break
        if best is not None:
            taken.add(best.jid)
            b.prev = best.jid
            b.gap = max(0.0, b.arrival - (best.arrival + best.m_total))


def _ds_files_header(path):
    with open(path) as f:
        return json.loads(f.readline())


def load_ds(paths, name=None):
    """DeepSeek rt-trace files of one build, in time order. Jobs come from rq end records."""
    jobs = []
    pf, dec = [], []
    hdr = None
    t0 = None
    ends = []
    steps = []
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.startswith('{"r":"hdr"'):
                    h = json.loads(line)
                    hdr = hdr or h
                    continue
                if line.startswith('{"r":"rq"'):
                    d = json.loads(line)
                    if d["ev"] != "end" or d.get("age", -1) < 0:
                        continue
                    ends.append(d)
                    continue
                if not line.startswith('{"r":"s"'):
                    continue
                d = json.loads(line)
                ms = d.get("ms", 0.0)
                if ms <= 0:
                    continue
                seqs = d.get("s", [])
                steps.append((d["t"], ms, d.get("np", 0), [(s["tk"], s["st"], s["d"], s.get("n", 0), s.get("e", 0))
                                                           for s in seqs]))
    # nested steps (decode inside a prefill's layer-yield pause) overlap their outer step: wall time is split at
    # each record's start, never summed from the records' own durations
    steps.sort(key=lambda x: x[0])
    last_pf = {}  # task -> steady ns of its last step with prompt rows
    for i, (t, ms, np_, seqs) in enumerate(steps):
        nxt = steps[i + 1][0] if i + 1 < len(steps) else t + ms * 1e6
        wall = min((nxt - t) / 1e6, ms)
        for tk, st, dd, n, e in seqs:
            if st == "p" and n > 0:
                last_pf[tk] = t
        if wall <= 0:
            continue
        # a prompt counts as pending only while it moves: one stalled more than 2 s waits on a restore, a
        # cell or the queue, which the model has as its own phase
        pend = [dd for tk, st, dd, n, e in seqs if st == "p" and t - last_pf.get(tk, -1e30) <= 2e9]
        dec_s = [(dd, e) for tk, st, dd, n, e in seqs if st == "d"]
        kdec = len(dec_s)
        if pend:
            pf.append((kdec, max(pend), np_, wall))
        if kdec:
            dec.append((kdec, 1 if pend else 0, max(dd for dd, _ in dec_s), sum(e for _, e in dec_s) / kdec, wall))
    ends.sort(key=lambda d: d["w"] - d["age"])
    if not ends:
        return None
    # restore and launch costs as the requests saw them: a turn with almost nothing to prefill spends its prompt
    # time restoring (restored) or launching (resident)
    restore, launch = [], []
    for d in ends:
        if d["pp"] < 600 and d["pms"] > 0:
            if d["rs"] > 0:
                restore.append((d["rs"] * DS_BYTES_PER_TOKEN, d["pms"] / 1000.0))
            elif d["rs"] == 0 and d["ca"] > 0:
                launch.append(d["pms"] / 1000.0)
    t0 = ends[0]["w"] - ends[0]["age"]
    for i, d in enumerate(ends):
        arr_ms = d["w"] - d["age"]
        jobs.append(
            Job(
                jid=i,
                arrival=(arr_ms - t0) / 1000.0,
                cls=0 if d["c"] == 0 else 1,
                prompt=d["p"],
                cached=d["ca"],
                restored=d["rs"] if d["rs"] > 0 else 0,
                gen=d["g"],
                key=d.get("key", ""),
                m_wait=d["wait"] / 1000.0,
                m_ttft=d["ttft"] / 1000.0 if d["ttft"] >= 0 else -1.0,
                m_total=d["age"] / 1000.0,
            )
        )
    chain_by_key(jobs)
    set_conv(jobs)
    span = max(j.arrival + j.m_total for j in jobs)
    tr = Trace(
        name=name or hdr.get("build", "?")[:4],
        kind="ds",
        meta=hdr or {},
        jobs=jobs,
        t0_ms=t0,
        span_s=span,
        pf_samples=pf,
        dec_samples=dec,
        restore_samples=restore,
    )
    tr.launch_samples = launch
    return tr


# ---------------------------------------------------------------- darwin

_ISO = re.compile(r"^(\S+) \S+ \S+: ")
_WEAR = re.compile(r"\[l2-wear\] written ([\d.]+) MiB")
_RWAIT = re.compile(r"restore after waiting (\d+) ms: (\d+) tokens, reading ([\d.]+) MiB")
_PARK = re.compile(r"(parked at \d+ of \d+ prompt tokens|parking the largest prefill)")
_SUSP = re.compile(r"(suspended after \d+ generated tokens|suspending the largest running generation)")
_RESUME_DEADLINE = re.compile(r"resumed on the deadline after (\d+) ms")
_RESUMED = re.compile(r"resumed (?:prefill at \d+ of \d+ prompt tokens|at \d+ generated tokens) after (\d+) ms (parked|suspended)")
_RESTORED = re.compile(r"L2: restored +(\d+) tokens \(([\d.]+) MiB\) in (\d+) ms")
_PROMPT_EVAL = re.compile(r"task (\d+) \| prompt eval time = +([\d.]+) ms / +(\d+) tokens")
_EVAL = re.compile(r"task (\d+) \| +eval time = +([\d.]+) ms / +(\d+) tokens")
_LAUNCH = re.compile(r"launch_slot_: id +(\d+) \| task (\d+) \| processing task")
_RELEASE = re.compile(r"release: id +(\d+) \| task (\d+) \| stop processing: n_tokens = (\d+)")
_SPANS = re.compile(r"task (\d+) \| message spans: .* \((\d+) tokens\)")
_CHUNK = re.compile(r"task (\d+) \| prompt processing, n_tokens = +(\d+), progress = ([\d.]+)")
_TG = re.compile(r"task (\d+) \| n_gen = +(\d+), tg = +[\d.]+ t/s, tg_3s = +([\d.]+) t/s")


def _iso_s(s):
    return datetime.fromisoformat(s).timestamp()


def parse_journal(path, t_lo, t_hi):
    """Events from a darwin journal inside [t_lo, t_hi) unix seconds."""
    ev = {"park": [], "suspend": [], "resume_deadline": [], "resumed": [], "restored": [], "tasks": {},
          "chunks": [], "tg": [], "wear": [], "rwait": []}
    tasks = ev["tasks"]
    with open(path, errors="replace") as f:
        for line in f:
            m = _ISO.match(line)
            if not m:
                continue
            t = _iso_s(m.group(1))
            if t < t_lo or t >= t_hi:
                continue
            if "seat_release" in line and "parked at" in line:
                ev["park"].append(t)
            elif "seat_release" in line and "suspended after" in line:
                ev["suspend"].append(t)
            elif "pool_move_vi" in line and "left the pool" in line:
                (ev["park"] if "parked" in line else ev["suspend"]).append(t)
            mm = _RESUME_DEADLINE.search(line)
            if mm:
                ev["resume_deadline"].append((t, int(mm.group(1))))
            mm = _RESUMED.search(line)
            if mm:
                ev["resumed"].append((t, int(mm.group(1)), mm.group(2)))
            mm = _RESTORED.search(line)
            if mm:
                ev["restored"].append((t, int(mm.group(1)), float(mm.group(2)), int(mm.group(3))))
            mm = _WEAR.search(line)
            if mm:
                ev["wear"].append((t, float(mm.group(1))))
                continue
            mm = _RWAIT.search(line)
            if mm:
                ev["rwait"].append((t, int(mm.group(1)), int(mm.group(2)), float(mm.group(3))))
                continue
            mm = _CHUNK.search(line)
            if mm:
                ev["chunks"].append((t, int(mm.group(1)), int(mm.group(2)), float(mm.group(3))))
                continue
            mm = _TG.search(line)
            if mm:
                ev["tg"].append((t, int(mm.group(1)), float(mm.group(3))))
                continue
            mm = _LAUNCH.search(line)
            if mm:
                tasks.setdefault(int(mm.group(2)), {})["launch"] = t
                continue
            mm = _SPANS.search(line)
            if mm:
                tasks.setdefault(int(mm.group(1)), {})["n_prompt"] = int(mm.group(2))
                continue
            mm = _PROMPT_EVAL.search(line)
            if mm:
                tasks.setdefault(int(mm.group(1)), {})["pe"] = (float(mm.group(2)), int(mm.group(3)))
                continue
            mm = _EVAL.search(line)
            if mm:
                tasks.setdefault(int(mm.group(1)), {})["ev"] = (float(mm.group(2)), int(mm.group(3)))
                continue
            mm = _RELEASE.search(line)
            if mm:
                d = tasks.setdefault(int(mm.group(2)), {})
                d["release"] = t
                d["n_tokens"] = int(mm.group(3))
    return ev


def load_darwin(router_log, backend, journal, t_lo, t_hi, name, meta):
    """Jobs from the router's request log for one backend; parks and rates from that box's journal."""
    jobs = []
    rows = []
    with open(router_log) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("backend") != backend or "ms" not in d or d.get("ttft_ms") is None:
                continue
            if d.get("path") != "/v1/chat/completions" or d.get("class") == "probe":
                continue
            arr = d["ts_ms"] / 1000.0 - d["ms"] / 1000.0
            if arr < t_lo or arr >= t_hi:
                continue
            rows.append((arr, d))
    rows.sort(key=lambda r: r[0])
    if not rows:
        return None
    t0 = rows[0][0]
    for i, (arr, d) in enumerate(rows):
        pr = d.get("prompt_tokens") or 0
        ca = min(d.get("cached_tokens") or 0, pr)
        jobs.append(
            Job(
                jid=i,
                arrival=arr - t0,
                cls=1 if d.get("priority") == "batch" else 0,
                prompt=pr,
                cached=ca,
                restored=0,
                gen=d.get("completion_tokens") or 0,
                m_wait=(d.get("queue_ms") or 0) / 1000.0,
                m_ttft=d["ttft_ms"] / 1000.0,
                m_total=d["ms"] / 1000.0,
            )
        )
    chain_by_prefix(jobs)
    set_conv(jobs)
    ev = parse_journal(journal, t_lo, t_hi)
    span = max(j.arrival + j.m_total for j in jobs)
    tr = Trace(name=name, kind="darwin", meta=meta, jobs=jobs, t0_ms=int(t0 * 1000), span_s=span)
    tr.journal = ev
    for t, ntok, mib, ms in ev["restored"]:
        if ms > 0:
            tr.restore_samples.append((mib * 1048576.0, ms / 1000.0))
    # service samples: one per 2048-token prompt chunk (gap to the task's previous chunk) and one per 3 s decode
    # window; the concurrency is the number of other launched, unreleased tasks at that time
    spans = sorted((d["launch"], d["release"]) for d in ev["tasks"].values() if "launch" in d and "release" in d)
    prev = {}
    for t, task, ntok, prog in ev["chunks"]:
        p = prev.get(task)
        prev[task] = (t, ntok)
        if p is None or ntok <= p[1]:
            continue
        dt = t - p[0]
        if dt <= 0 or dt > 20.0:  # a park or a restore between the two chunks
            continue
        d = ev["tasks"].get(task, {})
        total = d.get("n_prompt") or (ntok / prog if prog > 0 else ntok)
        done = d.get("pe", (0, total))[1]
        depth = max(0, total - done) + ntok
        k = max(0, _active(spans, t) - 1)
        tr.pf_samples.append((k, depth, ntok - p[1], dt * 1000.0))
    for t, task, tps in ev["tg"]:
        if not 0.0 < tps < 200.0:  # tg_3s over a near-empty window
            continue
        k = max(1, _active(spans, t))
        tr.dec_samples.append((k, 0, 0, tps * 3.0, 3000.0))
    return tr


def _active(spans, t):
    n = 0
    for s, e in spans:
        if s > t:
            break
        if e > t:
            n += 1
    return n


def _mean_overlap(spans, a, b):
    if b <= a:
        return 1.0
    tot = 0.0
    for s, e in spans:
        if s >= b:
            break
        lo, hi = max(a, s), min(b, e)
        if hi > lo:
            tot += hi - lo
    return tot / (b - a)
