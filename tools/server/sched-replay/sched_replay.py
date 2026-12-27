#!/usr/bin/env python3
"""Replay today's DeepSeek and darwin traces under three scheduling policies; calibrate legacy first.

  sched_replay.py make-report [--only NAME] [--seeds N]   calibration errors and the policy table (markdown)
  sched_replay.py rates NAME                              the rate table a trace was fitted to
  sched_replay.py fetch-darwin                            copy today's darwin journals (read-only) to data-local/
"""

import argparse
import math
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rates as rates_mod  # noqa: E402
import traces  # noqa: E402
from rates import pct  # noqa: E402
from sim import Box, Sim  # noqa: E402

RT = "/data/rt-trace/deepseek41-lab2x1%s.jsonl"
ROUTER = os.path.expanduser("~/.config/llama-router/requests.jsonl")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SCHED_REPLAY_DATA", os.path.join(HERE, "data-local"))
TOL = 0.20

# today's DeepSeek builds: rt-trace files and whether --seat-priority was on (deepseek41.service drop-ins)
DS = [
    ("ds-533d", [".7", ".6", ".5"], False),
    ("ds-e0ad", [".3"], False),
    ("ds-6039", [".2"], True),
    ("ds-6a2e", [".1"], True),
    ("ds-8d9f", [""], True),
]

# darwin windows between restarts (router backend, journal host, local time +01:00); [hol] in 77490b80ae
DARWIN = [
    ("lu3-1442", "192.168.1.82", "lubuntu3", "2026-12-27T14:42:44", "2026-12-27T17:54:09"),
    ("lu3-1910", "192.168.1.82", "lubuntu3", "2026-12-27T19:10:21", "2026-12-27T21:20:19"),
    ("lu1-1821", "192.168.1.76", "lubuntu1", "2026-12-27T18:21:43", "2026-12-27T21:29:19"),
]

POLICIES = ["legacy", "easy", "easy+cost"]


def _ts(s):
    return datetime.fromisoformat(s + "+01:00").timestamp()


_LOADED = {}


def load(name):
    if name not in _LOADED:
        _LOADED[name] = _load(name)
    return _LOADED[name]


def _load(name):
    for n, files, prio in DS:
        if n == name:
            tr = traces.load_ds([RT % f for f in files], n)
            box = Box("ds", seats=tr.meta.get("seats", 4), pool_cells=None, slot_cells=tr.meta.get("ctx_seat"),
                      bpt=traces.DS_BYTES_PER_TOKEN, seat_prio=prio, dt=0.05,
                      chunk=tr.meta.get("prefill_chunk", 4096), prefill_short=tr.meta.get("prefill_short", 0))
            return tr, box
    for n, ip, host, a, b in DARWIN:
        if n == name:
            tr = traces.load_darwin(ROUTER, "http://%s:18091" % ip, os.path.join(DATA, host + ".journal"), _ts(a),
                                    _ts(b), n, {})
            ev = tr.journal
            rw = ev["rwait"]
            # bytes a restore reads per token, from "[pool] restore after waiting": rows and checkpoint states
            bpt = (sum(r[3] for r in rw) * 1048576.0 / max(1, sum(r[2] for r in rw))) if rw else 34000.0
            wear = ev["wear"]
            write_bps = (wear[-1][1] - wear[0][1]) * 1048576.0 / max(1.0, wear[-1][0] - wear[0][0]) if len(wear) > 1 else 0
            turns = sum(1 for d in ev["tasks"].values() if "release" in d)
            write_bytes = (wear[-1][1] - wear[0][1]) * 1048576.0 / max(1, turns) if len(wear) > 1 else 0
            box = Box("darwin", seats=4, pool_cells=528384, slot_cells=262144, bpt=bpt, hol=True,
                      resume_after_s=30.0, dt=0.25, write_bps=write_bps, write_bytes_turn=write_bytes)
            return tr, box
    raise SystemExit("unknown trace " + name)


def measured(tr):
    out = {}
    for c, name in ((0, "int"), (1, "bat")):
        t = [j.m_ttft for j in tr.jobs if j.cls == c and j.m_ttft >= 0]
        w = [j.m_wait for j in tr.jobs if j.cls == c and j.m_wait >= 0]
        out[name + "_n"] = len(t)
        out[name + "_ttft_p50"] = pct(t, 50)
        out[name + "_ttft_p90"] = pct(t, 90)
        out[name + "_ttft_p99"] = pct(t, 99)
        out[name + "_wait_max"] = max(w) if w else float("nan")
    # tokens per second while at least one request is in service: service = [arrival + wait, arrival + total]
    iv = sorted((j.arrival + max(0.0, j.m_wait), j.arrival + j.m_total) for j in tr.jobs)
    busy, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    out["tok_s_busy"] = sum(max(1, j.prompt - j.cached) + j.gen for j in tr.jobs) / max(1e-9, busy)
    if tr.kind == "darwin":
        h = tr.span_s / 3600.0
        out["parks_h"] = len(tr.journal["park"]) / h
        out["susp_h"] = len(tr.journal["suspend"]) / h
    return out


_BASE = {}


def base_rates(kind):
    """rates fitted on every trace of today on the same box kind: the fallback for thin buckets"""
    if kind not in _BASE:
        b = rates_mod.Rates()
        names = [n for n, _, _ in DS] if kind == "ds" else [n for n, *_ in DARWIN]
        for n in names:
            b.fit(load(n)[0])
        _BASE[kind] = b
    return _BASE[kind]


def run(tr, box, policy, seeds):
    rs = []
    for seed in range(1, seeds + 1):
        r = rates_mod.Rates(seed, base=base_rates(tr.kind)).fit(tr)
        rs.append(Sim(tr, r, box, policy, seed).run())
    keys = [k for k in rs[0] if isinstance(rs[0][k], (int, float)) and not isinstance(rs[0][k], bool)]
    out = {k: _mean([x[k] for x in rs]) for k in keys}
    out["complete"] = all(x["complete"] for x in rs)
    out["policy"] = policy
    return out


def _mean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def calib_metrics(tr):
    m = ["tok_s_busy"]
    for name in ("int", "bat"):
        if sum(1 for j in tr.jobs if j.cls == (0 if name == "int" else 1)) >= 20:
            m += [name + "_ttft_p50", name + "_ttft_p90"]
    if tr.kind == "darwin":
        m += ["parks_h"]
    return m


def fmt(x):
    if isinstance(x, float):
        if math.isnan(x):
            return "-"
        if abs(x) >= 100:
            return "%.0f" % x
        return "%.1f" % x
    return str(x)


def make_report(names, seeds):
    calib_rows = []
    table = []
    for name in names:
        tr, box = load(name)
        meas = measured(tr)
        res = {p: run(tr, box, p, seeds) for p in POLICIES}
        errs = {}
        for k in calib_metrics(tr):
            mv, sv = meas[k], res["legacy"][k]
            errs[k] = (sv - mv) / mv if mv else float("nan")
        gate = all(abs(e) <= TOL for e in errs.values() if not math.isnan(e))
        calib_rows.append((name, len(tr.jobs), round(tr.span_s / 3600, 2), meas, res["legacy"], errs, gate))
        for p in POLICIES:
            r = res[p]
            table.append((name, p, gate, r))
        table.append((name, "measured", None, meas))
    print("## Calibration: legacy replay against the measured trace (gate: every metric within %d%%)\n" % (TOL * 100))
    print("| trace | jobs | hours | metric | measured | legacy sim | error | gate |")
    print("|---|---|---|---|---|---|---|---|")
    for name, nj, h, meas, leg, errs, gate in calib_rows:
        first = True
        for k, e in errs.items():
            print("| %s | %s | %s | %s | %s | %s | %+.0f%% | %s |" % (
                name if first else "", nj if first else "", h if first else "", k, fmt(meas[k]), fmt(leg[k]),
                100 * e, ("PASS" if gate else "FAIL") if first else ""))
            first = False
    print("\n## Policies (TTFT s; idle seat-s = empty seats while work waited)\n")
    cols = ["int_ttft_p50", "int_ttft_p99", "bat_ttft_p50", "bat_ttft_p99", "tok_s_busy", "idle_seat_s", "parks_h",
            "susp_h", "overruns", "bat_wait_max", "bat_wait_over_aging", "deadlocks"]
    print("| trace | policy | counts | " + " | ".join(cols) + " |")
    print("|---|---|---|" + "---|" * len(cols))
    for name, p, gate, r in table:
        counts = "" if gate is None else ("yes" if gate else "no (gate failed)")
        print("| %s | %s | %s | %s |" % (name, p, counts, " | ".join(fmt(r.get(c, float("nan"))) for c in cols)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mr = sub.add_parser("make-report")
    mr.add_argument("--only", action="append")
    mr.add_argument("--seeds", type=int, default=3)
    rt = sub.add_parser("rates")
    rt.add_argument("name")
    sub.add_parser("fetch-darwin")
    a = ap.parse_args()
    if a.cmd == "fetch-darwin":
        import subprocess

        os.makedirs(DATA, exist_ok=True)
        for host in sorted({h for _, _, h, _, _ in DARWIN}):
            with open(os.path.join(DATA, host + ".journal"), "wb") as f:
                subprocess.run(["ssh", host, "journalctl --user -u darwin-fork --since 2026-12-27 --no-pager "
                                "-o short-iso-precise"], stdout=f, check=True)
        return
    if a.cmd == "make-report":
        names = a.only or [n for n, _, _ in DS] + [n for n, *_ in DARWIN]
        make_report(names, a.seeds)
    else:
        tr, _ = load(a.name)
        for row in rates_mod.Rates().fit(tr).table():
            print(*row)


if __name__ == "__main__":
    main()
