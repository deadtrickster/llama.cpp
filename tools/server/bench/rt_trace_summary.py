#!/usr/bin/env python3
"""[rt-trace] summary of LLAMA_RT_TRACE files: per-class decode rate and ITL, sit-out reasons, plan reasons, step
time by (max depth, tokens), request lifecycle. --features writes one CSV row per step for policy training.

usage: rt_trace_summary.py <prefix-or-files...> [--features steps.csv] [--json]
A prefix expands to <prefix>.N.jsonl ... <prefix>.jsonl, oldest first.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

CLS = {0: "interactive", 1: "background"}
KIND = {0: "all", 1: "fast", 2: "full"}


def expand(args):
    files = []
    for a in args:
        if os.path.isfile(a):
            files.append(a)
            continue
        rot = glob.glob(glob.escape(a) + ".*.jsonl")
        rot = [f for f in rot if re.fullmatch(r"\d+", f[len(a) + 1:-len(".jsonl")])]
        rot.sort(key=lambda f: -int(f[len(a) + 1:-len(".jsonl")]))
        files += rot
        if os.path.isfile(a + ".jsonl"):
            files.append(a + ".jsonl")
    return files


def records(files):
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield {"r": "bad"}  # a torn last line after a crash


def pct(v, q):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def depth_bin(d):
    return 0 if d <= 0 else 1 << int(math.log2(d))


def depth_str(lo):
    return f"{lo // 1024}k" if lo >= 1024 else str(lo)


TOK_BINS = (1, 4, 16, 64, 256, 512, 2048, 1 << 30)


def tok_bin(n):
    return next(hi for hi in TOK_BINS if n <= hi)


FEATURES = ["host", "t_ns", "wall_ms", "step", "kind", "split", "why", "n", "np", "dmax", "n_live", "n_dec", "n_pre",
            "n_dec_i", "n_dec_b", "n_sat", "rows_dec", "rows_pre", "draft_p", "draft_a", "emit", "q_i", "q_b",
            "pool_free", "pool_held", "pool_size", "slow_share", "min_credit_i", "ub", "n_views", "dec_ms", "post_ms",
            "ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--features", help="write a per-step feature CSV here")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    a = ap.parse_args()

    files = expand(a.paths)
    if not files:
        sys.exit("no trace files")

    hdrs = []
    n_steps = n_bad = 0
    drops = 0
    kinds = Counter()
    whys = Counter()
    so = defaultdict(Counter)            # class -> reason -> count
    emit = Counter()                     # class -> tokens emitted while decoding
    busy_ms = Counter()                  # class -> step ms in which the class decoded
    last_emit = {}                       # (host, task) -> step end ns
    itl = defaultdict(list)              # class -> ms per token between emissions
    cells = defaultdict(list)            # (depth bin, token bin) -> decode ms of single-view steps
    draft = Counter()
    req = defaultdict(lambda: defaultdict(list))
    req_n = Counter()
    host = "?"
    t_first = t_last = None

    fw = None
    if a.features:
        fh = open(a.features, "w", newline="")
        fw = csv.writer(fh)
        fw.writerow(FEATURES)

    for r in records(files):
        kind = r.get("r")
        if kind == "hdr":
            hdrs.append(r)
            host = r.get("host", "?")
            continue
        if kind == "bad":
            n_bad += 1
            continue
        if kind == "rq":
            c = CLS.get(r["c"], str(r["c"]))
            if r["ev"] == "end":
                req_n[c] += 1
                if r["g"] > 0 and r["ttft"] >= 0:
                    req[c]["ttft"].append(r["ttft"])
                    req[c]["wait"].append(r["wait"])
                    if r["g"] > 1 and r["tps"] > 0:
                        req[c]["tps"].append(r["tps"])
                    req[c]["cached_frac"].append(r["ca"] / r["p"] if r["p"] else 0.0)
                    req[c]["restored"].append(r["rs"])
            continue
        if kind != "s":
            continue

        n_steps += 1
        drops = max(drops, r.get("dr", 0))
        kinds[KIND.get(r["k"], r["k"])] += 1
        whys[r["y"]] += 1
        t_end = r["t"] + int(r["ms"] * 1e6)
        t_first = r["t"] if t_first is None else t_first
        t_last = t_end

        decoding = set()
        for s in r["s"]:
            c = CLS.get(s["c"], str(s["c"]))
            if "so" in s:
                so[c][s["so"]] += 1
            if s["st"] == "d":
                decoding.add(c)
                emit[c] += s["e"]
                draft["proposed"] += s["dp"]
                draft["accepted"] += s["da"]
            if s["e"] > 0:
                k = (host, s["tk"])
                if k in last_emit and s["st"] == "d":
                    itl[c].append((t_end - last_emit[k]) / 1e6 / s["e"])
                last_emit[k] = t_end
        for c in decoding:
            busy_ms[c] += r["ms"]

        if len(r["v"]) == 1:
            cells[(depth_bin(r["dm"]), tok_bin(r["n"]))].append(r["v"][0]["dec"] + r["v"][0]["post"])

        if fw:
            ss = r["s"]
            dec = [s for s in ss if s["st"] == "d"]
            pre = [s for s in ss if s["st"] == "p"]
            cr = [s["cr"] for s in dec if s["c"] == 0]
            fw.writerow([
                host, r["t"], r["w"], r["i"], r["k"], r["sp"], r["y"], r["n"], r["np"], r["dm"], len(ss), len(dec),
                len(pre), sum(1 for s in dec if s["c"] == 0), sum(1 for s in dec if s["c"] == 1),
                sum(1 for s in ss if "so" in s), sum(s["n"] for s in dec), sum(s["n"] for s in pre),
                sum(s["dp"] for s in ss), sum(s["da"] for s in ss), sum(s["e"] for s in ss), r["q"][0], r["q"][1],
                r["pf"], r["ph"], r["ps"], r["sh"], min(cr) if cr else "", r["v"][0]["ub"] if r["v"] else "",
                len(r["v"]), round(sum(v["dec"] for v in r["v"]), 3), round(sum(v["post"] for v in r["v"]), 3),
                r["ms"],
            ])

    span_s = (t_last - t_first) / 1e9 if t_first is not None else 0.0
    out = {
        "files": len(files), "hosts": sorted({h.get("host", "?") for h in hdrs}),
        "models": sorted({h.get("model", "?") for h in hdrs}), "builds": sorted({h.get("build", "?") for h in hdrs}),
        "steps": n_steps, "span_s": round(span_s, 1), "steps_per_s": round(n_steps / span_s, 1) if span_s else 0,
        "dropped": drops, "torn_lines": n_bad, "kinds": dict(kinds), "plan_why": dict(whys),
        "draft": dict(draft), "classes": {}, "sit_out": {c: dict(v) for c, v in so.items()},
        "step_ms": {},
    }
    for c in sorted(set(emit) | set(itl) | set(req_n)):
        out["classes"][c] = {
            "tokens": emit[c],
            "decode_tps": round(emit[c] / (busy_ms[c] / 1e3), 1) if busy_ms[c] else 0.0,
            "itl_ms": {q: round(pct(itl[c], v), 3) for q, v in (("p50", .5), ("p90", .9), ("p95", .95), ("p99", .99))},
            "requests": req_n[c],
            "ttft_ms_p50": round(pct(req[c]["ttft"], .5), 1), "ttft_ms_p95": round(pct(req[c]["ttft"], .95), 1),
            "queue_wait_ms_p50": round(pct(req[c]["wait"], .5), 1),
            "req_tps_p50": round(pct(req[c]["tps"], .5), 1),
            "cached_frac_p50": round(pct(req[c]["cached_frac"], .5), 3),
            "restored_tokens": sum(req[c]["restored"]),
        }
    for (d, t), v in sorted(cells.items()):
        ts = f"<={t}" if t < TOK_BINS[-1] else f">{TOK_BINS[-2]}"
        out["step_ms"][f"depth {depth_str(d):>5} | tokens {ts:>6}"] = {"n": len(v), "p50": round(pct(v, .5), 3),
                                                            "p95": round(pct(v, .95), 3)}

    if a.json:
        print(json.dumps(out, indent=1))
        return

    print(f"{out['files']} file(s), hosts {out['hosts']}, models {out['models']}, builds {out['builds']}")
    print(f"{n_steps} steps over {out['span_s']} s ({out['steps_per_s']}/s), dropped {drops}, torn lines {n_bad}")
    print(f"step kinds {dict(kinds)}  plan reasons {dict(whys)}  draft {dict(draft)}")
    print("\nclass         tokens  dec t/s  itl p50   p90    p95    p99   reqs  ttft p50  p95   wait p50  req t/s  cached  restored")
    for c, v in out["classes"].items():
        i = v["itl_ms"]
        print(f"{c:<12} {v['tokens']:>7} {v['decode_tps']:>8} {i['p50']:>7} {i['p90']:>6} {i['p95']:>6} {i['p99']:>6} "
              f"{v['requests']:>5} {v['ttft_ms_p50']:>8} {v['ttft_ms_p95']:>6} {v['queue_wait_ms_p50']:>8} "
              f"{v['req_tps_p50']:>8} {v['cached_frac_p50']:>7} {v['restored_tokens']:>9}")
    print("\nsit-out reasons (sequence-steps)")
    for c, v in out["sit_out"].items():
        print(f"  {c:<12} " + "  ".join(f"{k} {n}" for k, n in sorted(v.items(), key=lambda kv: -kv[1])))
    print("\nstep ms (decode + post, single-view steps) by max depth and batch tokens")
    for k, v in out["step_ms"].items():
        print(f"  {k}  n {v['n']:>6}  p50 {v['p50']:>9}  p95 {v['p95']:>9}")


if __name__ == "__main__":
    main()
