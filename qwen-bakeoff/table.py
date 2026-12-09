#!/usr/bin/env python3
"""Print the cross-arm table the report uses, from results/summary-<tag>.json files.

Usage: table.py results [tag ...]
"""
import glob
import json
import os
import sys


def f(x, nd=1, dash="-"):
    return dash if x is None else ("%." + str(nd) + "f") % x


def main():
    d = sys.argv[1]
    found = sorted(glob.glob(os.path.join(d, "summary-*.json")) + glob.glob(os.path.join(d, "*", "summary-*.json")))
    tags = sys.argv[2:] or [os.path.basename(p)[8:-5] for p in found]
    rows = []
    for t in tags:
        p = os.path.join(d, "summary-%s.json" % t)
        if not os.path.exists(p):
            p = os.path.join(d, t, "summary-%s.json" % t)
        if not os.path.exists(p):
            print("(missing %s)" % p)
            continue
        rows.append(json.load(open(p)))
    print("| arm | quality | agent | reason tok mean/p90 | wall q mean/p90 | wall agent mean/p90 | never finished | agent ok/min | 8k prefill/decode | 32k prefill/decode |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in rows:
        q, a = s["quality"], s["agent"]
        rt, w, nf = s["reasoning_tokens"], s["wall_s"], s["never_finished"]
        th = s["throughput"]
        p8 = th.get("8k_x1", {})
        p32 = th.get("32k_x1", {})
        print("| %s | %d/%d (%s) | %d/%d (%s) | %s/%s | %s/%s | %s/%s | %d | %s | %s/%s | %s/%s |" % (
            s["tag"],
            q["correct"], q["n"], f(q["accuracy"], 2),
            a["ok"], a["n"], f(a["accuracy"], 2),
            f(rt["quality_mean"], 0), f(rt["quality_p90"], 0),
            f(w["quality_mean"]), f(w["quality_p90"]),
            f(w["agent_mean"]), f(w["agent_p90"]),
            nf["quality"] + nf["agent"],
            f(s["quality_per_minute"]["agent_tasks_ok_per_min"], 2),
            f(p8.get("prefill_tps"), 0), f(p8.get("decode_tps"), 1),
            f(p32.get("prefill_tps"), 0), f(p32.get("decode_tps"), 1)))


main()
