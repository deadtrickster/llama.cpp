#!/usr/bin/env python3
"""Aggregate one arm's results into summary.json + a markdown table row.

Usage: summarize.py --dir RESULTS_DIR --tag ARM_TAG [--json OUT]
Expects <dir>/quality-<tag>.json, quality-<tag>.graded.json, agent-<tag>.json, throughput-<tag>.json
(any of them may be missing; the summary says so rather than inventing a number).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lib import mean, pctl  # noqa: E402


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    q = load(os.path.join(a.dir, "quality-%s.json" % a.tag)) or []
    g = load(os.path.join(a.dir, "quality-%s.graded.json" % a.tag)) or []
    ag = load(os.path.join(a.dir, "agent-%s.json" % a.tag)) or []
    th = load(os.path.join(a.dir, "throughput-%s.json" % a.tag)) or []

    q_ok = sum(1 for x in g if x.get("correct"))
    q_fin = sum(1 for x in q if x.get("finished"))
    ag_ok = sum(1 for x in ag if x.get("grade", {}).get("ok") and x.get("finished"))
    ag_fin = sum(1 for x in ag if x.get("finished"))
    rt = [x.get("reasoning_tokens") for x in q if x.get("reasoning_tokens") is not None]
    q_wall = [x.get("wall_s") for x in q if x.get("wall_s")]
    ag_wall = [x.get("wall_s") for x in ag if x.get("wall_s")]
    ag_reason = [x.get("reasoning_tokens") for x in ag]

    shapes = {}
    for s in th:
        key = s["shape"]
        shapes.setdefault(key, []).append(s)
    tp = {}
    for key, reps in shapes.items():
        pre, dec, wall = [], [], []
        for r in reps:
            reqs = [x for x in r["reqs"] if x]
            pre += [x["prefill_tps"] for x in reqs if x.get("prefill_tps")]
            dec += [x["decode_tps"] for x in reqs if x.get("decode_tps")]
            wall.append(r["wall_s"])
        agg = None
        if key.endswith("x3"):
            # aggregate prefill throughput: tokens in / slowest request's prefill time
            tot = []
            for r in reps:
                reqs = [x for x in r["reqs"] if x]
                if reqs and all(x.get("prompt_ms") for x in reqs):
                    tot.append(3 * r["ntokens"] / (max(x["prompt_ms"] for x in reqs) / 1000.0))
            agg = mean(tot)
        tp[key] = {"prefill_tps": mean(pre), "decode_tps": mean(dec),
                   "prefill_tps_aggregate": agg, "wall_s": mean(wall)}

    # quality per minute of wall time: agent tasks answered correctly per minute of agent wall
    ag_min = sum(ag_wall) / 60.0 if ag_wall else None
    q_per_min = round(ag_ok / ag_min, 2) if ag_min else None
    qacc_per_min = round((q_ok / len(g) * 100) / (sum(q_wall) / 60.0), 1) if q_wall else None

    out = {
        "tag": a.tag,
        "quality": {"n": len(g), "correct": q_ok, "finished": q_fin,
                    "accuracy": round(q_ok / len(g), 3) if g else None},
        "agent": {"n": len(ag), "ok": ag_ok, "finished": ag_fin,
                  "accuracy": round(ag_ok / len(ag), 3) if ag else None,
                  "mean_turns": mean([x.get("turns") for x in ag]),
                  "mean_tool_calls": mean([x["grade"]["n_tool_calls"] for x in ag if x.get("grade")])},
        "reasoning_tokens": {"quality_mean": mean(rt), "quality_p90": pctl(rt, 90),
                             "agent_mean": mean(ag_reason)},
        "wall_s": {"quality_mean": mean(q_wall), "quality_p90": pctl(q_wall, 90),
                   "quality_total": round(sum(q_wall), 1) if q_wall else None,
                   "agent_mean": mean(ag_wall), "agent_p90": pctl(ag_wall, 90),
                   "agent_total": round(sum(ag_wall), 1) if ag_wall else None},
        "never_finished": {"quality": len(q) - q_fin, "agent": len(ag) - ag_fin},
        "throughput": tp,
        "quality_per_minute": {"agent_tasks_ok_per_min": q_per_min,
                               "quality_pct_per_min": qacc_per_min},
    }
    txt = json.dumps(out, indent=1)
    print(txt)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


main()
