#!/usr/bin/env python3
"""Fold a separate run's agent results into an arm's agent file.

qwen4 ran all 18 agent tasks in one pass; the Qwen3.8 arms ran the easy 12, then the six hard ones
in a second short window. Same tasks, same settings - this makes the arm's file say so.

Usage: merge_agent.py results/<tag> [--out FILE]
"""
import json
import os
import sys


def main():
    d = sys.argv[1]
    tag = os.path.basename(os.path.normpath(d))
    base = os.path.join(d, "agent-%s.json" % tag)
    extra = os.path.join(d, "agent-hard-%s.json" % tag)
    recs = json.load(open(base)) if os.path.exists(base) else []
    if os.path.exists(extra):
        have = {r["id"] for r in recs}
        for r in json.load(open(extra)):
            if r["id"] not in have:
                recs.append(r)
        json.dump(recs, open(base, "w"), indent=0)
    ok = sum(1 for r in recs if r.get("grade", {}).get("ok") and r.get("finished"))
    print("%-12s agent %d/%d" % (tag, ok, len(recs)))


main()
