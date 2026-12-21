#!/usr/bin/env python3
# lu3-summary.py <results dir>: per arm, the median prompt and decode tok/s of each client.py request over the
# runs, and whether the greedy texts (exact_*, no nonce) match arm A's.
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

d = sys.argv[1]
pp = defaultdict(list)
tg = defaultdict(list)
text = defaultdict(set)
for f in sorted(glob.glob(os.path.join(d, "res-*.json"))):
    arm, mode = os.path.basename(f)[4:-5].split("-")[:2]
    rows = json.load(open(f))
    if isinstance(rows, dict):
        rows = rows.get("results", [])
    seen = defaultdict(int)
    for r in rows:
        lab = r["label"]
        seen[lab] += 1
        key = (arm, mode, f"{lab}#{seen[lab]}")
        t = r.get("timings", {})
        if t.get("prompt_per_second"):
            pp[key].append(t["prompt_per_second"])
        if r.get("n_pred", 0) and r["n_pred"] > 8 and t.get("predicted_per_second"):
            tg[key].append(t["predicted_per_second"])
        if lab.startswith("exact"):
            text[(arm, lab)].add(r["text"])

arms = sorted({k[0] for k in pp})
for mode in ("pp", "decode"):
    labels = sorted({k[2] for k in pp if k[1] == mode}, key=lambda s: (s.split("#")[0], s))
    print(f"\n{mode}: prompt tok/s, median over runs (n)")
    print("request".ljust(16) + "".join(a.rjust(14) for a in arms))
    for lab in labels:
        cells = []
        for a in arms:
            v = pp.get((a, mode, lab), [])
            cells.append(f"{statistics.median(v):8.0f} ({len(v)})" if v else "-")
        print(lab.ljust(16) + "".join(c.rjust(14) for c in cells))
    tl = sorted({k[2] for k in tg if k[1] == mode})
    if tl:
        print(f"{mode}: decode tok/s, median over runs (n)")
        for lab in tl:
            cells = []
            for a in arms:
                v = tg.get((a, mode, lab), [])
                cells.append(f"{statistics.median(v):8.1f} ({len(v)})" if v else "-")
            print(lab.ljust(16) + "".join(c.rjust(14) for c in cells))
print("\ngreedy texts (exact_*): distinct texts per arm, and equal to A")
for (arm, lab), ts in sorted(text.items()):
    same = ts == text.get(("A", lab), set())
    print(f"{arm} {lab}: {len(ts)} distinct, {'same as A' if same else 'DIFFERS from A'}")
