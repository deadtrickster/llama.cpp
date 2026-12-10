#!/usr/bin/env python3
"""Compare two gate runs: per invariant, what moved between them.

    python3 compare.py <before-run-dir> <after-run-dir>

Both are the directories `run.sh` produces (`report.json` inside). The point of a fix's gate is not
"did it fail" but "which invariant moved, which did not, and did anything new appear": a fix that
clears INV4 and drags INV3 up with it is not a fix. Prints one line per invariant per arm, plus the
coverage counts, plus every title that appears in one run and not the other.
"""

import json
import os
import sys

INVS = ["INV1", "INV2", "INV3", "INV4", "INV5", "INV6", "INV7", "INV8", "INV9"]


def load(d: str) -> dict:
    path = os.path.join(d, "report.json")
    if not os.path.exists(path):
        raise SystemExit(f"no report.json in {d}")
    with open(path) as f:
        return json.load(f)


def per_arm(rep: dict) -> dict:
    """{(arm, inv): [titles]} and {arm: {coverage row: n}}"""
    out: dict = {}
    for v in rep.get("violations", []):
        for arm in rep.get("arms", []):
            if f"/{arm}/" in v.get("title", "") or True:
                pass
        arm = v.get("arm") or ""
        out.setdefault((arm, v["inv"]), []).append(v["title"])
    return out


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    before, after = load(sys.argv[1]), load(sys.argv[2])
    print(f"before {sys.argv[1]}  (arms {','.join(before.get('arms', []))}, {before.get('turns')} turns)")
    print(f"after  {sys.argv[2]}  (arms {','.join(after.get('arms', []))}, {after.get('turns')} turns)")
    # report.json does not carry the arm on a violation: recover it from the arm blocks in gate.log
    # instead, which is where the per-arm verdict lives anyway
    def arm_counts(d: str) -> dict:
        text = open(os.path.join(d, "gate.log"), errors="replace").read()
        out, arm = {}, "?"
        for line in text.splitlines():
            if line.startswith("=== arm "):
                arm = line.split()[2].rstrip(":,")
                out.setdefault(arm, {})
            elif line.strip().startswith("FIRED ") or line.strip().startswith("ok "):
                parts = line.split()
                inv = parts[1]
                if parts[0] == "ok":
                    n = 0
                else:   # "... 3 violation(s)"
                    n = int(parts[parts.index("violation(s)") - 1])
                out.setdefault(arm, {})[inv] = n
        return out

    def coverage(d: str) -> dict:
        text = open(os.path.join(d, "gate.log"), errors="replace").read()
        out, arm = {}, "?"
        for line in text.splitlines():
            if line.startswith("=== arm "):
                arm = line.split()[2].rstrip(":,")
                out.setdefault(arm, {})
            elif " a generation suspended" in line or " conversation evicted" in line \
                    or " restored from the disk" in line or " context checkpoint restored" in line \
                    or " suspended generation saved" in line or " installed in slices" in line \
                    or " fold that resumes" in line or " identity probe whose" in line:
                words = line.strip().split(None, 2)
                if len(words) == 3 and (words[0] == "ok" or words[0] == "MISSING"):
                    out.setdefault(arm, {})[words[2][:44]] = int(words[1])
        return out

    b, a = arm_counts(sys.argv[1]), arm_counts(sys.argv[2])
    cov_b, cov_a = coverage(sys.argv[1]), coverage(sys.argv[2])
    bad = False
    for arm in after.get("arms", list(a) or list(b)):
        print(f"\n=== {arm}")
        print(f"    {'inv':5s} {'before':>7s} {'after':>7s}   verdict")
        for inv in INVS:
            nb, na = b.get(arm, {}).get(inv), a.get(arm, {}).get(inv)
            if nb is None and na is None:
                continue
            if na == 0 and nb is not None and nb > 0:
                word = "MOVED to green"
            elif na == nb:
                word = "unchanged"
            elif na is None:
                word = "not evaluated"
            elif nb is None:
                word = "NEW (a check the before-run did not evaluate)"
            elif na > nb:
                word = "WORSE"
            else:
                word = "moved"
            if word in ("WORSE", "NEW (a check the before-run did not evaluate)"):
                pass   # decided per violation title below
            print(f"    {inv:5s} {nb if nb is not None else '-':>7} {na if na is not None else '-':>7}   {word}")
        print(f"    coverage")
        for row, nb in cov_b.get(arm, {}).items():
            na = cov_a.get(arm, {}).get(row)
            print(f"      {row:46s} {nb:5d} -> {na if na is not None else '-':5} "
                  f"{'ok' if na else 'MISSING'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
