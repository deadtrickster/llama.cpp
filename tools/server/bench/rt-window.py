#!/usr/bin/env python3
"""Steps, generated tokens, finished requests and heap allocations of the rt-trace step records between two
alloc-sites dumps (their T lines), so the site table can be given per step, per token and per request.
usage: rt-window.py <rt jsonl> <dump a> <dump b> [load.jsonl]"""
import json, sys


def t_of(path):
    for l in open(path):
        if l.startswith("T "):
            return float(l.split()[1])


def main():
    rt, a, b = sys.argv[1], t_of(sys.argv[2]), t_of(sys.argv[3])
    steps = dec_steps = toks = ma = mb = 0
    ma_dec = []
    for l in open(rt):
        if not l.startswith('{"r":"s"'):
            continue
        r = json.loads(l)
        w = r["w"] / 1000.0
        if not (a <= w < b):
            continue
        steps += 1
        e = sum(s.get("e", 0) for s in r.get("s", []) if s.get("st") == "d")
        toks += e
        if "ma" in r:
            ma += r["ma"]
            mb += r["mb"]
            if r.get("np", 0) == 0:
                dec_steps += 1
                ma_dec.append(r["ma"])
    reqs = 0
    if len(sys.argv) > 4:
        for l in open(sys.argv[4]):
            try:
                j = json.loads(l)
            except ValueError:
                continue
            if a <= j.get("t", 0) < b and j.get("pred_n"):
                reqs += 1
    ma_dec.sort()
    p50 = ma_dec[len(ma_dec) // 2] if ma_dec else 0
    print(json.dumps({"window_s": round(b - a, 1), "steps": steps, "decode_steps": dec_steps, "gen_tokens": toks,
                      "requests": reqs, "step_ma": ma, "step_mb": mb, "decode_step_ma_p50": p50}))


if __name__ == "__main__":
    main()
