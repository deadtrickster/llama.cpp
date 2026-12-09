#!/usr/bin/env python3
"""Prefill and decode throughput: 8k and 32k prompts, one request alone and three at once.

Reads the server's own timings (prompt_per_second / predicted_per_second) and the wall clock.
Usage: throughput.py --base URL --out FILE [--reps 2]
"""
import argparse
import json
import threading
import time

import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lib import make_tokens, post  # noqa: E402


def one(base, ntokens, n_predict, offset, out, key):
    ids = make_tokens(base, ntokens, offset=offset)
    t0 = time.time()
    r = post(base, "/completion", {"prompt": ids, "n_predict": n_predict, "temperature": 0.0,
                                   "top_k": 1, "cache_prompt": False, "ignore_eos": True,
                                   "stream": False, "timings_per_token": False}, timeout=3600)
    wall = time.time() - t0
    t = r.get("timings") or {}
    out[key] = {"prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
                "prefill_tps": t.get("prompt_per_second"),
                "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
                "decode_tps": t.get("predicted_per_second"),
                "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                "wall_s": round(wall, 2)}


def group(base, ntokens, n_predict, conc, rep):
    outs = [None] * conc
    ths = [threading.Thread(target=one, args=(base, ntokens, n_predict, 37 * (rep * conc + i) + i * 91,
                                              outs, i)) for i in range(conc)]
    t0 = time.time()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    wall = time.time() - t0
    return {"shape": "%dk_x%d" % (ntokens // 1024, conc), "ntokens": ntokens, "conc": conc,
            "rep": rep, "wall_s": round(wall, 2), "reqs": outs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--n-predict", type=int, default=128)
    a = ap.parse_args()
    res = []
    for ntokens, conc in [(8192, 1), (8192, 3), (32768, 1), (32768, 3)]:
        for rep in range(a.reps):
            g = group(a.base, ntokens, a.n_predict, conc, rep)
            res.append(g)
            tps = [r["prefill_tps"] for r in g["reqs"] if r and r.get("prefill_tps")]
            dtps = [r["decode_tps"] for r in g["reqs"] if r and r.get("decode_tps")]
            print("%-10s rep%d wall=%6.1fs prefill=%s decode=%s" % (
                g["shape"], rep, g["wall_s"],
                "/".join("%.0f" % x for x in tps), "/".join("%.1f" % x for x in dtps)), flush=True)
            json.dump(res, open(a.out, "w"), indent=0)
    print("THROUGHPUT_DONE %s" % a.out, flush=True)


main()
