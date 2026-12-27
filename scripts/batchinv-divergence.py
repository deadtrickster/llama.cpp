#!/usr/bin/env python3
"""Divergence of one greedy request under varying batch composition.

The same target prompt is sent repeatedly at temperature 0 while background requests of random prompt length,
output length and start offset run beside it, so the target's rows land in ubatches of different size and
company. Each target run is compared with a solo run of the same prompt (the reference):

  first_div  first output position whose token differs from the reference (none: all n_predict equal)
  drift      max |logprob difference| over the reference's top-5 tokens, at the positions before first_div
             (same context there, so this is the numerical noise alone)
  exact      every top-5 logprob of every position bit-identical to the reference

Stdlib only. Prints one JSON line per trial and a summary line; --out writes the whole result as JSON.
"""

import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.request


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def complete(args, prompt, n_predict: int, n_probs: int) -> dict:
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "n_probs": n_probs,
            "cache_prompt": False, "ignore_eos": True}
    return post(args.url, body, args.timeout)


def probs(resp: dict) -> list:
    out = []
    for p in resp["completion_probabilities"]:
        out.append((p["id"], {t["id"]: t["logprob"] for t in p["top_logprobs"]}))
    return out


def compare(ref: list, run: list) -> dict:
    first_div = None
    drift = 0.0
    exact = True
    set_changes = 0
    for i, ((rid, rtop), (sid, stop)) in enumerate(zip(ref, run)):
        if rid != sid:
            first_div = i
            exact = False
            break
        if rtop != stop:
            exact = False
        if set(rtop) != set(stop):
            set_changes += 1
        for tid, lp in rtop.items():
            if tid in stop:
                drift = max(drift, abs(lp - stop[tid]))
    if first_div is None and len(run) != len(ref):
        first_div = min(len(run), len(ref))
        exact = False
    return {"first_div": first_div, "drift": drift, "exact": exact, "top5_set_changes": set_changes}


def rand_prompt(rng: random.Random, n: int, vocab_lo: int, vocab_hi: int) -> list:
    return [rng.randrange(vocab_lo, vocab_hi) for _ in range(n)]


def trial(args, rng: random.Random, target) -> dict:
    n_bg = rng.randint(args.bg_min, args.bg_max)
    bg = []
    for _ in range(n_bg):
        bg.append({
            "prompt": rand_prompt(rng, rng.randint(args.bg_min_tokens, args.bg_max_tokens), args.vocab_lo, args.vocab_hi),
            "n_predict": rng.randint(4, args.bg_max_predict),
            "offset": rng.uniform(-args.bg_lead, args.bg_lag),
        })
    lead = max([0.0] + [-b["offset"] for b in bg])
    res = {}
    errors = []

    def go(key, prompt, n, n_probs, delay):
        time.sleep(delay)
        try:
            res[key] = complete(args, prompt, n, n_probs)
        except Exception as e:  # a failed background request is reported, a failed target fails the trial
            errors.append(f"{key}: {e}")

    th = [threading.Thread(target=go, args=("t", target, args.n_predict, 5, lead))]
    for i, b in enumerate(bg):
        th.append(threading.Thread(target=go, args=(f"b{i}", b["prompt"], b["n_predict"], 0, lead + b["offset"])))
    for t in th:
        t.start()
    for t in th:
        t.join()
    if "t" not in res:
        raise RuntimeError("target failed: " + "; ".join(errors))
    return {"n_bg": n_bg, "bg_tokens": [len(b["prompt"]) for b in bg], "errors": errors, "resp": res["t"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--arm", default="")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--solo", type=int, default=3, help="solo runs: the first is the reference, the rest an A/A")
    ap.add_argument("--n-predict", type=int, default=64)
    ap.add_argument("--prompt-file", help="target prompt as text (default: random token ids)")
    ap.add_argument("--target-tokens", type=int, default=300)
    ap.add_argument("--vocab-lo", type=int, default=0)
    ap.add_argument("--vocab-hi", type=int, default=128)
    ap.add_argument("--bg-min", type=int, default=1)
    ap.add_argument("--bg-max", type=int, default=3)
    ap.add_argument("--bg-min-tokens", type=int, default=8)
    ap.add_argument("--bg-max-tokens", type=int, default=600)
    ap.add_argument("--bg-max-predict", type=int, default=48)
    ap.add_argument("--bg-lead", type=float, default=0.3, help="background starts up to this many s before the target")
    ap.add_argument("--bg-lag", type=float, default=0.5, help="and up to this many s after it")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if args.prompt_file:
        with open(args.prompt_file) as f:
            target = f.read()
    else:
        target = rand_prompt(random.Random(args.seed + 1000), args.target_tokens, args.vocab_lo, args.vocab_hi)

    solo = [probs(complete(args, target, args.n_predict, 5)) for _ in range(max(1, args.solo))]
    ref = solo[0]
    aa = [compare(ref, s) for s in solo[1:]]
    print(json.dumps({"arm": args.arm, "solo_aa": aa}), flush=True)

    rows = []
    for i in range(args.trials):
        t = trial(args, rng, target)
        c = compare(ref, probs(t["resp"]))
        tm = t["resp"].get("timings", {})
        row = {"arm": args.arm, "trial": i, "n_bg": t["n_bg"], "bg_tokens": t["bg_tokens"], **c,
               "prompt_ms": tm.get("prompt_ms"), "predicted_ms": tm.get("predicted_ms"), "errors": t["errors"]}
        rows.append(row)
        print(json.dumps(row), flush=True)

    divs = [r["first_div"] for r in rows if r["first_div"] is not None]
    drifts = [r["drift"] for r in rows]
    summary = {
        "arm": args.arm,
        "trials": len(rows),
        "solo_aa_exact": all(a["exact"] for a in aa),
        "diverged": len(divs),
        "diverged_rate": len(divs) / len(rows) if rows else 0.0,
        "first_div_median": statistics.median(divs) if divs else None,
        "first_div_min": min(divs) if divs else None,
        "exact": sum(r["exact"] for r in rows),
        "drift_max": max(drifts) if drifts else 0.0,
        "drift_median": statistics.median(drifts) if drifts else 0.0,
        # above the reorder noise of a forward pass: a discrete choice (expert, indexer pick) went the other way
        "drift_gt_1e-4": sum(d > 1e-4 for d in drifts),
        "n_predict": args.n_predict,
    }
    print(json.dumps({"summary": summary}), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "solo_aa": aa, "rows": rows, "summary": summary}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
