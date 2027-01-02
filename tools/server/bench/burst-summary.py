#!/usr/bin/env python3
"""One line per burst run: steps, generated tokens, decode tok/s, heap allocations (rt-trace "ma") per step, per
generated token and per finished turn, and compaction per minute from compact-sampler.py, over the load window
(the first rt-trace step to the last).
usage: burst-summary.py <run dir with rt.jsonl and compact.jsonl> <load.jsonl> [skip seconds]"""
import json, sys


def main():
    d, load = sys.argv[1], sys.argv[2]
    skip = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    recs = [json.loads(l) for l in open(f"{d}/rt.jsonl") if l.startswith('{"r":"s"')]
    recs = [r for r in recs if "ma" in r]
    t0 = recs[0]["w"] / 1000.0 + skip
    recs = [r for r in recs if r["w"] / 1000.0 >= t0]
    t1 = recs[-1]["w"] / 1000.0
    gen = sum(sum(s.get("e", 0) for s in r.get("s", []) if s.get("st") == "d") for r in recs)
    dec = [r for r in recs if r.get("np", 0) == 0]
    dec_gen = sum(sum(s.get("e", 0) for s in r.get("s", []) if s.get("st") == "d") for r in dec)
    dec_ms = sum(r["ms"] for r in dec)
    ma = sum(r["ma"] for r in recs)
    mb = sum(r["mb"] for r in recs)
    dma = sorted(r["ma"] for r in dec)
    turns = 0
    for l in open(load):
        try:
            j = json.loads(l)
        except ValueError:
            continue
        if j.get("pred_n"):
            turns += 1
    cs = [json.loads(l) for l in open(f"{d}/compact.jsonl")]
    cs = [c for c in cs if t0 <= c["t"] <= t1]
    mins = max((t1 - t0) / 60.0, 1e-9)
    stall = sum(c.get("d_compact_stall", 0) for c in cs)
    fail = sum(c.get("d_compact_fail", 0) for c in cs)
    psi = sum((c.get("psi_cg_us") or 0) for c in cs) / 1e3
    minflt = sum((c.get("minflt") or 0) for c in cs)
    out = {
        "run": d.rstrip("/").split("/")[-1], "window_s": round(t1 - t0), "steps": len(recs), "gen_tokens": gen,
        "turns_done": turns, "decode_tok_s": round(dec_gen / (dec_ms / 1000.0), 2) if dec_ms else None,
        "heap_allocs": ma, "heap_MiB": round(mb / 2**20), "allocs_per_step": round(ma / max(len(recs), 1)),
        "decode_step_allocs_p50": dma[len(dma) // 2] if dma else None, "allocs_per_gen_token": round(ma / max(gen, 1)),
        "compact_stall_per_min": round(stall / mins, 2), "compact_fail_per_min": round(fail / mins, 2),
        "server_psi_ms_per_min": round(psi / mins, 1), "server_minflt_per_min": round(minflt / mins),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
