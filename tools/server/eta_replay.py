#!/usr/bin/env python3
"""Replay the scheduler's time-to-first-token estimates from the eta dataset.

The server writes <slot-save-path>/eta-dataset/eta-YYYYMMDD.jsonl: an "est" record with every input an estimate
read, and an "act" record at the first token with what happened between arrival and seat.

  eta_replay.py FILES... --task N         one request, term by term
  eta_replay.py FILES... --req ID         the same, by the router's req_id
  eta_replay.py FILES... --worst K        the K worst misses (|err| > max(5 s, 25%)), each replayed
  eta_replay.py FILES... --table          error by feature bucket
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict

KIND = {1: "launch", 2: "launch as backfill", 3: "release", 4: "paused", 5: "resumed"}


def load(paths):
    est, act = {}, {}
    for p in paths:
        with open(p, errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("ev") == "est":
                    est[(r["build"], r["task"])] = r
                elif r.get("ev") == "act":
                    act[(r["build"], r["task"])] = r
    pairs = []
    for k, a in act.items():
        e = est.get(k)
        if e is not None:
            pairs.append((e, a))
    return pairs


def miss(e, a):
    est_ms = e["parts"]["total"] * 1000.0 if e["parts"]["known"] else None
    act_ms = a["ttft_ms"]
    if est_ms is None:
        return None
    return est_ms - act_ms


def replay(e, a):
    p = e["parts"]
    s = e["sched"]
    r = e["rates"]
    print(f"task {e['task']} req {e['req'] or '-'} build {e['build']}: prompt {e['n']}, saved {e['d']} at {e['src']}, "
          f"lane {e['lane']}, {s['waiting']} waiting, {s['running']} running, snapshot {s['age_ms']} ms old")
    err = miss(e, a)
    print(f"  ttft: estimated {p['total'] * 1000:.0f} ms, actual {a['ttft_ms']:.0f} ms"
          + (f", error {err:+.0f} ms" if err is not None else " (estimate not known)"))
    w_est, w_act = p["start"] * 1000, a["wait_ms"]
    f_est = (p["restore"] + p["prefill"] + p["fixed"]) * 1000
    print(f"  wait  : estimated {w_est:8.0f} ms (seat {p['seat'] * 1000:.0f}, cells {max(0, p['start'] - p['seat']) * 1000:.0f}"
          f"{', as a backfill' if p['backfill'] else ''}, {p['ahead']} ahead)   actual {w_act:8.0f} ms   error {w_est - w_act:+.0f}")
    print(f"  fill  : estimated {f_est:8.0f} ms (restore {p['restore'] * 1000:.0f}, prefill {p['prefill'] * 1000:.0f}, "
          f"fixed {p['fixed'] * 1000:.0f})   actual {a['fill_ms']:8.0f} ms (prompt {a['prompt_ms']:.0f} ms over "
          f"{a['prefilled']} tokens, restored {a['restored']}{' from a peer' if a['peer'] else ''})   error {f_est - a['fill_ms']:+.0f}")
    busy_rate = r["by_busy"][min(r["busy"], 4)] or r["prefill"]
    if a["prefilled"] >= 512 and a["prompt_ms"] > 0:
        print(f"  prefill rate: priced {busy_rate:.0f} t/s at {r['busy']} decoding, achieved "
              f"{a['prefilled'] / a['prompt_ms'] * 1000:.0f} t/s at {a['busy']} decoding")
    print(f"  pool at estimate: {s['seats']} seats ({s['seats_now']} free now), {s['cells_free']} cells free, "
          f"spare {s['spare_now']}, head at {s['head_s']:.1f} s needing {s['head_cells']}")
    # the holders: their predicted ends against the releases that happened
    released = {}
    for dt, task, kind, cells in a["events"]:
        if kind == 3 and task not in released:
            released[task] = dt
    print("  seats at estimate (predicted end -> actual release, from arrival):")
    for h in e["seats"]:
        rel = released.get(h["task"])
        got = f"{rel:.0f} ms" if rel is not None else "not before this request was seated"
        print(f"    task {h['task']}: {h['cells']} cells, {h['n_gen']} generated at {h['tps']:.1f} t/s, "
              f"{h['left']:.0f} tokens left predicted -> end {h['finish_s'] * 1000:.0f} ms; released {got}")
    ahead = [ev for ev in a["events"] if ev[2] in (1, 2, 4, 5)]
    line = {t[0]: t for t in s["line"]}
    if ahead:
        print("  between arrival and seat:")
        for dt, task, kind, cells in ahead:
            where = "in the line ahead" if task in line else "not in the line at the estimate"
            print(f"    +{dt:.0f} ms task {task} {KIND.get(kind, kind)} ({cells} tokens), {where}")
    # the verdict: the term that carries the miss, and the input behind it
    terms = {"wait": w_est - w_act, "fill": f_est - a["fill_ms"]}
    worst = max(terms, key=lambda k: abs(terms[k]))
    why = ""
    if worst == "wait":
        def off(h):
            return max(1000.0, 0.25 * h["finish_s"] * 1000)
        late = [h for h in e["seats"] if h["task"] in released and released[h["task"]] > h["finish_s"] * 1000 + off(h)]
        early = [h for h in e["seats"] if h["task"] in released and released[h["task"]] + off(h) < h["finish_s"] * 1000]
        jumped = [ev for ev in ahead if ev[2] in (1, 2) and ev[1] not in line]
        if late:
            why = f"{len(late)} holder(s) ran past their predicted end (turn-length model)"
        elif early:
            why = f"{len(early)} holder(s) ended before their predicted end (turn-length model)"
        if jumped:
            why += ("; " if why else "") + f"{len(jumped)} launch(es) not in the line took seats or cells (arrivals/backfill)"
        if any(ev[2] == 4 for ev in ahead):
            why += ("; " if why else "") + "a pause moved the schedule"
        if not why:
            why = "no holder or launch explains it: the queue model (FIFO, cells) itself"
    else:
        if a["prefilled"] >= 512 and a["prompt_ms"] > 0:
            why = "prefill rate (priced vs achieved above)"
        if e["d"] != a["cached"]:
            why += ("; " if why else "") + f"the saved depth: estimated {e['d']} at {e['src']}, the launch reused {a['cached']}"
        if not why:
            why = "restore or fixed cost"
    print(f"  => the {worst} term carries {terms[worst]:+.0f} ms of the error: {why}")
    print()


def table(pairs):
    rows = defaultdict(list)
    for e, a in pairs:
        err = miss(e, a)
        if err is None:
            continue
        n = e["n"]
        band = "<8k" if n < 8192 else "<64k" if n < 65536 else "<160k" if n < 163840 else ">=160k"
        rows[("depth", band)].append((err, a["ttft_ms"]))
        rows[("busy", str(min(e["rates"]["busy"], 4)))].append((err, a["ttft_ms"]))
        rows[("waiting", str(min(e["sched"]["waiting"], 5)))].append((err, a["ttft_ms"]))
        rows[("src", e["src"])].append((err, a["ttft_ms"]))
        rows[("backfill", str(e["parts"]["backfill"]))].append((err, a["ttft_ms"]))
    print(f"{'feature':<10}{'bucket':<10}{'n':>6}{'med|err| s':>12}{'p90|err| s':>12}{'med err s':>11}{'med act s':>11}")
    for (feat, b), v in sorted(rows.items()):
        errs = sorted(abs(x) / 1000 for x, _ in v)
        signed = [x / 1000 for x, _ in v]
        acts = [y / 1000 for _, y in v]
        p90 = errs[min(len(errs) - 1, int(0.9 * (len(errs) - 1) + 0.5))]
        print(f"{feat:<10}{b:<10}{len(v):>6}{statistics.median(errs):>12.2f}{p90:>12.2f}"
              f"{statistics.median(signed):>11.2f}{statistics.median(acts):>11.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--task", type=int)
    ap.add_argument("--req")
    ap.add_argument("--worst", type=int)
    ap.add_argument("--table", action="store_true")
    o = ap.parse_args()
    pairs = load(o.files)
    if o.table:
        table(pairs)
    if o.task is not None or o.req:
        for e, a in pairs:
            if (o.task is not None and e["task"] == o.task) or (o.req and e["req"] == o.req):
                replay(e, a)
    if o.worst:
        bad = []
        for e, a in pairs:
            err = miss(e, a)
            if err is not None and abs(err) > max(5000, 0.25 * a["ttft_ms"]):
                bad.append((abs(err), e, a))
        bad.sort(key=lambda x: -x[0])
        for _, e, a in bad[:o.worst]:
            replay(e, a)
    if not pairs:
        print("no request has both records", file=sys.stderr)


if __name__ == "__main__":
    main()
