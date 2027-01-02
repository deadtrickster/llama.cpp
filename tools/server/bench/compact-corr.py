#!/usr/bin/env python3
"""Joins compact-sampler.py seconds with the alloc-sites event log: per second, compaction stalls and the server's
memory PSI beside the large allocations, mmap family calls and KFD ioctls made in that second. Prints totals per
minute and the seconds with stalls, with what the server did in them and the second before.
usage: compact-corr.py <compact.jsonl> [<as.ev>] [--from T] [--to T]"""
import argparse, collections, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cj")
    ap.add_argument("ev", nargs="?")
    ap.add_argument("--from", dest="t0", type=float, default=0)
    ap.add_argument("--to", dest="t1", type=float, default=1e18)
    ap.add_argument("--show", type=int, default=25)
    a = ap.parse_args()
    secs = [json.loads(l) for l in open(a.cj)]
    secs = [s for s in secs if a.t0 <= s["t"] < a.t1]
    ev = collections.defaultdict(collections.Counter)
    evb = collections.defaultdict(collections.Counter)
    if a.ev:
        for l in open(a.ev, errors="replace"):
            p = l.split()
            if len(p) < 4:
                continue
            try:
                t = int(float(p[0]))
            except ValueError:
                continue
            ev[t][p[2]] += 1
            evb[t][p[2]] += int(p[3])
    if not secs:
        print("no seconds")
        return
    dur = secs[-1]["t"] - secs[0]["t"] + 1
    tot = collections.Counter()
    for s in secs:
        for k, v in s.items():
            if k.startswith("d_") or k in ("psi_cg_us", "psi_box_us", "rd_bytes", "rchar", "wr_bytes"):
                tot[k] += v or 0
    m = dur / 60
    print(f"{len(secs)} s sampled; per minute: compact_stall {tot['d_compact_stall'] / m:.1f}, compact_fail "
          f"{tot['d_compact_fail'] / m:.1f}, compact_success {tot['d_compact_success'] / m:.1f}, allocstall "
          f"{(tot['d_allocstall_normal'] + tot['d_allocstall_movable']) / m:.1f}, pgscan_direct {tot['d_pgscan_direct'] / m:.0f}, "
          f"pgfault {tot['d_pgfault'] / m:.0f}, pgmajfault {tot['d_pgmajfault'] / m:.0f}, migrated {tot['d_pgmigrate_success'] / m:.0f}, "
          f"server memory PSI {tot['psi_cg_us'] / 1e3 / m:.0f} ms, box {tot['psi_box_us'] / 1e3 / m:.0f} ms, server read "
          f"{tot['rd_bytes'] / 2**20 / m:.0f} MiB")
    evt = collections.Counter()
    for s in secs:
        evt.update(ev.get(int(s["t"]), {}))
        evt.update(ev.get(int(s["t"]) - 1, {}) if False else {})
    if a.ev:
        print("events per minute: " + ", ".join(f"{k} {v / m:.1f}" for k, v in sorted(evt.items())))
    stall = [s for s in secs if s.get("d_compact_stall", 0) > 0 or (s.get("psi_cg_us") or 0) > 50000]
    with_ev = collections.Counter()
    for s in stall:
        t = int(s["t"])
        for k in set(ev.get(t, {})) | set(ev.get(t - 1, {})):
            with_ev[k] += 1
    print(f"{len(stall)} seconds with stalls or server PSI > 50 ms; events in them or the second before: "
          + ", ".join(f"{k} in {v}" for k, v in with_ev.most_common()))
    for s in sorted(stall, key=lambda s: -(s.get("d_compact_stall", 0)))[:a.show]:
        t = int(s["t"])
        e = collections.Counter(ev.get(t, {})) + collections.Counter(ev.get(t - 1, {}))
        print(f"{s['t']:.0f} stall {s.get('d_compact_stall')} fail {s.get('d_compact_fail')} psi_cg {(s.get('psi_cg_us') or 0) / 1e3:.0f} ms "
              f"pgfault {s.get('d_pgfault')} free {s.get('nr_free_pages', 0) * 4 // 1024} MiB thr {s.get('thr_sys')[:3]} | "
              + " ".join(f"{k}:{v}" for k, v in e.items()))


if __name__ == "__main__":
    main()
