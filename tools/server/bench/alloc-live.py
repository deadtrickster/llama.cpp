#!/usr/bin/env python3
"""Ranks what holds the process's memory, from alloc-live.c dumps (tools/server/bench/alloc-live.c).

usage: alloc-live.py [--top N] [--frames K] [--min-mib M] [--sites | --maps] <dump> [<dump>]

One dump: the heap's live bytes per allocation site, the live anonymous mappings per mmap site, and the
/proc/self/smaps totals. Two dumps (start, end): the same as deltas over the window, and the traffic in it.
A site's owner is the first stack frames in our own libraries past the library frames (std::, nlohmann,
minja, operator new); --frames prints that many of them, outermost first.
"""
import argparse
import collections
import re
import subprocess

LIBRARY = re.compile(
    r"^(void |bool |char\* |std::|__gnu_cxx::|nlohmann::|minja::|basic_string|operator new|operator delete|"
    r"__new_allocator|_Hashtable|_Rb_tree|vector<|_Sp_|_M_|ggml_aligned_malloc|ggml_new_|.*::_M_|__libc_|malloc$|"
    r"calloc$|realloc$|free$|mmap$|munmap$|posix_memalign$|memalign$|aligned_alloc$|cfree$|mmap_track|track_|"
    r"libllama_alloc_live)")


def parse_smaps(lines):
    """the mappings of a /proc/self/smaps text"""
    maps, cur = [], None
    head = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) ([0-9a-f]+) \S+ \d+\s*(.*)$")
    for line in lines:
        m = head.match(line)
        if m:
            cur = {"start": int(m.group(1), 16), "end": int(m.group(2), 16), "perm": m.group(3),
                   "off": int(m.group(4), 16), "name": m.group(5).strip(),
                   "size": int(m.group(2), 16) - int(m.group(1), 16), "rss": 0, "anon": 0, "flags": []}
            maps.append(cur)
        elif cur is None:
            continue
        elif line.startswith("Rss:"):
            cur["rss"] = int(line.split()[1]) * 1024
        elif line.startswith("Anonymous:"):
            cur["anon"] = int(line.split()[1]) * 1024
        elif line.startswith("VmFlags:"):
            cur["flags"] = line.split(":", 1)[1].split()
    return maps


def load(path):
    d = {"sites": {}, "maps": [], "mreg": [], "head": {}}
    in_maps, smap = False, []
    with open(path, errors="replace") as f:
        for line in f:
            if in_maps:
                smap.append(line)
                continue
            p = line.split()
            if not p:
                continue
            if p[0] == "MAPS":
                in_maps = True
            elif p[0] == "T":
                d["t"] = float(p[1])
            elif p[0] == "TOTAL":
                d["n"], d["b"] = int(p[1]), int(p[2])
            elif p[0] == "S":
                fi = p.index("F")
                d["sites"][p[1]] = dict(kind=p[2], n=int(p[3]), b=int(p[4]), live_n=int(p[5]), live=int(p[6]),
                                        live_max=int(p[7]), f=[int(x, 16) for x in p[fi + 1:]])
            elif p[0] == "M":
                d["mreg"].append(dict(a=int(p[1], 16), len=int(p[2], 16), prot=int(p[3], 16), flags=int(p[4], 16), site=p[5]))
            else:
                d["head"][p[0]] = p[1:]
    d["maps"] = parse_smaps(smap)
    return d


class Sym:
    """addresses to function names through the ELF they were mapped from"""

    def __init__(self, maps):
        self.maps = [m for m in maps if m["name"].startswith("/") and "x" in m["perm"]]
        self.loads = {}
        self.cache = {}

    def _loads(self, path):
        if path not in self.loads:
            segs = []
            try:
                out = subprocess.run(["readelf", "-lW", path], capture_output=True, text=True).stdout
                for l in out.splitlines():
                    q = l.split()
                    if q and q[0] == "LOAD":
                        segs.append((int(q[1], 16), int(q[2], 16), int(q[4], 16)))
            except OSError:
                pass
            self.loads[path] = segs
        return self.loads[path]

    def where(self, a):
        for m in self.maps:
            if m["start"] <= a < m["end"]:
                fo = a - m["start"] + m["off"]
                for so, sv, sz in self._loads(m["name"]):
                    if so <= fo < so + sz:
                        return m["name"], fo - so + sv
                return m["name"], fo
        return None, a

    def resolve(self, addrs):
        """a -> [function names], the physical frame first, then the inlined ones"""
        todo = collections.defaultdict(list)
        for a in addrs:
            if a in self.cache:
                continue
            path, va = self.where(a - 1)   # a return address: the byte before it is the call
            if path is None:
                self.cache[a] = ["?"]
            else:
                todo[path].append((a, va))
        for path, lst in todo.items():
            for i in range(0, len(lst), 500):
                chunk = lst[i:i + 500]
                out = subprocess.run(["addr2line", "-a", "-f", "-C", "-i", "-e", path] + [hex(v) for _, v in chunk],
                                     capture_output=True, text=True).stdout.splitlines()
                groups = []
                for line in out:
                    s = line.strip()
                    if re.match(r"^0x[0-9a-f]+$", s):
                        groups.append([])
                    elif groups:
                        groups[-1].append(line)
                for (a, _), g in zip(chunk, groups):
                    names = [g[j] for j in range(0, len(g) - 1, 2)]
                    self.cache[a] = list(reversed(names)) or ["?"]
                for a, _ in chunk[len(groups):]:
                    self.cache[a] = ["?"]
        return self.cache


def short(s, n=120):
    s = re.sub(r"std::__cxx11::", "", s)
    s = re.sub(r"\(.*$", "", s)
    s = re.sub(r"<[^<>]*(<[^<>]*>)*[^<>]*>", "<>", s)
    return s if len(s) <= n else s[:n] + "~"


def owner_chain(full, k):
    """the first k non-library names in a frame list (physical and inlined frames in stack order)"""
    chain = []
    for name in full:
        if len(chain) >= k:
            break
        if not LIBRARY.match(name):
            chain.append(name)
    return chain


def mib(b):
    return f"{b / 2**20:.1f} MiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--min-mib", type=float, default=0.05)
    ap.add_argument("--sites", action="store_true", help="only the heap sites")
    ap.add_argument("--maps", action="store_true", help="only the mappings")
    ap.add_argument("--group", action="store_true", help="heap sites by owner (the first two of our frames)")
    args = ap.parse_args()
    A = load(args.a)
    B = load(args.b) if args.b else None
    D = B or A
    dt = (D["t"] - A["t"]) if B else 0.0
    print(f"== {args.a}" + (f" -> {args.b}, {dt:.0f} s" if args.b else ""))

    def head_int(d, key, i):
        h = d["head"].get(key)
        return int(h[i]) if h else 0

    def mall(d):
        h = d["head"].get("MALLINFO", [])
        return dict(zip(h[::2], h[1::2]))

    ma, md = mall(A), mall(D)
    print(f"threads {head_int(A, 'THREADS', 0)}" + (f" -> {head_int(D, 'THREADS', 0)}" if B else "")
          + f" | heap calls {A['n']:,}" + (f" -> {D['n']:,} ({(D['n'] - A['n']):,} in the window, {mib(D['b'] - A['b'])})"
                                          if B else ""))
    for tag, d, m in ((("start", A, ma), ("end  ", D, md)) if B else (("now  ", A, ma),)):
        print(f"{tag}: heap in use {int(m.get('uordblks', 0)) / 2**20:.0f} MiB, free in the arenas {int(m.get('fordblks', 0)) / 2**20:.0f} MiB, "
              f"arena {int(m.get('arena', 0)) / 2**20:.0f} MiB, mmapped chunks {int(m.get('hblkhd', 0)) / 2**20:.0f} MiB | "
              f"tracked chunks {head_int(d, 'PTABLE', 3)}, missed {head_int(d, 'PTABLE', 9)}, sites {head_int(d, 'STABLE', 3)}")

    # ---- mappings
    if not args.sites:
        def maps_report(d, label):
            maps = d["maps"]
            anon = sum(m["anon"] for m in maps)
            ph, sh = d["head"].get("PTABLE"), d["head"].get("STABLE")
            pt, st = (int(ph[0], 16), int(sh[0], 16)) if ph and sh else (0, 0)
            pt_sz, st_sz = (int(ph[1]), int(sh[1])) if ph and sh else (0, 0)
            tracer = sum(m["rss"] for m in maps if (pt and pt <= m["start"] < pt + pt_sz) or (st and st <= m["start"] < st + st_sz))
            heap = sum(m["rss"] for m in maps if m["name"] == "[heap]")
            stacks = sum(m["rss"] for m in maps if m["name"].startswith("[stack"))
            print(f"{label}: anon Rss {anon / 2**30:.3f} GiB = [heap] {mib(heap)} + tracer tables {mib(tracer)} + "
                  f"stacks {mib(stacks)} + {len([m for m in maps if not m['name'] and m['anon'] > 0])} other anon mappings "
                  f"({mib(anon - heap - tracer - stacks)}) | file-backed Rss {mib(sum(m['rss'] - m['anon'] for m in maps))}")
            return anon, heap, tracer, stacks

        r0, r1 = maps_report(D, "smaps now"), None
        if B:
            r1 = maps_report(A, "smaps was")
            print(f"window: anon {(r0[0] - r1[0] - (r0[2] - r1[2])) / 2**20:+.0f} MiB (tracer tables taken out), "
                  f"[heap] {(r0[1] - r1[1]) / 2**20:+.0f} MiB, stacks {(r0[3] - r1[3]) / 2**20:+.0f} MiB")
        sym = Sym(D["maps"])
        covered = []
        mrows = []
        for r in D["mreg"]:
            rss = sum(m["rss"] for m in D["maps"] if m["start"] < r["a"] + r["len"] and m["end"] > r["a"])
            covered.append(r)
            mrows.append((rss, r, D["sites"].get(r["site"])))
        mrows.sort(key=lambda x: -x[0])
        allf = sorted({f for _, _, s in mrows if s for f in s["f"][:12]})
        names = sym.resolve(allf) if allf else {}
        print(f"live mmap regions the shim saw: {len(D['mreg'])}, {sum(r['len'] for _, r, _ in mrows) / 2**20:.0f} MiB mapped, "
              f"{sum(r for r, _, _ in mrows) / 2**20:.0f} MiB resident")
        for rss, r, s in mrows[:args.top]:
            if rss < args.min_mib * 2**20:
                break
            full = [n for f in (s["f"][:12] if s else []) for n in names.get(f, ["?"])]
            print(f"  {mib(rss):>12} of {r['len'] / 2**20:9.1f} MiB mapped, prot {r['prot']:#x} flags {r['flags']:#x}, "
                  f"at {r['a']:#x}: " + " <- ".join(short(c, 60) for c in owner_chain(full, args.frames)))
        unseen = sorted(((m["anon"], m) for m in D["maps"]), key=lambda x: -x[0])
        unseen = [(a, m) for a, m in unseen if a >= args.min_mib * 2**20 and not m["name"] and not m["name"].startswith("[stack")
                  and not any(r["a"] <= m["start"] < r["a"] + r["len"] for r in covered)]
        groups = collections.defaultdict(lambda: [0, 0])
        for a, m in unseen:
            g = groups[(m["size"], m["perm"], " ".join(m["flags"]))]
            g[0] += a
            g[1] += 1
        print(f"anon mappings the shim did not see (glibc arenas and chunks, thread stacks, the loader): {len(unseen)}")
        for (size, perm, flags), (a, n) in sorted(groups.items(), key=lambda x: -x[1][0])[:args.top]:
            print(f"  {mib(a):>12} in {n:3} mappings of {size / 2**20:8.2f} MiB {perm} {flags}")
        for a, m in unseen[:args.top]:
            print(f"  {mib(a):>12} of {m['size'] / 2**20:8.2f} MiB {m['perm']} at {m['start']:#x}")

    # ---- heap sites
    if not args.maps:
        sym = Sym(D["maps"])
        srows = []
        for h, s in D["sites"].items():
            if s["kind"] != "heap":
                continue
            a = A["sites"].get(h) if B else None
            live = s["live"] - (a["live"] if a else 0) if B else s["live"]
            dn = s["n"] - (a["n"] if a else 0) if B else s["n"]
            db = s["b"] - (a["b"] if a else 0) if B else s["b"]
            srows.append((live, dn, db, s))
        if B:
            srows.sort(key=lambda x: -abs(x[0]))
        else:
            srows.sort(key=lambda x: -x[0])
        tot = sum(s["live"] for s in D["sites"].values() if s["kind"] == "heap")
        tot0 = sum(s["live"] for s in A["sites"].values() if s["kind"] == "heap") if B else tot
        nch = sum(s["live_n"] for s in D["sites"].values() if s["kind"] == "heap")
        print(f"heap live at sites: {mib(tot)} now in {nch:,} chunks" + (f", was {mib(tot0)} ({(tot - tot0) / 2**20:+.1f} MiB)" if B else ""))
        allf = sorted({f for r in srows[:args.top * 2] for f in r[3]["f"][:14]})
        names = sym.resolve(allf)
        w = "window MiB" if B else "live MiB"
        rows = []
        for live, dn, db, s in srows[:args.top * 4]:
            if (B and abs(live) < args.min_mib * 2**20) or (not B and live < args.min_mib * 2**20):
                break
            full = [n for f in s["f"][:14] for n in names.get(f, ["?"])]
            rows.append((s["live"], live, db, dn if B else s["n"], s["live_n"], s["live_max"], owner_chain(full, args.frames), s["f"][:14]))
        if args.group:
            # one row per owner (the first two of our frames): many stacks allocate the same thing
            groups = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
            for live, dlive, db, dn, nch, mx, chain, _ in rows:
                g = groups[tuple(chain[:2])]
                g[0] += live
                g[1] += dlive
                g[2] += db
                g[3] += dn
                g[4] += nch
                g[5] = max(g[5], mx)
            print(f"{'now MiB':>10} {w:>10} {'traffic MiB':>11} {'calls':>10} {'chunks':>9} {'max chunk':>10}  owner")
            for chain, g in sorted(groups.items(), key=lambda kv: -abs(kv[1][1] if B else kv[1][0]))[:args.top]:
                print(f"{g[0] / 2**20:10.1f} {g[1] / 2**20:+10.1f} {g[2] / 2**20:11.1f} {g[3]:10,} {g[4]:9,} {g[5] / 1024:7.0f} KiB  " +
                      " <- ".join(short(c) for c in chain))
        else:
            print(f"{'now MiB':>10} {w:>10} {'traffic MiB':>11} {'calls':>10} {'chunks':>9} {'max chunk':>10}  owner")
            for live, dlive, db, dn, nch, mx, chain, _ in rows[:args.top]:
                print(f"{live / 2**20:10.1f} {(dlive / 2**20) if B else live / 2**20:10.1f} {db / 2**20:11.1f} "
                      f"{dn:10,} {nch:9,} {mx / 1024:7.0f} KiB  " + " <- ".join(short(c) for c in chain))


if __name__ == "__main__":
    main()
