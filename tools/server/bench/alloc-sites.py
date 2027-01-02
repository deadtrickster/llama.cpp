#!/usr/bin/env python3
"""Ranks the allocation sites of alloc-sites.c dumps over a window.
usage: alloc-sites.py <dump at window start> <dump at window end> [--steps N] [--tokens N] [--requests N] [--top N]
Per site: calls and bytes in the window (small calls are sampled one in AS_SAMPLE and scaled), the size classes,
and the stack with the first frame in our own libraries as the owner."""
import argparse, collections, os, re, subprocess

OURS = re.compile(r"(llama-server|libllama|libggml|libmtmd|libllama-server-impl|libllama-common)")
# library code inlined into our objects: the owner is the first frame past it
LIBRARY = re.compile(r"^[^:]+:(void |bool |char\* |)(std::|__gnu_cxx::|nlohmann::|minja::|basic_string|operator new|"
                     r"__new_allocator|_Hashtable|_Rb_tree|vector<|_Sp_|_M_|ggml_aligned_malloc|ggml_new_|.*::_M_)")


def load(path):
    d = {"sites": {}, "maps": [], "kind": {}, "cls": {}}
    in_maps = False
    for line in open(path, errors="replace"):
        if in_maps:
            m = re.match(r"([0-9a-f]+)-([0-9a-f]+) (\S+) ([0-9a-f]+) \S+ \d+\s*(.*)", line)
            if m and m.group(5).startswith("/"):
                d["maps"].append((int(m.group(1), 16), int(m.group(2), 16), int(m.group(4), 16), m.group(5)))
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
        elif p[0] == "KIND":
            d["kind"][p[1]] = (int(p[2]), int(p[3]))
        elif p[0] == "CLS":
            d["cls"][int(p[1])] = (int(p[2]), int(p[3]))
        elif p[0] == "S":
            ci, fi = p.index("C"), p.index("F")
            cls = {int(a): int(b) for a, b in (x.split(":") for x in p[ci + 1:fi])}
            d["sites"][p[1]] = dict(kind=p[2], n=int(p[3]), b=int(p[4]), ns=int(p[5]), aux=int(p[6], 16), cls=cls,
                                    f=[int(x, 16) for x in p[fi + 1:]])
    return d


class Sym:
    def __init__(self, maps):
        self.maps = maps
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
        for lo, hi, off, path in self.maps:
            if lo <= a < hi:
                fo = a - lo + off
                for so, sv, sz in self._loads(path):
                    if so <= fo < so + sz:
                        return path, fo - so + sv
                return path, fo
        return None, a

    def resolve(self, addrs):
        todo = collections.defaultdict(list)
        for a in addrs:
            if a in self.cache:
                continue
            path, va = self.where(a - 1)
            if path is None:
                self.cache[a] = "?"
            else:
                todo[path].append((a, va))
        for path, lst in todo.items():
            out = subprocess.run(["addr2line", "-f", "-C", "-e", path] + [hex(v) for _, v in lst],
                                 capture_output=True, text=True).stdout.splitlines()
            base = os.path.basename(path)
            for i, (a, _) in enumerate(lst):
                fn = out[2 * i] if 2 * i < len(out) else "?"
                self.cache[a] = f"{base}:{fn}"
        return [self.cache[a] for a in addrs]


def short(s, n=110):
    s = re.sub(r"std::__cxx11::", "", s)
    s = re.sub(r"<[^<>]*(<[^<>]*>)*[^<>]*>", "<>", s)
    return s if len(s) <= n else s[:n] + "~"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--steps", type=float, default=0)
    ap.add_argument("--tokens", type=float, default=0)
    ap.add_argument("--requests", type=float, default=0)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--kind", default="")
    ap.add_argument("--skip", type=int, default=0, help="frames to skip when printing a stack")
    ap.add_argument("--grep", default="", help="only owners matching this")
    ap.add_argument("--bytes", action="store_true", help="rank by bytes, not calls")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    dt = B["t"] - A["t"]
    sym = Sym(B["maps"])
    n, b = B["n"] - A["n"], B["b"] - A["b"]
    print(f"window {dt:.0f} s: {n} heap allocations, {b / 2**20:.1f} MiB, {n / dt:.0f}/s")
    per = []
    if args.steps:
        per.append(("step", args.steps))
    if args.tokens:
        per.append(("token", args.tokens))
    if args.requests:
        per.append(("request", args.requests))
    for name, v in per:
        print(f"  per {name}: {n / v:.1f} allocations, {b / v / 1024:.1f} KiB")
    print("kinds (window): " + ", ".join(
        f"{k} {B['kind'][k][0] - A['kind'].get(k, (0, 0))[0]} ({(B['kind'][k][1] - A['kind'].get(k, (0, 0))[1]) / 2**20:.1f} MiB)"
        for k in B["kind"]))
    print("size classes (window, 2^(c-1) <= size < 2^c): " + ", ".join(
        f"{c}:{B['cls'][c][0] - A['cls'].get(c, (0, 0))[0]}" for c in sorted(B["cls"]) if B["cls"][c][0] - A["cls"].get(c, (0, 0))[0]))
    rows = []
    for h, s in B["sites"].items():
        a = A["sites"].get(h)
        dn = s["n"] - (a["n"] if a else 0)
        db = s["b"] - (a["b"] if a else 0)
        if dn <= 0:
            continue
        if args.kind and s["kind"] != args.kind:
            continue
        cls = {c: v - (a["cls"].get(c, 0) if a else 0) for c, v in s["cls"].items()}
        rows.append((s["kind"], dn, db, cls, s, h))
    allf = sorted({f for r in rows for f in r[4]["f"][:24]})
    names = dict(zip(allf, sym.resolve(allf)))
    # group by the owner frame: the first frame in our libraries, else the first frame outside libc
    groups = collections.defaultdict(lambda: [0, 0, collections.Counter(), []])
    for kind, dn, db, cls, s, h in rows:
        fr = [names.get(f, "?") for f in s["f"][:24]]
        owner = next((x for x in fr if OURS.match(x) and not LIBRARY.match(x)), None)
        if owner is None:
            owner = next((x for x in fr if not x.startswith(("libc.so", "libstdc++", "libgcc", "?"))), fr[0] if fr else "?")
        g = groups[(kind, owner)]
        g[0] += dn
        g[1] += db
        g[2].update(cls)
        g[3].append((dn, fr, s["aux"]))
    order = ["kfd_alloc", "kfd_free", "kfd_other", "mmap", "munmap", "mremap", "madvise", "malloc_big", "free_big", "malloc_small"]
    for kind in order:
        gs = sorted(((k[1], v) for k, v in groups.items() if k[0] == kind), key=lambda x: -x[1][1 if args.bytes else 0])
        if not gs:
            continue
        tot = sum(v[0] for _, v in gs)
        print(f"\n== {kind}: {tot} calls in {dt:.0f} s ({tot / dt * 60:.1f}/min)" +
              "".join(f", {tot / v:.2f}/{nm}" for nm, v in per))
        for owner, (dn, db, cls, stacks) in [g for g in gs if re.search(args.grep, g[0])][:args.top]:
            cs = " ".join(f"{1 << (c - 1) if c else 0}+:{v}" for c, v in sorted(cls.items()) if v)
            print(f"{dn:>12} {db / 2**20:>10.1f} MiB  {dn / dt:>9.1f}/s  {short(owner)}\n{'':>14}sizes {cs}")
            stacks.sort(key=lambda x: -x[0])
            for sn, fr, aux in stacks[:2]:
                print(f"{'':>14}[{sn}{' aux ' + hex(aux) if aux else ''}] " + " < ".join(short(x, 60) for x in fr[args.skip:args.skip + args.frames]))


if __name__ == "__main__":
    main()
