#!/usr/bin/env python3
"""Symbolize a memcount stacks dump and rank allocation sites.

usage: symbolize.py <stacks file> [--per N] [--top K] [--depth D]
--per divides counts (e.g. by tokens generated in the armed window) to print allocs per unit.
"""
import argparse
import bisect
import collections
import subprocess

SKIP = ('libc.so', 'libstdc++', 'memcount.so', 'libgcc_s', 'ld-linux')


def load(path):
    stacks, maps = [], []
    for line in open(path):
        if line.startswith('S '):
            f = line.split()
            stacks.append((int(f[1]), int(f[2]), [int(x, 16) for x in f[3:]]))
        elif line.startswith('M '):
            f = line[2:].split()
            if len(f) < 6 or 'x' not in f[1]:
                continue
            lo, hi = (int(x, 16) for x in f[0].split('-'))
            maps.append((lo, hi, int(f[2], 16), f[5]))
    maps.sort()
    return stacks, maps


def resolve(stacks, maps):
    starts = [m[0] for m in maps]
    want = collections.defaultdict(set)
    loc = {}
    for _, _, pcs in stacks:
        for pc in pcs:
            i = bisect.bisect_right(starts, pc) - 1
            if i < 0 or pc >= maps[i][1]:
                loc[pc] = ('?', 0)
                continue
            lo, _, off, mod = maps[i]
            # return addresses point after the call; -1 lands inside it
            rel = pc - lo + off - 1
            loc[pc] = (mod, rel)
            want[mod].add(rel)
    names = {}
    for mod, rels in want.items():
        if any(s in mod for s in SKIP):
            for r in rels:
                names[(mod, r)] = mod.rsplit('/', 1)[-1]
            continue
        rels = sorted(rels)
        out = subprocess.run(['addr2line', '-f', '-C', '-e', mod] + [hex(r) for r in rels],
                             capture_output=True, text=True).stdout.splitlines()
        for k, r in enumerate(rels):
            fn = out[2 * k] if 2 * k < len(out) else '?'
            fl = out[2 * k + 1] if 2 * k + 1 < len(out) else '?'
            fl = fl.split(' (')[0]
            fl = fl.replace('/build/tmp/mem-audit/', '')
            names[(mod, r)] = f'{fn[:90]} @ {fl}'
    return {pc: names.get(loc[pc], loc[pc][0]) for pc in loc}, {pc: loc[pc][0] for pc in loc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--per', type=float, default=1.0)
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--group', action='append', default=[],
                    help='name=regex; a stack goes to the first group whose regex matches any frame')
    ap.add_argument('--only', default=None, help='keep only stacks with a frame matching this regex')
    ap.add_argument('--exclude', default=None, help='drop stacks with a frame matching this regex')
    a = ap.parse_args()
    stacks, maps = load(a.path)
    sym, mod = resolve(stacks, maps)
    import re
    if a.only:
        rx = re.compile(a.only)
        stacks = [s for s in stacks if any(rx.search(sym[p]) for p in s[2])]
    if a.exclude:
        rx = re.compile(a.exclude)
        stacks = [s for s in stacks if not any(rx.search(sym[p]) for p in s[2])]
    total = sum(c for c, _, _ in stacks)
    by_site = collections.Counter()
    bytes_site = collections.Counter()
    chains = {}
    for c, b, pcs in stacks:
        ours = [pc for pc in pcs if not any(s in mod[pc] for s in SKIP)]
        key = sym[ours[0]] if ours else '(libs only)'
        by_site[key] += c
        bytes_site[key] += b
        chains.setdefault(key, collections.Counter())[' <- '.join(sym[p] for p in ours[1:a.depth])] += c
    if a.group:
        import re
        groups = [(g.split('=', 1)[0], re.compile(g.split('=', 1)[1])) for g in a.group]
        gc = collections.Counter()
        gb = collections.Counter()
        for c, b, pcs in stacks:
            frames = [sym[p] for p in pcs]
            name = next((n for n, rx in groups if any(rx.search(f) for f in frames)), 'other')
            gc[name] += c
            gb[name] += b
        for n, c in gc.most_common():
            print(f'group {n:28} {c / a.per:10.2f} per unit  {gb[n] / a.per:12.0f} B per unit')
    print(f'total sampled allocations {total} ({total / a.per:.1f} per unit)')
    for key, c in by_site.most_common(a.top):
        print(f'{c / a.per:10.2f}  {bytes_site[key] / max(c, 1):10.0f} B/alloc  {key}')
        for ch, cc in chains[key].most_common(3):
            print(f'{"":14}{cc / a.per:8.2f}  <- {ch}')


if __name__ == '__main__':
    main()
