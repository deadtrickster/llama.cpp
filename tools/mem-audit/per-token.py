#!/usr/bin/env python3
"""Allocations and memcpy per generated token on a llama-server running under memcount.so.

Runs S concurrent /completion requests of N1 and N2 tokens and reports (delta(N2) - delta(N1)) / (S * (N2 - N1)),
which cancels the per-request fixed cost. Prompts are token ids, so the test model needs no tokenizer text.

usage: per-token.py --port P --out <MEMCOUNT_OUT> --ctl <MEMCOUNT_CTL> [--streams 1,4] [--n1 32 --n2 160]
                    [--extra '{"json": "fields"}'] [--stacks]
"""
import argparse
import json
import os
import threading
import time
import urllib.request


def counters(path):
    time.sleep(0.06)  # the poller rewrites every 20 ms
    d = {}
    for kv in open(path).read().split():
        k, v = kv.split('=')
        d[k] = [int(x) for x in v.split(',')] if ',' in v else int(v)
    return d


def delta(a, b):
    out = {}
    for k in b:
        out[k] = [y - x for x, y in zip(a[k], b[k])] if isinstance(b[k], list) else b[k] - a[k]
    return out


def post(port, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def run(port, streams, n, extra, seed_base):
    res = [None] * streams
    def one(i):
        # distinct prompts per stream so slots do not share a prefix
        prompt = [((seed_base + i) * 7 + j) % 100 + 10 for j in range(24)]
        body = {'prompt': prompt, 'n_predict': n, 'ignore_eos': True, 'cache_prompt': False, 'seed': 42 + i,
                'temperature': 0.0}
        body.update(extra)
        res[i] = post(port, body)
    th = [threading.Thread(target=one, args=(i,)) for i in range(streams)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    toks = sum(r.get('tokens_predicted', 0) for r in res)
    return toks, time.time() - t0, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ctl', required=True)
    ap.add_argument('--streams', default='1,4')
    ap.add_argument('--n1', type=int, default=32)
    ap.add_argument('--n2', type=int, default=160)
    ap.add_argument('--extra', default='{}')
    ap.add_argument('--stacks', action='store_true', help='capture stacks during the N2 run (one dump per stream count)')
    a = ap.parse_args()
    extra = json.loads(a.extra)
    run(a.port, 1, 8, extra, 999)  # warm-up
    for s in [int(x) for x in a.streams.split(',')]:
        c0 = counters(a.out)
        t1, _, _ = run(a.port, s, a.n1, extra, 100 * s)
        c1 = counters(a.out)
        if a.stacks:
            open(a.ctl, 'w').write('1')
            time.sleep(0.06)
        t2, dt, res = run(a.port, s, a.n2, extra, 100 * s + 50)
        if a.stacks:
            open(a.ctl, 'w').write('0')
        c2 = counters(a.out)
        d1, d2 = delta(c0, c1), delta(c1, c2)
        dtok = t2 - t1
        row = {'streams': s, 'tokens_n1': t1, 'tokens_n2': t2, 'tok_s_n2': round(t2 / dt, 1)}
        for k in ('alloc', 'free', 'realloc', 'alloc_bytes', 'mmap', 'munmap', 'mmap_bytes'):
            row[k + '_per_tok'] = round((d2[k] - d1[k]) / dtok, 2)
            row[k + '_per_req_n2'] = round(d2[k] / s, 1)
        row['cpy_n_per_tok'] = [round((y - x) / dtok, 2) for x, y in zip(d1['cpy_n'], d2['cpy_n'])]
        row['cpy_b_per_tok'] = [round((y - x) / dtok, 1) for x, y in zip(d1['cpy_b'], d2['cpy_b'])]
        row['stacks_tokens'] = t2
        draft = [r.get('timings', {}).get('draft_n', 0) for r in res]
        if any(draft):
            row['draft_n'] = sum(draft)
            row['draft_accepted'] = sum(r.get('timings', {}).get('draft_n_accepted', 0) for r in res)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
