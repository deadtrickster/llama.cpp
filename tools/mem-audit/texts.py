#!/usr/bin/env python3
"""Greedy outputs of a llama-server as md5s, for proving a change does not move them.

Runs a fixed set of token-id prompts sequentially, then the same set 4 at a time, and prints one md5 per
request over the returned token ids and text (never the text itself).

usage: texts.py --port P [--n 48] [--extra '{"json": "fields"}']
"""
import argparse
import hashlib
import json
import threading
import urllib.request


def post(port, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def digest(r):
    h = hashlib.md5()
    h.update(json.dumps(r.get('tokens', [])).encode())
    h.update(r.get('content', '').encode())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--extra', default='{}')
    a = ap.parse_args()
    extra = json.loads(a.extra)
    prompts = [[(k * 13 + j * 7) % 100 + 10 for j in range(8 + 5 * k)] for k in range(8)]

    def body(p):
        b = {'prompt': p, 'n_predict': a.n, 'ignore_eos': True, 'temperature': 0.0, 'cache_prompt': True,
             'return_tokens': True}
        b.update(extra)
        return b

    out = []
    for k, p in enumerate(prompts):
        out.append(('seq', k, digest(post(a.port, body(p)))))
    # a follow-up turn on the first prompt exercises the prompt cache and checkpoints
    first = post(a.port, body(prompts[0]))
    out.append(('turn2', 0, digest(post(a.port, body(prompts[0] + first.get('tokens', [])[:16] + [11, 12])))))
    res = {}

    def one(k):
        res[k] = digest(post(a.port, body(prompts[k])))
    for start in (0, 4):
        th = [threading.Thread(target=one, args=(k,)) for k in range(start, start + 4)]
        for t in th:
            t.start()
        for t in th:
            t.join()
    for k in sorted(res):
        out.append(('par4', k, res[k]))
    for row in out:
        print(*row)


if __name__ == '__main__':
    main()
