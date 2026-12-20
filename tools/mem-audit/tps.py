#!/usr/bin/env python3
"""Aggregate decode tok/s of S concurrent greedy requests, median of R runs. usage: tps.py --port P [--streams 4] [--n 400] [--runs 5]"""
import argparse
import json
import statistics
import threading
import time
import urllib.request


def post(port, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, required=True)
ap.add_argument('--streams', type=int, default=4)
ap.add_argument('--n', type=int, default=400)
ap.add_argument('--runs', type=int, default=5)
a = ap.parse_args()
rates = []
for r in range(a.runs + 1):
    toks = [0] * a.streams

    def one(i):
        out = post(a.port, {'prompt': [10 + i, 20, 30], 'n_predict': a.n, 'ignore_eos': True, 'cache_prompt': False,
                            'temperature': 0.0})
        toks[i] = out['tokens_predicted']
    th = [threading.Thread(target=one, args=(i,)) for i in range(a.streams)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    if r > 0:  # first run warms up
        rates.append(sum(toks) / (time.time() - t0))
print(json.dumps({'streams': a.streams, 'median_tok_s': round(statistics.median(rates), 1),
                  'min': round(min(rates), 1), 'max': round(max(rates), 1)}))
