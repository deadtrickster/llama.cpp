#!/usr/bin/env python3
"""Memory soak for llama-server: N multi-turn conversations of varying length, memory sampled as they run.

Prompts are token ids drawn from [10, vocab), so it runs on the tiny test models and on real ones alike.
Every --every seconds it records, for the server pid:
  - /proc status: VmRSS, RssAnon, RssFile, VmHWM; smaps_rollup Locked; the number of mappings
  - the newest [mem] line's "MiB:" fields (rss, live, cache, pooled, staging, ...); start the server with
    LLAMA_SERVER_MEM_LOG_MS=1000 so the line is fresh
  - with --gpu nvidia|amd, the process's device memory from nvidia-smi / amd-smi (pools, compute buffers, KV)
and writes one CSV row per sample plus a summary: peak, end, and the growth per conversation over the second
half of the run (a pool that has warmed up should be flat there).

usage: soak.py --port P --pid PID --log SERVER_LOG --out DIR [--convs 200] [--conc 4] [--max-len 2048]
               [--turns 1-4] [--n-predict 16-128] [--vocab 100] [--seed 1] [--every 2] [--gpu none]
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.request


def post(port, body, timeout=1800):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def proc_mem(pid):
    out = {}
    with open(f'/proc/{pid}/status') as f:
        for line in f:
            k, _, v = line.partition(':')
            if k in ('VmRSS', 'RssAnon', 'RssFile', 'VmHWM', 'VmSwap'):
                out[k + '_mib'] = int(v.split()[0]) // 1024
    try:
        with open(f'/proc/{pid}/smaps_rollup') as f:
            for line in f:
                if line.startswith('Locked:'):
                    out['Locked_mib'] = int(line.split()[1]) // 1024
    except OSError:
        pass
    with open(f'/proc/{pid}/maps') as f:
        out['n_maps'] = sum(1 for _ in f)
    return out


MEM_RX = re.compile(r'\[mem\].*\| MiB: (.*)$')


def last_mem_line(log, pos):
    """Newest [mem] MiB fields after byte offset pos; returns (fields, new pos)."""
    fields = None
    try:
        with open(log, 'rb') as f:
            f.seek(pos)
            data = f.read()
            pos += len(data)
    except OSError:
        return None, pos
    for line in data.decode(errors='replace').splitlines():
        m = MEM_RX.search(line)
        if m:
            fields = {}
            for kv in m.group(1).split(','):
                kv = kv.strip()
                k, _, v = kv.rpartition(' ')
                if k and v.lstrip('-').isdigit():
                    fields['mem_' + k.replace(' ', '_')] = int(v)
    return fields, pos


def gpu_mem(kind, pid):
    try:
        if kind == 'nvidia':
            q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10).stdout
            return {'gpu_mib': sum(int(l.split(',')[1]) for l in q.splitlines() if l.split(',')[0].strip() == str(pid))}
        if kind == 'amd':
            q = subprocess.run(['amd-smi', 'process', '--json'], capture_output=True, text=True, timeout=10).stdout
            tot = 0
            for gpu in json.loads(q or '[]'):
                for p in gpu.get('process_list', []):
                    info = p.get('process_info', p)
                    if str(info.get('pid')) == str(pid):
                        mem = info.get('memory_usage', {}).get('vram_mem', {})
                        tot += int(mem.get('value', 0)) // (1 << 20) if isinstance(mem, dict) else 0
            return {'gpu_mib': tot}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {}


def parse_range(s):
    lo, _, hi = s.partition('-')
    return int(lo), int(hi or lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--pid', type=int, required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--convs', type=int, default=200)
    ap.add_argument('--conc', type=int, default=4)
    ap.add_argument('--max-len', type=int, default=2048, help='longest user turn in tokens')
    ap.add_argument('--turns', default='1-4')
    ap.add_argument('--n-predict', default='16-128')
    ap.add_argument('--vocab', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--every', type=float, default=2.0)
    ap.add_argument('--gpu', default='none', choices=['none', 'nvidia', 'amd'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    turns_lo, turns_hi = parse_range(a.turns)
    np_lo, np_hi = parse_range(a.n_predict)
    plan = []
    for c in range(a.convs):
        # lengths spread over two orders of magnitude so slabs of many sizes are taken and returned
        turns = [(int(min(a.max_len, 16 * 2 ** rng.uniform(0, 7))), rng.randint(np_lo, np_hi))
                 for _ in range(rng.randint(turns_lo, turns_hi))]
        plan.append(turns)

    done = [0]
    tokens = [0]
    lock = threading.Lock()
    errors = []

    def worker(ids):
        for c in ids:
            r = random.Random(a.seed * 1000003 + c)
            ctx = []
            for user_len, n_predict in plan[c]:
                ctx = ctx + [r.randrange(10, a.vocab) for _ in range(user_len)]
                try:
                    res = post(a.port, {'prompt': ctx, 'n_predict': n_predict, 'ignore_eos': True,
                                        'cache_prompt': True, 'temperature': 0.0, 'return_tokens': True})
                except Exception as e:  # a failed turn ends the conversation, the soak goes on
                    msg = ''
                    if hasattr(e, 'read'):
                        try:
                            msg = json.loads(e.read()).get('error', {}).get('message', '')[:120]
                        except (ValueError, OSError, AttributeError):
                            pass
                    with lock:
                        errors.append(f'conv {c}: {type(e).__name__} {msg}')
                    break
                ctx = ctx + res.get('tokens', [])
                with lock:
                    tokens[0] += res.get('tokens_evaluated', 0) + res.get('tokens_predicted', 0)
            with lock:
                done[0] += 1

    shards = [list(range(i, a.convs, a.conc)) for i in range(a.conc)]
    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in shards]
    t0 = time.time()
    for t in threads:
        t.start()

    rows = []
    pos = os.path.getsize(a.log) if os.path.exists(a.log) else 0
    mem_fields = {}
    while True:
        alive = any(t.is_alive() for t in threads)
        row = {'t_s': round(time.time() - t0, 1), 'convs_done': done[0], 'tokens': tokens[0]}
        try:
            row.update(proc_mem(a.pid))
        except OSError:
            errors.append('server process gone')
            break
        fields, pos = last_mem_line(a.log, pos)
        if fields:
            mem_fields = fields
        row.update(mem_fields)
        if a.gpu != 'none':
            row.update(gpu_mem(a.gpu, a.pid))
        rows.append(row)
        if not alive:
            break
        time.sleep(a.every)

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(a.out, 'soak.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def growth(k):
        half = [r for r in rows if r['convs_done'] >= a.convs // 2 and k in r]
        if len(half) < 2 or half[-1]['convs_done'] == half[0]['convs_done']:
            return None
        return round((half[-1][k] - half[0][k]) / (half[-1]['convs_done'] - half[0]['convs_done']), 3)

    summary = {'convs': a.convs, 'done': done[0], 'tokens': tokens[0], 'wall_s': round(time.time() - t0, 1),
               'errors': errors[:20], 'n_errors': len(errors)}
    for k in keys:
        if k in ('t_s', 'convs_done', 'tokens'):
            continue
        vals = [r[k] for r in rows if k in r]
        if vals:
            summary[k] = {'peak': max(vals), 'end': vals[-1], 'mib_per_conv_2nd_half': growth(k)}
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
