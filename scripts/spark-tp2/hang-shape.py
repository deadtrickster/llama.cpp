#!/usr/bin/env python3
# The request shape that hung TP2 over RPC: 8k prompts at 1 and 4 streams, then one 33016-token prompt
# followed by decode. A stream that sends nothing for --stall seconds is reported as a hang (exit 3).
import argparse
import hashlib
import json
import random
import sys
import threading
import time
import urllib.request


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def run(url, prompt, n_predict, stall, out, tag):
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "stream": True, "temperature": 0.0,
                       "cache_prompt": True}).encode()
    req = urllib.request.Request(url + "/completion", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    n = 0
    text = []
    # the socket timeout is the stall detector: no byte for `stall` seconds raises
    try:
        with urllib.request.urlopen(req, timeout=stall) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data: "):
                    continue
                d = json.loads(line[6:])
                if d.get("content") or d.get("tokens"):
                    n += 1
                    text.append(d.get("content", ""))
                    if first is None:
                        first = time.time()
                if d.get("stop"):
                    break
    except Exception as e:  # noqa: BLE001 - any stall or reset is the finding
        out.append({"tag": tag, "ok": False, "error": repr(e), "after_s": round(time.time() - t0, 1),
                    "tokens": n, "ttft_s": round(first - t0, 1) if first else None})
        return
    # greedy output digest: arms are compared by it
    out.append({"tag": tag, "ok": True, "tokens": n, "ttft_s": round(first - t0, 1) if first else None,
                "total_s": round(time.time() - t0, 1), "md5": hashlib.md5("".join(text).encode()).hexdigest()[:12]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--vocab", type=int, default=128)
    ap.add_argument("--short", type=int, default=8192)
    ap.add_argument("--long", type=int, default=33016)
    ap.add_argument("--n-predict", type=int, default=64)
    ap.add_argument("--stall", type=float, default=600)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    def prompt(n):
        return [rng.randrange(a.vocab) for _ in range(n)]

    results = []
    for streams in (1, 4):
        threads = [threading.Thread(target=run, args=(a.url, prompt(a.short), a.n_predict, a.stall, results,
                                                     f"{a.short}x{streams}#{i}")) for i in range(streams)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    run(a.url, prompt(a.long), a.n_predict, a.stall, results, f"{a.long}x1")

    for r in results:
        print(json.dumps(r))
    if not all(r["ok"] for r in results):
        try:
            print(get(a.url + "/slots"))
        except Exception as e:  # noqa: BLE001
            print("slots:", repr(e))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
