#!/usr/bin/env python3
"""Disk bytes and restore sources for one agent-like workload, today's policy against --cache-tier-ram-first.

K conversations share one seat and come back round after round with a pause between rounds, some of them batch
(X-Llama-Priority). Time is scaled: production's 60 s idle clock and 600 s checkpoint interval become --idle-s and
--interval-s. The run reports what the tier wrote before the stop, what the stop wrote, and how many returns were
installed from RAM and how many read a record.

    python3 tools/server/bench/ram_first_wear.py --bin /build/tmp/x/build-cpu/bin --label today
    python3 tools/server/bench/ram_first_wear.py --bin ... --label ram-first --ram-first

Nothing here is a test: it prints numbers a person writes down.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

SENT = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. ",
    "In a small village by the sea an old fisherman mended his nets every morning and told stories. ",
    "A white rocket left the pad at dawn and climbed through three layers of cloud toward the station. ",
    "Deep in the forest a quiet cabin stood between two pines and a stream that never froze. ",
    "The old library kept its clocks a minute slow so nobody would ever leave in a hurry. ",
    "On the harbor wall a cat watched the fishing boats come home one by one at dusk. ",
]


def free_port(start: int) -> int:
    for port in range(start, start + 40):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port")


def post(port: int, body: dict, headers: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def cache_metrics(port: int) -> dict:
    out = {}
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=60) as r:
        for line in r.read().decode().splitlines():
            if line.startswith("llamacpp:cache_"):
                name, value = line.rsplit(" ", 1)
                out[name[len("llamacpp:"):]] = float(value)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="directory holding llama-server")
    ap.add_argument("--model", default="/build/tmp/hostram-models/test-models/deepseek41-moe.gguf")
    ap.add_argument("--label", default="")
    ap.add_argument("--ram-first", action="store_true")
    ap.add_argument("--convs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=3, help="how many of the conversations are batch")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--idle-s", type=int, default=2, help="--cache-tier-idle-write-seconds (production 60)")
    ap.add_argument("--interval-s", type=int, default=10, help="--cache-tier-disk-interval-s (production 600)")
    ap.add_argument("--port", type=int, default=8530)
    ap.add_argument("--turn-words", type=int, default=6)
    ap.add_argument("--extra", default="", help="more server arguments, space separated")
    ap.add_argument("--cache-ram", type=int, default=1024, help="MiB; small values make the RAM tier evict")
    ap.add_argument("--n-predict", type=int, default=8)
    args = ap.parse_args()

    port = free_port(args.port)
    cache_dir = tempfile.mkdtemp(prefix="ram-first-wear-")
    log_path = os.path.join(cache_dir, "server.log")
    cmd = [os.path.join(args.bin, "llama-server"), "-m", args.model, "-ngl", "0", "-t", "4", "-tb", "4",
           "-c", "16384", "-np", "1", "-kvu", "-b", "256", "-ub", "256", "--metrics", "--host", "127.0.0.1",
           "--port", str(port), "--slot-save-path", cache_dir, "--cache-ram", str(args.cache_ram), "--cache-tier-disk-mib", "4096",
           "--cache-tier-wt-tokens", "0", "--cache-tier-group-tokens", "0", "--temp", "0",
           "--cache-tier-idle-write-seconds", str(args.idle_s)]
    cmd += args.extra.split()
    if args.ram_first:
        cmd += ["--cache-tier-ram-first", "--cache-tier-disk-interval-s", str(args.interval_s), "--cache-tier-disk-mib-per-s", "0"]

    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    try:
        deadline = time.time() + 180
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                if proc.poll() is not None or time.time() > deadline:
                    raise RuntimeError(f"the server did not come up: {log_path}")
                time.sleep(0.2)

        convs = [f"#{i}# " + SENT[i % 6] for i in range(args.convs)]
        tokens = 0
        returns = 0
        reused = 0
        for r in range(args.rounds):
            for i in range(args.convs):
                convs[i] += f" Turn {r}: " + " ".join(SENT[(i + r) % 6].split()[:args.turn_words])
                headers = {"X-Llama-Priority": "batch"} if i < args.batch else {}
                body = post(port, {"prompt": convs[i], "n_predict": args.n_predict, "cache_prompt": True}, headers)
                t = body["timings"]
                tokens += int(t["prompt_n"]) + int(t["predicted_n"])
                if r > 0:
                    returns += 1
                    reused += 1 if int(t.get("cache_n", 0)) > 0 else 0
                convs[i] += body["content"]
            time.sleep(args.pause)

        before = cache_metrics(port)
    finally:
        proc.terminate()
        proc.wait(timeout=300)
        log.close()

    text = open(log_path, errors="replace").read()
    disk_reads = len(re.findall(r"L2: restored +\d+ tokens", text))
    wear = [l for l in text.splitlines() if "[l2-wear]" in l]
    m = re.search(r"written ([\d.]+) MiB", wear[-1]) if wear else None
    total = float(m.group(1)) if m else 0.0
    trig = lambda k: before.get(f'cache_write_trigger_bytes_total{{trigger="{k}"}}', 0.0) / 1048576
    written = sum(v for k, v in before.items() if k.startswith("cache_write_bytes_total")) / 1048576
    out = {
        "label": args.label,
        "written_before_stop_mib": round(written, 3),
        "by_trigger_mib": {k: round(trig(k), 3) for k in ("idle", "evict", "periodic", "per_turn", "mirror")},
        "written_incl_stop_mib": round(total, 3),
        "records": int(before.get("cache_records_total", 0)),
        "tokens": tokens,
        "mib_per_token_before_stop": round(written / max(1, tokens), 5),
        "returns": returns,
        "returns_reused": reused,
        "restores_from_disk": disk_reads,
        "restores_from_ram": reused - disk_reads,
        "batch_bytes_mib": round(before.get('cache_class_write_bytes_total{class="batch"}', 0.0) / 1048576, 3),
        "ram_dropped": int(before.get("cache_ram_dropped_total", 0)),
        "evicted_written": int(before.get("cache_ram_evicted_written_total", 0)),
        "log": log_path,
    }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
