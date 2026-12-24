#!/usr/bin/env python3
"""A synthetic agent loop on CPU, and what the disk cache tier wrote to serve it.

Every turn appends to one conversation and asks for a short reply, which is what an agent session looks like
from the cache's side: a growing prompt on one seat, a write-through boundary and a checkpoint grid moving with
it. The run ends with the tier's own figures (the [l2-wear] counters, read from /metrics), so a change to the
write policy is judged by the bytes it wrote and what made it write them, not by a stopwatch.

    python3 tools/server/bench/wear_loop.py --build /build/tmp/l2wear/build-cpu --turns 12
    python3 tools/server/bench/wear_loop.py --wt-tokens 0 --cache-ram 0 --label "config 2"

Nothing here is a test: it needs a model and a CPU build, and it prints numbers a person writes down.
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

SYSTEM = (
    "You are a careful engineering assistant working in a checked-out source tree. Answer briefly and "
    "concretely, and say what you checked rather than what you assume. "
)

TURNS = [
    "Read src/main.cpp and tell me what it does in one sentence.",
    "Now the same for src/ggml.c: what is the tensor type table for?",
    "Which of the two files would you change to add a new quantisation type, and why?",
    "Sketch the three edits that would be needed, one line each.",
    "What could break in a build that only compiles one backend?",
    "Name the test you would run first, and what it would prove.",
    "Summarise the plan in three bullets.",
    "What is the riskiest step, and what is the cheapest check for it?",
    "If the change touched the KV cache, what would you measure before and after?",
    "Give the one-line commit message you would use.",
]


def free_port(start: int = 8790) -> int:
    for port in range(start, start + 40):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port")


def post(port: int, path: str, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def get(port: int, path: str, timeout: float = 60.0) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.read().decode()


def cache_metrics(port: int) -> dict:
    out = {}
    for line in get(port, "/metrics").splitlines():
        if line.startswith("llamacpp:cache_"):
            name, value = line.rsplit(" ", 1)
            key = name[len("llamacpp:"):]
            out[key] = float(value)
    return out


def wear_line(log_path: str) -> str:
    last = ""
    try:
        with open(log_path, errors="replace") as f:
            for line in f:
                if "[l2-wear]" in line:
                    last = line.rstrip("\n")
    except OSError:
        pass
    return last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, help="a cpu build dir holding bin/llama-server")
    ap.add_argument("--model", default=os.environ.get("CACHE_TIER_MODEL", ""), help="test model gguf")
    ap.add_argument("--turns", type=int, default=len(TURNS))
    ap.add_argument("--label", default="", help="what this run is, for the table")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--n-predict", type=int, default=24)
    ap.add_argument("--cache-ram", type=int, default=8)
    ap.add_argument("--cache-disk", type=int, default=256)
    ap.add_argument("--wt-tokens", type=int, default=32)
    # production writes row groups (--cache-tier-group-tokens); a hybrid model's whole-state write-through has nothing
    # to copy and writes nothing, so the loop would measure an empty tier
    ap.add_argument("--group-tokens", type=int, default=32)
    ap.add_argument("--checkpoint-grid", type=int, default=0, help="0 = the server's own default")
    ap.add_argument("--ckpt-tokens", type=int, default=None,
                    help="--cache-tier-ckpt-tokens: -1 every record, 0 only at eviction, N every N tokens")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--json", action="store_true", help="print the figures as json, for a table")
    args = ap.parse_args()

    model = args.model or os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))
    if not os.path.exists(model):
        print(f"no model at {model}", file=sys.stderr)
        return 2

    server = os.path.join(args.build, "bin", "llama-server")
    if not os.path.exists(server):
        print(f"no server at {server}", file=sys.stderr)
        return 2

    port = args.port or free_port()
    cache_dir = tempfile.mkdtemp(prefix="wear-loop-cache-")
    log_path = os.path.join(cache_dir, "server.log")

    cmd = [
        server, "-m", model, "-ngl", "0", "-t", "2",
        "-c", str(args.ctx), "-np", str(args.slots), "-b", "64", "-ub", "64",
        "--cache-prompt", "--metrics", "--host", "127.0.0.1", "--port", str(port),
        "--slot-save-path", cache_dir, "--cache-ram", str(args.cache_ram), "--cache-tier-disk-mib", str(args.cache_disk),
        "-n", str(args.n_predict), "--temp", "0",
    ]
    if args.wt_tokens >= 0:
        cmd += ["--cache-tier-wt-tokens", str(args.wt_tokens)]
    if args.group_tokens > 0:
        cmd += ["--cache-tier-group-tokens", str(args.group_tokens)]
    if args.checkpoint_grid > 0:
        cmd += ["--checkpoint-grid", str(args.checkpoint_grid)]
    if args.ckpt_tokens is not None:
        cmd += ["--cache-tier-ckpt-tokens", str(args.ckpt_tokens)]

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LLAMA_SERVER_WEAR_LOG_MS="200")
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

    try:
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                get(port, "/health", timeout=2)
                break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"the server exited: see {log_path}")
                time.sleep(0.2)
        else:
            raise RuntimeError("the server never answered")

        conversation = []
        started = time.time()
        prompt_tokens = 0
        generated = 0
        served = 0
        for i in range(args.turns):
            conversation.append(SYSTEM + " ".join(TURNS[: i + 1]))
            # a test model's context is a few hundred tokens, so the loop keeps a rolling window the way an agent
            # does: on an over-long prompt the oldest turn goes and the same turn is asked again
            while True:
                try:
                    body = post(port, "/completion", {
                        "prompt": conversation[-1],
                        "n_predict": args.n_predict,
                        "temperature": 0,
                        "cache_prompt": True,
                    })
                    break
                except urllib.error.HTTPError as err:
                    if err.code != 400 or len(conversation[-1]) < 200:
                        raise
                    # drop everything but the system prompt and the turns still owed
                    tail = conversation[-1][len(SYSTEM):]
                    parts = tail.split(" ")
                    conversation[-1] = SYSTEM + " ".join(parts[len(TURNS[0].split()) + 1:])
                    if conversation[-1] == SYSTEM:
                        raise
            t = body.get("timings", {})
            prompt_tokens += int(t.get("prompt_n", 0))
            generated += int(t.get("predicted_n", 0))
            served += 1
        args.turns = max(1, served)
        elapsed = time.time() - started

        figures = cache_metrics(port)
        time.sleep(0.3)  # the log line is written by a worker thread
        line = wear_line(log_path)

        kinds = {k.split('{')[1].split('}')[0]: v for k, v in figures.items()
                 if k.startswith("cache_write_bytes_total")}
        triggers = {k.split('{')[1].split('}')[0]: v for k, v in figures.items()
                    if k.startswith("cache_write_trigger_bytes_total")}
        out = {
            "label": args.label or f"wt={args.wt_tokens} ram={args.cache_ram}",
            "turns": args.turns,
            "prompt_tokens": prompt_tokens,
            "generated": generated,
            "wall_s": round(elapsed, 1),
            "written_bytes": int(sum(kinds.values())),
            "written_mib": round(sum(kinds.values()) / 1048576.0, 1),
            "kinds_mib": {k: round(v / 1048576.0, 2) for k, v in sorted(kinds.items())},
            "triggers_mib": {k: round(v / 1048576.0, 2) for k, v in sorted(triggers.items())},
            "records": int(figures.get("cache_records_total", 0)),
            "records_never_read": int(figures.get("cache_records_never_read_total", 0)),
            "never_read_mib": round(figures.get("cache_records_never_read_bytes_total", 0) / 1048576.0, 1),
            "bytes_per_turn_mib": round(sum(kinds.values()) / 1048576.0 / max(1, args.turns), 1),
        }
        if args.json:
            print(json.dumps(out))
        else:
            print(f"== {out['label']}: {out['turns']} turns, {prompt_tokens} prompt + {generated} generated "
                  f"tokens in {out['wall_s']} s")
            print(f"   written {out['written_mib']} MiB = {out['bytes_per_turn_mib']} MiB/turn")
            print(f"   by kind:    " + ", ".join(f"{k} {v}" for k, v in out["kinds_mib"].items()))
            print(f"   by trigger: " + ", ".join(f"{k} {v}" for k, v in out["triggers_mib"].items()))
            print(f"   records {out['records']}, never read {out['records_never_read']} ({out['never_read_mib']} MiB)")
            if line:
                print("   " + line.strip())
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
