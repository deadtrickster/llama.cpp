#!/usr/bin/env python3
"""[delta] host time per turn, full body against delta, on a running llama-server with --delta-turns.

Builds a tool-loop conversation to each depth, sends it once in full (the cold prefill), then alternates turns sent
in full and as deltas. Both hit the seat. Reports the server's x-llama-delta-host-ms and the client's wall time to the
answer (max_tokens 1), median of the turns.

  delta_turns_e2e.py --url http://127.0.0.1:18799 --depths 50000,120000,250000 --turns 6
"""

import argparse
import hashlib
import json
import random
import statistics
import time

import requests

WORDS = ("the server keeps a record of each response tokens seam window fn main return if else value "
         "file path line error test build cache prefix tail render").split()


def words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def body_bytes(head: dict, messages: list, tail: dict) -> tuple[bytes, str]:
    s = "{" + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in head.items())
    s += ',"messages":[' + ",".join(json.dumps(m) for m in messages)
    end = len(s)
    s += "]," + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in tail.items()) + "}"
    b = s.encode()
    return b, hashlib.sha256(b[:end]).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--depths", default="50000,120000,250000")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--tokens-per-word", type=float, default=1.3)
    args = ap.parse_args()

    rng = random.Random(1)
    tools = [{"type": "function", "function": {"name": "read_file", "description": "read a file",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    head = {"model": "m", "tools": tools}
    vol = {"max_tokens": 1, "temperature": 0.0}
    url = args.url + "/v1/chat/completions"
    hdr = {"Content-Type": "application/json"}

    for depth in [int(d) for d in args.depths.split(",")]:
        history = [{"role": "system", "content": "You are a careful assistant. " + words(rng, 200)},
                   {"role": "user", "content": f"Depth {depth}: fix the bug. " + words(rng, 50)}]
        n_call = 0

        def tool_turn(n_words: int):
            nonlocal n_call
            n_call += 1
            cid = f"call_{n_call}"
            history.append({"role": "assistant", "content": "", "reasoning_content": words(rng, 40),
                            "tool_calls": [{"id": cid, "type": "function", "function": {
                                "name": "read_file", "arguments": json.dumps({"path": f"src/{n_call}.cpp"})}}]})
            history.append({"role": "tool", "tool_call_id": cid, "content": words(rng, n_words)})

        while len(json.dumps(history)) / 6 * args.tokens_per_word < depth:
            tool_turn(2000)

        b, h = body_bytes(head, history, vol)
        t0 = time.time()
        r = requests.post(url, data=b, headers=hdr, timeout=7200)
        r.raise_for_status()
        cold = r.json()
        prev_id = cold["delta_state"]["response_id"]
        sent = len(history)
        print(f"depth {depth}: cold prompt {cold['usage']['prompt_tokens']} tokens, body {len(b) / 1024:.0f} KiB, "
              f"{time.time() - t0:.1f} s", flush=True)

        rows = {"full": [], "delta": []}
        for t in range(args.turns):
            mode = "delta" if t % 2 else "full"
            # the reply as the client keeps it, then a small tool result
            msg = r.json()["choices"][0]["message"]
            history.append({"role": "assistant", "content": msg.get("content") or "",
                            **({"reasoning_content": msg["reasoning_content"]} if msg.get("reasoning_content") else {})})
            history[-1]["tool_calls"] = [{"id": f"call_x{t}", "type": "function",
                                          "function": {"name": "read_file", "arguments": json.dumps({"path": "a"})}}]
            history.append({"role": "tool", "tool_call_id": f"call_x{t}", "content": words(rng, 60)})
            if mode == "delta":
                b, h2 = body_bytes(head, history[sent:], {**vol, "previous_response_id": prev_id,
                                                           "conversation_hash": h})
            else:
                b, h2 = body_bytes(head, history, vol)
            t0 = time.time()
            r = requests.post(url, data=b, headers=hdr, timeout=7200)
            wall = (time.time() - t0) * 1000
            if r.status_code != 200:
                print(f"  turn {t} {mode}: {r.status_code} {r.text[:300]}")
                break
            st = r.json()["delta_state"]
            host = float(r.headers.get("x-llama-delta-host-ms", "nan"))
            rows[mode].append((host, wall, len(b), st["prefilled"], st["reused"]))
            print(f"  turn {t} {mode:5}: host {host:8.1f} ms, wall {wall:8.1f} ms, body {len(b) / 1024:8.1f} KiB, "
                  f"prefilled {st['prefilled']}, reused {st['reused']}, hit {st['hit']}", flush=True)
            prev_id, h, sent = st["response_id"], h2, len(history)
        for mode, xs in rows.items():
            if xs:
                print(f"depth {depth} {mode:5}: host median {statistics.median(x[0] for x in xs):.1f} ms, "
                      f"wall median {statistics.median(x[1] for x in xs):.1f} ms over {len(xs)} turns", flush=True)


if __name__ == "__main__":
    main()
