#!/usr/bin/env python3
"""[rt-sched] interactive chats beside a deep background decode, measured from the client side.

Phases: one chat alone (the ceiling), then a background request with --deep-tokens of context that keeps generating
while --chats concurrent chats run --turns replies each. Every stream is timed per SSE chunk; a speculative step
sends several tokens in a burst, so the gap between chunks that carry tokens is what a reader sees.

Prints one JSON line (and --out writes it) with, per class: tok/s per sequence, ITL p50/p95 (ms per token) and gap
p95 (ms between emissions), plus aggregate tok/s over the window and the server's own llamacpp:rt_* lines.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.request


def post_stream(url: str, body: dict, on_chunk, timeout: float = 3600.0) -> None:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            ev = json.loads(data)
            on_chunk(time.perf_counter(), ev)
            if ev.get("stop"):
                return


def get(url: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def tokenize(base: str, text: str) -> list[int]:
    req = urllib.request.Request(base + "/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["tokens"]


def deep_prompt(base: str, n_tokens: int, seed: int) -> list[int]:
    """code-like text, deterministic per seed, cut to n_tokens: attention cost does not depend on the content"""
    rnd = random.Random(seed)
    words = ["def", "return", "self", "value", "index", "buffer", "result", "config", "request", "stream",
             "token", "cache", "offset", "length", "error", "handler", "context", "params", "batch", "slot"]
    lines = []
    for i in range(n_tokens // 9 + 64):
        lines.append(f"    {rnd.choice(words)}_{i} = {rnd.choice(words)}({rnd.choice(words)}, {rnd.randint(0, 99999)})")
    toks = tokenize(base, "\n".join(lines))
    while len(toks) < n_tokens:
        toks = toks + toks
    return toks[:n_tokens]


class Stream:
    def __init__(self, cls: str):
        self.cls = cls
        self.t_start = 0.0
        self.t_first = 0.0
        self.events: list[tuple[float, int]] = []  # (arrival, tokens in the chunk)

    def on_chunk(self, t: float, ev: dict) -> None:
        n = len(ev.get("tokens") or []) or (1 if ev.get("content") else 0)
        if n == 0:
            return
        if not self.t_first:
            self.t_first = t
        self.events.append((t, n))


def run_completion(base: str, prompt, n_predict: int, priority: str, s: Stream, extra: dict | None = None) -> None:
    body = {"prompt": prompt, "n_predict": n_predict, "stream": True, "return_tokens": True,
            "cache_prompt": True, "priority": priority, "temperature": 0.0}
    body.update(extra or {})
    s.t_start = time.perf_counter()
    post_stream(base + "/completion", body, s.on_chunk)


def window_stats(streams: list[Stream], t0: float, t1: float) -> dict:
    """per-sequence tok/s, ITL and gap percentiles over the chunks that landed inside [t0, t1]"""
    itl, gap, rates = [], [], []
    tokens = 0
    for s in streams:
        ev = [e for e in s.events if t0 <= e[0] <= t1]
        tokens += sum(n for _, n in ev)
        for (ta, _), (tb, nb) in zip(ev, ev[1:]):
            g = (tb - ta) * 1000.0
            gap.append(g)
            itl.extend([g / nb] * nb)
        if len(ev) >= 2:
            span = ev[-1][0] - ev[0][0]
            if span > 0:
                rates.append(sum(n for _, n in ev[1:]) / span)

    def pct(v, q):
        if not v:
            return None
        v = sorted(v)
        return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 2)

    return {
        "sequences": len(rates),
        "tok_s_per_seq": round(statistics.mean(rates), 2) if rates else None,
        "itl_p50_ms": pct(itl, 0.5),
        "itl_p95_ms": pct(itl, 0.95),
        "gap_p95_ms": pct(gap, 0.95),
        "tokens": tokens,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", default="run")
    ap.add_argument("--deep-tokens", type=int, default=230000, help="context of the background request")
    ap.add_argument("--deep-seed", type=int, default=7, help="same seed both arms, so the disk cache can serve it")
    ap.add_argument("--bg-predict", type=int, default=6000)
    ap.add_argument("--chats", type=int, default=2, help="concurrent interactive chats")
    ap.add_argument("--turns", type=int, default=3, help="replies per chat")
    ap.add_argument("--chat-tokens", type=int, default=384)
    ap.add_argument("--settle", type=float, default=10.0, help="s of background-only decode before the chats")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = a.url.rstrip("/")

    chat_prompts = [
        "Explain in plain words how a hash map handles collisions, with a short example.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "List the main differences between TCP and UDP and when to use each.",
        "Describe how to make a good cup of coffee with a French press, step by step.",
        "What are the trade-offs between a monolith and microservices for a small team?",
        "Summarize the plot of a heist movie you would like to see, in one paragraph.",
    ]

    def chat_body(i: int) -> str:
        return f"User: {chat_prompts[i % len(chat_prompts)]}\nAssistant:"

    res: dict = {"label": a.label, "url": base, "deep_tokens": a.deep_tokens, "chats": a.chats, "turns": a.turns}

    # the ceiling: one chat alone
    solo = Stream("interactive")
    run_completion(base, chat_body(0), a.chat_tokens, "interactive", solo, {"ignore_eos": True})
    res["solo"] = window_stats([solo], 0, float("inf"))
    res["solo"]["ttft_ms"] = round((solo.t_first - solo.t_start) * 1000.0, 1)

    # the background decode; its prefill (or restore) is not measured
    prompt = deep_prompt(base, a.deep_tokens, a.deep_seed)
    bg = Stream("background")
    bg_err: list[str] = []

    def bg_run():
        try:
            run_completion(base, prompt, a.bg_predict, "background", bg, {"ignore_eos": True})
        except Exception as e:  # reported, the window still closes
            bg_err.append(repr(e))

    tb = threading.Thread(target=bg_run, daemon=True)
    tb.start()
    t_wait = time.perf_counter()
    while not bg.events:
        if bg_err or time.perf_counter() - t_wait > 3600:
            print(json.dumps({"error": "background never started generating", "detail": bg_err}))
            return 1
        time.sleep(0.2)
    res["bg_ttft_s"] = round(bg.t_first - bg.t_start, 1)
    time.sleep(a.settle)

    # the chats, concurrent, each a few sequential turns
    chat_streams: list[Stream] = []
    ttfts: list[float] = []
    lock = threading.Lock()

    def chat(k: int):
        for turn in range(a.turns):
            s = Stream("interactive")
            run_completion(base, chat_body(k * a.turns + turn + 1), a.chat_tokens, "interactive", s,
                           {"ignore_eos": True})
            with lock:
                chat_streams.append(s)
                ttfts.append((s.t_first - s.t_start) * 1000.0)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=chat, args=(k,)) for k in range(a.chats)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t1 = time.perf_counter()

    res["window_s"] = round(t1 - t0, 1)
    res["interactive"] = window_stats(chat_streams, t0, t1)
    res["interactive"]["ttft_p50_ms"] = round(statistics.median(ttfts), 1) if ttfts else None
    res["background"] = window_stats([bg], t0, t1)
    res["background_still_running"] = tb.is_alive()
    res["aggregate_tok_s"] = round((res["interactive"]["tokens"] + res["background"]["tokens"]) / (t1 - t0), 2)
    try:
        res["server_rt"] = [ln for ln in get(base + "/metrics").splitlines() if ln.startswith("llamacpp:rt_")]
    except Exception as e:
        res["server_rt"] = [f"metrics unavailable: {e!r}"]

    # the background is cancelled by closing its stream with the process; say so instead of waiting it out
    line = json.dumps(res)
    print(line)
    if a.out:
        with open(a.out, "w") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
