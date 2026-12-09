#!/usr/bin/env python3
"""Shared helpers for the lab1x3 model bake-off: HTTP, tokenizing, effort kwargs."""
import json
import time
import urllib.request

CORPUS = (
    "The river carried the last of the winter ice past the mill, and the miller counted the days "
    "until the wheel could turn again without breaking. Every spring the same argument started: "
    "who would clear the channel, who would pay for the timber, and who would admit that the old "
    "dam had been a mistake from the beginning. The clerk wrote it all down in a ledger that nobody "
    "read, and the water went where it wanted. Later, when the road came through and the mill was "
    "quiet, people said the river had won, which was true but not useful. What was useful was the "
    "bridge, and even that had been built by accident, as a scaffold for the dam that failed. "
)


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path,
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(base, path, timeout=60):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.load(r)


def effort_kwargs(level):
    """Reasoning effort as the chat template kwarg; None means "do not override the template default"."""
    kw = {"enable_thinking": True}
    if level:
        kw["reasoning_effort"] = level
    return kw


def chat(base, messages, level=None, max_tokens=32768, temperature=0.0, tools=None,
         timeout=3600, extra=None):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "stream": False, "chat_template_kwargs": effort_kwargs(level)}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if extra:
        body.update(extra)
    t0 = time.time()
    r = post(base, "/v1/chat/completions", body, timeout=timeout)
    wall = time.time() - t0
    ch = r["choices"][0]
    msg = ch.get("message") or {}
    usage = r.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason"),
        "usage": usage,
        "wall_s": round(wall, 2),
        "timings": r.get("timings"),
    }


def tokenize(base, text, add_special=False):
    return post(base, "/tokenize", {"content": text, "add_special": add_special})["tokens"]


def make_tokens(base, n, offset=0):
    """Exactly n token ids of prose, starting `offset` characters into the corpus (to defeat prefix reuse)."""
    text = (CORPUS * (2 + n // 40))[offset % 200:]
    ids = tokenize(base, text)
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


def pctl(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = max(0, min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1)))))
    return xs[k]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None
