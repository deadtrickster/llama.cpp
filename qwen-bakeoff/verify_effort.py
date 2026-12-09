#!/usr/bin/env python3
"""Prove what each reasoning-effort level actually does to the prompt and to the thinking.

Two halves:
 1. /apply-template: the rendered prompt head and its token count per level. This is where the
    template puts the effort instruction (token 3 for Qwen3.8, token 9 for qwen4), so a level that
    renders nothing shows up here.
 2. three hard prompts per level, one request each, thinking on, max_tokens 32768: the reasoning
    token count (the reasoning body tokenized) and the wall time.

Usage: verify_effort.py --base URL --out FILE [--levels low,medium,xhigh] [--label NAME]
"""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lib import chat, post, tokenize  # noqa: E402

PROMPTS = [
    ("A train leaves A at 60 km/h, another leaves B 340 km away at 80 km/h toward A one hour later. "
     "After how many hours from the first departure do they meet? Give the number."),
    ("Write a Python function that returns the two indices adding to a target, then a one-line "
     "proof that it is O(n) in time and O(n) in space."),
    ("A farmer must ferry a wolf, a goat and a cabbage; the boat carries him and one item. Give the "
     "shortest sequence and argue that no shorter one exists."),
]


def render(base, level):
    kw = {"enable_thinking": True}
    if level:
        kw["reasoning_effort"] = level
    r = post(base, "/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                       "chat_template_kwargs": kw})
    p = r["prompt"]
    ids = tokenize(base, p)
    return {"chars": len(p), "tokens": len(ids), "head": p[:160].replace("\n", "\\n"),
            "first_ids": ids[:12]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="low,medium,xhigh")
    ap.add_argument("--label", default="")
    ap.add_argument("--skip-runs", action="store_true")
    a = ap.parse_args()
    levels = [x for x in a.levels.split(",") if x]
    out = {"label": a.label, "levels": levels, "render": {}, "runs": []}
    for lv in [None] + levels:
        try:
            out["render"][lv or "default"] = render(a.base, lv)
            print("render %-8s tokens=%-5d head=%s" % (lv or "default",
                  out["render"][lv or "default"]["tokens"], out["render"][lv or "default"]["head"][:100]))
        except Exception as e:
            out["render"][lv or "default"] = {"error": str(e)[:200]}
            print("render %-8s ERROR %s" % (lv or "default", str(e)[:120]))
    if not a.skip_runs:
        for lv in levels:
            for p in PROMPTS:
                try:
                    r = chat(a.base, [{"role": "user", "content": p}], level=lv, max_tokens=32768)
                    rt = len(tokenize(a.base, r["reasoning"])) if r["reasoning"] else 0
                    rec = {"level": lv, "prompt": p[:60], "reasoning_tokens": rt,
                           "completion_tokens": (r["usage"] or {}).get("completion_tokens"),
                           "wall_s": r["wall_s"], "finish_reason": r["finish_reason"],
                           "answer_starts": (r["content"] or "")[:80]}
                except Exception as e:
                    rec = {"level": lv, "prompt": p[:60], "error": str(e)[:200]}
                out["runs"].append(rec)
                print("%-8s reasoning=%-6s wall=%ss finish=%s" % (lv, rec.get("reasoning_tokens"),
                      rec.get("wall_s"), rec.get("finish_reason")))
                json.dump(out, open(a.out, "w"), indent=1)
    json.dump(out, open(a.out, "w"), indent=1)
    print("EFFORT_DONE", a.out)


main()
