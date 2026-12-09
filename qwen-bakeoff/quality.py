#!/usr/bin/env python3
"""The 20 graded prompts from ~/radiance-bench/work/quality.py, at this bake-off's settings.

thinking on, max_tokens 32768, temperature 0, one request after another.
Usage: quality.py --base URL --out FILE [--effort low|medium|xhigh] [--tag NAME] [--max-tokens N]
"""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lib import chat, tokenize  # noqa: E402


def n_reasoning(base, text):
    """usage in this fork carries no reasoning counter; the reasoning body tokenizes exactly."""
    if not text:
        return 0
    try:
        return len(tokenize(base, text))
    except Exception:
        return None

QUALITY = [
    ("math", "What is 48271 * 9137? Show the result as a single number."),
    ("math", "A train leaves city A at 60 km/h. Another leaves city B, 340 km away, at 80 km/h toward A, one hour later. After how many hours from the FIRST departure do they meet? Reason briefly, then give the number."),
    ("math", "Solve for x: 3x^2 - 12x + 9 = 0. List both roots."),
    ("math", "What is 17! (17 factorial)? Give the exact integer."),
    ("math", "A bag has 5 red and 3 blue marbles. Draw 2 without replacement. What is the probability both are red? Give the exact fraction."),
    ("math", "Compute gcd(1071, 462) and lcm(1071, 462). Give both numbers."),
    ("math", "Expand (a+b)^5 as a polynomial with integer coefficients."),
    ("code", "Write a Python function `two_sum(nums, target)` that returns the indices of the two numbers adding to target. Return only the code."),
    ("code", "Write a C function `int reverse_bits(uint32_t x)` that reverses the bits of a 32-bit unsigned integer. Return only the code."),
    ("code", "Write a bash one-liner that prints the 5 largest files under /var/log by size. Return only the command."),
    ("code", "Write a Python function that parses an IPv4 address string and returns a tuple of four ints, raising ValueError on invalid input. Return only the code."),
    ("code", "Fix the bug: `def f(n): return n if n <= 1 else f(n-1) + f(n-2)` claimed to run in O(n). Explain the bug and give a correct O(n) version."),
    ("code", "Write a SQL query for a table `orders(id, customer_id, amount, created_at)` returning the top 3 customers by total amount in 2025. Return only the SQL."),
    ("code", "Implement a stack class in Python with push, pop, and O(1) minimum. Return only the code."),
    ("reason", "I have 3 apples. I eat one, buy a dozen, give half of what I then have to a friend, and find 2 more. How many apples do I have? Reason step by step, then state the number."),
    ("reason", "All bloops are razzies. No razzies are lazzies. Are any bloops definitely lazzies? Answer yes or no with one sentence of reasoning."),
    ("reason", "A farmer needs to transport a wolf, a goat, and a cabbage across a river; the boat holds only the farmer plus one item. Give the shortest sequence of crossings."),
    ("reason", "If it takes 5 machines 5 minutes to make 5 widgets, how long does it take 100 machines to make 100 widgets? One sentence."),
    ("reason", "Mirror the string 'abcdef' and then remove every vowel from the mirror. State the result."),
    ("reason", "Three switches outside a room control three bulbs. You may enter the room once. Explain how to determine which switch controls which bulb."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--effort", default=None, help="low|medium|xhigh; omitted = the template default")
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--only", default="", help="comma separated prompt indices")
    a = ap.parse_args()
    only = {int(x) for x in a.only.split(",") if x != ""}
    out = []
    for i, (cat, p) in enumerate(QUALITY):
        if only and i not in only:
            continue
        try:
            r = chat(a.base, [{"role": "user", "content": p}], level=a.effort,
                     max_tokens=a.max_tokens)
        except Exception as e:
            out.append({"i": i, "cat": cat, "prompt": p, "error": str(e)[:400]})
            print("%2d %-7s ERROR %s" % (i, cat, str(e)[:110]), flush=True)
            json.dump(out, open(a.out, "w"), indent=0)
            continue
        rec = {"i": i, "cat": cat, "prompt": p, "tag": a.tag, "effort": a.effort}
        rec.update({k: r[k] for k in ("content", "reasoning", "finish_reason", "usage", "wall_s")})
        rec["reasoning_tokens"] = n_reasoning(a.base, r["reasoning"])
        rec["answer_tokens"] = n_reasoning(a.base, r["content"])
        rec["finished"] = r["finish_reason"] == "stop" and bool(r["content"].strip())
        out.append(rec)
        u = r["usage"] or {}
        print("%2d %-7s finish=%-6s reasoning_tok=%-6s completion=%-6s wall=%ss" %
              (i, cat, r["finish_reason"], rec["reasoning_tokens"],
               u.get("completion_tokens"), r["wall_s"]), flush=True)
        json.dump(out, open(a.out, "w"), indent=0)
    json.dump(out, open(a.out, "w"), indent=0)
    stopped = sum(1 for r in out if r.get("finish_reason") == "stop")
    print("QUALITY_DONE %s stop=%d/%d" % (a.out, stopped, len(out)), flush=True)


main()
