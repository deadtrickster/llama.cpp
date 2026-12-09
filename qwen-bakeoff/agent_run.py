#!/usr/bin/env python3
"""Drive the agent tasks: opencode-style tool loop, grade state + answer.

Usage: agent_run.py --base URL --out FILE [--effort low|medium|xhigh] [--tag NAME]
                    [--tasks a,b,c] [--max-turns 10]
"""
import argparse
import json
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import agent_tasks as AT  # noqa: E402
from lib import chat, tokenize  # noqa: E402

SYSTEM = ("You are a coding agent working in a small workspace. Use the tools to inspect and change "
          "files. When the task is done, reply with the final answer and make no further tool calls.")


def ntok(base, text):
    if not text:
        return 0
    try:
        return len(tokenize(base, text))
    except Exception:
        return 0


def run_task(base, task, effort, max_turns):
    ws = AT.seed(task)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]
    trace, reason_tok, gen_tok = [], 0, 0
    t0 = time.time()
    answer, finished, err = "", False, None
    for turn in range(max_turns):
        try:
            r = chat(base, msgs, level=effort, max_tokens=32768, tools=AT.TOOLS)
        except Exception as e:
            err = str(e)[:300]
            break
        reason_tok += ntok(base, r["reasoning"])
        gen_tok += (r["usage"] or {}).get("completion_tokens") or 0
        calls = r["tool_calls"]
        if not calls:
            answer = r["content"] or r["reasoning"] or ""
            finished = r["finish_reason"] == "stop" and bool(r["content"].strip())
            msgs.append({"role": "assistant", "content": r["content"] or ""})
            break
        amsg = {"role": "assistant", "content": r["content"] or "", "tool_calls": calls}
        msgs.append(amsg)
        for c in calls:
            fn = (c.get("function") or {})
            name = fn.get("name") or ""
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except Exception:
                args = {}
            out = AT.run_tool(ws, name, args)
            trace.append({"name": name, "args": args})
            msgs.append({"role": "tool", "tool_call_id": c.get("id") or name, "content": out})
    else:
        # ran out of turns: still give it no credit for a final answer, but grade the state
        finished = False
    wall = round(time.time() - t0, 1)
    g = AT.grade(task, ws, trace, answer)
    rec = {"id": task["id"], "prompt": task["prompt"], "effort": effort,
           "finished": finished, "answered": bool(answer.strip()), "answer": answer[:4000],
           "turns": len(trace), "tool_calls": [{"name": t["name"], "args": t["args"]} for t in trace],
           "reasoning_tokens": reason_tok, "completion_tokens": gen_tok,
           "wall_s": wall, "grade": g, "error": err}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--max-turns", type=int, default=10)
    a = ap.parse_args()
    only = {x for x in a.tasks.split(",") if x}
    out = []
    for task in AT.TASKS:
        if only and task["id"] not in only:
            continue
        rec = run_task(a.base, task, a.effort, a.max_turns)
        rec["tag"] = a.tag
        out.append(rec)
        print("%-14s finished=%-5s grade=%-5s turns=%d wall=%ss tools=%s" %
              (rec["id"], rec["finished"], rec["grade"]["ok"], rec["turns"], rec["wall_s"],
               ",".join(rec["grade"]["tools_used"])), flush=True)
        json.dump(out, open(a.out, "w"), indent=0)
    ok = sum(1 for r in out if r["grade"]["ok"] and r["finished"])
    print("AGENT_DONE %s ok=%d/%d" % (a.out, ok, len(out)), flush=True)


main()
