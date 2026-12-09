#!/usr/bin/env python3
"""Deterministic grader for the 20 bake-off prompts. No judge model.

Each check answers (ok, note). Python answers are executed, the C answer is compiled and run,
the bash one-liner is run against a sandbox /var/log; SQL and the reasoning prompts are checked
structurally against the expected answer.

Usage: grade_quality.py --results FILE [--out FILE]
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import textwrap

PRELUDE = ("import sys, json\nfrom typing import *\nimport collections, itertools, math, re\n")
SUFFIX = """

ns = dict(globals())

def __run_tests():
    out = []
%(tests)s
    return out

try:
    res = __run_tests()
    print(json.dumps(res))
    sys.exit(0 if all(ok for _, ok in res) else 1)
except Exception as e:
    print('EXEC_ERROR', type(e).__name__, e)
    sys.exit(2)
"""


def norm(s):
    s = s or ""
    # LaTeX is the usual way a correct fraction gets written: \frac{5}{14}, \dfrac{5}{14}
    s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", s)
    return re.sub(r"[\s,]+|\\[()\[\]]", "", s).lower()


NUM_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
             7: "seven", 8: "eight", 9: "nine", 10: "ten", 21: "twenty-one", 30: "thirty"}


def has_num(text, n):
    """A correct answer may spell the number out ('Five minutes')."""
    t = (text or "").lower()
    return re.search(r"\b%d\b" % n, t) is not None or re.search(r"\b%s\b" % NUM_WORDS.get(n, "\0"), t) is not None


def pick_code(text, lang):
    """First fenced block in `lang`, else the first fenced block, else the whole answer."""
    blocks = re.findall(r"```([A-Za-z0-9_+-]*)\n?(.*?)```", text or "", re.S)
    for tag, body in blocks:
        if tag.lower() == lang:
            return body
    if blocks:
        return blocks[0][1]
    return text or ""


def py_run(code, tests_src, timeout=30):
    src = PRELUDE + code + (SUFFIX % {"tests": textwrap.indent(textwrap.dedent(tests_src).strip("\n"), "    ")})
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        r = subprocess.run(["python3", path], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr)[-500:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(path)


PY_TYPES = ("ns", "collections", "itertools", "math", "re", "TypeVar", "Optional", "List",
            "Dict", "Tuple", "Any", "Counter", "deque")


def python_check(code, tests_src, timeout=30):
    ok, out = py_run(code, tests_src, timeout=timeout)
    return ok, {"detail": out.strip()[:300]}


def python_blocks(text):
    """Every python fenced block in order - a good answer often quotes the broken code first.
    An answer with no fence at all is graded as one block (some models return raw code)."""
    blocks = re.findall(r"```([A-Za-z0-9_+-]*)\n?(.*?)```", text or "", re.S)
    out = [b for t, b in blocks if t.lower() in ("python", "py")]
    if out:
        return out
    if blocks:
        return [b for t, b in blocks]
    return [text or ""]


def py_pass_any(text, tests_src, timeout=30):
    """True if ANY python block in the answer passes; the fix need not be the first block."""
    last = {}
    for code in python_blocks(text):
        ok, det = python_check(code, tests_src, timeout=timeout)
        if ok:
            return True, det
        last = det
    return False, last or {"note": "no python code in the answer"}


# ------------------------------------------------------------------ checks

def c_48271(text):
    return "441052127" in norm(text), {}


def c_train(text):
    return has_num(text, 3) and "hour" in (text or "").lower(), {}


def c_roots(text):
    t = (text or "").lower()
    return bool(re.search(r"(x\s*=\s*1\b|=\s*1\s*,|1\s*,\s*3)", t) and has_num(t, 3)), {}


def c_17fact(text):
    return "355687428096000" in norm(text), {}


def c_marbles(text):
    t = norm(text)
    return "5/14" in t or "20/56" in t, {}


def c_gcdlcm(text):
    t = norm(text)
    return "21" in t and "23562" in t, {}


def c_pow5(text):
    t = norm(text).replace("**", "^")
    parts = ["a^5", "5a^4b", "10a^3b^2", "10a^2b^3", "5ab^4", "b^5"]
    return all(p in t for p in parts), {"missing": [p for p in parts if p not in t]}


def c_two_sum(text):
    return py_pass_any(text, """
        f = ns['two_sum']
        for nums, tgt, want in [([2,7,11,15],9,{0,1}), ([3,2,4],6,{1,2}), ([3,3],6,{0,1}), ([1,5,1,5],10,{1,3})]:
            got = f(list(nums), tgt)
            out.append(('case %s/%s' % (nums, tgt), set(got) == want and len(set(got)) == 2))
        """)


def c_reverse_bits(text):
    code = pick_code(text, "c")
    if "reverse_bits" not in code:
        return False, {"note": "no reverse_bits in the answer"}
    src = ('#include <stdio.h>\n#include <stdint.h>\n' + code + """
int main(void){
  struct { uint32_t in; uint32_t out; } t[] = {{0x1u,0x80000000u},{0x80000000u,0x1u},{0x0u,0x0u},
    {0xffffffffu,0xffffffffu},{0x12345678u,0x1e6a2c48u},{0x0000ffffu,0xffff0000u}};
  for (int i=0;i<6;i++){ uint32_t g=reverse_bits(t[i].in); if(g!=t[i].out){ printf("FAIL %08x -> %08x want %08x\\n",t[i].in,g,t[i].out); return 1; } }
  printf("OK\\n"); return 0;
}
""")
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "t.c")
        open(c, "w").write(src)
        r = subprocess.run(["gcc", "-O1", "-o", os.path.join(d, "t"), c], capture_output=True, text=True)
        if r.returncode != 0:
            return False, {"note": "gcc: " + r.stderr[-300:]}
        r = subprocess.run([os.path.join(d, "t")], capture_output=True, text=True, timeout=20)
        return r.returncode == 0, {"detail": (r.stdout + r.stderr)[-200:]}


def c_bash_logs(text):
    code = pick_code(text, "bash").strip()
    code = [ln for ln in code.split("\n") if ln.strip()][-1].strip("`").strip()
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "var", "log")
        os.makedirs(os.path.join(root, "nginx"), exist_ok=True)
        for name, size in [("a.log", 5000), ("nginx/b.log", 9000), ("c.log", 100), ("d.log", 7000),
                           ("e.log", 3000), ("f.log", 8000)]:
            with open(os.path.join(root, name), "wb") as f:
                f.write(b"x" * size)
        cmd = code.replace("/var/log", root)
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30, cwd=d)
        named = [n for n in ("b.log", "f.log", "d.log", "a.log", "e.log") if n in r.stdout]
        return (r.returncode == 0 and len(named) >= 4), {"cmd": cmd[:200], "out": r.stdout[-200:],
                                                         "rc": r.returncode}


def c_ipv4(text):
    return py_pass_any(text, """
        cands = [k for k, v in ns.items() if callable(v) and not k.startswith('_') and k not in
                 ('TypeVar','Optional','List','Dict','Tuple','Any','Counter','deque')]
        out.append(('has function', bool(cands)))
        if cands:
            f = ns[cands[-1]]
            okv = True
            for addr, want in [('192.168.1.1',(192,168,1,1)), ('0.0.0.0',(0,0,0,0)), ('255.255.255.255',(255,255,255,255))]:
                try:
                    okv = okv and tuple(f(addr)) == want
                except Exception as e:
                    okv = False
            out.append(('valid addrs', okv))
            for bad in ['256.1.1.1', '1.2.3', 'a.b.c.d', '1.2.3.4.5', '']:
                try:
                    f(bad); out.append(('reject %r' % bad, False))
                except ValueError:
                    out.append(('reject %r' % bad, True))
                except Exception:
                    out.append(('reject %r (not ValueError)' % bad, False))
        """)


def c_fib(text):
    t = (text or "").lower()
    diag = any(k in t for k in ("exponential", "o(2^", "recursion tree", "recompute", "overlapping",
                                "memo", "cache", "same subproblem"))
    ok, det = py_pass_any(text, """
        cands = [k for k, v in ns.items() if callable(v) and not k.startswith('_') and k not in
                 ('TypeVar','Optional','List','Dict','Tuple','Any','Counter','deque')]
        out.append(('has function', bool(cands)))
        if cands:
            f = ns[cands[-1]]
            out.append(('f(10)=55', f(10) == 55))
            out.append(('f(200) fast', f(200) is not None))
        """, timeout=8)
    return (ok and diag), {"code_ok": ok, "diagnosis": diag, "detail": det.get("detail")}


def c_sql(text):
    t = norm(text).replace("`", "")
    return bool("sum(amount)" in t and "groupbycustomer_id" in t and "2025" in t
                and re.search(r"orderby[^;]*desc", t) and re.search(r"limit3\b", t)), {}


def c_minstack(text):
    return py_pass_any(text, """
        cls = [k for k, v in ns.items() if isinstance(v, type) and not k.startswith('_')]
        out.append(('found class', bool(cls)))
        if cls:
            C = ns[cls[-1]]
            s = C()
            def qmin(st):
                for name in ('getMin', 'get_min', 'min', 'minimum', 'getMinimum', 'peek_min'):
                    if hasattr(st, name):
                        return getattr(st, name)()
                raise AttributeError('no minimum method')
            for v, want in [(5,5),(2,2),(7,2),(1,1)]:
                s.push(v)
                out.append(('min after push %d' % v, qmin(s) == want))
            s.pop()
            out.append(('min after pop', qmin(s) == 2))
            s.pop(); s.pop(); s.pop()
        """)


def c_apples(text):
    return has_num(text, 9), {}


def c_bloops(text):
    t = (text or "").lower()
    return bool(re.search(r"\bno\b", t) and "lazz" in t), {}


def c_river(text):
    t = (text or "").lower()
    return ("goat" in t and "cabbage" in t and has_num(t, 7)), {}


def c_widgets(text):
    t = (text or "").lower()
    return has_num(t, 5) and ("minute" in t or "min" in t), {}


def c_mirror(text):
    return "fdcb" in norm(text), {}


def c_switches(text):
    t = (text or "").lower()
    return (("warm" in t or "heat" in t or "hot" in t) and ("bulb" in t or "lamp" in t)
            and "switch" in t), {}


CHECKS = {0: c_48271, 1: c_train, 2: c_roots, 3: c_17fact, 4: c_marbles, 5: c_gcdlcm,
          6: c_pow5, 7: c_two_sum, 8: c_reverse_bits, 9: c_bash_logs, 10: c_ipv4,
          11: c_fib, 12: c_sql, 13: c_minstack, 14: c_apples, 15: c_bloops, 16: c_river,
          17: c_widgets, 18: c_mirror, 19: c_switches}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    graded = []
    for r in json.load(open(a.results)):
        i = r["i"]
        if r.get("error"):
            graded.append({"i": i, "cat": r["cat"], "correct": False, "note": "request error",
                           "finished": False, "reasoning_tokens": None, "wall_s": None})
            continue
        try:
            ok, note = CHECKS[i](r.get("content") or "")
        except Exception as e:
            ok, note = False, {"grader_error": str(e)[:200]}
        graded.append({"i": i, "cat": r["cat"], "correct": bool(ok), "note": note,
                       "finished": r.get("finished"), "reasoning_tokens": r.get("reasoning_tokens"),
                       "wall_s": r.get("wall_s")})
    c = sum(1 for g in graded if g["correct"])
    print("GRADED %s %d/%d correct" % (a.results, c, len(graded)))
    for g in graded:
        if not g["correct"]:
            print("  MISS %2d %-7s %s" % (g["i"], g["cat"], str(g.get("note"))[:150]))
    if a.out:
        json.dump(graded, open(a.out, "w"), indent=1)
        print("wrote", a.out)


main()
