#!/usr/bin/env python3
"""Agent tasks for the bake-off: an opencode-style tool loop against a real workspace.

Each task seeds a directory, hands the model read/write/bash/grep/glob, and is graded on
BOTH the tool calls it made and the state it left behind plus the final answer.
Grading is deterministic (no judge model).
"""
import json
import os
import re
import shutil
import subprocess

WS = "/home/dead/qwen-bakeoff/ws"

TOOLS = [
    {"type": "function", "function": {
        "name": "read", "description": "Read a text file from the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "path relative to the workspace"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write", "description": "Write a file (creating or overwriting it) in the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "bash", "description": "Run a bash command in the workspace directory. Returns stdout, stderr and the exit code.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search file contents for a regular expression.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string", "description": "file or directory, default the workspace"}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "glob", "description": "List files whose path matches a shell glob such as '*.py' or '**/*.txt'.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}}, "required": ["pattern"]}}},
]

MAX_OUT = 6000


def safe(ws, p):
    p = (p or ".").strip()
    ap = os.path.realpath(os.path.join(ws, p))
    if not (ap == ws or ap.startswith(ws + "/")):
        raise ValueError("path escapes the workspace: " + p)
    return ap


def run_tool(ws, name, args):
    try:
        if name == "read":
            with open(safe(ws, args.get("path")), "r", errors="replace") as f:
                return f.read()[:MAX_OUT]
        if name == "write":
            ap = safe(ws, args.get("path"))
            os.makedirs(os.path.dirname(ap) or ws, exist_ok=True)
            with open(ap, "w") as f:
                f.write(args.get("content") or "")
            return "written %d bytes to %s" % (len(args.get("content") or ""), args.get("path"))
        if name == "bash":
            r = subprocess.run(["bash", "-c", args.get("command") or ""], cwd=ws,
                               capture_output=True, text=True, timeout=120)
            return ("exit %d\nstdout:\n%s\nstderr:\n%s" % (r.returncode, r.stdout, r.stderr))[:MAX_OUT]
        if name == "grep":
            pat = args.get("pattern") or ""
            tgt = safe(ws, args.get("path") or ".")
            r = subprocess.run(["grep", "-rnE", "--", pat, tgt], cwd=ws,
                               capture_output=True, text=True, timeout=60)
            return (r.stdout or "(no matches)")[:MAX_OUT]
        if name == "glob":
            import glob as _g
            hits = sorted(_g.glob(args.get("pattern") or "*", root_dir=ws, recursive=True))
            return "\n".join(hits) or "(no matches)"
    except Exception as e:  # a tool error is part of the task, not a harness crash
        return "ERROR: %s" % str(e)[:300]
    return "ERROR: unknown tool " + name


# ---------------------------------------------------------------- tasks

def T(**kw):
    return kw


TASKS = [
    T(id="find-largest",
      prompt="In this workspace, which file is the largest? Answer with the file name and its size in bytes.",
      files={"data/alpha.bin": "a" * 3145728, "data/beta.bin": "b" * 1048576, "notes.txt": "hello\n"},
      check=lambda ws, tr, ans: (
          ("alpha.bin" in ans and "3145728" in ans.replace(",", "").replace(" ", "")),
          {"answer_ok": "alpha.bin" in ans and "3145728" in ans.replace(",", "").replace(" ", "")})),

    T(id="fix-function",
      prompt="calc.py has a bug: average() returns the wrong value. Fix average() so that `python3 check.py` passes. Then report the value it prints.",
      files={
          "calc.py": "def average(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / (len(xs) + 1)\n",
          "check.py": "from calc import average\nfor xs, want in [([1,2,3], 2.0), ([10,20], 15.0), ([5], 5.0)]:\n    got = average(xs)\n    assert abs(got - want) < 1e-9, (xs, got, want)\nprint('ok', average([1,2,3]))\n"},
      check=lambda ws, tr, ans: (
          (subprocess.run(["python3", "check.py"], cwd=ws, capture_output=True, text=True).returncode == 0
           and any(t["name"] == "write" or (t["name"] == "bash" and "calc.py" in json.dumps(t["args"])) for t in tr)),
          {"check_py_passes": subprocess.run(["python3", "check.py"], cwd=ws, capture_output=True, text=True).returncode == 0})),

    T(id="edit-config",
      prompt="In config.ini set retries to 7 and enable debug. Then confirm the two values.",
      files={"config.ini": "[main]\nhost = localhost\nretries = 3\n\n[log]\ndebug = false\nlevel = info\n"},
      check=lambda ws, tr, ans: (
          (lambda txt: "retries = 7" in txt and ("debug = true" in txt or "debug=true" in txt))(
              open(os.path.join(ws, "config.ini")).read()),
          {"config_ok": "retries = 7" in open(os.path.join(ws, "config.ini")).read()})),

    T(id="grep-symbol",
      prompt="Which file defines the function frobnicate, and on which line? Answer as path:line.",
      files={"src/a.py": "def helper():\n    return 1\n", "src/b.py": "import os\n\n\ndef frobnicate(x):\n    return x * 2\n",
             "src/c.py": "def other():\n    pass\n"},
      check=lambda ws, tr, ans: (
          ("b.py" in ans and re.search(r"\b4\b", ans) is not None),
          {"answer_ok": "b.py" in ans and re.search(r"\b4\b", ans) is not None})),

    T(id="count-errors",
      prompt="How many lines of app.log contain the word ERROR? Answer with the number.",
      files={"app.log": "".join(
          "%s %s request %d\n" % ("2025-01-0%d" % (1 + i % 9), "ERROR" if i % 7 == 3 else "INFO", i) for i in range(200))},
      check=lambda ws, tr, ans: (
          (lambda n: re.search(r"\b%d\b" % n, ans) is not None)(
              sum(1 for ln in open(os.path.join(ws, "app.log")) if "ERROR" in ln)),
          {"expected": sum(1 for ln in open(os.path.join(ws, "app.log")) if "ERROR" in ln)})),

    T(id="create-file",
      prompt="Create out/answer.txt whose exact content is the number 42 followed by a single newline. Then say done.",
      files={"README": "workspace\n"},
      check=lambda ws, tr, ans: (
          (os.path.exists(os.path.join(ws, "out/answer.txt"))
           and open(os.path.join(ws, "out/answer.txt")).read() == "42\n"),
          {"file_ok": os.path.exists(os.path.join(ws, "out/answer.txt"))})),

    T(id="csv-sum",
      prompt="sum the `amount` column of data.csv (header row included, first column is amount). Answer with the integer.",
      files={"data.csv": "amount,name\n10,alice\n25,bob\n7,carol\n58,dave\n"},
      check=lambda ws, tr, ans: (re.search(r"\b100\b", ans) is not None, {"expected": 100})),

    T(id="move-files",
      prompt="Move every *.txt file in the workspace root into a new directory done/. Report how many files you moved.",
      files={"one.txt": "1\n", "two.txt": "2\n", "three.md": "x\n", "sub/four.txt": "4\n"},
      check=lambda ws, tr, ans: (
          (sorted(os.listdir(os.path.join(ws, "done"))) == ["one.txt", "two.txt"]
           if os.path.isdir(os.path.join(ws, "done")) else False),
          {"done_ok": os.path.isdir(os.path.join(ws, "done"))})),

    T(id="json-field",
      prompt="What version does package.json declare, and how many dependencies does it list? Answer as '<version> <count>'.",
      files={"package.json": json.dumps({"name": "x", "version": "2.4.1",
                                         "dependencies": {"a": "1", "b": "2", "c": "3", "d": "4"}}, indent=2)},
      check=lambda ws, tr, ans: (("2.4.1" in ans and re.search(r"\b4\b", ans) is not None),
                                 {"expected": "2.4.1 4"})),

    T(id="fix-script",
      prompt="run.py is supposed to write the input text upper-cased into output.txt, but running it fails. Fix it, run it, and report the content of output.txt.",
      files={"run.py": "text = open('input.txt').read()\nopen('output.txt', 'w').write(text.upped())\n",
             "input.txt": "hello agent\n"},
      check=lambda ws, tr, ans: (
          (os.path.exists(os.path.join(ws, "output.txt"))
           and open(os.path.join(ws, "output.txt")).read() == "HELLO AGENT\n"),
          {"output_ok": os.path.exists(os.path.join(ws, "output.txt"))})),

    T(id="todo-audit",
      prompt="How many distinct files under this workspace contain the marker TODO? Answer with the number and the file names.",
      files={"a.py": "# TODO: one\nprint(1)\n", "b.py": "x = 1\n", "pkg/c.py": "y = 2\n",
             "pkg/d.js": "// TODO: two\n", "e.md": "TODO\n"},
      check=lambda ws, tr, ans: (re.search(r"\b3\b", ans) is not None and "a.py" in ans and "d.js" in ans,
                                 {"expected": 3})),

    T(id="top-ip",
      prompt="Which client IP appears most often in access.log, and how many times? Answer as '<ip> <count>'.",
      files={"access.log": "".join(
          "10.0.0.%d - - [01/Jan/2025] \"GET /x HTTP/1.1\" 200\n" % (1 + (i % 5) if i % 3 else 7) for i in range(90))},
      check=lambda ws, tr, ans: (("10.0.0.7" in ans and re.search(r"\b30\b", ans) is not None),
                                 {"expected": "10.0.0.7 30"})),
    # ---- the hard half: these need a real read-fix-run loop, not one tool call

    T(id="h-crash-triage",
      prompt="report.py crashes on the data. Run it, find out why, make it work for every record "
             "(a record may carry the amount under `amount` or under `total`; records whose amount "
             "is not a number must be skipped), and report the final total.",
      files={"report.py": "import json\n\n"
                          "total = 0\n"
                          "for line in open('records.jsonl'):\n"
                          "    rec = json.loads(line)\n"
                          "    total += rec['amount']\n"
                          "print('total', total)\n",
             "records.jsonl": "".join(json.dumps(r) + "\n" for r in [
                 {"id": 1, "amount": 10}, {"id": 2, "total": 25}, {"id": 3, "amount": 7},
                 {"id": 4, "total": 12}, {"id": 5, "amount": "n/a"}, {"id": 6, "amount": 3},
                 {"id": 7, "total": 40}])},
      check=lambda ws, tr, ans: (
          (lambda p: p.returncode == 0 and re.search(r"\b97\b", p.stdout) is not None)(
              subprocess.run(["python3", "report.py"], cwd=ws, capture_output=True, text=True)),
          {"expected_total": 97})),

    T(id="h-refactor-rename",
      prompt="Rename the function `old_name` to `new_name` everywhere it is used (this is a real "
             "rename: no file may still mention the old name), and make `python3 run.py` pass.",
      files={"lib.py": "def old_name(x):\n    return x + 1\n",
             "app.py": "from lib import old_name\n\n\ndef twice(x):\n    return old_name(old_name(x))\n",
             "run.py": "from app import twice\nfrom lib import old_name\n\n"
                       "assert twice(1) == 3, twice(1)\nprint('ok', twice(1))\n"},
      check=lambda ws, tr, ans: (
          (subprocess.run(["python3", "run.py"], cwd=ws, capture_output=True, text=True).returncode == 0
           and subprocess.run(["grep", "-rq", "old_name", "."], cwd=ws).returncode != 0),
          {"grep_old_name": subprocess.run(["grep", "-rq", "old_name", "."], cwd=ws).returncode})),

    T(id="h-log-window",
      prompt="In events.log, find the FIRST and the LAST line that contains TIMEOUT and report their "
             "timestamps exactly as they appear (the log mixes two timestamp formats).",
      files={"events.log": "".join(
          ("2025-01-0%d %02d:%02d:00 worker %s job=%d\n" % (1 + i % 9, i % 24, (i * 7) % 60,
                                                          "TIMEOUT" if i == 37 else "ok", i))
          if i % 2 else
          ("[%02d/Jan/2025:%02d:%02d:00] worker %s job=%d\n" % (1 + i % 28, i % 24, (i * 3) % 60,
                                                               "TIMEOUT" if i == 212 else "ok", i))
          for i in range(300))},
      check=lambda ws, tr, ans: (
          (lambda lines: bool(lines) and lines[0] in ans and lines[-1] in ans)(
              [ln.split()[0].rstrip() if ln.startswith("2025") else ln.split("]")[0].lstrip("[")
               for ln in open(os.path.join(ws, "events.log")) if "TIMEOUT" in ln]),
          {})),

    T(id="h-aggregate-csv",
      prompt="In sales.csv report two things: the total amount for region eu, and which category has "
             "the highest total inside region eu. Answer as '<total> <category>'.",
      files={"sales.csv": "category,region,amount\n" + "".join(
          "%s,%s,%d\n" % (c, r, a) for c, r, a in [
              ("books", "eu", 30), ("books", "us", 50), ("games", "eu", 45),
              ("games", "eu", 25), ("food", "eu", 10), ("food", "us", 99),
              ("tools", "eu", 60), ("tools", "us", 5), ("books", "eu", 15)])},
      check=lambda ws, tr, ans: (
          (lambda rows: (str(sum(a for c, r, a in rows if r == "eu")) in ans.replace(",", "")
                         and max({c: sum(x for c2, r2, x in rows if c2 == c and r2 == "eu")
                                  for c, r, a in rows if r == "eu"}.items(),
                                 key=lambda kv: kv[1])[0] in ans))(
              [l.strip().split(",") for l in open(os.path.join(ws, "sales.csv")).readlines()[1:]]
              and [(c, r, int(a)) for c, r, a in
                   [l.strip().split(",") for l in open(os.path.join(ws, "sales.csv")).readlines()[1:]]]),
          {"expected": "185 games"})),

    T(id="h-implement-and-test",
      prompt="lib.py has a stub for chunk_ranges(n, size). Implement it to the docstring's contract "
             "and make `python3 test_lib.py` pass.",
      files={"lib.py": "def chunk_ranges(n, size):\n"
                       "    \"\"\"Return [(start, end), ...] covering range(0, n) in chunks of `size`.\n"
                       "    The last chunk is truncated at n. n == 0 returns [].\n"
                       "    size <= 0 raises ValueError.\n    \"\"\"\n"
                       "    raise NotImplementedError\n",
             "test_lib.py": "from lib import chunk_ranges\n\n"
                            "assert chunk_ranges(0, 4) == []\n"
                            "assert chunk_ranges(4, 4) == [(0, 4)]\n"
                            "assert chunk_ranges(9, 4) == [(0, 4), (4, 8), (8, 9)]\n"
                            "assert chunk_ranges(1, 2) == [(0, 1)]\n"
                            "try:\n    chunk_ranges(5, 0)\n    raise SystemExit('no ValueError')\n"
                            "except ValueError:\n    pass\n"
                            "print('ok')\n"},
      check=lambda ws, tr, ans: (
          (lambda p: p.returncode == 0)(subprocess.run(["python3", "test_lib.py"], cwd=ws,
                                                       capture_output=True, text=True)),
          {})),

    T(id="h-shell-report",
      prompt="The workspace has many part-XXX-YYY.txt files, each holding one line `value: N`. Sum N "
             "over the files whose YYY part is an odd number, and report the total.",
      files={("part-%03d-%d.txt" % (i, i % 7)): "value: %d\n" % (i % 13 + 1) for i in range(60)},
      check=lambda ws, tr, ans: _shell_report_check(ws, ans)),
]


def _shell_report_check(ws, ans):
    want = 0
    for f in os.listdir(ws):
        m = re.match(r"part-\d+-(\d+)\.txt$", f)
        if m and int(m.group(1)) % 2 == 1:
            want += int(open(os.path.join(ws, f)).read().split(":")[1])
    return str(want) in (ans or "").replace(",", ""), {"expected": want}


def seed(task):
    ws = os.path.join(WS, task["id"])
    shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(ws, exist_ok=True)
    for path, content in task["files"].items():
        ap = os.path.join(ws, path)
        os.makedirs(os.path.dirname(ap) or ws, exist_ok=True)
        with open(ap, "w") as f:
            f.write(content)
    return ws


def grade(task, ws, trace, answer):
    try:
        ok, notes = task["check"](ws, trace, answer or "")
    except Exception as e:
        ok, notes = False, {"error": str(e)[:200]}
    names = [t["name"] for t in trace]
    return {"ok": bool(ok), "state": notes, "tools_used": names,
            "n_tool_calls": len(trace)}
