#!/usr/bin/env python3
"""Drives one llama-server under tools/server/bench/alloc-live.c and takes a dump at each phase.

usage: alloc-live-drive.py --bin DIR --model GGUF --port P --out DIR --tag T [--phase1 KxTxN] [--phase2 KxTxN]
                           [--threads 8] [--trace 1] [--gdb 0] [--big KxN] [--max-tokens 32] [--env K=V] -- [server args]

Each phase runs K new conversations of T turns each; a turn's user message is about N tokens of distinct words
(a 2k-token system prompt is shared), sent through /v1/chat/completions with cache_prompt on, 6 at a time.
--big KxN adds K POST /tokenize of about N tokens after each phase, 12 at a time: the HTTP path's load of a
production-sized body without a prefill behind it. The server runs from <bin>, where libllama-alloc-live.so
must be; its log goes to <out>/<tag>.log.
Before the phases, after each one and after 10 idle seconds it writes RssAnon, RssShmem, VmRSS and the thread
count to <out>/<tag>.status and signals a dump (SIGUSR2) to <out>/<tag>.d.<n>.
"""
import argparse
import concurrent.futures
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import json

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point home "
         "water room mother area money story fact month lot right study book eye job word business issue side kind head "
         "house service friend father power hour game line end member law car city community name president team minute "
         "idea kid body information back parent face others level office door health person art war history party result "
         "change morning reason research girl guy moment air teacher force education foot boy age policy process music "
         "market sense nation plan college interest death experience effect use class control care field development "
         "role effort rate heart drug show leader light voice wife police mind price report decision son view "
         "relationship town road arm difference value building action model season society tax director position "
         "player record paper space ground form event official matter center couple site project activity star table "
         "need court oil situation cost industry figure street image phone data picture practice piece land product "
         "doctor wall patient worker news test movie north love support technology step baby computer type attention "
         "film tree source truth performance radio recognition board oven shirt pupil money dollar").split()
SYSTEM = ("You are a careful assistant. " + " ".join(WORDS[i * 7 % len(WORDS)] for i in range(2000)) + " ")
SYSTEM_TOKENS = 2000


def words(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n)) + "."


def status(pid):
    st = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith(("RssAnon", "RssShmem", "RssFile", "VmRSS", "VmLck", "VmSwap", "Threads")):
                k, v = line.split(":", 1)
                st[k] = int(v.split()[0]) * (1024 if k != "Threads" else 1)
    return st


class Dump:
    def __init__(self, path):
        self.path, self.n = path, 0

    def take(self, pid):
        n = self.n
        os.kill(pid, signal.SIGUSR2)
        p = f"{self.path}.{n}"
        t0 = time.time()
        while not os.path.exists(p) and time.time() - t0 < 60:
            time.sleep(0.05)
        last, stable = -1, 0
        while time.time() - t0 < 120:
            sz = os.path.getsize(p) if os.path.exists(p) else -1
            if sz == last:
                stable += 1
                if stable >= 6:
                    break
            else:
                stable = 0
            last = sz
            time.sleep(0.1)
        self.n += 1
        return os.path.getsize(p)


def http(port, method, path, data=None, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method,
                                 data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def conversation(port, seed, turns, n_tokens, max_tokens, stream, tools):
    rng = random.Random(seed)
    msgs = [{"role": "system", "content": SYSTEM}]
    out = []
    for t in range(turns):
        msgs.append({"role": "user", "content": f"Turn {t}. Write about: " + words(rng, int(n_tokens * 0.75))})
        body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "cache_prompt": True, "stream": stream,
                "seed": seed * 100 + t}
        if tools and t == 0:
            body["tools"] = [{"type": "function", "function": {"name": "lookup", "description": "look a word up",
                                                               "parameters": {"type": "object", "properties": {"word": {"type": "string"}},
                                                                              "required": ["word"]}}}]
        if stream:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", method="POST",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            text = ""
            with urllib.request.urlopen(req, timeout=1800) as r:
                for line in r:
                    line = line.decode(errors="replace").strip()
                    if line.startswith("data: ") and line != "data: [DONE]":
                        try:
                            delta = json.loads(line[6:])["choices"][0]["delta"]
                        except Exception:
                            continue
                        text += delta.get("content") or ""
        else:
            _, raw = http(port, "POST", "/v1/chat/completions", body)
            text = json.loads(raw)["choices"][0]["message"].get("content") or ""
        out.append(len(text))
        msgs.append({"role": "assistant", "content": text[:400]})
        msgs.append({"role": "user", "content": "Continue: " + words(rng, int(n_tokens * 0.25))})
        if t == turns - 1:
            break
    return out


def big_bodies(port, k, n, threads):
    """k POST /tokenize of about n tokens of text each, `threads` at a time: the HTTP path's JSON and tokenizer load
    of production-sized bodies, without a prefill behind it"""
    rng = random.Random(4242)
    bodies = [{"content": words(rng, int(n * 0.75)), "add_special": True} for _ in range(k // 8 + 1)]
    t0 = time.time()

    def one(i):
        http(port, "POST", "/tokenize", bodies[i % len(bodies)], timeout=600)

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(one, range(k)))
    return time.time() - t0


def run_phase(port, first_seed, k, t, n, threads, stream_frac, tools_frac, max_tokens=32):
    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(conversation, port, first_seed + i, t, n, max_tokens, (i % 100) < stream_frac * 100, (i % 100) < tools_frac * 100)
                for i in range(k)]
        for f in concurrent.futures.as_completed(futs):
            f.result()
            done += 1
            if done % 10 == 0:
                print(f"  {done}/{k} conversations, {time.time() - t0:.0f} s", flush=True)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--phase1", default="40x2x2000")
    ap.add_argument("--phase2", default="40x2x2000")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--stream", type=float, default=0.5)
    ap.add_argument("--tools", type=float, default=0.1)
    ap.add_argument("--idle-s", type=float, default=10.0)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--big", default="0x0", help="KxN: K /tokenize bodies of about N tokens after each phase, 12 at a time")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--trace", type=int, default=1, help="0: run without the tracer and without dumps")
    ap.add_argument("--gdb", type=int, default=0, help="1: under gdb -batch, which prints every stack on a crash")
    ap.add_argument("server", nargs="*")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = dict(os.environ)
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v
    # line-buffered logs through the coreutils stdbuf library itself (a crash keeps its last lines): the stdbuf
    # command would replace LD_PRELOAD and drop the tracer
    pre = ["/usr/libexec/rust-coreutils/libstdbuf.so"]
    env["_STDBUF_O"], env["_STDBUF_E"] = "L", "L"
    if args.trace:
        pre.append(os.path.join(args.bin, "libllama-alloc-live.so"))
        env["AS_OUT"] = os.path.join(args.out, f"{args.tag}.d")
    env["LD_PRELOAD"] = ":".join(pre)
    # a dump of an earlier run with this tag would be taken for this one's
    for f in os.listdir(args.out):
        if f.startswith(f"{args.tag}.d."):
            os.remove(os.path.join(args.out, f))
    srv_cmd = [os.path.join(args.bin, "llama-server"), "--host", "127.0.0.1", "--port", str(args.port)] + args.server
    cmd = srv_cmd
    if args.gdb:
        cmd = ["gdb", "-q", "-batch", "-ex", "set pagination off", "-ex", "set print thread-events off", "-ex", "handle SIGUSR2 nostop noprint pass",
               "-ex", "run", "-ex", "thread apply all bt 30", "--args"] + srv_cmd
    log = open(os.path.join(args.out, f"{args.tag}.log"), "wb")
    srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=args.bin)
    dump = Dump(env.get("AS_OUT", "/dev/null"))
    st = open(os.path.join(args.out, f"{args.tag}.status"), "w")

    def server_pid():
        if not args.gdb:
            return srv.pid
        with open(f"/proc/{srv.pid}/task/{srv.pid}/children") as f:
            return int(f.read().split()[0])

    def mark(label):
        time.sleep(1.5)   # let the last response's frees land
        pid = server_pid()
        s = status(pid)
        sz = dump.take(pid) if args.trace else 0
        line = (f"{time.time() - t0:7.1f} s {label:12s} RssAnon {s['RssAnon'] / 2**20:8.1f} MiB  RssShmem {s['RssShmem'] / 2**20:7.1f}  "
                f"RssFile {s['RssFile'] / 2**20:7.1f}  VmRSS {s['VmRSS'] / 2**20:8.1f} MiB  lck {s['VmLck'] / 2**20:6.1f}  "
                f"threads {s['Threads']:3d}  dump {dump.n - 1} ({sz // 1024} KiB)")
        print(line, flush=True)
        st.write(line + "\n")
        st.flush()

    t0 = time.time()
    try:
        while True:
            try:
                if http(args.port, "GET", "/health", timeout=5)[0] == 200:
                    break
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            if srv.poll() is not None:
                print("server exited", srv.returncode)
                sys.exit(1)
            if time.time() - t0 > 1800:
                print("server did not come up")
                sys.exit(1)
            time.sleep(0.5)
        mark("after load")
        seed = 1
        for name, spec in (("phase1", args.phase1), ("phase2", args.phase2)):
            k, t, n = (int(x) for x in spec.split("x"))
            dt = run_phase(args.port, seed, k, t, n, args.threads, args.stream, args.tools, args.max_tokens)
            print(f"{name}: {k} conversations x {t} turns x {n} tokens in {dt:.0f} s", flush=True)
            kb, nb = (int(x) for x in args.big.split("x"))
            if kb > 0:
                db = big_bodies(args.port, kb, nb, 12)
                print(f"{name} bodies: {kb} /tokenize of about {nb} tokens, 12 at a time, in {db:.0f} s", flush=True)
            mark(name)
            seed += k
        time.sleep(args.idle_s)
        mark("idle")
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
        st.close()
        log.close()


if __name__ == "__main__":
    main()
