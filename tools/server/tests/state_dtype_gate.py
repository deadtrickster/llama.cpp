#!/usr/bin/env python3
"""The state-dtype quality gate: a checkpoint saved narrow, restored, and scored against f32 and a never-saved run.

At each depth one fixed text is put through the disk tier four ways on one card:

  live    no cache dir. the conversation as its own prefill left it. the reference path.
  f32     one lifetime writes the record (--cache-tier-state-dtype f32), a fresh lifetime restores it.
  bf16    the same, through bf16, which halves the record's state stream.
  f8      the same, through f8, which quarters it (e4m3 with one absmax float scale in front of each row).

Scoring asks the server for `logprobs`, which it fills from the raw logits before any sampler runs
(get_token_probabilities -> llama_get_logits_ith), so the reported top-K is the model's own distribution
at T=1 whatever the samplers are. top_k 1 makes the path deterministic. Two numbers come out of it: the KLD
of the next-token distributions over the positions all arms reach with the same context, and the first
position where the greedy paths split. --forced adds a second pass that walks one arm's path token by token
with a logit bias, which keeps all arms at the same position even after their paths diverge.

Every user of the card takes its lock, so the whole run holds it, and nothing here writes outside --work.

usage, card 2, three depths, then the same at max depth:
  python3 state_dtype_gate.py --model /build/models/Qwen3.8-Flash-Next-Q8_0/mtp-Qwen3.8-Flash-Next-Q8_0.gguf \
      --depths 16384,65536 --out /build/tmp/bf16-states/gate.json
  python3 state_dtype_gate.py --model MODEL --probe 131072,98304,81920   # what actually fits
"""

import argparse
import fcntl
import glob
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time

import requests

# one fixed text, repeated and trimmed to the depth: no model output, so the prompt is the same for every arm
PARAS = [
    "The river ran low that summer and the mill wheel turned only when the wind came down the valley from the "
    "north, so the miller kept a second ledger of the days it turned and the days it did not, and at the end of "
    "the season he found the two ledgers disagreed by eleven days.",
    "Nobody in the village could say when the old bridge had been built, only that the stone under the third "
    "arch was warmer in the morning than the stone beside it, and that the bell in the tower rang a note of its "
    "own when the water was high enough to reach the second course.",
    "The cart came down the lane every second Thursday with salt, rope, lamp oil and letters, and the children "
    "learned to read the letters by the shape of the seal rather than the hand, so that a letter from the coast "
    "was known before it was opened.",
    "In the archive below the sacristy there were two chests of accounts, one in a hand that stopped in spring "
    "and one that began in autumn, and the gaps between them were marked with a small cross that no one alive "
    "could explain.",
    "She measured the tide with a notched stake and a slate, and wrote the numbers twice, once for the record "
    "and once for herself, and the two copies differed only in where the ink had run.",
]

STATE_SIZE_RE = re.compile(r"(spilled|saved|writing) [^\n]*?MiB")

# the arms of every pass: `live` has no disk tier at all and is the reference; every other name is a dtype, whose
# record one lifetime writes and a fresh lifetime of the same name restores
ARMS = ("live", "f32", "bf16", "f8")

# the comparisons the gate reports: each narrowed dtype against the restored f32 record, and the restored f32
# record against a run that never left its own prefill
PAIRS = (("bf16", "f32"), ("f8", "f32"), ("f32", "live"), ("f8", "live"))


def arm_cache(args, depth, dtype):
    """the directory of one arm: None for the arm that has no disk tier"""
    return None if dtype is None else f"{args.work}/d{depth}-{dtype}"


def arm_dtype(name):
    return None if name == "live" else name


def free_port(base):
    for p in range(base, base + 60):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port in the block")


class Server:
    """One llama-server lifetime. cache_dir None means no disk tier at all, which is the never-saved arm."""

    def __init__(self, args, name, depth, dtype=None, cache_dir=None, wt_tokens=0, extra=None):
        self.args = args
        self.name = name
        self.dtype = dtype
        self.cache_dir = cache_dir
        self.log_path = os.path.join(args.work, f"{name}-{depth}.log")
        self.log = open(self.log_path, "w")
        self.port = free_port(args.port_base)
        n_ctx = depth + args.score + 2048
        cmd = [
            args.bin, "--model", args.model, "--alias", "state-gate", "--offline",
            "--host", "127.0.0.1", "--port", str(self.port), "--no-ui", "--no-slots",
            "-c", str(n_ctx), "-b", "2048", "-ub", "512", "-np", "1", "--kv-unified",
            "-ngl", str(args.ngl), "-t", str(args.threads), "--seed", "42",
            "--cache-tier-state-dtype", dtype or "f32",
            "--cache-ram", str(args.cache_ram_mib), "--cache-tier-disk-mib", str(args.cache_disk_mib),
            "--cache-tier-group-tokens", "256", "--cache-tier-wt-tokens", str(wt_tokens),
            "--cache-tier-write-at-reply-end", "off",
        ]
        if cache_dir is not None:
            cmd += ["--slot-save-path", cache_dir]
        if extra:
            cmd += extra
        cmd += args.extra_server_arg
        self.cmd = cmd
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.card)}
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        self._wait_healthy()

    def _wait_healthy(self):
        deadline = time.time() + self.args.load_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name}: server died ({self.proc.returncode}):\n" + self.text()[-2500:])
            try:
                r = requests.get(f"http://127.0.0.1:{self.port}/health", timeout=3)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(0.4)
        raise RuntimeError(f"{self.name}: never became healthy")

    def completion(self, prompt, n_predict, logprobs=0, logit_bias=None):
        body = {
            "prompt": prompt, "n_predict": n_predict, "cache_prompt": True,
            "samplers": ["top_k"], "top_k": 1, "seed": 42,
        }
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = logprobs
        if logit_bias:
            body["logit_bias"] = logit_bias
        r = requests.post(f"http://127.0.0.1:{self.port}/completion", json=body, timeout=self.args.req_timeout)
        r.raise_for_status()
        return r.json()

    def tokenize(self, text):
        r = requests.post(f"http://127.0.0.1:{self.port}/tokenize",
                          json={"content": text, "add_special": True}, timeout=120)
        r.raise_for_status()
        return r.json()["tokens"]

    def text(self):
        self.log.flush()
        with open(self.log_path, "r", errors="replace") as f:
            return f.read()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def build_prompt(server, depth):
    """The fixed text, tokenized once with the BOS the server would add, cut to exactly `depth` ids.

    It grows by what is still missing rather than by a fixed slab, and it gives up: a step that overshoots
    sends a body the HTTP layer refuses (httplib's cap is 100 MB), and a tokenizer that answers with
    nothing at all would otherwise loop for minutes getting slower every time.
    """
    text = " ".join(PARAS * (1 + depth // 900))
    for _ in range(64):
        ids = server.tokenize(text)
        if len(ids) >= depth:
            return ids[:depth]
        if len(ids) == 0:
            raise RuntimeError("/tokenize returned no ids at all")
        text += " " + " ".join(PARAS * max(1, (depth - len(ids)) // 900))
    raise RuntimeError(f"corpus did not reach {depth} tokens (last {len(ids)})")


def record_bytes(cache_dir):
    """What the tier left behind: the record files, and the pack files the rows went into."""
    recs = sorted(glob.glob(os.path.join(cache_dir, "*.spill")))
    packs = sorted(glob.glob(os.path.join(cache_dir, "**", "*.pack"), recursive=True))
    out = {"records": len(recs), "record_bytes": sum(os.path.getsize(p) for p in recs)}
    if packs:
        out["pack_bytes"] = sum(os.path.getsize(p) for p in packs)
    return out


def state_sizes(log_text):
    """The server's own numbers for the state it wrote, in MiB, from the spill and write-through lines."""
    return [float(x) for x in re.findall(r"(?:main|state|non-row state)[^0-9]*([0-9]+\.[0-9]+) MiB", log_text)]


def restored_tokens(log_text):
    return [int(x) for x in re.findall(r"L2: restored\s+(\d+)\s+tokens", log_text)]


def dist_from(item):
    """The top-K of one position, as token -> logprob, from a content entry's top_logprobs."""
    return {e["id"]: e["logprob"] for e in item.get("top_logprobs", []) if e["logprob"] is not None}


def kld(p, q):
    """D(P||Q) over the union of the two top-K sets plus one tail bucket.

    A token in one arm's top-K and not the other's gets the other arm's smallest reported probability, which
    is an upper bound on it, so the result is a lower bound on the true divergence. The tail bucket is the
    mass neither top-K names.
    """
    lo_p = min(p.values())
    lo_q = min(q.values())
    total = 0.0
    mp = 0.0
    mq = 0.0
    for tok in set(p) | set(q):
        lp = p.get(tok, lo_p)
        lq = q.get(tok, lo_q)
        pp = math.exp(lp)
        qq = math.exp(lq)
        mp += pp
        mq += qq
        total += pp * (lp - lq)
    tp = max(0.0, 1.0 - mp)
    tq = max(0.0, 1.0 - mq)
    if tp > 0.0 and tq > 0.0:
        total += tp * (math.log(tp) - math.log(tq))
    return total


def first_mismatch(a, b, limit):
    for i in range(min(len(a), len(b), limit)):
        if a[i] != b[i]:
            return i
    return -1


def score_pair(arms, a, b, limit):
    """KLD of arm a against arm b, at the positions where their paths are still the same."""
    pa, pb = arms[a]["probs"], arms[b]["probs"]
    n = min(len(pa), len(pb), limit)
    vals = [kld(pa[i], pb[i]) for i in range(n)]
    ta, tb = arms[a].get("tokens", []), arms[b].get("tokens", [])
    dl = [abs(pa[i].get(ta[i], -87.0) - pb[i].get(tb[i], -87.0))
          for i in range(min(n, len(ta), len(tb))) if ta[i] == tb[i]]
    if not vals:
        return {"positions": 0}
    return {
        "positions": len(vals),
        "mean_nats": sum(vals) / len(vals),
        "max_nats": max(vals),
        "mean_abs_dlogprob_ref": (sum(dl) / len(dl)) if dl else None,
        "top_logprobs": arms[a]["top_k"],
    }


def greedy_pass(args, depth, prompt):
    """One lifetime per arm, one greedy request of --score tokens with logprobs on."""
    arms = {}
    for name in ARMS:
        dtype = arm_dtype(name)
        srv = Server(args, f"greedy-{name}", depth, dtype=dtype, cache_dir=arm_cache(args, depth, dtype))
        try:
            res = srv.completion(prompt, args.score, logprobs=args.top_k_probs)
        finally:
            log = srv.text()
            srv.stop()
        # this endpoint has no `choices` and leaves `tokens` empty: every generated id and the top-K behind
        # it arrive in completion_probabilities, one entry per position, filled before the sampler runs
        cp = res.get("completion_probabilities", [])[:args.score]
        arms[name] = {
            "tokens": [e["id"] for e in cp],
            "probs": [dist_from(e) for e in cp],
            "top_k": args.top_k_probs,
            "prompt_n": res["timings"]["prompt_n"],
            "prompt_ms": res["timings"]["prompt_ms"],
            "restored": restored_tokens(log),
        }
        print(f"  d{depth} greedy/{name:4s} prompt_n {arms[name]['prompt_n']:7d} "
              f"restored {arms[name]['restored']} generated {len(cp)}", flush=True)
    return arms


def forced_pass(args, depth, prompt, ref):
    """Walk the live arm's path one token per request, every arm at the same position.

    The next token is pinned with a logit bias so no arm wanders off the reference, and the reported
    distribution is taken before sampling, so the bias does not touch what is measured.
    """
    out = {}
    for name in ARMS:
        dtype = arm_dtype(name)
        srv = Server(args, f"forced-{name}", depth, dtype=dtype, cache_dir=arm_cache(args, depth, dtype))
        per = []
        try:
            for i in range(args.forced):
                res = srv.completion(prompt + ref[:i], 1, logprobs=args.top_k_probs,
                                     logit_bias={str(ref[i]): 100.0})
                cp = res.get("completion_probabilities", [])
                per.append(dist_from(cp[0]) if cp else {})
                if (i + 1) % 64 == 0:
                    print(f"  d{depth} forced/{name:4s} {i + 1}/{args.forced}", flush=True)
            log = srv.text()
        finally:
            srv.stop()
        out[name] = {"probs": per, "top_k": args.top_k_probs, "restored": restored_tokens(log),
                     "positions": len(per)}
        print(f"  d{depth} forced/{name:4s} done, restored {out[name]['restored']}", flush=True)
    return out


def write_passes(args, depth, prompt):
    """Write one record per dtype, at exactly this depth: the write-through gate opens at --cache-tier-wt-tokens."""
    sizes = {}
    for dtype in ("f32", "bf16", "f8"):
        cache = arm_cache(args, depth, dtype)
        os.makedirs(cache, exist_ok=True)
        for stale in glob.glob(os.path.join(cache, "*")):
            if os.path.isfile(stale):
                os.remove(stale)
        srv = Server(args, f"writer-{dtype}", depth, dtype=dtype, cache_dir=cache, wt_tokens=depth)
        try:
            srv.completion(prompt, 1)
            log = srv.text()
        finally:
            srv.stop()
        sizes[dtype] = record_bytes(cache)
        sizes[dtype]["state_mib"] = state_sizes(log)
        sizes[dtype]["wrote_lines"] = [ln.strip() for ln in log.splitlines()
                                       if "MiB" in ln and ("L2" in ln or "prompt_write" in ln)][-3:]
        print(f"  d{depth} wrote {dtype}: {sizes[dtype]['record_bytes'] / 2**20:.3f} MiB in "
              f"{sizes[dtype]['records']} record(s)", flush=True)
    if sizes["f32"]["record_bytes"]:
        sizes["ratio"] = {d: sizes[d]["record_bytes"] / sizes["f32"]["record_bytes"]
                          for d in ("bf16", "f8") if sizes[d]["record_bytes"]}
    return sizes


def probe(args):
    """The largest n_ctx the card will start with, tried high first."""
    fits = []
    for n_ctx in [int(x) for x in args.probe.split(",")]:
        try:
            srv = Server(args, "probe", n_ctx - args.score - 2048)
            srv.completion([srv.tokenize(" ".join(PARAS))[0]] * 8, 1)
            srv.stop()
            fits.append(n_ctx)
            print(f"  probe {n_ctx}: starts and decodes", flush=True)
            break
        except Exception as e:
            print(f"  probe {n_ctx}: {str(e)[:160]}", flush=True)
    return fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", default="/build/tmp/bf16-states/build-cuda/bin/llama-server")
    ap.add_argument("--depths", default="16384,65536")
    ap.add_argument("--score", type=int, default=512, help="greedy tokens to score at each depth")
    ap.add_argument("--greedy", type=int, default=256, help="how far the first-mismatch report looks")
    ap.add_argument("--forced", type=int, default=0, help="positions of the pinned-path second pass, 0 to skip")
    ap.add_argument("--top-k-probs", type=int, default=64)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--threads", type=int, default=4, help="-t for every server: this box runs production too")
    ap.add_argument("--card", default="2")
    ap.add_argument("--lock", default="/build/tmp/card2.lock")
    ap.add_argument("--port-base", type=int, default=8760)
    ap.add_argument("--cache-ram-mib", type=int, default=64)
    ap.add_argument("--cache-disk-mib", type=int, default=65536)
    ap.add_argument("--work", default="/build/tmp/bf16-states/gate")
    ap.add_argument("--out", default="/build/tmp/bf16-states/gate.json")
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--req-timeout", type=int, default=3600)
    ap.add_argument("--probe", default="", help="n_ctx candidates to try, high first; implies no gate run")
    ap.add_argument("--extra-server-arg", action="append", default=[],
                    help="passed to every server, repeatable: a dummy needs its train ctx raised")
    args = ap.parse_args()

    os.makedirs(args.work, exist_ok=True)
    with open(args.lock, "a+") as lock:
        print(f"waiting for {args.lock}", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"hold {args.lock}, card {args.card}", flush=True)

        report = {"model": args.model, "bin": args.bin, "card": args.card, "depths": {}}

        if args.probe:
            report["probe"] = probe(args)
        else:
            for depth in [int(x) for x in args.depths.split(",")]:
                print(f"== depth {depth}", flush=True)
                tok = Server(args, "tokenize", 256)
                try:
                    prompt = build_prompt(tok, depth)
                finally:
                    tok.stop()
                entry = {"prompt_tokens": len(prompt)}
                entry["sizes"] = write_passes(args, depth, prompt)
                arms = greedy_pass(args, depth, prompt)
                entry["greedy"] = {a: {k: v for k, v in arms[a].items() if k != "probs"} for a in arms}
                entry["first_mismatch"] = {
                    f"{a}_vs_{b}": first_mismatch(arms[a]["tokens"], arms[b]["tokens"], args.score)
                    for a, b in PAIRS
                }
                entry["first_mismatch"]["in_greedy_window"] = {
                    f"{a}_vs_{b}": first_mismatch(arms[a]["tokens"], arms[b]["tokens"], args.greedy)
                    for a, b in PAIRS
                }
                entry["kld"] = {f"{a}_vs_{b}": score_pair(arms, a, b, args.score) for a, b in PAIRS}
                if args.forced:
                    fp = forced_pass(args, depth, prompt, arms["live"]["tokens"][:args.forced])
                    entry["forced"] = {
                        "positions": args.forced,
                        "kld": {f"{a}_vs_{b}": score_pair(fp, a, b, args.forced) for a, b in PAIRS},
                        "arms": {a: {k: v for k, v in fp[a].items() if k != "probs"} for a in fp},
                    }
                report["depths"][depth] = entry
                with open(args.out, "w") as f:
                    json.dump(report, f, indent=1)
                print(json.dumps({"depth": depth, "kld": entry["kld"],
                                  "first_mismatch": entry["first_mismatch"],
                                  "ratio": entry["sizes"].get("ratio")}), flush=True)

        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"report: {args.out}", flush=True)


if __name__ == "__main__":
    # importable without running: the live gate borrows the corpus and the scoring from here
    main()
