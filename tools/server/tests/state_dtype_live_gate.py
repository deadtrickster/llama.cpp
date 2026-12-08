#!/usr/bin/env python3
"""The live state-dtype gate: a running server's restored state, against the same prompt prefilled cold.

This one does not start a server. It measures the one you point it at, and for each prompt at each depth
it makes four requests:

  fresh      cache_prompt false. the answer and the pre-sampling top-K of a cold prefill: the reference.
  write      cache_prompt true, one token. the server prefills and leaves a record in its own disk tier.
  force      POST /slots/<id> {"action": "erase"} on every slot, so the next request cannot be answered by
             the slot that wrote the record. --restart-cmd is the stronger form of the same step: the
             script runs it and waits for /health, which is what forces the disk read when the server's
             RAM tier would otherwise have answered.
  restored   cache_prompt true, --n-predict greedy tokens with n_probs on.

Two numbers come out of each pair: the KLD of the restored arm against the fresh arm over the positions
both reach with the same path, and the first position where the greedy paths split. `timings.prompt_n` of
the restored pass is the evidence that a restore happened at all - it is what the server still had to
prefill - and a value near the depth means nothing was restored, so the KLD is measuring nothing. With
--log, the server's own "L2: restored N tokens" lines from that pass are collected as well.

The prompts are windows of one fixed corpus, tokenized by the server itself, so the same ids reach both
arms and the depth is exact. Nothing here touches the server's cache directory: records land wherever the
server keeps them, and the gate only reads what the two answers say.

usage:
  python3 state_dtype_live_gate.py --url http://127.0.0.1:8895 --depths 16384,65536,131072
  python3 state_dtype_live_gate.py --url URL --log /var/log/llama.log \
      --restart-cmd 'systemctl restart llama-darwin-1'
  python3 state_dtype_live_gate.py --url URL --check     # what the server is, then stop
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from state_dtype_gate import PARAS, dist_from, first_mismatch, score_pair  # one corpus, one metric

RESTORED_RE = re.compile(r"L2: restored\s+(\d+)\s+tokens")


class Live:
    """The server under test: HTTP only, no lifecycle of its own unless --restart-cmd says otherwise."""

    def __init__(self, url, req_timeout, log_path=None):
        self.url = url.rstrip("/")
        self.req_timeout = req_timeout
        self.log_path = log_path

    def health(self):
        r = requests.get(f"{self.url}/health", timeout=10)
        r.raise_for_status()
        return r.json()

    def wait_healthy(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                h = self.health()
                if h.get("status") in ("ok", "no_slot"):
                    return h
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError(f"{self.url}: never became healthy again after the restart")

    def props(self):
        try:
            r = requests.get(f"{self.url}/props", timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            return {"error": str(e)}

    def tokenize(self, text):
        r = requests.post(f"{self.url}/tokenize", json={"content": text, "add_special": True},
                          timeout=self.req_timeout)
        r.raise_for_status()
        return r.json()["tokens"]

    def completion(self, prompt, n_predict, n_probs, cache_prompt):
        body = {
            "prompt": prompt, "n_predict": n_predict, "cache_prompt": cache_prompt,
            "temperature": 0, "samplers": ["top_k"], "top_k": 1, "seed": 42,
        }
        if n_probs:
            # n_probs is the legacy name of the pre-sampling top-K: the same logits the sampler saw
            body["n_probs"] = n_probs
        r = requests.post(f"{self.url}/completion", json=body, timeout=self.req_timeout)
        r.raise_for_status()
        return r.json()

    def slots(self):
        try:
            r = requests.get(f"{self.url}/slots", timeout=30)
            r.raise_for_status()
            data = r.json()
            # the endpoint answers with a pool summary around the list, not with the list itself
            for s in (data.get("slots") if isinstance(data, dict) else data) or []:
                if isinstance(s, dict) and s.get("id") is not None:
                    yield s["id"]
        except Exception:
            return

    def erase_slots(self):
        """Clear every slot's cached prompt, which is the only way a running server can be made to look
        for a conversation somewhere other than in the slot that produced it. The action is a query
        parameter on this endpoint, not a body field."""
        erased = {}
        for sid in self.slots():
            try:
                r = requests.post(f"{self.url}/slots/{sid}", params={"action": "erase"}, timeout=120)
                r.raise_for_status()
                erased[str(sid)] = r.json().get("n_erased")
            except Exception as e:
                erased[str(sid)] = f"failed: {str(e)[:80]}"
        return erased

    def log_size(self):
        if not self.log_path or not os.path.exists(self.log_path):
            return 0
        return os.path.getsize(self.log_path)

    def log_restored_since(self, mark):
        if not self.log_path or not os.path.exists(self.log_path):
            return []
        with open(self.log_path, "r", errors="replace") as f:
            f.seek(mark)
            return [int(m.group(1)) for m in RESTORED_RE.finditer(f.read())]


def corpus(server, n_tokens):
    """One fixed text, tokenized by the server, long enough for the deepest window of every prompt.

    Grown by what is still missing, not by a fixed slab: an overshooting step sends a body the HTTP layer
    refuses (httplib's cap is 100 MB), and a tokenizer answering with nothing would loop forever.
    """
    text = " ".join(PARAS * (1 + n_tokens // 900))
    for _ in range(64):
        ids = server.tokenize(text)
        if len(ids) >= n_tokens:
            return ids
        if len(ids) == 0:
            raise RuntimeError("/tokenize returned no ids at all")
        text += " " + " ".join(PARAS * max(1, (n_tokens - len(ids)) // 900))
    raise RuntimeError(f"corpus did not reach {n_tokens} tokens (last {len(ids)})")


def arm_from(res, limit):
    """The generated ids and the per-position top-K of one answer. `tokens` is empty on this endpoint:
    each generated id is carried by its own completion_probabilities entry."""
    cp = res.get("completion_probabilities", [])[:limit]
    return {
        "tokens": [e["id"] for e in cp],
        "probs": [dist_from(e) for e in cp],
        "top_k": max((len(e.get("top_logprobs", [])) for e in cp), default=0),
        "prompt_n": res.get("timings", {}).get("prompt_n"),
        "prompt_ms": res.get("timings", {}).get("prompt_ms"),
        "predicted": res.get("tokens_predicted", len(cp)),
    }


def one_prompt(server, args, prompt, depth, index):
    entry = {"depth": depth, "prompt": index, "tokens": len(prompt)}

    entry["erased"] = {"before_fresh": server.erase_slots(), "write_prompt_n": None}

    fresh = arm_from(server.completion(prompt, args.n_predict, args.top_probs, cache_prompt=False),
                     args.n_predict)

    entry["erased"]["before_write"] = server.erase_slots()
    wrote = server.completion(prompt, 1, 0, cache_prompt=True)
    entry["write_prompt_n"] = wrote.get("timings", {}).get("prompt_n")

    entry["erased"]["before_read"] = server.erase_slots()
    if args.restart_cmd:
        subprocess.run(args.restart_cmd, shell=True, check=False)
        server.wait_healthy(args.restart_timeout)
    mark = server.log_size()

    rest = arm_from(server.completion(prompt, args.n_predict, args.top_probs, cache_prompt=True),
                    args.n_predict)
    rest["log_restored"] = server.log_restored_since(mark)

    entry["fresh"] = fresh
    entry["restored"] = rest
    entry["kld_restored_vs_fresh"] = score_pair({"fresh": fresh, "restored": rest}, "restored", "fresh",
                                                args.n_predict)
    entry["first_mismatch"] = first_mismatch(rest["tokens"], fresh["tokens"], args.n_predict)

    # a restore is only a restore if the server stopped before the tip: prompt_n is what it still prefilled.
    # With --log the server's own line is the stronger claim - a pass that skipped prefill without one was
    # served by something that is not the record (the slot's own KV, or the RAM tier)
    entry["restore_suspect"] = (rest["prompt_n"] is None or rest["prompt_n"] > max(args.min_restored_n,
                                                                                   depth // 2)
                                or (bool(args.log) and not rest["log_restored"]))
    print(f"  d{depth} p{index}: fresh prompt_n {fresh['prompt_n']} | restored prompt_n {rest['prompt_n']} "
          f"log_restored {rest['log_restored']} | KLD {entry['kld_restored_vs_fresh'].get('mean_nats')} "
          f"first mismatch {entry['first_mismatch']}"
          + ("  <-- NOTHING WAS RESTORED" if entry["restore_suspect"] else ""), flush=True)
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8895", help="the server to measure; nothing here starts one")
    ap.add_argument("--depths", default="16384,65536,131072", help="prompt depths in tokens, comma separated")
    ap.add_argument("--prompts", type=int, default=3, help="how many different windows of the corpus")
    ap.add_argument("--n-predict", type=int, default=256, help="greedy tokens scored per prompt")
    ap.add_argument("--top-probs", type=int, default=64, help="n_probs: the top-K taken at each position")
    ap.add_argument("--min-restored-n", type=int, default=0,
                    help="a restored pass that prefilled more than this (or more than half the depth) is called suspect")
    ap.add_argument("--restart-cmd", default="", help="run between the write and the read, then wait for /health")
    ap.add_argument("--restart-timeout", type=int, default=900)
    ap.add_argument("--log", default="", help="the server's log, for its own L2 restore lines")
    ap.add_argument("--req-timeout", type=int, default=3600)
    ap.add_argument("--out", default="state-dtype-live.json")
    ap.add_argument("--check", action="store_true", help="report what the server is and stop")
    args = ap.parse_args()

    server = Live(args.url, args.req_timeout, args.log or None)
    server.wait_healthy(60)
    props = server.props()

    report = {"url": args.url, "props": {k: props.get(k) for k in ("model", "model_path", "n_ctx", "n_ctx_train")
                                         if isinstance(props, dict) and k in props},
              "depths": [int(x) for x in args.depths.split(",")], "prompts": args.prompts,
              "n_predict": args.n_predict, "top_probs": args.top_probs, "entries": []}

    print(f"measuring {args.url}: {json.dumps(report['props'])}", flush=True)
    if args.check:
        print(json.dumps({"health": server.health(), "props": props}, indent=1)[:4000], flush=True)
        return

    server.erase_slots()
    if not list(server.slots()):
        print("  note: no slots endpoint on this server, so the erase step does nothing - run it with --slots "
              "and --slot-save-path, or pass --restart-cmd to force the disk read that way", flush=True)

    depths = report["depths"]
    ids = corpus(server, max(depths) * args.prompts)

    for depth in depths:
        for i in range(args.prompts):
            window = ids[i * depth:(i + 1) * depth]
            if len(window) < depth:
                # the corpus ran out: the last window is taken from the end so the depth still holds
                window = ids[-depth:]
            report["entries"].append(one_prompt(server, args, window, depth, i))
            with open(args.out, "w") as f:
                json.dump(report, f, indent=1)

    suspect = [e for e in report["entries"] if e["restore_suspect"]]
    print(f"{len(report['entries'])} prompt/depth pairs, {len(suspect)} with no restore detected: {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
