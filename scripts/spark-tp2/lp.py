#!/usr/bin/env python3
# Greedy tokens with top-k logprobs from llama-server /completion, and a comparison of two dumps.
#   lp.py dump <base url> <prompts dir> <out.json>
#   lp.py cmp <a.json> <b.json>
import json
import os
import sys
import urllib.request

PROMPTS = ("short.txt", "prompt-8k.txt", "prompt-32k.txt")
N_PREDICT = 64


def complete(url, text):
    body = {"prompt": text, "n_predict": N_PREDICT, "temperature": 0.0, "top_k": 1, "n_probs": 5,
            "cache_prompt": False, "post_sampling_probs": False}
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    toks = []
    for p in d.get("completion_probabilities", []):
        toks.append({"id": p.get("id"), "logprob": p.get("logprob"),
                     "top": [[t.get("id"), t.get("logprob")] for t in p.get("top_logprobs", [])]})
    return {"text": d.get("content", ""), "tokens": toks}


def dump(url, pdir, out):
    res = {}
    for name in PROMPTS:
        with open(os.path.join(pdir, name)) as f:
            res[name] = complete(url.rstrip("/"), f.read())
        print(name, repr(res[name]["text"][:60]), flush=True)
    with open(out, "w") as f:
        json.dump(res, f)


def cmp(a_path, b_path):
    with open(a_path) as f:
        a = json.load(f)
    with open(b_path) as f:
        b = json.load(f)
    ok = True
    for name in a:
        ta, tb = a[name]["tokens"], b.get(name, {}).get("tokens", [])
        n = min(len(ta), len(tb))
        div = next((i for i in range(n) if ta[i]["id"] != tb[i]["id"]), None)
        same = n if div is None else div
        # top-k logprob drift over the shared prefix, on ids present in both lists
        drift = 0.0
        for i in range(same):
            la = dict((t[0], t[1]) for t in ta[i]["top"])
            for tid, lp in tb[i]["top"]:
                if tid in la and la[tid] is not None and lp is not None:
                    drift = max(drift, abs(la[tid] - lp))
        print("%-16s tokens %d/%d equal, first divergence %s, max top-5 |dlogprob| %.4f"
              % (name, same, n, "none" if div is None else div, drift))
        ok = ok and div is None
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 4 and sys.argv[1] == "cmp":
        sys.exit(cmp(sys.argv[2], sys.argv[3]))
    else:
        sys.exit("usage: lp.py dump <url> <prompts dir> <out.json> | lp.py cmp <a.json> <b.json>")
