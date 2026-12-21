#!/usr/bin/env python3
# ttft.py <port> <prompt file> <label>: one fresh chat request (random nonce, no cache match), streamed; prints the
# time to the first streamed token and the server's prompt tok/s. Never prints prompt or output text.
import json
import sys
import time
import urllib.request
import uuid

port, path, label = int(sys.argv[1]), sys.argv[2], sys.argv[3]
text = f"[{uuid.uuid4().hex}]\n" + open(path).read()
body = json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 16, "temperature": 0.0,
                   "stream": True, "timings_per_token": True, "stream_options": {"include_usage": True}}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
ttft = None
timings = {}
with urllib.request.urlopen(req, timeout=1800) as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ev = json.loads(line[5:])
        ch = ev.get("choices") or []
        if ttft is None and ch and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content")):
            ttft = time.time() - t0
        if ev.get("timings"):
            timings = ev["timings"]
print(f"{label}\tprompt_n={timings.get('prompt_n')}\tttft_s={ttft:.2f}\tprefill_tps={timings.get('prompt_per_second', 0):.0f}")
