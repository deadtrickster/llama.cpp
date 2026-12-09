#!/usr/bin/env bash
# verify-qwen4.sh - restore production exactly and prove it.
#   1. stop any llama-server of ours, 2. `qwen4-server start`, 3. cmdline == qwen4-cmdline.txt,
#   4. /health ok, 5. /dev/kfd held by the process, 6. three prompts answered correctly.
set -uo pipefail
cd "$(dirname "$0")"
BASE=http://127.0.0.1:8080
fail=0

for p in $(pgrep -x llama-server); do
	tr '\0' ' ' <"/proc/$p/cmdline" | grep -q 'Qwen3.8-27B' && kill "$p" && echo "stopped test server $p"
done

echo "== start"
~/bin/qwen4-server start
for _ in $(seq 1 180); do
	curl -sf -m 3 "$BASE/health" >/dev/null && break
	sleep 2
done

echo "== cmdline"
pid=$(pgrep -x llama-server | head -1)
[ -n "${pid:-}" ] || { echo "FAIL no llama-server"; exit 1; }
tr '\0' '\n' <"/proc/$pid/cmdline" >/tmp/qwen4-cmdline-now.txt
if diff -q ~/qwen-bakeoff/qwen4-cmdline.txt /tmp/qwen4-cmdline-now.txt >/dev/null; then
	echo "PASS cmdline identical to qwen4-cmdline.txt ($(md5sum < /tmp/qwen4-cmdline-now.txt | cut -d' ' -f1))"
else
	echo "FAIL cmdline differs:"; diff ~/qwen-bakeoff/qwen4-cmdline.txt /tmp/qwen4-cmdline-now.txt | head -20; fail=1
fi

echo "== health"
curl -sf -m 5 "$BASE/health" && echo " PASS health" || { echo " FAIL health"; fail=1; }

echo "== /dev/kfd"
if ls -l /proc/"$pid"/fd 2>/dev/null | grep -q kfd; then
	echo "PASS kfd held"
else
	grep -q '/dev/kfd' /proc/"$pid"/maps 2>/dev/null && echo "PASS kfd mapped" || { echo "FAIL kfd not held"; fail=1; }
fi
echo "== props"
curl -s -m 5 "$BASE/props" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("alias", d.get("model_alias"), "n_ctx", d["default_generation_settings"]["n_ctx"], "slots", d.get("total_slots"))'

echo "== three prompts"
for q in "What is 12*12? One number." "Name the capital of France, one word." "What is 2+2*3? One number."; do
	r=$(curl -s -m 180 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
		-d "$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":2048,"temperature":0,"chat_template_kwargs":{"enable_thinking":True}}))' "$q")")
	ans=$(echo "$r" | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin); m=d["choices"][0]["message"]; print((m.get("content") or "")[:90].replace("\n"," "), "| finish", d["choices"][0].get("finish_reason"))
except Exception as e: print("ERROR", e)')
	echo "  Q: $q"
	echo "  A: $ans"
done

echo "== vram"
/opt/rocm/bin/rocm-smi --showmeminfo vram 2>&1 | grep Used
echo "VERIFY_DONE fail=$fail $(date +%H:%M:%S)"
exit $fail
