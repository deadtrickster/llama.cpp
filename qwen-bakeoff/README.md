# qwen-bakeoff: qwen4-35B-A3B vs Qwen3.8-27B as lab1x3's local agent lane

Measurements only. Which model, at which reasoning effort, gives the most correct agent work per
minute of wall time on 2x Radeon AI PRO R9700 (gfx1201).

The verdict is in `/build/tmp/qwen-bakeoff/REPORT.md`; this directory is the harness and the raw
results it produced.

## Arms

| arm | model | served as | reasoning effort |
|---|---|---|---|
| `qwen4-prod` | Qwen4-35B-A3B UD-Q4_K_XL + engram PLE | production launcher, untouched (`~/bin/qwen4-server`), :8080 | template default (`high`), server cap `--reasoning-budget 16384` |
| `q38-low` | Qwen3.8-27B UD-Q6_K_XL | `start-q38.sh`, :8090 | `low` |
| `q38-medium` | " | " | `medium` (renders NO instruction: the template only writes a string for xhigh and low) |
| `q38-xhigh` | " | " | `xhigh` |

Throughput is measured on both split modes for Qwen3.8 (`layer`, qwen4's style; `tensor`, the TP2
config recovered from the earlier lab2x1 work on the same cards), because TP2's RCCL allreduce was
the open question.

## Files

- `lib.py` - HTTP, tokenizing, the effort kwarg, percentile helpers.
- `quality.py` - the 20 graded prompts (reused from `~/radiance-bench/work/quality.py`), thinking on,
  `max_tokens` 32768, temperature 0, one at a time; records `finish_reason`, reasoning tokens
  (the reasoning body tokenized, because this fork's `usage` has no reasoning counter), wall time.
- `grade_quality.py` - deterministic grader, no judge model: Python answers are executed, the C
  answer is compiled with gcc and run, the bash one-liner is run against a sandbox `/var/log`,
  SQL and the reasoning prompts are matched structurally. Verified 20/20 on golden answers.
- `agent_tasks.py` - 12 agent tasks in opencode style (read/write/bash/grep/glob against a real
  seeded workspace), each graded on the state it leaves behind plus the final answer.
- `agent_run.py` - the tool loop; up to 10 turns; a model that never stops calling tools or never
  reaches a final answer is a failure.
- `throughput.py` - prefill/decode at 8k and 32k, one request alone and 3 at once, from the
  server's own `timings`.
- `summarize.py` - one arm's summary.json + the numbers the report quotes.
- `run_arm.sh` - quality -> agent -> throughput for one arm.
- `start-q38.sh` - Qwen3.8-27B with the same binary, pool and KV dtype as qwen4.

## Reproduce

```sh
./run_arm.sh q38-low    http://127.0.0.1:8090 low
./run_arm.sh q38-xhigh  http://127.0.0.1:8090 xhigh
./run_arm.sh qwen4-prod http://127.0.0.1:8080
```

Results land in `results/<tag>/`. `qwen4-cmdline.txt` in `~/qwen-bakeoff` on lab1x3 is the
production cmdline captured before the first window; the qwen4 arm runs against that process.
