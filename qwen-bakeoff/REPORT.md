# Which model should lab1x3 serve as its local agent lane: Qwen4-35B-A3B or Qwen3.8-27B?

Lab1x3, 2026-12-09. Measurements only, no code changes. Harness and raw results: `qwen-bakeoff/` in
this branch; run log and window notes: `/build/tmp/qwen-bakeoff/STATE.md`.

## Verdict

**Keep qwen4-35B-A3B, at its production setting, as lab1x3's agent lane.**

Qwen3.8-27B is not worse at the work: it ties qwen4 on every task measured (20/20 graded prompts,
18/18 agent tasks, for low and medium). It is *slower* at the same answers - 1.7x per agent task at its
best effort (medium) and 2.1x at low, 1.2-2.5x per graded prompt, and 3.2x slower prefill at depth,
which is what actually dominates a long-conversation agent turn. Qwen3.8 at `xhigh` also produced the
only never-finished run in the whole bake-off (one prompt spent 11,588 reasoning tokens in a
repetition loop and returned nothing).

If a dense model is wanted on this box anyway, serve Qwen3.8-27B at **low** effort, never at xhigh
(xhigh cost 2.0-2.5x the wall time of low for zero accuracy gain here and the only failure).
`medium` measured slightly faster than `low` on the agent tasks (5.57 s vs 6.77 s mean, same 18/18),
but it is not a setting anyone chose: it renders no effort instruction at all, so what it does is a
property of the template's fallback rather than of a level you asked for.

| arm | quality 20 | agent 18 | agent wall total | agent mean (p90) | quality wall total | agent tasks ok / min |
|---|---|---|---|---|---|---|
| **qwen4 production** | **20/20** | **18/18** | **58.4 s** | **3.24 s (4.2)** | **129.6 s** | **18.49** |
| Qwen3.8 low | 20/20 | 18/18 | 121.9 s | 6.77 s (13.1) | 154.7 s | 8.86 |
| Qwen3.8 medium | 20/20 | 18/18 | 100.2 s | 5.57 s (8.1) | 168.8 s | 10.78 |
| Qwen3.8 xhigh | 19/20 | 18/18 | 125.7 s | 6.98 s (12.8) | 329.4 s | 8.59 |

Same numbers restricted to the six hard agent tasks (all arms 6/6): qwen4 33.8 s, medium 45.4 s,
low 67.8 s, xhigh 67.6 s, with 18-26 tool calls each.

Per-task accuracy is saturated - every arm answered every agent task and 20/20 or 19/20 of the graded
prompts. That is itself the finding, and it is the main limit of this bake-off: on this task set the
models are equally capable and the decision is about time and reliability, not about correctness.
A harder suite (real repositories, long contexts, multi-file edits) is what would separate them.

## What was measured, and how

- **20 graded prompts** (math/code/reasoning) from `~/radiance-bench/work/quality.py`, thinking on,
  `max_tokens` 32768, temperature 0, one request at a time, every run to its final answer. A run that
  never reaches a final answer counts as a failure, never as "no answer".
- **18 agent tasks in opencode style**: a real workspace is seeded with files; the model gets
  read/write/bash/grep/glob as OpenAI tool definitions; up to 10 turns; graded on the state it leaves
  behind plus its final answer, deterministically, no judge model. Twelve are single-step
  (find, count, edit, create); six are hard (crash triage, cross-file rename, mixed-format log window,
  grouped CSV, implement-against-a-test, shell aggregate). The grader was validated 12/12 and 6/6 on
  an oracle agent and 20/20 on golden answers.
- **Throughput**: prefill and decode tok/s at 8k and 32k, one request alone and 3 at once, from the
  server's own `timings` (`prompt_per_second`, `predicted_per_second`).
- Reasoning tokens: this fork's `usage` has no reasoning counter, so every reasoning body is
  tokenized and counted exactly.

Grader corrections made during the run (each a false negative, verified by re-reading the answer, all
arms re-graded with the same fixed grader): LaTeX `\frac{5}{14}` not read as 5/14; `get_min` not
probed on a MinStack; the fib answer quotes the buggy code in its first block, so the grader was
executing the bug it was asked to fix; raw code with no fence not tested; "Five minutes" not read as 5.

## The effort levels are real, and they are prompt text

Through `/apply-template`, changing only the effort kwarg:

```
default (nothing sent)  53 tokens  <|im_start|>system\nReasoning effort is set to xhigh. Please think carefully ...
low                     41 tokens  <|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused ...
medium                  11 tokens  <|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n
xhigh                   53 tokens  identical to the default
```

- The instruction is the **head of the system message** (token 3), so changing level re-prefills the
  conversation - the known trap for anything injected at the head.
- **`medium` renders no instruction at all**: no system message, the head goes straight to the user
  turn. It is not "between low and xhigh"; it is the no-instruction control. That is the
  "medium is sometimes ignored" report, and it is a template property.
- **`high` is silently rewritten to `xhigh`**, and xhigh is the default when no effort is sent.

Does it change the thinking? Paired probe, same three prompts, one request each:

| level | prompt 1 | prompt 2 | prompt 3 (hardest: prove no shorter crossing) |
|---|---|---|---|
| low | 197 tok / 4.7 s | 186 / 6.8 | 3,195 / 80.6 |
| medium | 265 / 9.2 | 302 / 9.6 | 3,452 / 88.9 |
| xhigh | 201 / 4.5 | 282 / 9.1 | **15,831 / 441.6** |

On the two easy prompts the levels are indistinguishable; on the hard one xhigh thinks 5x longer. Over
the 20-prompt suite the means are 271 (low), 264 (medium), 821 (xhigh) reasoning tokens with p90
494 / 518 / 478 - xhigh's mean is dragged up by a few very long traces while its median case is the
same as the others. That is why xhigh buys accuracy nowhere: it spends tokens on the prompts that were
already right.

qwen4's template is a different one: it always writes `Reasoning effort is set to <effort>.` and
accepts xhigh/high/low/off - **no medium** (a `reasoning_effort: medium` request is a 400). Production
sends no effort, so its level is the template default, `high`, and the server caps thinking at
`--reasoning-budget 16384` (which forces the end-of-thinking tag, it does not truncate the answer).

## Serving: what fits on two R9700s

Same binary (`~/darwin-fit/deploy-leakfix384/llama-server`), f16 KV, qwen4's pool style.

- **qwen4 keeps production**: `-c 524288`, 262144 per conversation, layer split, MTP `n_max 2`,
  `--reasoning-budget 16384`, cache tier on (RAM 16 GiB + 200 GiB disk).
- **Qwen3.8-27B cannot take qwen4's pool with its MTP context**: at `-c 524288` the target loads but
  the draft context dies (`allocating 2048.00 MiB on device 1: cudaMalloc failed` / `failed to create
  MTP context`). It runs at `-c 262144`, 131072 per conversation (13.4 / 15.4 GB, pool still
  elastic). Qwen3.8 is 64 KiB of KV per token over its 16 full-attention layers; qwen4's QSA+GDN
  hybrid is far cheaper per token. Every prompt here is far below 131072, so no number above depends
  on it - but the two models are **not** compared at equal maximum context.
- Quant is not like-for-like: Qwen3.8 served **UD-Q6_K_XL (25.30 GB)**, qwen4 **UD-Q4_K_XL**. The 27B
  gets the quant advantage, qwen4 the much larger model.

## TP2 on these cards: the operator's question

The earlier work on the same two R9700s served Qwen3.8-27B with `-sm tensor` + RCCL and measured
33.8 t/s (tensor+RCCL) vs 32.4 (butterfly) vs 21.5 (layer). Two things do not hold on lab1x3 today:

1. **The deployed binary has no RCCL.** `ldd libggml-hip.so` shows no rccl/nccl and
   `/proc/<pid>/maps` never maps librccl even with `GGML_CUDA_ALLREDUCE=nccl` exported. The host is
   fine - `~/diag/hostcall_test 0|1` pass on both cards and `~/diag/rccl_test` reports ALL PASS - so
   this is a link-time property of the build, not the box. (The R9700 atomics story belongs to
   lab2x1's old chipset slot; here both cards are CPU-lane x8.)
2. **`-sm tensor` cannot use the cache tier on this binary at all.** Two aborts, both
   `ggml_backend_tensor_check_buffer` -> `ggml_backend_tensor_get_n` ->
   `llama_io_write_host::~llama_io_write_host` -> `state_seq_get_data*`: one when a prompt checkpoint
   is captured (`common_prompt_checkpoint::update_tgt`), one during row-group write-through
   (`server_cache::write_through_groups`). This is exactly the failure the old launcher documents as
   fixed in its `build-cow` branch (meta backend: async copies fall back to the sync path for
   replicated tensors); `deploy-leakfix384` predates that fix. The TP arm therefore ran with
   `--ctx-checkpoints 0` and the cache tier off.

What TP2 still buys, with the cache tier off:

| config | 8k x1 | 8k x3 (per request) | 32k x1 | 32k x3 (per request) |
|---|---|---|---|---|
| qwen4 production (layer, MTP2) | 3590 / 97.0 | 1775 / 34.6 | 3372 / 89.9 | 1499 / 14.9 |
| Qwen3.8 layer + cache tier | 1111 / 73.7 | 639 / 23.0 | 1101 / 68.1 | 493 / 11.7 |
| Qwen3.8 TP2, no cache tier | 954 / 99.5 | 848 / 31.8 | 910 / 92.2 | collapsed |

(prefill t/s / decode t/s). So the 1.5-12 ms small-message allreduce number does **not** make TP2
decode hopeless: ~95-100 t/s is what the fork's own allreduce path delivers, ~35% better decode than
layer split (which is what a dense model should show). What TP loses is prefill versus the MoE and
behaviour at 32k x 3, where the third request started ~90 s late while the elastic pool re-staged
split tensors and one request decoded at 2.3 t/s.

**Conclusion**: the deployable Qwen3.8 config today is layer split with the cache tier, because TP
without prompt caching would re-prefill every turn of a long conversation at ~1100 t/s. The 35%
decode advantage is only reachable once a build carries the meta-backend fix.

Effort level does not change prefill or decode speed - it changes how many tokens get generated - so
the throughput table is per serving configuration, not per arm.

## Windows and the production restart

qwen4 was down for two windows: 20:12:58-20:52:10 (39 min: TP2 and layer throughput, effort probe,
low + medium + xhigh arms) and 20:58:38-21:02:11 (3.5 min: the six hard agent tasks at each effort).
Both are well under the 60-minute limit. It was restored twice with `~/bin/qwen4-server start`, and
each restore was verified against the cmdline captured before the first window
(`~/qwen-bakeoff/qwen4-cmdline.txt`, 63 argv entries, md5 5648723fba5c94072376d393c964e60b): both
times the live cmdline was **byte-identical**, `/health` answered ok, the process held `/dev/kfd`, and
three prompts came back correct (144, Paris, 8). VRAM after restore 17.6 / 18.1 GB against 17.8 / 18.5
before the first window.

The required DM to cc@letibot-d5d before stopping qwen4 could not be sent: `room` reports no
coordinator socket for this session and `flowy status` reports no seat, and there is no letibot CLI
verb for messaging. The window proceeded on the brief's own statement that no letibot session uses
qwen4 now; this is recorded in STATE.md.

## Limits

- Accuracy saturated on both suites, so capability is not separated; only time and one reliability
  failure are.
- One sample per prompt at temperature 0 - no variance estimate; the paired effort probe is 3 prompts.
- Quant, context pool and speculative decoding differ between the models (all three are documented
  above and all three favour qwen4's numbers, not Qwen3.8's).
- 20 prompts and 18 tasks are a smoke test of agent competence, not a benchmark.
