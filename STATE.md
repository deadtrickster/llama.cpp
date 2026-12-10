# ckpt-ladder - checkpoint holes near the tip (darwin re-prefill)

Branch `pk/11474976/ckpt-ladder`, base `85c0ad10e` (the build both darwin replicas run, item D the
preamble rung included). Work dir `/build/tmp/ckpt-ladder`. Scratch in the session's `tmp/spill`.

## Step 1 - measured first (both logs, read-only)

Parsed every `prompt diverges from the cached one at D of N tokens` line in `~/logs/darwin-{1,0}.log`,
keyed `(lifetime, slot, task)`, and joined it to the task's `restored context checkpoint` line (the
resume point actually used) and its `prompt eval time ... / N tokens` (the tokens actually re-prefilled).
Script: `tmp/spill/parse_diverge.py`, per-event rows `tmp/spill/diverge_rows.jsonl`.

| metric | darwin-1 (n=1885) | darwin-0 (n=2272) |
|---|---|---|
| reply_start - divergence | p50 166, p90 7865, p95 27622 | p50 161, p90 8533, p95 52600 |
| divergence - restored (the hole) | p50 98, p90 4555, p95 10041, p99 35053, max 140464 | p50 98, p90 4816, p95 10457, p99 43435, max 142078 |
| re-prefilled tokens | p50 2189, p90 18491, sum 14.66M | p50 2364, p90 19691, sum 19.11M |
| full re-prefills | 25 | 34 |

The median resume is tight (98 tokens below the divergence); the damage is a tail: 350 events with a
hole > 5k, 6.66M tokens of hole, and each of those pays its whole prompt again (p90 re-prefill 19k).

Why: the seat's retention (`create_checkpoint` thinning) and the record's carry
(`l2_select_ckpt_state`) both double the distance from the tip, so the rungs sit at ~2k, 4k, 8k, 16k,
32k, 64k... and a divergence halfway between two rungs resumes from the *next rung down* - half the
distance. Measured on task 167303's seat (tip 165923): kept 165742/165355/162857/154664/85753/61174/8192,
so a divergence at 146917 (19k before the reply start) fell in the 68.9k gap between 154664 and 85753
and restored 85753: 92,311 tokens re-prefilled in 156 s.

Counterfactual (rungs at the tip anchors below the divergence, from the reply start = the tip the
last prefill saw):

| ladder (distances from the tip) | rungs | gross tokens saved | events helped | p90 hole |
|---|---|---|---|---|
| 2k,4k,8k,16k,32k (the brief's list) | 5 | 4,444,455 | 589 | 10,304 |
| 2k,4k,8k,12k,16k,24k,32k | 7 | 4,881,560 | 614 | 6,688 |
| 2k,4k,6k,8k,10k,12k,16k,20k,24k,32k | 10 | 5,211,308 | 653 | 6,327 |
| 2k steps to 32k | 16 | 5,310,260 | 660 | 5,685 |

The 7-rung ladder does not meet the operator's test (a divergence 10,240 before the tip resumes from
the 12,288 rung, a 2,048 hole); the 10-rung one does with a hole of 8 tokens on that shape (a 10,240
rung exists). 10 rungs is 656 MiB of state per conversation at production's 65.6 MiB a state, against
~460 MiB today - inside the existing budget (`--ctx-checkpoints 32`, `--cache-spill-checkpoint-mib 512`,
`spill_ckpt_max 8`). Chosen: **2k to 12k, 4k to 24k, 8k to 32k, then doubling**.

## Step 2 - the fix (flag `--cache-ckpt-tip-ladder`, default off)

1. creation: a checkpoint is taken at tip-A for every anchor A the prompt passes (`is_tip_anchor`),
   beside the existing near-end offsets and the grid;
2. retention: the thinning keeps the state nearest each anchor from the tip, so a later turn's pass
   cannot take them;
3. carry: `l2_select_ckpt_state` walks the same anchors from the newest state it carries, under the
   unchanged `--cache-spill-checkpoint-mib` and `spill_ckpt_max` budget, so a restored seat has the
   near-tip rungs too.

Red test first: `tools/server/tests/unit/test_cache_ckpt_trail.py`, a 16k-token conversation whose next
request diverges ~10k before the tip, must resume within ~2k of the divergence.

## Status

- [x] measured
- [ ] red test (must fail on 85c0ad10e / with the flag off)
- [ ] fix
- [ ] cache/pool suites diffed by test id vs base, same window
- [ ] restore-equivalence 14/14, four arms (`/build/tmp/rel39/on-leakfix/gate2.sh`)
- [ ] CUDA 89;120 deploy dir `/build/tmp/ckpt-ladder/deploy`
