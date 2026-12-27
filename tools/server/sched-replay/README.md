# sched-replay

Replays real request traces against a model of one llama-server box under three scheduling policies (S1 of
`fleet/designs/adaptive-scheduler.md`). Python 3, stdlib only, CPU, single process.

    python3 sched_replay.py fetch-darwin          # lu1/lu3 journals -> data-local/ (read-only ssh)
    nice -n 19 python3 sched_replay.py make-report [--only NAME] [--seeds 3]
    python3 sched_replay.py rates ds-e0ad         # the rate table a trace was fitted to

Inputs: DeepSeek rt-trace `/data/rt-trace/deepseek41-lab2x1*.jsonl` (one trace per build of 2026-12-27), and for
darwin the llama-router request log (`~/.config/llama-router/requests.jsonl`, per backend) plus the box's journal
for parks, chunk-level prefill rates, decode windows, restore bytes and the write rate. Windows are listed in
`DS` and `DARWIN` in `sched_replay.py`.

Model (`sim.py`): fixed tick (DS 50 ms, darwin 250 ms), seats, KV cells (darwin: one 528,384-cell pool; DS: the
seat is the KV). Turns are replayed closed-loop: a conversation's next turn is released by the simulated end of its
previous turn plus the client's measured think time (DS by session key, darwin by prompt-prefix chaining).
Rates come from the trace: DS aggregate prefill tok/s by (decoders, 64k depth bin) and per-stream decode tok/s by
(decoders, prefill moving), measured over wall time split at step starts; darwin per-chunk prefill and 3 s decode
windows from the journal. Noise is drawn per 2 s from each bucket's window distribution, clipped to [0.5, 2].
DS restore and launch costs are drawn from the measured prompt times of turns with almost nothing to prefill; the
prefill pass rotates per 4096-token chunk, prompts of at most 512 tokens ride with the decode rows. darwin keeps a
finished conversation resident until its record is written (one writer at the window's measured MiB/s), restores
wait for cells (30 min bound), parks are synchronous copies.

Policies: `legacy` (today's rules per build, see `sim.py` docstring), `easy` (EASY backfilling, H2 victims, no
resume timer), `easy+cost` (cost-chosen victims, R10 quantum, hysteresis 1.3).

Calibration gate: `legacy` must reproduce measured busy tok/s and per-class TTFT p50/p90 (classes with >= 20
turns; darwin also parks/hour) within 20%. A policy's numbers count only on traces that pass.

Known gaps:
- No trace passes yet. DS throughput is within 10% on four of five builds; TTFT p50/p90 errors are 2-111%.
- darwin's queueing comes from cache-tier internals (tip records over the stage cap, "not now" writes, restores
  waiting up to 30 min, residents re-seated without a seat) that the resident/writer model only approximates;
  the router log has no conversation key, so chaining is heuristic (36 of 107 turns on lu3-1910).
- DS EASY has one resource (seats): with no free seat there is nothing to backfill, so it differs from legacy only
  in parking and aging. Layer yield, rt-sched and decode share are inside the measured rates, not modelled.
- The policy is told the class's generated-length p50/p90 from the same trace.
