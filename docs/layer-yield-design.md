# Layer yield: decode steps inside a prefill ubatch

Status: default off. `--prefill-yield-layers N` (env `LLAMA_ARG_PREFILL_YIELD_LAYERS`), `--prefill-yield-min T`
(env `LLAMA_ARG_PREFILL_YIELD_MIN`, default 256). CPU-tested; no GPU measurement yet (plan at the end).

## The problem

A prefill ubatch beside generating slots is one indivisible forward. On production DeepSeek V4.1 (lab2x1, ub 2048,
4.1 h step trace) decode-only steps are p50 100 ms / p99 193 ms; steps that carry a prefill chunk with decoders are
p90 828 ms, p99 2.06 s, max 9.4 s, and 692 of them exceeded 1 s (about 2400 decoder-seconds stalled). The ubatch went
from 4096 to 2048 only to fit the 2M-token pool, and a smaller ubatch is the only lever the server has today: the
decoders wait for the whole ubatch whatever its size.

## What Crucible does (jaedync/crucible-strix-halo 116b545, Apache-2.0)

Crucible's `nemochonk` engine is a hand-written HIP forward pass, so the pause is a branch in its layer loop:

- `Network::Prefill` walks the layer pattern; after a layer chosen by `NemoInterleaveAfterLayer(i, every)` it calls
  `RunLayerPause`. A pause that would land just before an expert (`E`) layer is deferred by one layer, so the
  `shortcut` buffer is dead when the decoders run.
- `RunLayerPause` copies the live prefill state (`packed_streams`, `update`, and `routed` after an expert layer) into
  an untouched region of the `expert_mid` scratch at a 64 MiB offset, checked by `static_assert`s against every
  decode-side use of that scratch (decode batch, 512-row tail, logits). Per pause that is
  `rows * (3 * W * 2 + 2 * W * 4)` bytes copied twice. It then clears the prefill flags and routes, runs
  `VerifyStep(decoders)` (one full decode/verify step of every live decoder, published through the `part` callback)
  and copies the state back.
- Scheduling (Rust `sched/batch.rs`): with interleave the contended chunk cap rises from 512 to 2048 rows; a span
  below 256 rows does not pause (one verify pass before it instead); a pause needs pool room for two pages per
  decoder plus two; the pinned prefill cannot be a LIFO preemption victim; the queue reserves event room for every
  pass of a chunk; pause time is excluded from `prefill_seconds`.
- Result per its commit: output bit-identical, decoder max gap -54%, decode +22% beside an 8K cold prefill.

## How it maps onto ggml

Our forward pass is a ggml graph, allocated once by `ggml_gallocr` for the whole ubatch. The allocator keeps a
tensor alive until its last consumer, so computing the graph in node order in several parts is always valid: every
value a later part reads is still in its buffer, provided nothing else writes those buffers in between. That turns
Crucible's stash into "do not touch the main scheduler's compute buffers": no copy per pause, no layer-pattern rules
about which scratch is dead.

- **ggml** (`ggml-backend.cpp`): a node with `GGML_TENSOR_FLAG_YIELD` ends a part. With a yield callback set
  (`ggml_backend_sched_set_yield_callback`) the scheduler queues each split as graph views ending at flagged nodes and
  calls the callback after each queued view. Each view gets a stable graph uid (cached per split uid and node range),
  so the meta backend's graph LRU and the CUDA graph uid shortcut treat parts like any other graph. The eval callback
  path is untouched and wins if both are set.
- **llama** (`llama_set_layer_yield`, `llama-context.cpp`): the cut points are the residual-stream nodes `l_out-<il>`
  (most architectures) or `l_last-<il>` (`qwen4exp`) where `(il + 1) % N == 0` and `il + 1 < n_layer`; any node is a
  valid cut, these are just the natural ones. A ubatch yields only if: it is the first ubatch of its `decode()` call
  (no outputs or layer inputs extracted yet), it has `min_tokens` or more, the context is a default decoder context
  without embeddings or MoE cache, and the ubatch has no recurrent snapshot request. `llama_layer_yield_ready` answers
  the context-wide part, so the server holds decoders only when a pause can happen.
  Inside the callback `llama_decode()` is reentrant:
  - the graph builds on `sched_lane`, a scheduler with its own compute buffers (created on first use, sized by the
    first decode graph and grown by gallocr), with one kept graph result;
  - `balloc` is swapped for `balloc_lane`, so the paused ubatch's batch data survives;
  - `sched_reserve()`, `memory_update()` and the defrag retry are skipped (a reserve would reset the paused
    scheduler; a shift would move cells of the paused graph); `set_n_seq_max` and `set_n_ctx` refuse;
  - a batch that touches a paused sequence is refused (`-1`);
  - backend samplers: a graph build re-points every bound chain's input tensors (dist uniforms, penalties), so a
    graph is reused only if it was the last one built with samplers (`sampling_res`); across a pause the main graph
    and the lane graph each rebuild once. The inner decode does not begin the paused sequences' chains, and a chain
    shared by a paused and a running sequence refuses the pause;
  - after the callback the output views are re-reserved for the paused decode (the inner decode sized them for its
    own outputs and left its sampling counts), and the output bookkeeping of the paused ubatch is restored (`n_outputs`, `output_ids`,
    `output_swaps`, `embd_batch_idxs`, the expert-copy state, the active scheduler, the CPU thread setting), and the
    layer-input / `h_nextn` device buffers wait on their reader's event again, because the inner decode's draft
    reader consumed rows the paused ubatch will overwrite.
  A draft or MTP context created after yield is enabled does not share the target's compute buffers
  (`sched_shared_parent`), and enabling yield on a context whose children already share is refused.
- **KV visibility.** The paused ubatch's cells were placed and applied before its graph was built, so an inner
  `find_slot` cannot take them. Its K/V writes land only in its own cells, which the decoders' masks exclude; the
  decoders' new cells are masked out of the paused ubatch's attention by the mask it uploaded before part 0. Masked
  cells contribute exact zeros, so neither side changes. DeepSeek's compressed caches keep their state rows per
  stream; the test model passes bit-identical with per-sequence and unified KV.
- **Recurrent state** (GDN layers of `qwen4exp`, Mamba-style caches) is different: `find_slot` may gather the cells
  of the new ubatch by swapping cell metadata, and a swap of a paused cell would move state under a running graph.
  `llama_memory_i::set_pinned_seqs` pins the paused sequences for the duration of the callback; the recurrent
  `find_slot` snapshots its cells, runs, and fails (restoring the snapshot) if a pinned cell changed or became the
  zero source. A refused inner decode returns 1 and the server's step simply does not run for that pause.

## Memory cost

Per pause: nothing is copied. Standing cost while enabled:

- the lane compute buffer: the graph of a decode step (generating slots x (1 + draft)), on DeepSeek the
  depth-scaled layer-20 buffer at about 16 rows instead of 2048;
- the draft context's own compute buffer, which it no longer borrows from the target (DSpark with
  `--spec-draft-n-ubatch 512` is the case to measure);
- a second batch allocator and a copy of `output_ids` per pause (host, negligible).

The main compute buffer is unchanged: yield does not make ub 4096 fit next to a 2M pool, it only removes the decode
penalty of a large ubatch. Whether 4096 fits is a separate VRAM question the GPU plan measures.

## Where the server yields

`--prefill-yield-layers N` makes every prefill ubatch of `--prefill-yield-min` or more tokens pause after every N
layers. The server side (`server-context.cpp`, tagged `[layer-yield]`):

- **Hold tick.** When a slot is generating, `llama_layer_yield_ready` is true and a prompt with at least
  `--prefill-yield-min` tokens left is admissible, the tick's batch is that prompt alone: the generating slots sit out (like an rt-sched slow set) and the
  prompt is capped at one ubatch, because only the first ubatch of a decode pauses. If no prompt makes it into the
  batch, the tick is rebuilt with the generating slots, as rt-sched does for an empty fast step. A hold tick whose
  ubatch did not pause (pause count unchanged: a snapshot request, a short remainder) makes the next tick a normal one.
- **Step inside a pause.** The callback runs `yield_step()`: the generating-slot half of `pre_decode_once`
  (drafting included), a decode of that batch, and `post_decode`, in `batch_yield` so the prefill's batch stays as
  `llama_decode` read it. Inside a pause: no prompt work, no context shift, no room made by moving other sequences
  (a slot that does not fit waits for the next tick), no parent-to-child state copies, no write-through. The
  prefill's output rows are hidden from the step's `post_decode` and restored after.
- **Queue yield.** The prefill of a hold tick runs `llama_decode` without `yield_to_queue`: the steps inside its
  pauses change slots that the queue worker reads while yielded. `/metrics` waits for a hold ubatch, as it waits for
  any step that is not yielded.
- **rt-sched.** Each step's emissions are booked into rt-sched when they happen, so the ITL and gap percentiles see
  the real emission times. The nested `pre_decode_once` re-plans, so a slow-set decoder still sits out a step inside
  a pause; the outer plan and kind are restored afterwards and only the outer tick is priced (`observe`).
- **Trace.** A step inside a pause is a trace record of its own with `"yd":1`; the hold step counts them in `"yp"`.

The cut every N layers is a fixed fraction of the ubatch. On DeepSeek (40 layers) N = 8 gives 4 pauses and 5 parts,
N = 5 gives 7 pauses. A decoder waits at most one part plus its own step, so N trades prefill throughput (each pause
adds a decode step to the prefill's wall time) against the decoders' worst gap.

## Backends

- **CPU.** Graph compute is synchronous: the part has finished when the callback runs. The inner decode resets the
  CPU backend's threadpool and thread count; they are restored after the callback.
- **CUDA / HIP.** The callback runs as soon as a part is queued. The inner decode is queued behind it on the same
  streams, so a decoder waits for the rest of the current part plus its own step; its output read synchronizes.
  The q8_1 activation cache lives for one compute, so a part simply re-quantizes. CUDA graphs are captured per part
  (each part has its own uid and first node). Open question for bit-identity on GPU: a cut between two nodes that a
  CUDA fusion would join (for example the `l_out` add and the next layer's norm) computes them unfused, which may
  round differently. The GPU plan compares yield-on with a no-op callback against yield-off.
- **TP groups (`--tp-devices`, meta backend).** Parts are graph views (no leaf list) with cached uids. The meta
  backend maps tensors per view; the callback-eval path already computes meta views, but TP with yield is untested.
- **Pipeline parallel.** The lane scheduler is not parallel; the main scheduler's copy index is not touched by a
  synchronize, so its in-flight split inputs stay valid.

## Interactions

- **Drafter / MTP verify.** A step inside a pause is a full speculative round: draft on the draft context, verify on
  the target's lane, accept, and `common_speculative_process` feeds the draft the verified rows. The CPU server test
  runs this with a self-drafting server and checks the decoder's text against the same server running alone.
- **Preemption (`--slot-quantum`, `--slot-deadline-preempt`, `pool_preempt_running`).** A decoder may still suspend
  itself at its quantum inside a pause (that touches only its own sequence). Nothing inside a pause chooses a victim:
  `pool_admit` does not make room there, so the paused prefill cannot be suspended under its own graph.
- **CUDA graphs and kept graphs.** The lane holds one graph result, so verify widths that alternate rebuild and
  recapture. `LLAMA_GRAPH_WIDTH_CACHE` kept graphs are not used on the lane.
- **Recurrent checkpoints.** A ubatch with a snapshot request does not yield (the snapshot plan is per decode call).
  On hybrid models with scheduled prefill checkpoints that may disable yield on many chunks.

## What is not done

- Only the first ubatch of a decode call yields, and the hold tick caps the prompt at one ubatch. DeepSeek's
  `--prefill-chunk 4096` at ub 2048 becomes 2048 per hold tick.
- A hold tick is decided before the prompt cache is consulted: a prompt whose remainder shrinks below
  `--prefill-yield-min` after a cache hit still holds the generating slots out of that one (short) tick.
- The cut is static. Crucible scales the interval up for short sub-spans; a time-based cut (yield when a decoder is
  behind its rt-sched ITL target) would pause only when it pays.
- The lane keeps one graph; a small per-width cache would avoid rebuilds when verify widths vary.
- MoE cache, embeddings and recurrent snapshot requests disable yield for the ubatch.
- No `/metrics` counter; the trace (`yd`, `yp`) is the only record.
- GPU: not bit-identical in the first run, see the section above.

## Tests (CPU)

- `test-llama-context --test 'yield|yield-u'` on test models from `test-llama-archs -o` (deepseek41, qwen4exp,
  llama dense and MoE): decoders 0 and 2 step inside every pause of a 64-token prefill of sequence 1 (pause after
  every layer); the decoders' logits, the prefill's last 5 rows and one more step of all three must be bit-identical
  to running them apart, with per-sequence and unified KV; a decode of the paused sequence must be refused.
  `yield-u` runs 3 prefill ubatches in 512 unified cells, `yield-bs` binds a top-k + dist chain to every sequence and
  prefills two same-shape ubatches, so the second reuses the main graph after lane builds. The reference steps the
  decoders right after each part; the pause count must be exactly one per layer boundary. Models whose graph names
  no `l_out`/`l_last` node, without memory, or whose reserve takes one sequence skip.
- `test-llama-context-yield-topk-{deepseek41,hy_v4_flash}`: the same with `indexer_top_k` 8.
- `tests/test-llama-context-rpc.sh`: the same over two RPC CPU servers (layers split with `-ts 1,1`).
- `tools/server/tests/unit/test_prefill_yield.py` (stories15M MoE, 6 layers, `--prefill-yield-layers 1`): a decoder
  generating 1500 tokens beside a 3000-token prompt, per-sequence KV, unified KV, self-drafting and backend sampling.
  The trace must show the decoder emitting between the prompt's first and last step. The decoder's
  text and the prompt's answer must equal the runs alone; the decoder must emit during the prefill; the trace must
  show steps inside pauses with no prompt rows and hold steps with no decoder rows.

## GPU bit-identity: what the first run compared, candidates, next runs

First run (lab2x1, DeepSeek V4.1, TP pair + 2 more GPUs, ub 2048, chunk 4096, BS=0): `y0.py` first-token top-20
logprobs, yield N=8 alone vs beside one chat, max |d| 0.754, 0.596 with `GGML_CUDA_DISABLE_FUSION=1`, deterministic.
Yield off, alone vs beside: 0.0.

That A/B mixes several effects. The 6000-token prompt decodes as [0,3952) (2048 + 1904, the checkpoint at 3952
breaks the batch), [3952,5970), [5970,5996), [5996,6000):

- alone: llama pauses the first ubatch of each decode with nothing to step (the server is not holding), so [0,2048)
  and [3952,5970) are cut into parts and [2048,3952) is not;
- beside: every hold tick is one ubatch, so [2048,3952) is cut too, and decoder steps run inside every pause;
- that build cut every layer boundary twice on deepseek41 (`l_out-<il>` and `l_out-<il> (reshaped)`), so N=8 ran
  8 decoder steps per ubatch, not 4. Fixed: only the exact node name cuts.

Candidates, most likely first:

1. The cut splits a CUDA fusion. In deepseek41 `l_out-<il>` is the FFN-side HC_POST, and
   `ggml_cuda_try_fuse_hc_norm_inject` (`ggml-cuda/fusion.cu`) fuses HC_POST -> RMS_NORM -> MUL -> MUL_MAT -> SCALE across
   the layer boundary. A part ends at HC_POST, so at every cut the chain runs unfused. Deterministic; explains the
   part of the gap that `GGML_CUDA_DISABLE_FUSION=1` removed, not the 0.596 left.
2. The steps inside a pause change the paused prefill: not reproduced on CPU. All yield cases pass bitwise on every
   test model (deepseek41, hy_v4_flash and the other DSA models also with `indexer_top_k` 8, so the sparse
   selection runs), on one CPU and over two RPC servers. A decoder step inside a pause can no longer take an SWA
   cell of a paused sequence that the paused ubatch's first row still sees (`set_pinned_seqs` carries that row's
   position); no test reached that reuse.
3. CUDA graph capture state picks kernels: `argsort.cu` (stable radix sort when capturing, segmented sort eager) and
   `mean.cu`. Parts have their own uids and the lane's captured decode graphs set `any_cuda_graph_has_instance`.
4. With `GGML_CUDA_GRAPH_OPT=1` only: the lane's `graph_optimize` resets the shared stream context and drops the outer
   split's `concurrent_events` between parts.
5. Pipeline-split mirrors (`refill_comp_mirrors`, `llama-kv-cache-dsv4.cpp`): a decoder checkpoint restore inside a
   pause triggers a synchronous whole-tensor copy while the outer part may still write the prefill's rows. Racy, so
   unlikely given the deterministic result.

Checked clean by reading: the sched yield path skips nothing the normal path does; the expert copy state is saved
and restored; meta all-reduces do not move at an `l_out` cut (it is MIRRORED); DSV4 caches, compressor state and
indexer inputs are per sequence and frozen at `set_input`; `kv_unified_per_slot` adds no stream sharing.

Next runs, one variable each (`run/start.sh NAME BINDIR VAR=val -- args`, then `client/y0.py OUT [solo]`, compare
OUT files; same prompt, temperature 0, n_probs 20, BS=0, `--prefill-chunk 2048` on every arm so every ubatch pauses):

| arm | yield | load | env | isolates |
|---|---|---|---|---|
| A | off | solo | | reference |
| B | N=8 | solo | | the cut alone (no-op pauses) |
| C | N=8 | beside chat | `LLAMA_YIELD_NOOP=1` | hold ticks and cut, no steps |
| D | N=8 | beside chat | | steps inside pauses |
| B', C', D' | as above | | `GGML_CUDA_DISABLE_FUSION=1` | 1 vs the rest |
| D'' | N=8 | beside chat | `GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_DISABLE_GRAPHS=1` | 3 |

B differs from A only with fusion on: candidate 1. A = B' = C' and D' differs: steps inside pauses; repeat D' with
`--spec-draft-n-max` <= `n_rs_seq` (no checkpoint restores in pauses, 5) and with drafting off. Any arm that differs
with graphs on but not off: 3. Record whether `GGML_CUDA_GRAPH_OPT` is set (4). `LLAMA_YIELD_NOOP` is read once.

## GPU test plan: lab2x1 DeepSeek V4.1 (01:00-08:00 window)

Build in the window only (DeepSeek's CPU experts use all 16 cores): CUDA build of the branch in
`/build/tmp/layer-yield-cuda`, `nice -n 19 -j 4`. Deploy as a drop-in of `deepseek41.service`
(`zz-zz-zzz-yield.conf`) that changes only the binary and the flags below; remove it and restart before 08:00. After
every restart count `failed to restore` against restored slots, and check that draft acceptance is not exactly 0.

0. **Bit-identity, no load.** `test-llama-context`-style A/B is CPU-only, so on GPU: one server, temperature 0,
   `n_probs 20`, a 6k-token prompt beside one generating chat, yield off vs `--prefill-yield-layers 8` with the same
   flags. Compare the decoder's tokens and top-20 logprobs and the prompt's first 64 tokens. Any difference: repeat
   with `GGML_CUDA_DISABLE_FUSION=1` both sides (fusion across a cut) and with `--tp-devices` off (meta views). Also
   a 32k needle (the depth gate: QSA/indexer changes need one, KL alone misses sparse attention).
1. **Matrix.** ub 2048 vs 4096 x yield off / `N=8` / `N=5`, same pool where it fits (record when it does not).
   Load: the fleet replay or 4 generating chats (2k-token contexts, 1500-token answers) plus cold prompts of 8k, 32k
   and 128k arriving every 20 s, 20 minutes per cell, `LLAMA_RT_TRACE` on.
2. **Metrics per cell.**
   - prefill tok/s of the cold prompts (from `rq` records: prompt tokens over `pms`), reported in tok/s;
   - decoder ITL: per sequence, gaps between emissions from consecutive `s` records with `emit > 0` (nested records
     `yd:1` included, they carry the emissions now); p50/p99/max, and the stalled decoder-seconds metric used for
     today's numbers (sum over steps over 1 s of `ms x generating seats`), so the result compares with 2400;
   - decode tok/s per sequence while a prefill runs (`yp > 0` steps and the `yd` steps between them);
   - VRAM per card at idle and peak (`nvidia-smi --query-gpu=memory.used -lms 200`), and the lane and draft compute
     buffer sizes from the startup log;
   - host time per hold step (`LLAMA_PREFILL_HOST_TIMING=1` on one short run) and graph rebuilds per step.
3. **Decision rule.** Ship ub 4096 + yield if it fits the 2M pool (with `LLAMA_DSV4_UB_DEPTH`) and beats ub 2048
   without yield on both prefill tok/s and decoder ITL p99. Otherwise keep 2048 and ship yield alone if it cuts the
   stalled decoder-seconds without costing more than 5% prefill tok/s.

## Halo plan (Darwin qwen4exp, gfx1151)

On one halo (lubuntu1/3, free for Strix work), HIP build of the branch. Halos run prefill chunk 512 and MTP drafting,
and `qwen4exp` has GDN layers, so this mainly tests the recurrent pin and MTP on a real model:

- bit-identity as step 0 above (temperature 0 decoder beside an 8k prompt, yield off vs on);
- check how many hold ubatches actually yield (scheduled prefill checkpoints disable it per ubatch) from `yp`;
- chunk 512 vs 2048 with `--prefill-yield-layers` 4 and 8, 2 seats, prefill tok/s and decoder ITL p99 against the
  2k/200 target (2,000 prefill, 200 decode tok/s total at 4 conversations);
- VRAM: the MTP context loses compute-buffer sharing; record its buffer.
