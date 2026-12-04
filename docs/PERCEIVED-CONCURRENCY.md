# Perceived concurrency

Goal: many long conversations on one GPU per replica, each one always streaming. Nobody should see a
long stall, whatever the other conversations are doing. This note says where the stalls come from
today, what to measure, and which change to make first.

References are `tools/server/server-context.cpp` unless stated otherwise.

## Where a stall comes from today

**One thread does everything.** Task admission, prompt-cache save/restore, batch building and every
`llama_decode` run on the server loop thread (`:2513-2519`, `:6039`, `:6773`, `:8401`). Anything that
blocks that thread is a stall for every conversation, not only the one being served.
`queue_tasks.yield_to_queue()` runs its work on that same thread (`server-queue.cpp:233-279`): a yield
services HTTP and cancels, it never gives the GPU back to another conversation.

**A prefill chunk is a whole `n_batch`, not a quantum.** `n_chunk = min(n_batch - batch.size(),
remaining)` (`:8094`), so one conversation's prompt is evaluated up to 2048 tokens (the default
`n_batch`, `common/common.h:483`) in a single `llama_decode` (`:7121-7130`). `--slot-quantum` does not
bound it: `slot_maybe_yield()` returns unless the slot is GENERATING (`:8851`), and prefills are only
ever parked under pool pressure (`:4183-4282`), never on a clock. At the measured 1863-2243 t/s
prefill of this model (`~/bin/qwen-next-server`) that is 0.9-1.1 s during which a streaming
conversation's token cannot be sampled.

**Decode gets 8 batches per prefill batch.** `--decode-per-prefill` (`:7510-7540`) is the second
clock: while a prompt is pending it runs 8 decode-only batches, then one batch that carries the
prefill chunk plus one token per generating slot (`:7487-7501` is built before `:7546`). The streaming
rate during a 100k prefill is therefore `(N+1) / chunk_prefill_time`: about 7.6 t/s at N=8 and
chunk 2048 on this model, about 25 t/s at chunk 512. Merged (N=0) it is 0.85 t/s.

**A restore is one blocking install on that thread.** `prompt_load()` (`server-slot-sched.cpp:4145`)
is called from `launch_prompt_cache()` (`:4685-4761`), before the seat has ever decoded. The file read
is unit-chunked at `--cache-restore-unit-mib` (default 256, `common/common.h:707`) and yields between
units (`:2814-2838`), but that yield only drains the queue. `install_groups()` has no yield at all
(`server-slot-sched.cpp:2979-3065`): one `read_many` of every group, then a `set_data_span` per group,
all on the loop. A 115k conversation is ~2.76 GiB of KV at ~24 KiB/token; measured on this box a
2.5 GB state is ~1.6 s of staging one way (`:3892-3896`), and NVMe reads run at 6.5-10.5 GB/s.

**A state that has to move costs the same on both sides.** `seq_offload()` (`:2914-2933`) and
`seq_restore()` (`:2938-2971`) copy the whole state out and back, on the loop, while every other
conversation waits. A yield that keeps the cells is free by contrast: `seat_release()`
(`:1002-1097`) is struct moves only, and re-seating a resident sequence logs "zero copy" (`:4670`).

**Every launch also copies idle conversations out.** `cache_idle_slots()` (`:4476-4517`) runs at the
end of each launch (`:6051`) and saves every idle resident to the prompt cache; with write-through the
rows are adopted from disk, but the non-row state is still copied on the loop.

**Checkpoint copies land inside a prefill.** `create_checkpoint()` takes a PARTIAL state copy
(`:5740-5741`, called at `:8259`), and a restore of one is a copy back (`:7867`), both on the loop
thread between batches.

**Admission cannot see where the next conversation's state lives.** `get_available_slot()` scores
resident sequences by prefix and otherwise takes the LRU seat (`:4527-4684`); the queue is FIFO
(`server-queue.cpp:90-113`). `find_better()` ranks cache entries by restorable depth and prefix only
(`server-slot-sched.cpp:4023-4103`): a spilled entry one token deeper beats a resident one and pays a
full NVMe read plus install.

## What to measure

1. Per-conversation inter-token gap, p50 / p99 / max, split by what the neighbour was doing
   (prefill, restore, spill, idle). p99 is the metric; the max is the anecdote.
2. Time to first token after a switch, split by where the state came from: resident (zero copy),
   RAM tier (`seq_offload`), NVMe (`unspill` + `install_groups`), and by entry bytes.
3. Pass composition from `/metrics`: `add_decode(n_prompt, n_gen, us)` already records prompt and
   generation tokens per pass (`:7150`), so a gap can be attributed to a pass rather than guessed.
4. GPU idle between steps per cause (nsys step intervals), to separate "the loop was copying" from
   "the GPU was busy for someone else".
5. The worst conversation, not the mean: perceived concurrency is a max over conversations.

## Harness plan

A pytest in `tools/server/tests/unit`, modelled on what exists: `_stream()` already records first and
last arrival plus every gap (`test_seq_registry.py:464-506`), and
`test_a_spill_does_not_stall_a_running_generation` already asserts `max(gaps) < 1.0` against a
deliberately slowed neighbour (`test_cache_ladder.py:265-304`).

Shape: N=4 streamed conversations (temperature 0, `ignore_eos`), each recording gaps; then, staggered
in, (a) one ~100k-token prefill, (b) one cold NVMe restore of a conversation whose record is on disk,
(c) one conversation coming back from the RAM tier. Report per-conversation p50/p99/max per phase.

Arms, each run twice, compared by test id: default; `--prefill-chunk 512` (the change below);
`--decode-per-prefill 0` and `8` to prove the lever is the one being pulled. Test hooks that already
exist make the restore slow and visible: `LLAMA_SERVER_RESTORE_UNIT_BYTES`,
`LLAMA_SERVER_RESTORE_DELAY_MS`, `LLAMA_SERVER_L2_WRITE_DELAY_MS`.

Scale: the dummy models in the suite (train ctx 256, `n_batch 32`) reproduce the batch composition in
seconds; the numbers above only mean anything on the production model, so one run with
`Qwen3.8-Flash-Next` and a 100k document, on a quiet box, per arm. Assert p99 with a generous bound,
never max, and re-run alone before calling a regression (`test_cache_ladder`'s failure set moves
under load).

## Ranked changes

**1. Bound a prefill chunk when someone is generating.** `prefill_chunk = generating.empty() ? n_batch
: min(n_batch, quantum)` at `:8094`, reusing `--slot-quantum` or a new `--prefill-chunk`.
*Effect*: the streaming gap becomes chunk/prefill_rate, ~0.23 s instead of ~1.0 s at 512, and the
streaming rate during a prefill rises with it (~7.6 -> ~25 t/s at N=8). A lone prefill is unchanged.
*Risk*: prefill throughput drops a few percent from per-batch overhead, so TTFT of the prefilling
conversation grows; fewer tokens per pass interacts with checkpoint placement (`:8150-8190`) and needs
a test that checkpoints still land on the grid.

**2. Price residency in the cache choice.** In `find_better()` (`server-slot-sched.cpp:4049-4103`)
prefer a resident entry when two entries are within a few hundred tokens of restorable depth, or weigh
"bytes on disk / device rate" against "extra prefix / prefill rate"; log the decision.
*Effect*: removes the worst restore per switch, the one bought for a negligible prefix gain.
*Risk*: choosing the shallower entry costs re-prefill; the 0.25 `f_keep` floor and the "the seat's own
prompt is not a miss" rule must keep holding.

**3. Prefetch the next conversation's state while the current one decodes.** The write side already
has a worker (`server-slot-sched.cpp:2258`); a reader thread could fill a staging buffer for the head
of the deferred queue, and the loop installs at a tick boundary.
*Effect*: takes the 0.3-0.5 s disk read out of the stall; the H2D install remains.
*Risk*: a buffer the size of the conversation held in RAM (`read_many` already holds every group at
once, `:3040`), plus invalidation if a punch lands mid-prefetch; it needs a cost-ordered "who is next",
which does not exist yet (FIFO today).

**4. Chunk the install, not only the read.** Give the seat a RESTORING state and install k groups per
tick between decode batches; reuse the `restore_unit_mib` split for `install_groups()`
(`:2979-3065`) and make the yield return to the batch loop rather than only draining the queue.
*Effect*: a 1.5-2 s stall becomes 8-16 slices of ~50-150 ms; TTFT of that one conversation grows.
*Risk*: a half-installed sequence must be un-batchable and rollback-safe (`:3001-3007` sets the
precedent), and the batch builder must skip it.

**5. Take the copies out of the launch path.** `cache_idle_slots()` at `:6051` and the forced
write-through at the end of a reply (`:8646`) are the same class: a synchronous copy at a moment when
everyone else is streaming. Defer both to the L2 worker, or bound them per pass.

## First change

Do 1. It is one expression at `:8094` plus a flag, it needs no new state machine, and it moves the
metric the goal is stated in: the inter-token gap of a streaming conversation while another one
prefills, from ~1 s to ~0.25 s, with the streaming rate during a prefill rising by roughly the same
factor. 2 is the natural second: it removes the restores that are not worth their I/O, and it is the
cost model 3 needs anyway. 4 is the expensive one, because it touches the seat state machine.

## The single-threaded loop: what to move off it

Bounding a stall is not removing it. The loop thread does admission, restores, copies, checkpoints and
decode, so every copy it makes is GPU idle for every conversation. This is the inventory, then the
design that takes the copies away.

### A. Every blocking operation on the loop thread

| operation | where | what it blocks on | cost (2.76 GiB is a 115k conversation at ~24 KiB/token) |
|---|---|---|---|
| NVMe record read + install | `server-slot-sched.cpp:2979-3065` (`install_groups`), called from `load()` `:4145` | one `read_many` of every row group, then a `set_data_span` per group; no yield at all | 0.3-0.5 s read at 6.5-10.5 GB/s, plus the install, plus every group's buffer live in host RAM at once |
| spilled state read | `server-slot-sched.cpp:2718-2838` (`unspill`) | the file, in `--cache-restore-unit-mib` units; the yield drains the queue, not decode | measured 916 ms for 0.28 MiB with the delay hook; ~1.6 s for 2.5 GB without it |
| take the seat's state out (RAM tier) | `server-context.cpp:3059-3078` (`seq_offload`) | `llama_state_seq_get_data_ext`, a full device readback | ~1.5-2 s (`:4038-4041`: 2.5 GB out, 1.6 s of KV staging, 2.5 GB back) |
| put it back | `:3083-3116` (`seq_restore`) | `llama_state_seq_set_data_ext`, a full host write | the same, one way |
| idle conversations saved at every launch | `:4621-4662` (`cache_idle_slots`), called at `:6256` | one `prompt_state_save` per idle sequence | ~0 when the rows are already on disk (adopt), else a whole-state copy each |
| context checkpoint taken mid-prefill | `:5927` (`create_checkpoint`, PARTIAL) | `llama_state_seq_get_data_ext` with `PARTIAL_ONLY` | 180-330 MiB on the 27B, i.e. tens of ms, once per `--checkpoint-grid` tokens |
| checkpoint restored mid-prefill | `:8080` | the same call, the other way | the same |
| write-through per decode pass | `:7374` -> `:6773-6897` | extraction of one window's rows, bounded per pass | ~6 MiB per 256-token window for qwen4exp |
| the prefill batch | `:8321` | one `llama_decode` of up to the chunk | what `--prefill-chunk` bounds |

### B. A state-mover worker

One worker thread with a job queue and its own CUDA stream, and a pool of pinned staging buffers
(`SM_STAGE_MIB`, default 2 x 256 MiB). A job is one move:

```
kind:   fetch (record -> host staging) | store (host staging -> record) | save (state -> record)
seq:    the conversation, never a seat
plan:   [(pos_lo, n_window, hash, offset, len)]   resolved by the loop, read by the worker
state:  QUEUED -> RUNNING -> DONE(bytes)          set by the worker, read by the loop
```

What the worker may touch, and what it may not:

- It may read and write files (the pack store, the spill files), hash and verify bytes, and fill or
drain **its own** pinned staging buffers. All of that is RAM and disk, and none of it needs the
context.
- It may not call any `llama_*` function. `llama_context` is not thread-safe and its backend scheduler
  allocates graphs and syncs streams: a state get/set from a second thread races the next decode. That
  is why stage 1 moves only the *read*: the worker produces the prepared per-group buffers, and the
  loop does the install (the `set_data_span` calls) from those buffers with no read in front of it.
- The staging buffers are plain host memory today. `start_mover()` no longer takes a buffer type: the device's
  pinned host buffer type is resolved but unused until the install-from-pinned step, which is what the install
  time per GiB is there to price.
- Stage 2 gives the worker the device side too, and it needs a new hook in `llama_memory`: reserve the
  cells for a sequence, hand its tensor range and offset map to the caller, and accept an async copy on
  a caller-supplied stream. The worker then does `cudaMemcpyAsync` into reserved cells on its own
  stream, records an event, and the loop never sees the copy - it only checks `event.done()` before the
  sequence is admitted to a batch. Until that hook exists, an async copy cannot be expressed without
  reaching into the memory implementation from the server, which is the same race in a new place.

Ownership, so the two threads never touch one `seq_id`:

- One owner per record at a time, and the *task* is what waits. The loop owns a sequence while it is
  seated or resident; from `submit()` until the install the record's bytes live in the job. There is no
  `NOT_READY` sequence state in the implementation: the task that asked carries the read's key, the seat
  it was going to take is released, and the deferred queue will not hand it another seat until
  `fetch_ready(key)` - so nothing half-installed is ever batched, without a new state on the sequence.
- The loop is the only writer of the sequence state machine and the only caller of `pool_admit`, so a
  job never changes the resident set; it only fills cells the loop already reserved.
- A cancel or a shutdown drains the queue: submitted jobs are completed or rolled back by the worker
  before the context is freed, and a half-installed sequence is rolled back to empty (the rule
  `install_groups` already follows at `:3001-3007`).
- The only lock on the hot path is an atomic `done` flag per job; the loop's check is a load.

What stays on the loop, exactly: every `llama_*` call, the pool's accounting, `pool_admit`,
`seq_rm`/`seq_add`, the sampler, and the final commit of an installed sequence (its prompt, its
cursors, its group list). That is metadata and API calls that need the context; it is not a copy.

### C. Order, and where it stands

1. **NVMe read and host staging off-loop** (`install_groups` and `unspill`). The cheapest and the
   biggest: the 0.3-0.5 s read leaves the loop before the install does, with no `llama_memory` change.
   Fail-before: the harness's TTFT-by-tier test with `LLAMA_SERVER_RESTORE_DELAY_MS` set - the read's
   delay must stop appearing in every other conversation's inter-token gap.
   *Done for whole-state records* (`59a56652f`): `load()` submits a fetch and returns NOT_READY, the seat
   goes back and the task defers, the mover thread reads into its own staging from a copy of the record's
   metadata, and its completion wakes the loop to install from there. Measured on the CPU box with a
   0.28 MiB record slowed to ~600 ms of read: a streaming neighbour's worst gap inside the restore went
   from 406-624 ms (the whole read) to **2 ms**. *Not done*: a grouped record still reads its rows inside
   `install_groups` on the loop - the same trick one parameter away, `install_groups` taking the staged
   rows instead of calling `read_many` - and the staging buffers are plain host memory, not the pinned
   buffer type `start_mover()` was handed.
   **What the install costs** (CPU box, 1822-token conversation, 1.133 MiB of state, `set_data_ext` into
   the KV, timed on its own): **0.30 ms, 3.40 GiB/s, i.e. ~294 ms per GiB**. That is the part stage 1
   leaves on the loop, and it is why the read going away is not the end of it: a 115k conversation
   (2.76 GiB) still holds the loop for ~0.8 s while it installs.
   *Stage 2, done* (`6f562184a`, `3b09e7e44`): a staged whole-state record installs through
   `llama_state_seq_set_data_ext_async()`. The bookkeeping stays on the loop (it is `llama_context`'s);
   the tensor copies are enqueued on the context's own backends - the streams the decode already uses, so
   the sequence's first batch is ordered behind them - and the loop moves on. The staging is kept alive by
   a fence the mover waits off the loop (`llama_state_async_wait`, a device call that touches no context).
   **Measured** (RTX 4080 SUPER, card 2; Qwen3-Coder-Next Q4_K_M entirely on the device, `-ngl 99`;
   `-c 16384`, `--cache-ram 3000`, `--cache-stage-mib 4096`, `--cache-group-tokens 0`; a 9711-token
   conversation whose record is **2427.863 MiB** on disk, the size of a deep darwin one):

   | install | the loop's own time | |
   |---|---|---|
   | `--no-cache-stage-async` | **558.1 ms** | 4.25 GiB/s |
   | `--cache-stage-async` | **100.5 ms** | 23.59 GiB/s |

   The second figure is the enqueue loop's own cost, not a copy rate: the bytes are on their way on the
   context's streams and the mover waits the fence. **5.5x less loop time** for a 2.4 GiB install. The read,
   off the loop in both arms, was 1432-1676 ms.
   The staging is taken from the device's host buffer type (pinned), which is what makes the enqueue a real
   async copy rather than a synchronous bounce; `--no-cache-stage-async` remains the A/B.

   **Measured on card 1, production shape** (Darwin-180B-NVFP4, `POOL=589824`, `SLOT_CTX=262144`,
   `CACHE_RAM=32768`, `SPEC_NMAX=4`, `--cache-group-tokens 0`; the conversation runs, the server stops and
   the record is restored after a restart, with a second conversation streaming through it). Every arm gets
   `--cache-stage-mib 8192` so only the install's method differs — glm-all's default budget is 2 GiB and a
   3.5 GiB record would read on the loop there:

   | arm | depth | install on the loop | read off it | other stream's max gap | TTFT | acceptance | answer |
   |---|---|---|---|---|---|---|---|
   | glm-all `9020bbff6` | ~100k (115,000 tok) | `installed` 3,499.983 MiB / **471.1 ms** | 1,486 ms | **625.6 ms** | 2,302.6 ms | 0.9091 | reference |
   | stage2 sync | ~100k | **190.2 ms** (repeat 173.5) | 1,864 ms | 867.8 (repeat 1,041.6) | 2,935.5 ms | 0.9091 | differs from the reference at char 114, and differs from itself on a repeat |
   | stage2 async | ~100k | **43.4 ms** | 2,139 ms | 781.7 ms | 3,035.6 ms | 0.9091 | **byte-identical to the reference** |
   | glm-all | ~230k (230,000 tok) | `installed` 6,874.388 MiB / **704.3 ms** | 3,047 ms | **1,239.9 ms** | 4,262.0 ms | 0.9000 | reference |
   | stage2 sync | ~230k | **352.6 ms** | 3,292 ms | 1,497.0 ms | 4,657.9 ms | 0.9000 | identical to the reference |
   | stage2 async | ~230k | **79.1 ms** (repeat 93.4) | 5,041 (repeat 5,406) | **3,419.1 ms (repeat 2,235.4)** | 6,303.5 (repeat 6,667.5) | 0.9000 | identical to the reference |

   **What that says.** The install does leave the loop — 4-11x less loop time on the same bytes, stable
   across repeats — and the restored state is good: acceptance is 0.9091 / 0.9 on every arm and the greedy
   continuation matches between builds wherever the GPU is bit-stable (the one divergence is `stage2 sync`,
   which also disagrees with *itself* on a repeat, so it is tie-breaking, not state). But the other
   conversation does not gain, and at 230k it loses badly: 3,419 ms of gap for async against 1,240 ms for
   the baseline. The copies are enqueued on the same stream the decode uses, so the loop is free while the
   GPU is not — the next batch of every other sequence queues behind 3.5-6.9 GiB of copy. TTFT and the read
   also grow (read 5.0-5.4 s against 3.0 s): the staging is being copied *out of* while the read writes
   *into* it. So the metric the change was aimed at improves and the felt one regresses; the next step is
   per-chunk interleaving (one ~20-30 ms chunk of copies per loop tick, the sequence admitted only after
   the last chunk's fence), *not* a second copy stream: the KV tensors are shared, and a decode of another
   sequence can read cells mid-write - masked in the batch, but a torn value can be NaN and NaN*0 poisons
   softmax.

   The unit test (`tests/llama-context`, cases `rt_async` and `rt_async_mt`) proves the two paths produce
   identical state, and the second runs the loop-enqueues/mover-waits shape against a CUDA build.
   **Known, and not fixed:** the read a deferred task starts at defer time is chosen from the prompt cache only
   (`best_for`), and it ignores a *resident sequence* that could serve the same task zero-copy. A task that will be
   re-seated onto its own cells may therefore have started a disk read it never needed. It costs a read (bounded,
   released by the prune when the task installs or goes away), never a wrong state; production runs grouped records,
   which do not take this path at all.
2. **RAM-tier offload/restore as async copies on a side stream** (`seq_offload`/`seq_restore`), which
   needs the `llama_memory` reserve-and-copy hook above. Fail-before: the same test at the RAM tier.
3. **Idle-slot saves and checkpoint copies** on the same hook. Smallest total time, but the most call
   sites, so last.

## What the harness says, and what the server does with it

The private `x_hint` on a completion body (`docs/HARNESS-HINTS.md`) is the third input the scheduler
needs: the class of work (interactive, a job result, background), whether a person is watching this
stream, and when the conversation's next turn is expected. It is already used by admission, by the
yield quantum and by the pool's eviction order; the state mover is its natural fourth consumer - a
conversation whose next turn is expected in T seconds is the one to prefetch, and the one whose copy a
person is waiting on is the one to schedule first.
