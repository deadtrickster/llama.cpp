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
