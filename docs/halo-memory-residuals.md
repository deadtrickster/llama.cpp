# Halo memory residuals: what the heap and the other anon hold (darwin on lu1/lu2/lu3)

The ledger (`hands-off/fleet/designs/halo-memory-ledger.md`) leaves, beside the 5 GiB state arena that another
branch is sizing, two lines without an owner: the glibc heap (1.30 GiB before the slabs work, about 0.8 now) and
"other anon: l2 bufs, threads, small arenas" (0.90 GiB), plus two lines of the plan that are estimates: kept graphs
at 20.2 MiB a graph against 4.1 measured, and a fixed 1280 MiB for the device pools. Each GiB is 31k cells. This
is what those bytes are, measured with a new tracer on CPU, and what this branch changes.

## Method

`tools/server/bench/alloc-live.c` is an `LD_PRELOAD` shim that attributes every live heap chunk to its allocation
stack and every anonymous `mmap` to its caller; on `SIGUSR2` it writes the per-site live bytes, `mallinfo2` and
`/proc/self/smaps`. `alloc-live-drive.py` runs one traced server through conversations and large `/tokenize`
bodies and takes a dump after each phase; `alloc-live.py` ranks the sites and the mappings. Everything ran on
lab1x1 (24 cores, CPU build of this branch, RelWithDebInfo), `nice 19`, ports 29950-29999:

- the small test model `qwen4exp-moe.gguf`, 6 seats, `-c 262144`, `--mem-static --mem-plan`, a 4 GiB disk tier,
  80 conversations of 3 turns x 2000 tokens and 48 `/tokenize` bodies of 40k tokens (`small3`), 6 at a time;
- darwin's graph from the metadata-only shards (zero weights, real shapes: vocab 248320, MTP, indexer), 6 seats,
  `-c 598016`, same flags (`dm1`): 26 tok/s a request on CPU, and under the shim a decode step took 70 s a token
  (a stack walk per allocation on the MTP verify path), so only its dump after the load is used: the traffic side
  comes from the small model.

What a halo does differently: the KV pool and the compute buffers are GTT and pinned host memory there, not anon;
the HTTP thread count is `hardware_concurrency - 1` = 31 instead of 23; bodies are 130k-token conversations.

## What holds the memory

### After the load, darwin shape, 598016 cells (`dm1`, dump 0)

| Site | MiB | Owner | In the plan? |
|---|---|---|---|
| KV cells' bookkeeping | 210 | `llama_kv_cells::resize` 118.6 (pos, ext, shift, seq set, used bits) + `seq_pos` slabs 91.2: 368 B per cell over 4 cells objects (attention, indexer, MTP) | no, until 67540fc6f2 |
| graph meta buffers | 97 allocated | `llm_graph_result::reset` 6 x 16.2 MiB (reserve + 2 prev, target and MTP); touched part not measured | the kept-by-shape graphs only |
| vocabulary | 66 | `llama_vocab::impl::load` 34.7 + BPE ranks 31.1 + unicode tables 2 | yes: loaded before the plan reads MemAvailable |
| direct-write buffers | 48 | 6 x 8 MiB, malloc'd | yes: made before the plan |
| eta dataset ring, pack pool | 16 | `eta_dataset::start` 8, `cache_buf_pool::open_packs` 8 | no |
| output and work buffers | 211 | CPU backend only: on HIP these are device and pinned | yes (compute) |
| free in the arenas at load | 70 | glibc | - |

`[heap]` was 329 MiB resident for 262 MiB in use. Thread stacks: 42 threads, 8 MiB each, 1.5 MiB resident together.

The bookkeeping of the cells is the finding here: 368 B per cell is 1.1% of a cell's 32.5 KiB, 260 MiB at 704512
cells and 370 MiB at 1M, allocated when the context is made, that is after the plan has read MemAvailable, and in
no line of the plan. On the test model it is 92 B per cell against 712 B of buffer.

### Under traffic, small model (`small3`, 40 conversations x 3 turns x 2000 tokens a phase)

| Window | anon | [heap] | heap live at sites |
|---|---|---|---|
| load -> phase 1 | +488 MiB | +15 MiB | +43 MiB |
| phase 1 -> phase 2 | +146 MiB | +6 MiB | +16 MiB |

Almost all of the anon growth is the CPU compute buffer's pages (587 MiB touched at load, 760 after; GTT on a
halo). The heap's growth per phase is the disk index: one entry per turn, each with

- its prompt tokens, 4 B a token (`server_tokens::clone <- l2_prefix_at`, 2.6 MiB a phase);
- the delta record of the turn (`server_delta_record_full`: the window of history messages a delta render needs,
  6.9 MiB a phase, and the seam text `delta_cut_seam`, 4.1 MiB a phase).

Together 45 KiB a turn of 2000 tokens, 0.26-0.35 MiB a conversation: 60 MiB after 180 turns. Records that are not
exact prefixes of their successor are never superseded (the ledger: letibot re-tokenizes the reply it re-sends), so
the index grows until the disk tier's budget evicts by last use. On a halo a 130k-token turn is about 0.6 MiB of
tokens plus its delta window, and the number of turns is the tier's bytes over 4.2 GiB a record: a 500 GiB tier
holds about 120 records, 0.1 GiB of index. Everything else that stays is small or estimated: the samplers'
buffers (about 4 MiB a seat for this vocabulary: the candidates and the probabilities), the slot prompts, the
scheduler's per-step vectors, under 30 MiB together.

The rest of the request path is transient: 2100 MiB of allocation traffic a phase, 8.6k calls a request, and
what remains of it lives in the glibc arenas.

### The glibc arenas

Every HTTP thread that mallocs while the arenas it may use are busy gets an arena of its own (glibc's limit is
8 x the cores), and an arena keeps its high-water mark for the life of the process: glibc only releases the top of
an arena, and a freed chunk below a live one stays resident. On the base build, 36 large `/tokenize` bodies sent
16 at a time to a 16-thread server made 15 arenas (`test_arena_count_is_bounded_under_mem_static`, red run). After
`small3`'s traffic the 8 arenas the bound allows held 50 MiB resident, 48 MiB of it free (`mallinfo2`:
in use 83, free 53). A halo runs 31 HTTP threads on 0.5 MB bodies: each arena's high-water mark is the JSON DOM,
the render and the tokenizer's work of the largest request that thread parsed, 10-25 MiB at a guess, so 0.3-0.7 GiB
of mostly free pages that nothing frees. That is the bulk of the ledger's "other anon".

Thread stacks are not it: 8 MiB virtual each, 1.5 MiB resident for 42 threads.

## What this branch changes

| Commit | Change | Effect on the halos |
|---|---|---|
| 63ef3cab5e | `--malloc-arena-max`, 8 under `--mem-static`, set before any thread mallocs | the arenas' high-water is 8 marks instead of up to 31: 0.3-0.5 GiB of anon back, 9-15k cells |
| 67540fc6f2 | the plan's per-cell cost includes the cells' bookkeeping, measured by the dry runs (`llama_memory_host_bytes`) | no hole in the margin: 0.26 GiB at 704512 cells that used to come out of it |
| 34fd99a436 | the request path's growth is a plan line, `--mem-plan-heap-mib` (512): the arenas, the stacks, the index | the margin is the margin; set the line from the audit's lowest MemAvailable less the predicted floor |
| 34fd99a436 | the warm-up's measurements are written after every warm-up, a line it could not measure keeps the last good figure, `--mem-plan-measured` names the file without `--slot-save-path` | the second start prices kept graphs and device pools from measurements: N graphs x 16.1 MiB (520 cells a graph) and 1280 MiB less the pools |
| 34fd99a436 | the device pools line measures what the load-time warm-up grew, before the graph warm-up starts | the measured pools line no longer under-counts the pools |
| f7f5f8e5b3 | the tracer, its driver and its report in `tools/server/bench` | - |

Tests on lab1x1, this build: `test_mem_plan.py` 11, `test_mem_static.py` 6, `test_mem_residuals.py` 1,
`test-mem-plan-measured`: 19 passed. Red on the base commit's build: 15 arenas against the bound, no line for
the cells' bookkeeping, no measured-file-by-name, no request-path line.

## The table

GiB at 704512 cells x 6 sequences. "Now" is the ledger's line; "after" is this branch, with what is left and how.

| Item | GiB now | GiB after | How |
|---|---|---|---|
| HTTP threads' glibc arenas (other anon) | 0.3-0.7 (31 marks; estimated from the CPU runs) | 0.02-0.05 (8 marks, 5 MiB free between them) | `--malloc-arena-max` 8 under `--mem-static` (63ef3cab5e), and `--malloc-mmap-kib` 256 under `--mem-static`: the request path's transients are mappings of their own, so the arenas stay small and their tops are trimmed at 128 KiB. `malloc_trim` stays the last resort (`LLAMA_SERVER_MALLOC_TRIM_MIB`, default 512 MiB, which the free half no longer reaches) |
| l2 read buffers, row prefetch, state arena at first traffic (other anon) | counted in 0.9 | 0 | static, at load (S1, in production) |
| thread stacks | 0.001 | 0.001 | nothing to do |
| KV cells' bookkeeping | 0.26, in no line | 0.26, a plan line | 67540fc6f2: 368 B a cell, 0.36 GiB at 1M |
| vocabulary, graph meta buffers, eta ring | 0.07, 0.1, 0.01 | same | the first is read by the plan; the meta buffers' touched pages could be a warm-up measurement (not done) |
| disk index and delta records | 0.1-0.3 (tier size / 4.2 GiB records x 0.6-1.8 MiB) | same | bounded by `--cache-tier-disk-mib`; a later cut: keep hashes at a few depths per record and read a candidate's tokens from its header |
| request-path growth the plan did not count | 0.5-1.0 | counted | `--mem-plan-heap-mib 512` (34fd99a436), then the audit's figure |
| kept graphs at a first start | N x 0.016 over | 0 from the second start | the measured file survives every start (34fd99a436) |
| device pools at a first start | 1.25 fixed | measured | the load-time warm-up's growth is in the file (34fd99a436) |

Net: about 0.3-0.5 GiB of host memory comes back (the arenas), and 0.8-1.3 GiB that used to leave the margin
unannounced are now plan lines. Cells: +9-15k from the arenas; the plan lines cost the cells they always cost,
only knowingly.

## The two lu2 smaps questions (2026-12-31)

A smaps dump of a halo (`llama-server`, RSS 9.08 GiB, lu2) left two items of the ledger without a name: an unlabelled
512 MiB mlocked anonymous mapping, and a glibc heap 934 MiB resident of which 1.0 GiB was in use and 0.8 GiB free and
still held.

### The 512 MiB mlocked mapping is the group-read region

It is `cache_buf_pool::make_shared_static(read_bytes)` in `mem_static_make()` (server-context.cpp), the buffer the
row-group restores read into. `read_bytes` is `--read-buf-mib` when set, else `cache_buf_pool::readers_cap()`
(cache-pack.cpp): `rings x ring_bytes` = 8 (default, `LLAMA_SERVER_L2_RINGS`) x 64 MiB (default,
`LLAMA_SERVER_L2_RING_MIB` / `_BYTES`), so 512 MiB, and `LLAMA_SERVER_L2_BUF_OUT_MIB` / `_BYTES` override the total.
`cache_buf_pool(region_t, bytes)` mlocks it. It is not `--mem-plan-heap-mib 512`: that is the request path's heap line
and is not locked.

`--read-buf-mib N` shrinks it. The floor is what concurrent row restores need - one ring, 64 MiB - and what the bytes
buy is restore throughput and reads that are not deferred (a restore that finds no ring is asked again later, "not
now"). So the 512 MiB can come back at the cost of restores that wait, not of correctness.

### The glibc heap's 0.8 GiB held free

The `[mem]` block prints `glibc heap in use, free, mmapped (trimmed)` and calls `malloc_trim(0)` whenever
`mallinfo2().fordblks` is above `LLAMA_SERVER_MALLOC_TRIM_MIB` (default 512 MiB). `--malloc-arena-max 8` under
`--mem-static` (63ef3cab5e) bounds the number of arenas, not each arena's high-water mark; the 0.8 GiB is that mark.

What fills an arena is the request path's transients: the body of a long POST, the JSON of it, the rendered chat
prompt, the tokenizer's work and the JSON of a long `/tokenize` answer. glibc decides per block whether it is a
mapping or arena memory by `M_MMAP_THRESHOLD`, and it **raises that threshold to the size of every block it just
freed** (up to 32 MiB), then never lowers it, and with it `M_TRIM_THRESHOLD` to twice that. So the first long
request's buffers are mappings that free returns, and every later one comes out of an arena: the arena grows, and
its top, up to `M_TRIM_THRESHOLD`, is never given back. `malloc_trim(0)` only runs at the `[mem]` cadence into
the middle of the same churn, and it can only return what is free at that instant.

Measured on lab1x1 (small model, CPU, 200k-token `/tokenize` bodies 12 at a time and 8 conversations x 3 turns x
2000 tokens, production-shaped pools, `LLAMA_SERVER_MALLOC_TRIM_MIB=0`, `malloc_info` per arena at the [mem] tick):

| `--malloc-mmap-kib` | arenas `current` | of it free | free not in any bin (arena tops) | live in arenas | RssAnon after the traffic |
|---|---|---|---|---|---|
| 0 (glibc's own) | 187.25 MiB | 121.17 MiB | 112.64 MiB | 66.08 MiB | 11092.9 MiB |
| 256 (the new default under `--mem-static`) | 17.68 MiB | 5.07 MiB | 1.01 MiB | 12.61 MiB | 10974.8 MiB |

116 MiB of retained free and 118 MiB of RSS come back; the run's own wall clock is not compared, the box was at
load 90-160 from other work while both ran. The live blocks that were cut out of the arenas (54 MiB, the graph
outputs and the seats' own buffers) are mappings now, so `glibc_heap_mmapped_bytes` carries them: it is not a leak.

`--malloc-mmap-kib 256` (mallopt `M_MMAP_THRESHOLD` 256 KiB and `M_TRIM_THRESHOLD` 128 KiB, both before any thread
exists) is the fix: a block over the threshold is a mapping of its own, so its free returns the pages, and an arena
top over 128 KiB is trimmed on the free that reaches it. The transients do not change size or count, they change
where they live. Two consequences for the plan: the `mmapped` column is not a leak, and the `free` column is no
longer the request path's high-water mark.

What is left of the retention is `malloc_trim`'s job only as the last resort: with the pin the free half measures
5 MiB, so the 512 MiB default never fires. Nothing in this branch moves `malloc_trim`'s threshold.

## Not verified

- The halos themselves: the 0.8 GiB free and the mmap threshold creep that keeps it are measured on the CPU small
  model on lab1x1, not on lu1/lu2/lu3. What to read after the deploy: `glibc_heap_free_bytes` should fall to a few
  MiB per arena high-water and `glibc_heap_mmapped_bytes` should carry what it held; the sum of the two is what to
  compare against the ledger's line.
- The cost of the pin: it trades arena reuse of a block over 256 KiB for an mmap and a munmap, and a fault per page
  touched. Not measured: the two lab1x1 runs of this branch ran at load 90-160 from other work, so their wall clock
  is not comparable. A halo's own `[mem]` cadence and its prefill rate are the measurement that matters.
- The arena high-water mark on a halo: the `[mem]` line's "glibc heap in use, free" and the `[mem-plan]` audit's
  "lowest less the floor" are the two figures that size `--mem-plan-heap-mib`, and with the pin the free half is no
  longer the request path's peak.
- The cost of 31 HTTP threads sharing 8 arenas under a burst of large bodies (malloc lock contention while they
  parse and tokenize): not measured. `--malloc-arena-max 0` is glibc's own rule again.
- The device pools split (load-time warm-up against graph warm-up) on HIP: CPU only here; the code path is the
  one the warm-up already used for the graphs.
- The kept graphs' count N in production: the per-graph over-count is 16.1 MiB (20.2 planned, 4.1 measured).
- One traced run of the small model (`small1`, before the arena bound) died with a SIGSEGV at ip 0x1200 after
  about 130 tasks; the same workload under gdb ran 192 tasks, `small3` and `plain1` (no tracer) ran 1500+. The
  tracer's books were checked against a 12-thread malloc storm (exact). Not reproduced, not explained.
- The shim on the darwin shape under traffic: with MTP a decode step took 70 s a token, so no dump of that run
  covers the request path at production shapes (the delta records, the index and the sampler buffers there).
- The darwin-shaped run's `[heap]` after the load: 329 MiB resident for 262 MiB in use; the touched part of the
  six graph meta buffers (97 MiB allocated) is inside that difference and was not separated.
