# Halo GTT growth: what grows the darwin llama-server's device memory after warm-up (lu1/lu2/lu3, 12-30)

The operator's rule is static device memory after warm-up. It was not kept: `mem_info_gtt_used` of the darwin
server grew 10 to 15 MiB a minute under decode on lubuntu1 and lubuntu3, and MemAvailable fell with it, from
4.2 GiB at a start to 1.4-1.8 GiB 1.5 h later. This is what grows, measured read-only on production and on the
iGPU of lab2x1 with the halos' HIP runtime, and what this branch changes.

## What was measured on the halos

Read-only: `/sys/class/drm/card0/device/mem_info_gtt_used` every 30 s (every 250 ms for 4.5 min on lu1),
`drm-memory-gtt` of the server's fd in `/proc/<pid>/fdinfo`, the journal (`cuda-graph-stats`, every 500 graphs of
at most 64 matmul rows, `cuda-graph-new`, `[mem-plan]`). No request, no restart, no preload.

| Box, build, pid | Window | GTT growth | Re-captures (`capture` column) | Per re-capture |
|---|---|---|---|---|
| lu1, s10a, 2330469 | 04:27-04:46, 18.7 min | 250.8 MiB, 13.4 MiB/min | 3987, 213/min | 64 KiB |
| lu3, s10a, 1424491 | 04:27-04:53, 25.7 min | 237.9 MiB, 9.2 MiB/min | 4148, 161/min | 59 KiB |
| lu2, s11, 1645168 | 04:27-05:07, 39 min | 232 MiB, of which 214 in two steps (138.2 and 75.9 MiB) | 550, 14/min | 0.5 MiB/min outside the steps |
| lu1, s11, 3617253 | 04:49-04:57, warm-up | +852 MiB in 6.5 min, then +152 MiB once | 447, 22/min | about 1 MiB/min after |

- The growth sits in the server's own GTT (`drm-memory-gtt` of its fd tracks `mem_info_gtt_used` within 10 MiB),
  the host heap is flat: this is device memory.
- Over the 18.7 min window on lu1 the GTT delta of each 30 s window follows the count of graph re-captures
  (`corr` 0.51; replays -0.08, eager runs -0.28). On lu3, first 25 min: `corr` 0.82.
- The same on the long run, from the journal alone: lu1 s10a had 10-16 re-captures a minute from 02:50 to 03:40
  and a flat MemAvailable; at 03:40 the traffic turned to multi-seat decode, 86-247 re-captures a minute, and
  MemAvailable fell 17-35 MiB a minute for the next hour (70-126 KiB a re-capture by that noisier figure).
- Sampled every 250 ms, the growth comes in steps of 160 KiB (12 of 85 steps), 180 KiB (5) and multiples of 180 KiB
  up to 12x (2.3 MiB), with two steps down in 4.5 min: one exec graph, or all 12-15 chunks of one decode graph.
- The re-captures are the `[graph-cache]` map at work as designed: a captured decode graph changes shape (another
  batch, another KV length), runs eagerly once, and is captured again on the next call. Its exec instances already
  exist, so `ggml_cuda_graph_update_executable` called `hipGraphExecUpdate` on each chunk.
- New keys (`new=` of `cuda-graph-stats`, 30-2000 per 30 s) and eager runs cost nothing: a new entry has no exec.

## What the HIP runtime does with an exec update

lab2x1 has the same runtime build as the halos (`libamdhip64.so.7.14.60850`, kernel 7.0.0-48) on a GTT-only iGPU
(gfx1036). `tools/server/bench/hip-graph-exec-probe.cpp` and some one-off probes of the other HIP calls ggml makes
measure `mem_info_gtt_used` around each call:

| Operation | GTT after |
|---|---|
| exec graph of 128-224 kernel nodes / of 1000 nodes | 160 KiB / 380 KiB |
| 200-500 x capture, instantiate, launch, destroy | 0; also with the destroy right after two launches, no sync, 64 kept |
| 2000 events, 1500 pageable memcpyAsync, 1000 host funcs, 200 streams, 50 pinned, 50 registered ranges | 0 |
| 300 x `hipGraphExecUpdate` of one 500-node exec | +47.6 MiB, 158 KiB an update, all returned by the one `hipGraphExecDestroy` at the end |
| 300 x the same on a 200-node exec | +18.6 MiB, 62 KiB an update |

An update allocates the argument buffers of the nodes it changes and keeps the old ones until the exec is
destroyed. A hot decode graph is re-captured 200 times a minute and evicted never, so its exec keeps them for
good: 158 KiB a re-capture for a 500-node chunk, 62 for the 200-node draft graphs, 64 KiB averaged over the
halos' mix. On CUDA `cudaGraphExecUpdate` frees what it replaces, which is where the in-place update was written
for.

Host time per re-capture on the same box: 500 nodes 1.54 ms updated against 0.66 ms made anew, 200 nodes 0.36
against 0.33 ms.

## The fix

`ggml_graph_exec_traits` (`ggml/src/ggml-cuda/graph-cache.h`): a re-capture refreshes the exec in place where the
backend's update frees what it replaces (CUDA), and makes a new exec for the same capture and drops the old one
where it does not (HIP). The new one is made first, so a failed instantiate leaves the old exec. `ggml-cuda.cu`
routes `ggml_cuda_graph_update_executable` through it; the CUDA path is byte for byte the old one.

After it a re-capture costs one exec of transient room (160 KiB-2 MiB) and the execs are bounded by the map (64
entries), which the plan already counts (`[mem-plan] per device graph ... measured`). `tests/test-cuda-graph-exec.cpp`
replays 5 hot widths re-captured 200 times each through the real map with a runtime that keeps what an update
replaces: 142.7 MiB after warm-up refreshed in place, 0.21 MiB with the fix (the one exec made before the old one
is dropped), and a freeing runtime still refreshed in place with 5 execs in all.

## What is not fixed, and what a GPU window must check

- Two one-off steps of 76 and 138 MiB on lu2 (04:32, 04:38, 12 and 18 min after its start), +852 MiB in the 6.5
  min after lu1's restart and +152 MiB 9 min in, +533 MiB of lu1's first warm-up: the legacy device pool growing
  to shapes the load-time warm-up did not reach. It keeps its peak, so this is growth to a maximum, not a leak,
  but the maximum is not reserved and not in the plan (486 MiB measured against 2.5 GiB outside the plan 3 min
  after a fresh start). The candidates are the attention temporaries sized by the live KV length of a sequence
  and the query tile count (`ggml_cuda_pool_alloc` in `fattn-common.cuh`: `KV_max` at the sparse path, `dst_tmp`
  at `parallel_blocks * nelements(KQV)`), the dense f16 and MoE f16 scratches grown by `ggml_cuda_ctx_scratch`.
  Not verified: attribution needs an allocation log on a GPU, which this branch has: the legacy pool logs each new
  buffer (`ROCm pool[<dev>.<id>] (age <s>): new device buffer <MiB> for <op> <name> [ne], pool <MiB>`), one pool
  per backend context and stream, a rare event past warm-up.
- GPU check before a deploy: with the fix, `mem_info_gtt_used` after the first 10 min of multi-seat decode flat
  while `cuda-graph-stats` still shows 100-250 `capture` a minute (before: 10-15 MiB/min), and the steps of
  160 KiB gone from a 250 ms sampling. Then the one-off steps: read the pool's lines of the canary journal next to
  them, and size the warm-up for the shapes that reach past it.
