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

## The canary (s13 = 91577c8c8d, lubuntu1 from 05:36:44)

44 min after health ok: +874 MiB of GTT in five steps and +6 MiB outside them, over 768 re-captures. From
05:46 to 06:10 the GTT moved 2.9 MiB while 407 re-captures went by; before the fix they held 25 MiB.

| step | MiB | what ran | pool lines in it |
|---|---|---|---|
| 05:40:22 | +609.2 | first prefills | `MUL_MAT node_11 [2560,8192,1]` 85.05 MiB, `node_17 [320,107,1]` 2.21 MiB, five under 0.1 MiB: 90 MiB named |
| 06:10:36 | +209.6 | task 11247's prefill | `node_3 [4560,1152,1]` 10.52, `node_34 [3456,4560,1]` 31.56, `ffn_up-0 [4304,4560,1]` 39.31 MiB: 81 MiB named |
| 06:15:15 | +43.7 | two prefills (tasks 12787, 12793) | none |

So the pool is one of the things that grow, and the rest of each step is not the pool: the scratches
(`ggml_cuda_ctx_scratch`: dense x, f32 split to f16, hc xn, MoE sum), the BLAS workspace, the graph execs, and what
the library takes for a kernel or a shape it has not seen (code objects, workspaces). The canary build only named
the pool; since then every runtime allocation of the backend has a line.

## Naming the rest

`ROCm runtime[<dev>]: <site> new <MiB>, freed <MiB>, total <MiB> for <op> <name> [ne]`, one WARN line per
allocation, with the running total over all the sites. Read the total next to `mem_info_gtt_used`: what the total
does not cover is the library's. The sites:

- `pool <id>, <MiB> after it (age <s>)`: a new buffer of a legacy pool (one pool per backend context and stream,
  the MTP draft has its own), `pool <id>, full: buffer freed` and `pool <id> cleared` when it gives one back;
- `scratch <name>`: a scratch grown by `ggml_cuda_ctx_scratch` (dense x, f32 split to f16, hc xn f16 and rs, MoE
  sum rows and aux, route tickets); the replaced buffer is freed with its `freed` bytes after the context's
  captured graphs are dropped, since their execs name the old pointer;
- `moe h16 stash`, `lookahead plan`, `blas workspace, stream <n>`.

`ROCm gemm: first use <call> n=<rows> k=<cols> tokens=<n> batch=<b> w=<type> x=<type> y=<type>`: the first GEMM of
a shape through the BLAS (sgemm, gemm_ex, strided, batched, loop), the token count exact to 16 then a power of
two. The library may load a kernel and take a workspace for it; the line says when.

Not named: device code objects the HIP runtime loads at the first launch of a kernel's module (one per
translation unit, the fat attention instantiations included), and what rocBLAS takes beyond its workspace. They
are what a step holds when the runtime total did not move: to size them, take `mem_info_gtt_used` around a first
use, as `tools/server/bench/hip-graph-exec-probe.cpp` does for the graph exec.

## The widest shapes at load

What grew was monotone in the prompt chunk: each wider chunk asked for a buffer of its own size and the pool kept
the smaller ones too. On lubuntu3 `node_11 [2560,5808,1]` took 60.30 MiB and `node_11 [2560,8152,1]` 84.63 MiB
(1452 and 2038 tokens over the 4 hc streams), on lubuntu1 the same node 85.05 MiB at 8192 rows, then
`node_34 [3456,4560,1]` 31.56, `[3456,6324,1]` 43.77, `ffn_up-0 [4304,4560,1]` 39.31, `[4304,6324,1]` 54.51 MiB as
the chunks grew; on lubuntu2 `CUSTOM indexer_sel-3 [9216,2032,1]` 111.86 MiB. The decode side adds 0.05-0.09 MiB
per new width (`ffn_moe_down-[0,1,4,5] [2560,10,M]`, `node_165 [320,M,1]` for M = 4, 5, 6, 8).

So `mem_static_warm_graphs` now runs, before the kept graphs and on both the target and the MTP draft, a prefill
ubatch and a decode batch of every seat's verify (`n_seq_max x (n_max + 1)` tokens, `n_outputs_max` outputs), kept
by nothing since the width cache stops at 8. Each context's pool and scratches reach their peak there, and the
`[mem-plan]` line names the shapes it ran and counts what they took (`device pools and graphs`). On the CPU tests
(stories260K, with and without an MTP drafter): the kept graphs as before, the greedy and the drafted tokens the
same.

## What is left to do

- Not monotone in the chunk, so not covered: attention temporaries that grow with a sequence's KV length
  (`dst_tmp` at `parallel_blocks * nelements(KQV)`, `KV_max` of the sparse path), and the device code objects the
  HIP runtime loads at a module's first kernel. Both show as a `runtime` line, or as a step with none, after the
  warm-up.
- GPU check before the next deploy: the runtime total and the GTT delta of each step side by side; past the
  warm-up the pool and scratch lines must be absent and the total flat.
- The MoE tails: a warm-up of identical tokens sends every token to the same experts, traffic spreads them; the
  per-expert GEMM shapes of a spread batch are smaller than the warm-up's, so they should fit its buffers. Check it
  on the `gemm: first use` lines.
