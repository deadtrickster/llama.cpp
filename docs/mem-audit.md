# Memory audit: allocations, copies, transfers, fragmentation

Branch `ik/mem-audit` from `origin/glm-all` e8fe1bcd5, 2026-12-20, CPU only. Scope is the host runtime: the
server loop, `src/`, `common/`, the scheduler and the host side of ggml-cuda. Kernel bodies are out of scope.

Three deployment shapes:

| shape | model (GGUF header) | box | memory |
|---|---|---|---|
| darwin | `qwen4exp`, 48 layers, n_embd 2560, vocab 248,320, full attention every 4th layer, GDN state 128x128x48 f32 | Strix gfx1151 | UMA, 128 GB shared |
| DeepSeek V4.1 | `deepseek41`, 40 layers, n_embd 5120 (20,480 out), vocab 129,280, 384 experts / 6 used | lab2x1, 2x RTX PRO 6000 + 4080S on USB4 | layers 37-39 experts on the host |
| qwen4 | `qwen4exp` (assumed same arch as darwin; unverified) | lab1x3, R9700 gfx1201 | discrete, PCIe |

darwin's header was read from `/data/models/Darwin-180B-Q8_0/...-00001-of-00006.gguf` with
`tools/mem-audit/gguf-kv.py`. The brief calls darwin "GLM"; its architecture key is `qwen4exp`, so the tiny
`qwen4exp-moe` test model is the CPU stand-in for darwin and qwen4, and `deepseek41-moe` for DeepSeek.

Every number below names its source: a run directory under `/build/tmp/mem-audit-runs/`, a file:line, or a
document. "Unmeasured" means unmeasured.

## Top findings, ranked by expected effect on round time or RSS

1. **Host sampling over the full vocabulary, once per sampled row, on the loop thread.** Without
   `--backend-sampling`, `common_sampler::set_logits` (`common/sampling.cpp:162-166`) writes 12 B x n_vocab
   candidates and the chain runs over them, for every row: each draft position verified plus the bonus token.
   Microbench on lab2x1 (`sb.cpp`, scratch, 3 runs): V=248,320 0.26-0.44 ms per row (fill 0.12-0.23 +
   chain 0.13-0.21); V=129,280 0.14-0.28 ms. A 4-stream verify round at n_max 3 samples up to 16 rows:
   2.2-4.5 ms (DeepSeek) and 4.2-7.0 ms (darwin) of serial host time, if every row is sampled. Neither the
   DeepSeek command line (`/proc/<pid>/cmdline`, 12-20) nor the lab2x1 copies of the darwin drop-ins set `-bs`.
   Not fixed tonight. Morning: A/B `--backend-sampling` (gate below), then sampling rows of different
   sequences on workers.
2. **On Strix every host<->device staging copy is a copy within the same DRAM.** `ggml-cuda.cu:463` forces
   `integrated = false` ("corrupted output (e.g. #15034)"), so the zero-copy branch for host buffers
   (`ggml-cuda.cu:3422-3431`) never runs and `supports_buft` refuses host buffers. Per darwin decode round that
   is at least the logits readback, 4 x n_outputs x 248,320 B = 0.95 MiB per output row (15.2 MiB at 16 rows),
   plus every input tensor (table below). Not fixed: re-enabling `integrated` needs the #15034 corruption
   understood on gfx1151 first. Morning gate below.
3. **The `/slots` fallback JSON was rebuilt after every loop pass** (`publish_live`,
   `tools/server/server-context.cpp:10204`), ~100 allocations per slot. `endpoint_slots` defaults to true
   (`common/common.h:1017`), so all three deployments pay it. It was 418 of 526 allocations per decode round at
   1 stream (glm-base stacks.0). Fixed behind `--slots-live-ms` (default 0 = old behaviour): 431.4 -> 90.4
   allocations per token at 1 stream, 146.6 -> 41.2 at 4 streams (cnt-new vs cnt-new-live250). Round-time
   effect on GPU unmeasured; `LLAMA_SPEC_ROUND_PROF=1` prints it as "publish after".
4. **GDN state write-back is a separate CPY of the whole state unless the CUDA/HIP fusion matches.** The graph
   writes the final state into the op's result, then `ggml_cpy` copies it into the cache
   (`src/models/delta-net-base.cpp:389`, `:431`). On the tiny qwen4exp that is the largest copy node of a
   decode round (graph census below). For darwin it is 3 MiB per GDN layer per sequence, 36 layers: 108 MiB
   written and read per sequence per round. `ggml_cuda_try_gdn_cache_fusion` (`fusion.cu:477`) folds it into
   the kernel only when the destination is a `[D, n_seqs, n_written]` view with `n_written = min(n_tokens, K)`
   and K = op param 0 (`fusion.cu:491`, `:527`); the non-replay path's view is 2D and K may be 0, so whether
   darwin decode takes the fused path is unverified. Morning: `GGML_CUDA_DEBUG` on gfx1151 and gfx1201 (the
   fusion logs "fused gated_delta_net snapshot copies").
5. **The batched D2H path on CUDA registers the host span on every call** (`batch-copy.cu:236-362`;
   `cudaHostRegister` 53-124 ms/GiB, unregister 200-390 ms/GiB, `src/llama-kv-cache.cpp:2042`) and allocates
   a device and a `cudaMallocHost` descriptor buffer per call. It triggers on >= 2 reads with one > 128 KiB or
   >= 128 reads: state saves, checkpoints, write-through. DeepSeek runs `LLAMA_STATE_BUF_PIN_MIB=4096`, so its
   slabs are already registered in `g_pinned`, and the batched path registers them again anyway. Fixed behind
   `GGML_CUDA_BATCH_COPY_REUSE=1`: borrow the existing registration, skip the batch path for unregistered
   spans, keep descriptors per thread. Compile-checked only.
6. **The scheduler synchronizes a split's backend after queueing its host inputs**
   (`ggml-backend.cpp:2516-2518`). With layer split the same stream also holds the peer copy that waits on the
   previous GPU, so the host cannot queue GPU g's split until GPU g-1 has finished (code reading; effect
   unmeasured). Affects DeepSeek's 3-GPU split every ubatch. Not fixed: needs a GPU A/B. Candidate: queue the
   host-source copies first and wait on an event recorded right after them.
7. **A decode with host-resident experts makes about three blocking syncs per host MoE layer**: GPU->CPU input
   copy through a full sync of both backends, CPU compute, CPU->GPU output with a stream sync
   (`ggml-backend.cpp:2393-2400`, `:2361-2365`, `:2517`). DeepSeek decode pays this for layers 37-39. Inherent
   to `-ot ...=CPU`; listed so a later change does not add more.
8. **`llama_kv_cache::prepare()` copied a 43,381-byte `llama_kv_cells` object per ubatch per stream.** The
   object carries `LLAMA_MAX_SEQ` sets and vectors. Fixed (no behaviour change): snapshot only the moved cells
   into a stack kept across calls. 73.3 -> 54.5 KB allocated per token at 1 stream, 49.5 -> 16.8 KB at 4
   streams (cnt-base vs cnt-new).
9. **The meta backend's async get/set asserted on segmented (fused) tensors** (`ggml-backend-meta.cpp:2188`).
   Fixed: the async path walks the same layout as the sync path with 2D async copies. None of the three
   deployments uses `-sm tensor` today; this unblocks it for logits and embeddings readback.
10. **Prompt-cache RSS follows mapped slab capacity, and small checkpoints round up to 2 MiB.** CPU soak:
    with `--cache-ram 2048` RSS settles at 2.3 GiB (cache 2,048 MiB + pooled 104 MiB + ~170 MiB base), flat
    over 3,000 conversations, see Fragmentation. On the tiny model 5.1 of 6.9 GiB of cache was checkpoints
    because each few-KiB checkpoint maps a 2 MiB slab; on production models a checkpoint is 180-330 MiB
    (`mem:state-buf-pool-was-the-ram-leak`), so the rounding is under 1.2%. No fix needed in production.

## What was fixed

| commit | change | flag | proof |
|---|---|---|---|
| 415f98877 | meta async get/set handle segmented splits and row offsets | none (was an abort) | red/green `test-meta-async-segments` |
| c82f82a38 | `prepare()` snapshots only moved cells, stack kept across calls | none | texts identical, 4 models |
| 6d0a7a2de | `--slots-live-ms N` bounds the `/slots` fallback rebuild | default 0 | texts identical at 0 and 250 |
| 7a0391db1 | attention-mask fill bookkeeping in arrays, not two maps per call | none | texts identical, 4 models |
| b154584c6 | `GGML_CUDA_BATCH_COPY_REUSE=1` borrows pinned ranges, keeps descriptors | default 0 | nvcc sm_120 compile only |
| 422da8bc6 | `--warmup-ubatch` prefaults with a full ubatch at startup | default off | texts identical with the flag |

"Texts identical" means `tools/mem-audit/ab-texts.sh`: greedy token-id md5s from glm5next, deepseek41,
qwen4exp and llama-dense tiny models, 8 prompts sequential, a second turn through the prompt cache, and the
same 8 prompts 4 at a time. The base binary run twice gave identical output (A/A, `texts/base-a.txt` vs
`base-b.txt`). `test-backend-ops` needs a second backend and has none on a CPU-only build, so it gives no
evidence for these changes; it is in the morning gates.

Not exercised on CPU: speculative decoding. `--spec-type draft-mtp` on the tiny glm5next aborts at
`delta-net-base.cpp:411` (`GGML_ASSERT(cparams.n_rs_seq == 0)`) in the base build too.

## Hot-path allocations

Measured with `tools/mem-audit/memcount.so` (LD_PRELOAD counting allocator with sampled stacks) on
`llama-server`, tiny glm5next, `-c 8192 --parallel 4 -t 4`, greedy, `per-token.py`. Per token is
(delta at 160 tokens - delta at 32) / tokens, which cancels per-request costs. Per round = per token x streams.

| | 1 stream, per token | 4 streams, per token |
|---|---|---|
| base e8fe1bcd5 | 441.4 allocs, 73.3 KB | 153.1 allocs, 49.5 KB |
| + prepare snapshot | 431.4, 54.5 KB | 146.6, 16.8 KB |
| + `--slots-live-ms 250` | 90.4, 17.8 KB | 41.2, 5.5 KB |
| + mask arrays | 85.4, 17.4 KB | 38.3, 5.3 KB |

Sites per decode round, stacks from `glm-base/mc.txt.stacks.{0,1}` (base) and `stk-live250` (after the first
two fixes), symbolized with `symbolize.py`. Counts are per round at the stream count named.

| site | per round | fixed |
|---|---|---|
| `publish_live` -> `server_slot::to_json` -> `task_params::to_json` (`server-context.cpp:10236`, `server-task.cpp:57-146`) | 418 (1 s), 418 (4 s) | flag `--slots-live-ms` |
| `llama_kv_cache::prepare` 43 KB `llama_kv_cells` copy (`llama-kv-cache.cpp:863`, via `llama-memory-hybrid.cpp:142`) | 3 objects, ~130 KB | yes |
| `set_input_attn_mask_impl` two `unordered_map`s + list (`llama-kv-cache.cpp:2928`) | ~16 (4 s) | yes |
| `llama_kv_cells::seq_add` / `used.insert` rb-tree nodes, in `prepare` and again in `apply` (`llama-kv-cells.h:445`, `llama-kv-cache.cpp:904`, `:4661`) | ~27 (4 s) | no: `std::set` per cell is upstream's structure |
| `llama_memory_hybrid::init_batch` ubatch vectors, `split_equal` vectors, `slot_info` copies, bitsets (`llama-memory-hybrid.cpp:119-142`, `llama-batch.cpp:911`) | ~25 (4 s) | no |
| `llama_batch_allocr::init` `unordered_map<bitset>` and `std::set<int>` (`llama-context.cpp:3212`) | ~9 (4 s) | no |
| memory context objects, `make_unique` per decode (`llama-context.cpp:3284`, `:1685`, `llama-memory-hybrid.cpp:442-459`) | ~10 | no |
| `server_task` deque nodes, 3,928 B each, 3 pushes per round (`server-queue.cpp:290`, `server-context.cpp:10752`, `:13104`) | ~24 (4 s) | no |
| `common_batch::get_sub_batch` -> `llama_batch_ext_add_token` hash set (`llama-batch.cpp:1573`) | ~18 (4 s) | no |
| `send_partial_response` JSON | ~7 | no |
| `llama_recurrent` prepare/apply rb-tree (`llama-memory-recurrent.cpp:975`, `:1990`) | ~8 (4 s) | no |
| `ggml_cpu_init` per graph compute (`ggml-cpu.c:4080`) | 1 | no (CPU backend only) |

What is left is ~150 small allocations per 4-stream round. At glibc's tens of ns each that is microseconds
against a round of milliseconds; the remaining items are upstream structure and were left alone. The
allocations are not the lever. Item 1 above is.

## Graph copy census

`tools/mem-audit/graph-ops.cpp` counts copy-like nodes per graph through the scheduler's eval callback (ask
phase, no data read). CPU, 4 sequences, a 32-token prompt each, then 8 decode rounds of one token per sequence.
SET_ROWS is counted by its source (the rows written), not its destination (the whole cache). Output in
`graph-ops/<model>.txt`.

| tiny model | nodes per decode graph | copy nodes | copy bytes per round | largest copy per round |
|---|---|---|---|---|
| qwen4exp (darwin, qwen4) | 344 | 35 | 1,051,776 | `cache_s_l (copy of new_state)` 524,288 B |
| deepseek41 | 856 | 85 | 2,514,176 | CONCAT 1,077,248 B (10 `node_###`), GET_ROWS 870,656 B (19 nodes) |
| glm5next | 255 | 26 | 372,768 | `cache_s_l (copy of new_state)` 262,144 B |

Scaled to the real models by code reading:

- qwen4exp GDN state CPY: 128 x 128 x 48 x 4 B = 3 MiB per GDN layer per sequence; 36 GDN layers
  (48 layers, full attention every 4th): 108 MiB per sequence per round, written once and read once, unless
  the fusion of item 4 matches. The conv state CPY (`cache_r_l`): 3 x (6144 + 2 x 16 x 128) x 4 B = 120 KiB
  per layer per sequence.
- KV writes (SET_ROWS) are the irreducible copies: one row per token per attention layer.
- deepseek41 CONCAT and GET_ROWS are the compressed-attention pools and the engram gathers; on CUDA they are
  kernels and some are fused. Which of them could be views: unanalysed tonight.
- CONT after PERMUTE (`fattn_mla (permuted) (cont)`, `attn_wo_a (permuted) (cont)`) materialises a permute;
  small at decode (2-25 KB per round on the tiny models), proportional to n_tokens in prefill.

## Transfers per round

From code reading (a read-only audit with file:line for every row, then spot checks of the load-bearing rows:
`ggml-cuda.cu:463`, `batch-copy.cu:236-362`, `ggml-backend.cpp:2352-2370` and `:2505-2522`,
`server-context.cpp:11272-11310`). T = tokens in the ubatch, O = output rows, V = vocab, E = n_embd,
K = n_kv, G = GPUs in the layer split.

| transfer | site | dir, sync | host memory | size per round |
|---|---|---|---|---|
| graph inputs (tokens, pos, out_ids, k/v idxs, KQ mask) written by `set_input` | `llama-graph.cpp:178`, `:314`, `:406`; `llama-kv-cache.cpp:2803`, `:2819`, `:3098` | host memcpy into the CPU input buffer | pinned (`cudaMallocHost` via device 0's host buft, `llama-context.cpp:617-624`) | tokens 4T, pos 4T, idxs 8T each, mask 2KT (F16) |
| input upload | `ggml-backend.cpp:2361-2365` | H2D async, then `ggml_backend_synchronize` of the split backend (`:2517`) | pinned | as above, once per GPU that reads it (x G for mask/idxs/pos) |
| layer-split activation hand-off | `ggml-cuda.cu:2737-2770` | peer, async with events | - | (G-1) x 4TE |
| host-expert MoE in decode (T < `GGML_OP_OFFLOAD_MIN_BATCH`) | `ggml-backend.cpp:2393-2400`, `:2361` | D2H sync + H2D async + sync | pinned | per host MoE layer 4TE + router ids/weights each way |
| op_offload of host experts (T >= min batch) | `llama-context.cpp:4299-4422`, `ggml-cuda.cu:5146` | ids D2H + sync, experts H2D async | mmap'd file, pageable (`GGML_CUDA_REGISTER_HOST` defaults 0 on Linux, `ggml-cuda.cu:190-198`) | used experts x expert size x 3 per layer |
| logits readback | `llama-context.cpp:3483` | D2H async, synced at sampling (`common/sampling.cpp:639`) | pinned output buffer (`llama-context.cpp:3776-3783`) | 4 x O x V |
| MTP h_nextn rows | `llama-context.cpp:2312-2334` from `common/speculative.cpp:2391`, `:2475` | D2H/H2D sync | pageable `std::vector` | 4E per sequence per verify |
| speculative target checkpoint | `server-context.cpp:11291` (`update_tgt`) | D2H sync | pageable | recurrent state of one sequence, only when `draft.size() > n_rs_seq` or seq_rm type FULL |
| write-through / checkpoints | `server-context.cpp:8411`, `:9775`, `:10144` | D2H sync | slabs (pinned with `LLAMA_STATE_BUF_PIN_MIB`) | prompt phase and reply end, not decode rounds |

Per deployment, per 4-stream decode round at n_max 3 (16 output rows), the sizes that scale:

| | darwin (Strix UMA) | DeepSeek (lab2x1, 3 GPUs) | qwen4 (gfx1201) |
|---|---|---|---|
| logits D2H, 4 x 16 x V | 15.2 MiB, a same-DRAM copy | 7.9 MiB at ~28 GB/s pinned | 15.2 MiB |
| host candidates written by sampling, 12 x 16 x V | 45.5 MiB | 23.7 MiB | 45.5 MiB |
| KQ mask H2D, 2 x K x T | 1 MiB per 32k of K | x G | 1 MiB per 32k of K |
| activation hops | 0 | 2 x 4 x 16 x 5120 = 640 KiB | 0 |
| host-expert layers (3), each way | 0 | 3 x 4 x 16 x 5120 = 960 KiB + sync | 0 |
| GDN state CPY (D2D) if not fused | 108 MiB per sequence | 0 | 108 MiB per sequence |

Prefill per ubatch: DeepSeek's layers 37-39 see about 132 rows of the final ubatch (methods report 3.2),
under `GGML_OP_OFFLOAD_MIN_BATCH=512`, so no experts cross the bus. Pipeline parallelism is off there: it needs
no device overrides and `moe_cache_size == 0` (`llama-context.cpp:636-643`), and production passes
`-ot ...=CUDA0` and `--moe-cache-mib 1536`.

## UMA (Strix): copies that are pure waste

Because `integrated` is forced off, on gfx1151:

- every graph input is written into a pinned host buffer, then copied to a device buffer in the same DRAM;
- logits (and embeddings, h_nextn rows) are copied from a device buffer to a pinned host buffer in the same
  DRAM, 0.95 MiB per output row for darwin;
- state saves, checkpoints and write-through copy device KV into host slabs in the same DRAM (the batch kernel
  of `GGML_HIP_D2H_BATCH` already runs these at ~100 GB/s, strix-mtp NOTES rel23);
- with `-lm auto` the device type IGPU turns mmap off (`ggml-cuda.cu:4524`, `src/llama-model.cpp:1899-1907`),
  so host-buffer weights such as the PLE table sit in `cudaMallocHost` memory.

The first two are per round. Zero-copy for them needs `integrated = true`, which upstream disabled for
corrupted output; the morning plan has the gate.

## Host memcpy

`memcount.so` also counts `memcpy`/`memmove` through the PLT. On the CPU tiny model ~1,300-2,700 calls per
token, almost all inside CPU ops (`ggml_concat_copy_rows`, `ggml_compute_forward_dup_bytes`); on GPU those
are kernels, so the count says nothing about production. The server-side host copies that do matter per round
are the sampling candidates above. Slot state (de)serialisation runs through `llama_io_write_host` /
`llama_io_read_host` at prompt and reply time only.

## Fragmentation

CPU soak, tiny glm5next, `--parallel 4 -c 32768`, 1-4 turns per conversation, user turns 16-1536 tokens on a
log scale, 16-128 generated tokens (`soak.py`, seed 1).

| run | conversations | peak RSS MiB | end RSS | RSS growth, 2nd half | cache / pooled MiB at end |
|---|---|---|---|---|---|
| soak-base (default `--cache-ram` 8192) | 600 | 7,235 | 7,235 | 11.6 MiB per conversation (still filling) | 6,912 / 0 (`[mem]` 0.36.722) |
| soak-new | 600 | 7,230 | 7,230 | 11.5 | - |
| soak-arena2 (`MALLOC_ARENA_MAX=2`) | 600 | 7,209 | 7,209 | 11.5 | - |
| soak2-base (`--cache-ram 2048`) | 3,000 | 2,327 | 2,277 | -0.020 | 2,046 / 82 |
| soak2-new (`--slots-live-ms 250`) | 3,000 | 2,326 | 2,278 | -0.030 | 2,042 / 82 |
| soak2-arena2 (new + `MALLOC_ARENA_MAX=2`) | 3,000 | 2,315 | 2,269 | -0.019 | 2,044 / 88 |

Each soak2 arm processed 7.19M tokens in 383-388 s with 0 failed turns. Mappings peaked at 1,142 (1,080 with
two arenas) and fell at the end.

Findings:

- RSS follows the cache budget plus the pool: no growth outside the named owners on CPU over these runs.
- glibc arenas: `MALLOC_ARENA_MAX=2` changed peak RSS by -26 MiB of 7.2 GiB (600 conversations) and -12 MiB
  of 2.3 GiB (3,000) on CPU; the GB-scale state lives
  in `mmap` slabs, not the heap. Production DeepSeek's `[mem]` line (12-20, 63 h uptime): glibc heap in use 1.4,
  free 0.2, mmapped 2.2 GiB, RSS 18.9 GiB of which RssFile 11.3 (`/proc` and `~/logs/deepseek41.log`). With
  0.2 GiB free in the heap, `malloc_trim` would return at most that. Not added.
- The tiny model's cache was 5.1 GiB checkpoints of 6.9 GiB, from the 2 MiB rounding of few-KiB checkpoints
  (top finding 10).
- Device pools (`ggml_cuda_pool` legacy vs VMM), compute-buffer regrowth on batch-shape change, and
  `--seq-max` growth were read, not measured: the legacy pool `cudaMalloc`s only on a miss and syncs only on an
  OOM retry (`ggml-cuda.cu:606-953`); VMM grows by mapping. The GPU soak (morning) records device memory per
  process through `--gpu nvidia|amd`.

## Prefault and mlock policy

Code facts:

- Discrete CUDA/HIP: weights, KV and compute buffers are `cudaMalloc`/`hipMalloc`, committed at allocation.
  The CUDA VMM pool and the per-op scratch grow on the first large op, which is the first long prompt.
- Inputs and outputs use pinned host buffers already (above). Slabs are `mmap + MAP_POPULATE + mlock`
  (`common/common.cpp`, `state_buf_pool::fresh`) and registered with `LLAMA_STATE_BUF_PIN_MIB`.
- Host experts and the PLE/engram tables are file mappings; the lazy PLE table is pinned in the background
  after load (2635c013c).
- FastAsFuck "kv-precommit" prefaults all KV pages at start to avoid SVM faults
  (`/build/tmp/pins/fastasfuck/runtime/qwen4exp.cpp:1047`, halogen-study REPORT). Our KV is not SVM on the
  discrete path; on gfx1151 whether `hipMalloc` of a 100+ GB KV pool is backed lazily is unmeasured.

Policy:

- Prefault by doing the work once: `--warmup-ubatch` decodes one full ubatch of dummy tokens at startup and
  clears the cache, so the device pool, cuBLAS/hipBLAS workspaces, the compute and pinned input buffers reach
  prefill size before the first user prompt. On CPU the first-prompt A/B was noise (deepseek41 tiny, 500-token
  prompt, 3 restarts per arm: 476-3,315 ms either way on a loaded box). Default off until the GPU gate.
- Keep `mlock` for host buffers the GPU reads (ROCm: mlock reaches registered speed) and register on CUDA,
  as house style says. Do not mlock the KV on UMA without a number: it is device memory there.
- Prewarm the slab pool for the first write-through (blog notes section 3 open item, ~70-97 ms): not built;
  `--warmup-ubatch` does not touch slabs.

## Soak harness

```
# CPU, tiny model, one arm
tools/mem-audit/soak-run.sh <bin dir> <model.gguf> <port 18xxx> <out dir> <conversations> [server args]
# e.g.
SOAK_ARGS="--max-len 1536 --every 2" tools/mem-audit/soak-run.sh build-cpu/bin \
    /build/tmp/mem-audit-models/glm5next-moe.gguf 18761 /build/tmp/mem-audit-runs/soak 3000 \
    --override-kv glm5next.context_length=int:65536 -c 32768 --parallel 4 --cache-ram 2048
# against a running server (GPU): start it with LLAMA_SERVER_MEM_LOG_MS=1000, then
python3 tools/mem-audit/soak.py --port P --pid PID --log SERVER_LOG --out DIR --convs 400 \
    --vocab <n_vocab> --max-len 32768 --gpu nvidia|amd
```

It writes `soak.csv` (one row per sample: VmRSS, RssAnon, RssFile, VmHWM, VmSwap, Locked, number of mappings,
every `[mem]` "MiB:" field, and device memory with `--gpu`) and `summary.json` (peak, end, and MiB per
conversation over the second half). Prompts are token ids, so it needs no tokenizer. The tiny test models have
a 256-token trained context; `--override-kv <arch>.context_length=int:65536` lifts the slot cap.

Allocation counting (build the preload first: `gcc -O2 -fPIC -shared -fno-builtin -o tools/mem-audit/memcount.so tools/mem-audit/memcount.c -ldl -lpthread`):

```
tools/mem-audit/serve.sh <bin dir> <model> <port> <work dir> [server args]   # under memcount.so
python3 tools/mem-audit/per-token.py --port P --out <work>/mc.txt --ctl <work>/mc.ctl --stacks
python3 tools/mem-audit/symbolize.py <work>/mc.txt.stacks.1 --per <rounds> --group name=regex ...
```

`MEMCOUNT_BT_KIND=cpy` samples `memcpy`/`memmove` stacks instead. Greedy equality: `ab-texts.sh <bin dir>
<out>`. Graph copy census: build `graph-ops.cpp` with
`g++ -O1 -std=c++17 -Wno-deprecated-declarations -Iinclude -Iggml/include tools/mem-audit/graph-ops.cpp -o build-cpu/bin/mem-audit-graph-ops -Lbuild-cpu/bin -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build-cpu/bin`.

## GPU morning plan

All arms use the box's production flags plus the one change; nsys mean step for decode, the restore gate for
anything touching state, greedy text md5s for equality. One box at a time, after its owner releases it.

lab2x1 (DeepSeek, CUDA sm_120 + sm_89):

1. Build `ik/mem-audit` for both archs. `test-backend-ops` on CUDA0 and CUDA2: no new failures against
   glm-all. Gate: identical pass list.
2. `GGML_CUDA_BATCH_COPY_REUSE=1`: slot save and restore timing at 36k and 142k with
   `LLAMA_STATE_BUF_PIN_MIB=4096`, then `gate-restore-equivalence.sh`. Gate: restore equivalence passes, save
   time no worse than off. Count `draft acceptance 0.000` after the run.
3. `--slots-live-ms 250`: 4-stream decode, `LLAMA_SPEC_ROUND_PROF=1` "publish after" with and without.
   Gate: texts identical; adopt if "publish after" drops and the mean step does not rise.
4. `--backend-sampling`: 1 and 4 streams, code/prose prompts, temperature 1.0 as production. Gate: draft
   acceptance within the A/A spread, round time lower, greedy texts identical at temperature 0.
5. Scheduler sync (finding 6): nsys of one 4096-row ubatch, gap between GPU0's last kernel and GPU1's first.
   Only if the gap is over 1 ms, write the event-based patch.
6. `--warmup-ubatch`: TTFT of the first 36k prompt after restart, 3 restarts per arm. Gate: lower first TTFT,
   VRAM after warmup within 1 GiB of the steady state.
7. GPU soak: `soak.py --gpu nvidia` against a test instance (not production) for 400 conversations.
   Gate: RSS and device memory flat over the second half.

lubuntu2/3 (darwin, gfx1151, UMA):

1. `GGML_CUDA_DEBUG=1` build, one decode: does "fused gated_delta_net snapshot copies" appear for every GDN
   layer? If not, the 108 MiB per sequence per round CPY is real: count it in rocprof (not the full model,
   `mem:strix-dev-box-traps`) and hand it to ik/strix-decode.
2. `--backend-sampling` and `--slots-live-ms 250`, as on lab2x1, under `systemd-run --user -p
   LimitMEMLOCK=infinity`.
3. `integrated = true` experiment on a test instance only: KL gate and greedy md5s against integrated=false,
   then decode mean step. Gate: KL and texts identical, or drop it and record why (#15034).
4. `--warmup-ubatch`: first-prompt TTFT after restart.

lab1x3 (qwen4, gfx1201): ask before stopping qwen4 (`mem:qwen4-lab1x3-used-by-letibot`). Same as darwin
steps 1, 2 and 4 on a test port.

## Unverified

- That `--slots-live-ms` or the prepare fix change round time on any GPU box.
- Whether darwin decode takes the fused GDN state path (finding 4).
- The scheduler-sync serialization effect (finding 6) and the `integrated` corruption on gfx1151.
- Pipeline parallelism with `-ot exps=CPU` and no device override uploading whole expert tensors per ubatch
  through the sync path (code reading by the audit agent, `llama-context.cpp:4322-4325`); no deployment runs
  that shape today.
- HIP async uploads from pageable memory are not staged (`ggml-cuda.cu:1121-1128` stages only the sync path
  above 128 MiB).
- qwen4 on lab1x3 being `qwen4exp`.
- The sampling row count per round: assumed accepted + 1 rows per sequence, up to 1 + n_max.
- Speculative paths on CPU (MTP aborts on the tiny model).
