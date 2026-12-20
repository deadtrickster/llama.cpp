# DeepSeek V4.1 prefill with host experts (ik/ds-prefill-offload)

Branch `ik/ds-prefill-offload` on `0ae5980d2` (preamble-reuse, the deepseek41 production build). Worktree
`/build/tmp/ds-prefill/src`, build `/build/tmp/ds-prefill/build`, deploy copies `deploy-1` (first flags) and
`deploy-2` (all flags). Nothing pushed.

## Where prefill time goes

lab2x1, deepseek41 Q2_K_XL with DSpark, 2 x 256k pool, `-ub 4096`. Production keeps layers 18, 38 and 39 experts
in host RAM (about 5 GB each).

The model prunes rows: from layer 21 on (after the last KV source, layer 20) a ubatch runs only the rows within
`n_swa + n_rs_seq` of its end (`prune_layer_id` in `models/deepseek41.cpp`). So layers 38 and 39 see about 132 rows
per ubatch, and only layer 18 sees all 4096. A 132-row MoE still selects most experts, so it still uploads most of
the layer.

`LLAMA_OFFLOAD_PROF` per full ubatch (36k prompt, 9 ubatches):

| layout | uploaded per ubatch | upload time | link speed | graph time |
|---|---|---|---|---|
| production, pinned (`-lm none`) | 7.3-8.6 GB | 257-304 ms | 28.4 GB/s | 1.49-1.95 s |
| layer 37 instead of 18, mmap | 5.0-7.1 GB | 262-420 ms | 15.9-19.3 GB/s | 1.53-1.97 s |
| layer 37 instead of 18, pinned | 5.0-7.0 GB | 174-243 ms | 28.7 GB/s | 1.43-1.87 s |
| layer 37 + `GGML_OP_OFFLOAD_MIN_BATCH=512` | 0 | 0 | - | - |

Uploads were 13-20% of the graph time, not the 50% the 13.4 GB per ubatch estimate implied. The remaining
time is GPU compute (about 1.3-1.5 s per 4096 rows) and server chunking. The checkpoint grid adds 1-token ubatches
at 8193, 16385 and 24577, and a 443-token chunk before 32768. Together these cost about 1.5 s of an 18 s 36k
prefill.

H2D ceilings (`/build/tmp/ds-prefill/h2d/h2d.cu`, 64 MiB chunks, one link):

| source memory | per link | both links at once |
|---|---|---|
| pageable malloc | 14.6-15.0 GB/s | 16.4 GB/s total |
| mmap'd model file | 12.9-14.1 GB/s | - |
| mlock'd malloc | 13.9-14.3 GB/s | - |
| cudaHostRegister / cudaMallocHost | 28.6-28.9 GB/s | 43.0 GB/s total |

`cudaHostRegister` of the read-only model mapping fails on the open kernel module ("operation not supported"), so
pinning in place is not available on this driver. Pinned memory has to be a second copy (`-lm none` or `-lm mlock`
both give `CUDA_Host` buffers).

## Flags (all default off)

- `LLAMA_OFFLOAD_PROF=<path>`: while the file exists, times the host expert uploads of each large graph and logs an
  `offload-prof:` line. This synchronizes the backends. `1` turns it on for good.
- `GGML_SCHED_PROF=<path>`: the same at the scheduler level, for every host weight copy (`sched-prof:`).
- `LLAMA_OFFLOAD_SPLIT=1|2`: a large ubatch that a GPU computes from host experts computes half the experts on each
  of two GPUs (`LLAMA_OFFLOAD_SPLIT_DEVS=a,b`, default the first two GPUs; `LLAMA_OFFLOAD_SPLIT_FRAC`, default
  0.5). The upload then goes over both links.
  - Mode 1 adds the expert rows. This is exact, because the other part's rows are zero, but it moves
    `n_embd x n_used x n_tokens` F32 between GPUs.
  - Mode 2 weights and sums each part on its own device and adds the two sums. The summation order changes, so it
    differs from flag-off by rounding.
  - Not used with pipeline parallelism.
- Bug fix, not a flag: bound checks in the CUDA topk-moe fusion matcher (`fusion.cu`). It read past a split that ends
  after the router norm, which the split graph produces.

## Results (36k prefill, tok/s, two runs per load; decode set code/prose/ru, one run each)

Same session, one load per row, idle-gated restarts. `zz-pf-*` drop-ins are kept as `.off` in
`~/.config/systemd/user/deepseek41.service.d/`.

| config | 36k prefill | decode code / prose / ru | gate |
|---|---|---|---|
| production (0ae5980d2) | 1915 / 2063, 1940 / 2067 | 121 / 83 / 88 | reference |
| A: this build, production flags | 1906 / 2068 | 124 / 83 / 93 | identical |
| earlier trial: `-lm mlock` | 1891 / 1840 | 124 / 86 / 94 | - |
| B: pinned (`-lm none`) | 2105 / 2244 | 120 / 81 / 88 | identical |
| C: pinned + split 1 | 2040 / 2165 | 129 / 78 / 92 | identical |
| D: pinned + split 2 | 2180 / 2277 | 127 / 83 / 88 | rounding |
| a2t: production layout + offload min batch 512 | 2020 / 2165 | 118 / 81 / 88 | CPU rows |
| a37: layer 37 on CPU instead of 18, mmap | 1975 / 2168 | 130 / 88 / 94 | layout |
| b37: layer 37, pinned | 2175 / 2309 | 135 / 88 / 97 | layout |
| a37t: layer 37, mmap, min batch 512 | 2156 / 2282 | 128 / 90 / 91 | layout |
| b37t: layer 37, pinned, min batch 512 | 2232 / 2279 | 134 / 89 / 97 | layout |

Decode is one run per prompt at temperature 0.6, so differences under about 8% are noise.

Gate: `bench/gate.py` and `bench/gate2.py` (7,464-token prompt, temperature 0, no prompt cache). `gate2` prints the
first-token top-5 logprobs, which depend on the prefill alone.

- A, B and C give the same reply hashes as production. Pinning and the exact split do not change the math.
- D differs by rounding.
- Moving layer 37's experts to the CPU changes the first-token logprob from -0.0209 to -0.0211/-0.0214. The decode
  rows of a host layer run on the CPU. That shift is within the run-to-run spread of one load (-0.0209 / -0.0232).
- DSpark acceptance stays at code 0.87-0.94, prose 0.38-0.49 and ru 0.46-0.52 in every row.

## Decisions

- Deployed: `zz-dsprefill.conf`, deploy-3. It sits above `zz-dspark-prod.conf`, which is untouched. Rollback: remove
  `zz-dsprefill.conf`, daemon-reload, restart. What it changes:
  - Layer 18 experts go to CUDA1 and layer 37 experts to the CPU. The host layers 37-39 then sit in the pruned range.
  - `GGML_OP_OFFLOAD_MIN_BATCH=512`: their pruned rows run on the CPU, so prefill uploads no experts.
  - Layer 20 experts go to CUDA1 and layer 23 experts to CUDA2, so the 4080 holds only pruned layers.
  - `GGML_CUDA_FA_D512_NCOLS2=16`.
  - Load mode stays mmap. With no uploads, pinning adds nothing (a37t vs b37t).
- Split (idea 3): kept default-off.
  - Split 1 is slower than pinned alone. Split 2 is +1-4% over pinned.
  - GPU + CPU (trial G) moves about 3 GB per ubatch to CUDA1 while the CPU computes the rest. It lands within
    noise of the deployed config, and it needs the 15 GB pinned copy.
- Prefetch/overlap (idea 2): not built. After the layout change plus min batch 512, prefill uploads nothing.
  - Before that, uploads were 13-20% of graph time.
  - VRAM has no room to double-buffer a 2.3 GB tensor (CUDA0 2.3 GB free, CUDA1 2.4 GB).
- `-ub 8192` (idea 4): does not fit. The CUDA1 compute buffer alone needs 17,309 MiB (`cudaMalloc failed: out of
  memory`, load rolled back). At 4096 it is about half that. Dropped.

## Second round (same rules, one load per row)

| config | 36k prefill | decode code / prose / ru |
|---|---|---|
| a37t (first deploy), rerun | 2209 / 2350 | 135 / 89 / 93 |
| F16: a37t + `GGML_CUDA_FA_D512_NCOLS2=16` | 2365 / 2571 | 133 / 95 / 90 |
| F16L20: F16 + layer 20 on CUDA1, 23 on CUDA2 | 2457 / 2630, 2549 / 2701 | 131 / 79 / 100 |
| G: F16L20 + pinned + split CUDA1/CPU | 2422 / 2679 | 136 / 85 / 95 |

- F16L20 is deployed. At 142,508 tokens it does 2,264 tok/s; the reference reports 2,713 at 128K.
- Gate:
  - The 64-token greedy reply (`gate2`) is identical to production for F16/F16L20/G (sha `7dafc97b1cc7`).
  - The first token's top-1 logprob is -0.0215 (production -0.0209).
  - Lower ranks move by up to 0.35 (`'1'` -5.17 -> -4.82): the FA summation order changes once the sparse gather
    starts at 5,120 instead of 10,240 keys.
  - DSpark acceptance is unchanged.

## nsys of the deployed layout (a37t, two 36k prefills, `nsys/prefill-a37t.nsys-rep`)

Kernel time over the 36.2 s window was 22.6 s in total: CUDA0 19.1 s, CUDA1 3.0 s, CUDA2 0.5 s. Some GPU was busy for
22.4 s. Layers 0-20 run every row and sit on CUDA0. CUDA1 holds the pruned layers 21-39, so it is idle for most
of a prefill. Layer split runs one GPU at a time, so this idle time is not a cost by itself.

Kernel shares of the total:

| kernel group | share |
|---|---|
| MoE MMQ (IQ2_XXS/IQ2_S/IQ3_XXS/MXFP4) | about 33% |
| FA D=512: dense `<8,8>` 13% plus sparse gather `<1,8>` 13% | 26% |
| Q8_0 MMQ (attention projections) | 10% |
| indexer | 3.8% |

GPU-idle gaps over 2 ms total about 430 ms per 4096-row ubatch (about 28%):

- 3 x 60-70 ms: the CPU computes the host experts of the pruned rows (layers 37-39, `GGML_OP_OFFLOAD_MIN_BATCH`).
  `ggml_vec_dot_iq3_xxs_q8_K` takes 35% of CPU samples in perf.
- 33 + 29 + 26 ms: around layers 20-22, whose experts are on the 4080 behind USB4. The 4096-row activations go to
  and from it.
- About 120 ms at each ubatch boundary (`k_set_rows` -> next ubatch). The host is between decode calls. The engram
  gather is not the cause (`dequantize_row_q8_0` is 1.3% in perf).

## Port from the two-Spark DeepSeek V4.1 setup (Mia, TensorFold)

Survey: `/tmp/claude-1000/s/635762326915/scratchpad/mia-research/` (clones, nothing run). What each item means here:

- CED replay (layers 21-39 only on the last rows). The fork already does this (`prune_layer_id`,
  `n_swa + n_rs_seq` rows per ubatch), so there is nothing to port. The layout and offload changes above build on it.
- Sparse attention, a flat cost per row. The fork already gathers window + top-k columns in FA (`n_kv_max`). What
  was missing is Mia's 32 query heads per K tile. Ported as `GGML_CUDA_FA_D512_NCOLS2=16`: 16 of the 64 heads share
  one gathered K=V tile instead of 8. The gather now pays off from K >= 5,120 instead of 10,240.
  - test-backend-ops perf (nb=512, n_kv_max=640): 4,293 -> 777 us at kv=8192, 1,258 -> 793 us at kv=16384.
  - Eval cases for the DS4.1 shape pass on CUDA.
  - `<1,32>` would need the sparse device path checked for 32 columns. Not done.
- The 4080 holds only pruned layers. With layer 20 (a KV source, all rows) on CUDA2, every ubatch sent its
  4096-row activations over USB4. Layer 23 now sits there instead, and layer 20's experts are on CUDA1, where its
  attention already runs. Config only.
- Host expert rows split GPU + CPU (`LLAMA_OFFLOAD_SPLIT_DEVS=1,cpu`): see trial G below.
- FP8 KV at 1,790 B/token. Ours is f16: 512-dim rows plus 128-dim index keys, about 3.2 KB/token. The 524,288-cell
  pool is about 1.7 GB, so FP8 would save about 0.8 GB of VRAM and no prefill time. Not ported. The operator has
  ruled against KV quantization on darwin.
- FP8 dense projections and the EXL3 grouped GEMM are tied to EXL3 weights. Our experts are IQ2/IQ3/MXFP4 MMQ, so
  not ported.
- Engram read-ahead. perf shows the engram gather at about 1% of CPU time, not on the critical path. Not ported.
- Two-batch overlap: unmeasured upstream, and layer split already serializes the GPUs. Not ported.
- `EXPERT_TOPP=0.85` is decode-only in the reference and changes the math. Not ported:
  - It needs pruned ids set to -1, which the MoE cache lookup (`get_rows` on the slot map) cannot take.
  - It would need operator approval plus a KL check to turn on.
- TP over RDMA (`PF_OVERLAP`, `KV_SPLIT`, patch 0020, RoCE patches): not applicable.

## Third round: host time at the ubatch boundary (2026-12-20)

`LLAMA_HOST_PROF` (new, file-toggled like `LLAMA_OFFLOAD_PROF`, no synchronization) logs the host time of each
phase of a decode of 64+ tokens, per input in `set_inputs`, and the DS4.1 input sub-phases. Per 4096-token ubatch
of a 36k prefill on deploy-3 (production code, idle server):

| phase | ms |
|---|---|
| batch split + `init_batch` (slot search in the 524k pool) | 5 |
| graph build | 0.8 |
| sched alloc | 1.8 |
| `set_inputs` | 78-100 |
| - Engram `llama_prefetch_rows` (one `madvise(WILLNEED)` per row range) | 44-65 |
| - raw SWA mask | 15-19 |
| - HCA + CSA masks | 2-16, grows with depth |
| - `cand_pin` | 1-14, grows with depth |
| - Engram hash, pruned rows, others | 1-2 |
| graph compute (the CPU expert splits make it synchronous) | 1,230-1,340 |

`set_inputs` runs after the previous ubatch is done and before any copy of the next one, so all of it is GPU idle.
It is the 101-122 ms boundary gap the a37t nsys capture shows (no CUDA call in it, then the 80 MB + 34 MB + 2 x 96 MB
input uploads). Graph build, alloc, scheduling and the server loop are 1-10 ms. Graph reuse would save under 3 ms,
because `n_kv` changes every ubatch, and it is not worth the risk.

The 8-token ubatch in the first deploy-5 trial was another user's generation, batched with the prefill (the
operator saw 2 tok/s during it). An idle prefill splits 4096 tokens as one ubatch.

### Flags (all default off)

- `--checkpoint-no-sliver` (`LLAMA_ARG_CHECKPOINT_NO_SLIVER`): the schedule fallback inside a batch counts from a
  checkpoint taken at the batch start. Without it a grid point is due again one token later (the last checkpoint is
  still the previous grid point when the batch is filled), so 8193, 16385 and 24577 each got a 1-token batch. The
  checkpoints land on the same positions with the flag; `test_no_sliver_keeps_placements_and_drops_one_token_batches`
  checks placements, output and batch sizes. The restore-equivalence gate passes with it (14/14).
- `LLAMA_INPUT_THREADS=N`: the DS4 compressed masks, the raw SWA mask (row ranges, each with its own reuse
  bookkeeping) and `cand_pin` are filled by N threads with `fill_n`. Same bytes; tiny DS4.1, gemma3, gemma4-moe and
  llama give identical temperature-0 text and top-5 logprobs with 0 and 8.
- `LLAMA_PREFETCH_ASYNC=1`: the Engram readahead advice runs on a worker thread. It is advice only, so nothing waits
  for it.

### Results (same rules: idle-gated, one load per row, quiet 10 min before each restart)

36k: four runs per load (the last two with host profiling on, which does not synchronize). 142k: one run.
Decode: one run per prompt at temperature 0.6, so differences under about 8% are noise.

| config | 36k prefill | 142k prefill | decode code / prose / ru | DSpark acceptance |
|---|---|---|---|---|
| production (deploy-3), run A | 2480 / 2721 / 2716 / 2686 | - | 133 / 79 / 95 | 0.91 / 0.38 / 0.51 |
| production (deploy-3), run B | 2490 / 2701 / 2707 / 2698 | 2270 | 135 / 82 / 93 | 0.91 / 0.42 / 0.49 |
| hp2: deploy-6, flags off | 2386 / 2692 / 2706 / 2716 | - | 134 / 88 / 93 | 0.93 / 0.48 / 0.51 |
| hp2s: + `--checkpoint-no-sliver` | 2500 / 2725 / 2736 / 2739 | - | 130 / 85 / 92 | 0.90 / 0.43 / 0.49 |
| it: + `LLAMA_INPUT_THREADS=8` + `LLAMA_PREFETCH_ASYNC=1` | 2543 / 2845 / 2859 / 2854 | 2382 | 131 / 88 / 93 | 0.93 / 0.47 / 0.49 |

- The first 36k run of each load is cold (2386-2543). Warm, `it` is +5.4% over production (2853 vs 2705 mean) and
  142k is +4.9%. No-sliver alone is +1%: it removes three 1-token batches, about 0.15 s of a 13.4 s prefill.
- Gate: every row gives the same `gate` reply (`caf87a5cbc6d`), the same `gate2` reply (`7dafc97b1cc7`) and the same
  first-token top-5 logprobs to the fourth decimal (`'-'` -0.0215, `'Here'` -4.4331, `'1'` -4.8168). The flags do not
  change the math.
- Host time per 4096-token ubatch with `it`: `set_inputs` 8-20 ms (was 78-100). What is left: HCA mask 2-9 ms (grows
  with depth), CSA mask 1-4, raw mask 3, `cand_pin` 1-2, Engram hash 1, `init_batch` 5, alloc 2, build 1.

### nsys before/after (two 36k prefills each, `nsys/prefill-prod3` and `nsys/prefill-it`, `bench/nsys_gaps.py`)

A boundary gap is a GPU-idle gap of 20+ ms that the next ubatch's input upload (an H2D copy of 30+ MB) ends.

| | production (deploy-3) | `it` (deploy-7 + flags) |
|---|---|---|
| boundary gap, median (min-max) | 112 ms (102-124) | 38.5 ms (31-53) |
| boundary gaps, total over 18 ubatches | 2,007 ms | 707 ms |
| GPU busy per ubatch, including its boundary gap | 65-75% | 69-79% |
| GPU busy over the whole window | 63.0% | 66.8% |

The rest of the per-ubatch idle time is not host overhead: three gaps of 60-75 ms while the CPU computes the host
experts of the pruned rows of layers 37-39, and about 25 ms around layers 20-23.

### Decisions

- Deployed `zz-dsprefill2.conf` (deploy-7 with the three flags and the host-prof toggle). It sorts after and
  overrides `zz-dsprefill.conf`, which is untouched. Rollback: remove `zz-dsprefill2.conf`, daemon-reload, restart.
- The checkpoint grid was not the 1.5 s the second round estimated. The three 1-token batches cost about 0.15 s; the
  rest of that estimate was the per-ubatch host time above, which every ubatch pays. The near-end chunks (3653 + 443
  before 32768, then 26 and 4) are the `4 + n_ubatch`, 30 and 4 tip offsets: they decide where the tip checkpoints
  sit, so they stay.
- Snapshot inside a ubatch: not built. A checkpoint is the SWA, compressor and indexer state after a token, and the
  graph would have to emit that state at an inner row. No-sliver gets the measurable part without it.
- Graph reuse across prefill ubatches: not built. Build plus alloc is under 3 ms, and `n_kv` changes every ubatch.
- Not done: building ubatch N+1's inputs while N computes. What is left of `set_inputs` (8-20 ms, mostly the HCA
  mask, which grows with depth) plus `init_batch` (5 ms) is the remaining 30-50 ms boundary gap. It needs the next
  ubatch's memory context before the current one finishes, so the server loop would have to hand over two batches.
- `test_turn_start_checkpoints_survive_pressure` fails on deploy-3 as well (edit restored at 17, expected near the
  turn start). Not caused by this branch.

## Fourth round: run the pruned layers once per 8192 tokens (2026-12-20)

The tail rows that layers 21-39 compute are kept relative to the end of the batch, not of the ubatch: `output_pos`
falls back to the batch's last position. So in a batch of two 4096-token ubatches the first one keeps 0 rows. It
takes the `n_slice_rows == 0` path: it stops after layer 20, copies the compressed rows and gives DSpark zero
features. Only the batch-final ubatch runs layers 21-39 on its last 132 rows. That covers both gaps of the third
round for every other ubatch: no CPU experts (37-39), no 4080 hop (21-23), and no layer-21+ inputs.

The grid cuts a batch at every multiple of 8192, so `-b 8192` is the largest batch that helps. `-b 16384` cuts at the
same places.

### Flag (default off)

- `--checkpoint-tip-ubatch` (`LLAMA_ARG_CHECKPOINT_TIP_UBATCH`): the near-end checkpoint offsets are capped by
  `n_ubatch` instead of `n_batch`.
  - With `-b 4096 -ub 4096`, `4 + n_ubatch` is capped to 4096. With `-b 8192` it would be 4100, so the tip cut moves by
    4 tokens and with it the ubatch partition (tiny DS4.1: logprobs move by 1e-4).
  - With the flag every batch is a run of the `-b = -ub` batches, and the checkpoints sit at the same positions.
  - `test_tip_ubatch_keeps_the_partition_of_one_ubatch_batches` checks this. Tiny DS4.1 (2,896 tokens, grid 1024,
    `-b 1024 -ub 512` vs `-b 512`) gives identical text and top-5 logprobs. The restore-equivalence gate passes on
    deploy-8 (14/14).

### Results (same rules; deploy-8, `zz-pf-b8k`)

| config | 36k prefill | 142k prefill | decode code / prose / ru | DSpark acceptance |
|---|---|---|---|---|
| `it` (deploy-7, production before) | 2543 / 2845 / 2859 / 2854 | 2382 | 131 / 88 / 93 | 0.93 / 0.47 / 0.49 |
| b8k: + `-b 8192` + `--checkpoint-tip-ubatch` | 2862 / 3137 / 3192 / 3187 | 2587 | 129 / 80 / 84 | 0.88 / 0.44 / 0.47 |

- 36k warm is +11.3% (3172 vs 2853 mean) and 142k is +8.6%. The 36k host decode is 2.24-2.35 s per 8192 tokens, where
  it was 2 x 1.41 s.
- Gate: same `gate` reply (`caf87a5cbc6d`), same `gate2` reply (`7dafc97b1cc7`) and the same first-token top-5
  logprobs (`'-'` -0.0215, `'Here'` -4.4331, `'1'` -4.8168, `'#'` -7.0497, `'Based'` -7.8663).
- DSpark acceptance is within the earlier spread. The draft injects only the last `swa_bound` rows of each batch, so
  the tip batches it reads are unchanged. Decode is one run at temperature 0.6.
- VRAM after load: CUDA0 3.2 GB free, CUDA1 2.1 GB free (the layer-input buffer is sized by `n_batch`).
- `failed to restore` is 0 since the load.

### What is left, measured

- In-batch boundary: the second ubatch shows `alloc` at 38-63 ms. The two graphs differ in topology (pruned vs full),
  so `ggml_gallocr_alloc_graph` re-plans, and `ggml_backend_sched_alloc_splits` synchronizes every backend first. The
  host waits there for the first ubatch, so `set_inputs` (9-16 ms), the CPU split and the 12 ms input upload are
  still GPU idle. Skipping that sync when no buffer grows is not safe enough: a re-plan can put ubatch N+1's first
  CUDA0 tensors where a peer copy of ubatch N still reads. Not built. It is about 35 ms per 8192 tokens.
- Batch boundary (every 8192 tokens): unchanged at about 35 ms host plus the 12 ms input upload.
  - 83.9 MB of the upload is the token embeddings and 2 x 100.7 MB the Engram rows, all f32 from the CPU split.
  - Sending them as f16 changes the bytes (a q8_0 value `d * q` needs up to 18 mantissa bits). Not done.
- CPU experts of 37-39 on the batch-final ubatch: still 3 x 60-75 ms per 8192 tokens.
  - 132 rows x 6 of 384 experts touch about 70-87% of each 5.2 GB layer. A 16-thread AVX-512 read of 4 GB runs at
    53-56 GB/s here (8 threads 56, 32 threads 50), so 65 ms is the DRAM read of what is touched.
  - Thread count, affinity and a faster `iq3_xxs` vec_dot cannot beat that. Not done.
  - GPU staging of just the selected experts moves the same 3.6-4.5 GB over PCIe (28 GB/s pinned: 130-160 ms).
    Slower than the CPU. Dropped.
  - Overlap with the next batch's layers 0-20 would need two graphs in flight across `llama_decode` calls. Not built.
    The RTX PRO 4000s remove this cost.
- Keeping 0 tail rows at a batch end that has no outputs would also skip the batch-final 21-39. But the draft window
  reads the tail features of the last batches, and a checkpoint restored at a grid point would carry zero draft
  features. That changes DSpark state. Not built.

### Decisions

- Deployed `zz-dsprefill3.conf` (deploy-8, `-b 8192`, `LLAMA_ARG_CHECKPOINT_TIP_UBATCH=1`, the third-round flags). It
  sorts after and overrides `zz-dsprefill2.conf`, which is untouched.
  - The trial load is the production load: the drop-in replaced `zz-pf-b8k.conf` without a restart, and the unit's
    environment is identical to the running process.
  - Rollback: remove `zz-dsprefill3.conf`, daemon-reload, quiet-gated restart.
- `bench/nstrial.sh` now waits 10 quiet minutes before the restore restart, as every other restart does.

## Fifth round: decode variance and concurrency (2026-12-20)

Operator: "decode fluctuates and parallelism is shit". Harness `/build/tmp/ds-prefill/bench/dsconc.py` (logs in `bench/dec-logs/`): streamed
requests, temperature 0, unique prompts per stream, requests_processing watched for strangers. ms per round is
`predicted_ms / (n - accepted)`. All rows are tok/s; concurrency is always stated.

### Single stream: the round time is flat, acceptance is not

| prompt | tok/s (5 runs, prod) | ms/round | tok/round | acceptance |
|---|---|---|---|---|
| code | 139 (run 0), 149-153 | 24.5-27.0 | 3.75 | 0.92 |
| prose | 85-95 | 24.0-26.2 | 2.24-2.29 | 0.42-0.43 |
| ru | 96-101 | 24.3-25.6 | 2.45-2.52 | 0.49-0.51 |

- The round is 24-26 ms whatever the text; tok/s follows tokens per round. The 66-147 spread the operator saw is
  temperature 0.6 sampling moving acceptance.
- Run 0 after idle: the GPUs sit in P8 at 180 MHz and the first round runs at 27-30 ms. +10% for about a second.
  A new conversation with the same topic costs nothing (9 new conversations: 24.5-26.0 ms/round). A topic switch
  adds about 0.5-1 ms/round while the MoE cache of the host layers refills.
- nsys of one stream (`nsys/dec-dn4-c1`): GPU0 9.7 + GPU1 10.1 + GPU2 1.1 ms busy per 25.5 ms round, union 85%. The
  rest is the CPU expert split and syncs. perf: the 15 OpenMP workers are busy about 21% of the time, most of it
  spinning; `vec_dot_iq3_xxs` is 9% of samples. Decode is GPU bound on the two cards in turn.
- DSpark off: 14-15.7 ms per 1-row round, 64-71 tok/s. DSpark is +40% on prose, +110% on code.

### Causes found

1. Decode during a prefill: `--decode-per-prefill 0` merges a generating slot into every 8192-token prefill batch,
   so it gets one round per 2.5-2.8 s. Measured 2.6-3.4 chunks/s during a 30k prefill, max gap 2.5-2.8 s. That is
   the 2 tok/s letibot saw. Config: `--prefill-chunk 4096 --decode-share-ms 500` (both existed, default off).
2. Pool of 2: a third request waits for a whole generation (4.8-6.5 s behind 600-token replies, minutes behind long
   ones).
3. A non-unified DSV4 ubatch holds only consecutive sequence ids (`split_equal(..., sequential)`), so two generations
   on ids 0 and 2 run as two ubatches: 49-55 ms rounds instead of 36, aggregate equal to one stream. Invisible with
   2 seats (always 0 and 1). Weak LCP matches (a shared prefix, f_keep 0.01) pick the id, so it is common.
4. Two requests waiting for the same spilled record share one read, and the read wakes one deferred task. The second
   waited for a seat release with a seat free (rep 0 of the first conc2: 4.5 s).
5. `--decode-share-ms` holds back a 40-token prompt too: a new short request waited 0.8-2.0 s while others generated.
6. Under 3+ streams a round costs about 50-60 ms (12 rows). DSpark off at 3-4 streams beats DSpark on for prose
   (137-173 vs 110-155 aggregate) and loses for code. The draft depth that pays depends on acceptance.

Not causes: DSpark verify and draft are both batched across sequences (one `llama_process` each); host overhead
per round is under 1 ms of copies; GPU clocks hold 2.1-2.3 GHz under load.

### Flags (default off)

- `--defer-wake-all`: a finished disk read re-offers every deferred task. Test
  `test_two_requests_sharing_one_read_both_start`: the second request started 292-346 ms after the first without the
  flag (exactly the first's generation time), 72-73 ms with it.
- `--prefill-short N`: a prompt with at most N tokens left is never held back by the decode share.
- `--seq-pack`: a new conversation takes the id that keeps the running ids consecutive, and a similarity match on a
  packing id wins when it keeps within 256 tokens of the best match. `test_seq_pack.py`.
- `--spec-group-rows N`: each of k generating sequences drafts at most N/k - 1. DSpark keeps the first n_max tokens
  of its block when a server-side cap is on (it ignored `--spec-cost-depth` and `--spec-adaptive-n-max` before).
  Measured with N = 8 and 3 streams: worse (115 vs 209-230 tok/s code), because unequal depths (2,2,1) split the
  `split_equal` ubatch. Kept off. `--spec-cost-depth` never leaves depth 3 with DSpark: its table is exact-shape and
  only the full depth is ever measured.

### Concurrency (aggregate tok/s, per-stream in brackets; same harness)

| config | streams | code | prose | mix |
|---|---|---|---|---|
| prod (2 x 256k) | 1 | 140-149 | 90-96 | 143-148 |
| prod | 2 | 201-208 [101-105] | 117-135 [59-69] | 156-159 |
| prod | 3 | 180 (third waits 5.9-6.2 s) | 117-120 (4.9-5.3 s) | 132-136 (5.3-6.5 s) |
| p4 x 128k, DSpark on (nsys launch) | 4 | 218-259 [57-65] | 144-155 [38-41] | 152-156 |
| p4 x 128k, DSpark off | 1 / 2 / 3 / 4 | 68-71 / 106-120 / 133-154 / 170-186 | 64-68 / 63-65 (split) / 137-151 / 161-173 | 68-70 / 64 / 116-119 / 112-117 |
| deployed (3 x 256k + flags) | 1 | 142-148 | 96-98 | 143 |
| deployed | 2 | 194-195 [97-100] | 124-127 [65-69] | 155-157 |
| deployed | 3 | 212-229 [71-78] | 137 [46-48] | 141-142 |

Third-stream TTFT on the deployed config: 98-193 ms (was 4.9-6.5 s). p4 x 256k (`-c 1048576`) loads but dies on the
first decode (cuBLAS handle, CUDA1 out of memory); p3 x 256k leaves CUDA0 2.2 GB and CUDA1 1.1 GB free.

### Decode during a 30k prefill (one prose stream decoding)

| config | prefill tok/s | decode chunks/s during | max gap |
|---|---|---|---|
| prod | 2596-2935 | 2.6-3.4 | 2.5-2.8 s |
| deployed (chunk 4096, share 500 ms) | 1878-2226 | 15-17 | 1.5-1.7 s |

A chunk is one or more tokens; decode measured end to end was 31-38 tok/s against 36-40 on prod, because prod
catches up after the prefill. Prefill alone is unchanged: 36k 3011-3073, 142k 2584.

### Correctness

- `gate` caf87a5cbc6d and `gate2` 7dafc97b1cc7 with the same top-5 logprobs on every trial and on the deployed load.
  `libllama.so` of deploy-13 is byte-identical to deploy-8.
- DSpark acceptance unchanged (code 0.92-0.94, prose 0.42-0.54, ru 0.48-0.54).
- restore-equivalence 14/14 on deploy-13; `test_perceived_concurrency.py`, `test_seq_pack.py`,
  `test_spec_adaptive.py` pass. `test_speculative.py::test_with_ctx_shift` fails on deploy-8 too.
- Greedy text of a stream batched with others differs from the same prompt alone, on production as much as on the
  trials (batched matmul rounding). Not from these changes.
- `failed to restore` 0 after every load.

### Decisions

- Deployed `zz-dsx-decode.conf` (deploy-13): 3 x 256k static pool, `--prefill-chunk 4096`, `--decode-share-ms 500`,
  `--prefill-short 512`, `--defer-wake-all`, `--seq-pack`. Sorts after `zz-dsprefill3.conf`, which is untouched.
  Rollback: remove `zz-dsx-decode.conf`, daemon-reload, restart.
- Left: a returning conversation still keeps its own id, so two running on 0 and 2 still split (moving a sequence
  between streams, or a gathered stream view in the DSV4 graph, would fix it). A group-wide draft depth chosen from
  acceptance (equal depth for all, so the ubatch stays whole) would win 10-50% for prose at 3 streams. A 4th seat
  needs VRAM (CUDA1 has 1.1 GB).

## Integration (fleet-int, 2026-12-20)

`ik/fleet-int` = origin/glm-all `e4496fde1` + `ik/strix-mtp` at `fdb4d9353` (Strix rel20-23, shard cache, write-through
staging) + `ik/ds-prefill-offload` at `7d907c137`. Worktree `/build/tmp/fleet-int`, deploy copy `deploy-1`
(`448b521b0`), harness `/build/tmp/fleet-int-bench`.

### Merge resolutions (`723e42eae`)

- `generate_cu_files.py`: ncols2 16/32 instances for head sizes 192, 256, 320, 512 and 576. strix-mtp added 256 (Qwen
  QSA), ds-prefill added 512 (DeepSeek); both kept.
- `llama-context.cpp`: strix-mtp's phase timers (`phase(acc.t_*)`, `dtime.mark`) and ds-prefill's host-time profile
  (`hp_lap`, `hp_us`) both kept. The offload profile reads `sched_cur()`, not `sched.get()`, since strix-mtp can
  switch schedulers.
- `server-context.cpp`: strix-mtp's segment loop wins. ds-prefill's no-sliver batch-start rule moved to the segment
  start (`ckpt_at_seg_start`), and its in-batch due check (`is_checkpoint_due_in_batch`) is kept. The preamble entry
  save from strix-mtp stays.
- Fixes after the merge: `699f65d6c` (the HIP-only F32 split kernel left out of CUDA builds), `fc72f4b49`
  (`test-cache-pack` links cache-vfs), `e044de83e` (the prompt batch debug line the schedule tests read), `448b521b0`
  (tip cut tests set `LLAMA_SERVER_CKPT_UB_TAIL`).

### `LLAMA_SERVER_CKPT_UB_TAIL`

strix-mtp `00db7d036` drops the `4 + n_ubatch` tip checkpoint when the checkpoint grid is on and there are no
in-pass snapshots: the grid already bounds the depth, and the extra cut is a weight-bound pass per prompt.
deploy-13 still cuts it. `LLAMA_SERVER_CKPT_UB_TAIL=1` keeps it, so the DeepSeek prompt schedule and the restored
checkpoint depths stay as deploy-13 has them. Without it DeepSeek runs one ubatch fewer per prompt, and the deepest
restorable checkpoint sits 30 tokens from the tip instead of `n_ubatch + 4`. That has not been measured here.

### Checks

- restore-equivalence 14/14. Cache-tier and DS suites: 109 passed, 3 failed, and the same 3 fail on both parents.
  test-backend-ops passes on CUDA0 and CUDA2 (FLASH_ATTN_EXT hsk=512 with and without `GGML_CUDA_FA_D512_NCOLS2=16`,
  TOPK_MOE, MUL_MAT_ID, ARGSORT, TOP_K). HIP gfx1151 and gfx1201 compile.

### Results (`:8090` production deploy-13 = A, `:8091` trials; tok/s, two reps per row unless stated)

B = deploy-1 with production flags + `LLAMA_SERVER_CKPT_UB_TAIL=1`. C = B + `--cache-tip-records`,
`LLAMA_STATE_BUF_PIN_MIB=4096`, `LLAMA_WT_PROF=1`.

| | A deploy-13 | B fleet-int | C fleet-int + tip/pin |
|---|---|---|---|
| gate / gate2 | caf87a5cbc6d / 7dafc97b1cc7 | same | same |
| gate2 top-5 | `-`:-0.0215 Here:-4.4331 1:-4.8168 #:-7.0497 Based:-7.8663 | same | same |
| single code / prose / ru (warm runs) | 144-145 / 87-93 / 100-104 | 152 / 87-93 / 100-104 | 149-151 / 84-92 / 100-104 |
| conc 1 / 2 / 3 code | 141-151 / 200-201 / 211-213 | 142-151 / 200-201 / 212-235 | 141-151 / 199-200 / 211-234 |
| conc 1 / 2 / 3 prose | 97-100 / 125-127 / 124-130 | 96-102 / 124-131 / 131 | 97-101 / 122-131 / 130-131 |
| conc 1 / 2 / 3 mix | 144-148 / 154-155 / 134-135 | 144-151 / 156-157 / 134-137 | 143-149 / 147-154 / 132-134 |
| decode during a 30k prefill (chunks/s, max gap) | 17.6-17.7, 1.50-1.73 s | 16.3-18.0, 1.51-1.65 s | 17.1-17.4, 1.51-1.63 s |
| prefill 36k / 142k | 3016-3095 / 2619 | 3045-3095 / 2609 | 3014-3096 / 2596 |
| wear (MiB/token) | 0.0036 | 0.0035 | 0.0032 |
| `failed to restore` | 0 | 0 | 0 |

- The model key stays `deepseek_v4.1_flash-0ed66b20f0342121` (C indexed 152 entries, deployed load 158).
- Greedy text of a stream batched with two others differs from the same prompt alone on all three (batched matmul
  rounding), as before.
- Restore check (`rc.py`: a 7.5k prompt saved, restart, the same prompt restored from the 7496-token checkpoint):
  A text same, top-5 tail order differs (max |dlogprob| 1.68). C text same (0.85). B and one earlier C run: text
  differs at token 19, which is a three-way tie (` killing` -1.32 to -1.45, ` can` -1.23 to -1.53, ` /` -1.58 to
  -1.70 across loads). The first answer of the prompt is not stable across loads either, so the check cannot tell
  these builds apart. A better restore check needs a prompt without near-ties.
- Reply-end staging: DeepSeek has no row groups, so write-through is off, and there is no `wrote through` or
  `wt-prof` line to read. Tip records wrote 0 MiB in C. All of C's disk writes were the idle trigger (1057.9 MiB),
  plus 49 MiB at shutdown.

### Decisions

- Deployed `zz-fleet.conf`: deploy-1, `LLAMA_SERVER_CKPT_UB_TAIL=1`, `--cache-tip-records`,
  `LLAMA_STATE_BUF_PIN_MIB=4096`, `LLAMA_WT_PROF=1`. It sorts after `zz-dsx-decode.conf`, which is untouched. Gates
  match deploy-13 when the server is idle, with 0 `failed to restore`. Rollback: remove `zz-fleet.conf`,
  daemon-reload, restart.
- strix-mtp from `9cc002e29` on (rel24) is not merged. Another agent is still working on it.

## Sixth round: batching and parallelism on fleet-int (2026-12-20)

Harness `/build/tmp/fleet-int-bench` (`fm-gd.py`, `sw.py`, `pfconc.py`, `retconc.py`, logs `logs/run4-9.log`).
Benches run whenever requests_processing is 0 (operator), trials on 8091 in quiet-gated windows with rollback.
Aggregate tok/s, two reps; with 3 seats the 4th stream waits for a seat (6-9 s TTFT).

### Draft depth by streams (forced depth, deploy-3, `LLAMA_SPEC_GROUP_FORCE_FILE`)

| depth | code 1 / 2 / 3 / 4 | prose 1 / 2 / 3 / 4 | mix 1 / 2 / 3 / 4 |
|---|---|---|---|
| 3 (production) | 133-149 / 198 / 211-223 / 200-203 | 92-102 / 126-129 / 134 / 121-122 | 143-144 / 154 / 134-137 / 144-164 |
| 2 | 122-127 / 177-182 / 183-196 / 167-171 | 89-96 / 136-140 / 132 / 118-125 | 121-125 / 150-152 / 121-128 / 131-137 |
| 1 | 97-102 / 147-148 / 171-178 / 152 | 82-88 / 122-132 / 149 / 127-131 | 100-102 / 128-130 / 129 / 139-144 |
| 0 (no draft) | 69-70 / 116-119 / 141-146 / 117-118 | 69-71 / 111-118 / 143-146 / 114-116 | 69-70 / 96 / 101-102 / 113-128 |

Round ms (median) by streams 1 / 2 / 3: depth 0 14 / 17 / 21, depth 1 20 / 26 / 34, depth 2 23 / 32 / 47, depth 3
26 / 37 / 53. Depth 3 is best everywhere except prose at 2 streams (depth 2, +8%) and 3 streams (depth 1, +11%).

### `--spec-group-depth` (default off)

One depth for every generating stream, so the verify ubatch never splits. Each stream keeps decayed per-position
acceptance. The group takes the depth with the most expected tokens per round ms from the table above
(`LLAMA_SPEC_GROUP_MS` overrides it). One stream always drafts full depth, since depths 2 and 3 tie there and
flapping rebuilt the verify graph (prose lost 15%). A choice holds for 32 rounds, one shallow round in about 128
drafts full depth, and a stream near its end does not cap the group. The first version used a linear price and lost
up to 15% on prose at 1 stream; the second held depth 1 for code after one stream's end-of-reply cap.

### `--seq-relocate` (default off)

A returning conversation resident on an id that splits the running ids goes through the prompt cache to an id
beside them. If no such id is free, a finished conversation on one is evicted first. Without it, two generations on
ids 0 and 2 run as two ubatches (49-55 ms rounds instead of 36). `test_a_returning_conversation_moves_beside_the_running_one`
passes with and without the flag. `retconc.py` could not force the split on the live server, because weak LCP matches
pick the ids, so the speed effect there is not measured.

### Results (deploy-6, 3 x 256k, group depth + relocate; before = depth 3 above)

| | code 1 / 2 / 3 / 4 | prose 1 / 2 / 3 / 4 | mix 1 / 2 / 3 / 4 |
|---|---|---|---|
| before | 133-149 / 198 / 211-223 / 200-203 | 92-102 / 126-129 / 134 / 121-122 | 143-144 / 154 / 134-137 / 144-164 |
| after | 131-148 / 188-196 / 209-235 / 202-206 | 90-102 / 128-131 / 151-154 / 134 | 142-149 / 150-153 / 140-143 / 147 |

Gates unchanged (caf87a5cbc6d / 7dafc97b1cc7, same top-5), model key `0ed66b20f0342121`, 0 `failed to restore`.

### A 4th 256k seat

`CTX=1048576`, `--parallel 4 --parallel-max 4 --pool-static`, `--moe-cache-mib 1536` (was 2048), no layer moved to
the CPU. It loads and holds a 142k prefill. CUDA1 is left with 676 MiB free, CUDA0 1.4 GB.

| 4 seats | code 1 / 2 / 3 / 4 | prose 1 / 2 / 3 / 4 | mix 1 / 2 / 3 / 4 |
|---|---|---|---|
| depth 3 | 130-148 / 187-194 / 199-224 / 250-254 | 91-104 / 126-129 / 123-125 / 145-153 | 134-141 / 148-153 / 137-138 / 154-157 |
| + group depth + relocate | - | 90-100 / 125-128 / 141-143 / 162-168 | 142-149 / 149-150 / 121-136 / 153-156 |

(The code row of the second trial ran into the end-of-reply cap bug, fixed in `4f9aadb59`, and is not shown.)
Prefill 36k 2725-3075, 142k 2584. Single-stream decode unchanged. The cost: the geometry key changes
(`deepseek_v4.1_flash-99079f56fce611a5`), so every disk record of the 3-seat load is unreadable until it is rewritten
(392 records, 9.5 GB now). Not deployed, the operator decides.

### Prefill with concurrency (30k prompts)

| | 3 seats (production) | 4 seats + group depth |
|---|---|---|
| 1 prefill + 1 / 2 / 3 decoders: prefill tok/s | 1832 / 1981 / 1978 | 1895 / 1977 / 1959 |
| decode chunks/s during (all streams) | 16.3 / 24.5 / 71.7 | 18.1 / 24.7 / 22.4 |
| prefill wall with 3 decoders | 31.5 s (waits for a seat) | 15.6 s |
| 1 / 2 / 3 simultaneous prefills, aggregate | 3124 / 2961 / 2848 | 3032 / 2850 / 2792 |

Prefills of different conversations already alternate 4096-token chunks. At `-ub 4096` a chunk is compute bound,
so putting two prompts into one pass could not beat the single-prompt 3100 tok/s. The aggregate falls 5-9% with
2-3 prompts, from the switching. Batching prefills together is not worth doing here. Seats are what is short.

### Reply-end staging

DeepSeek writes nothing at the end of a reply in this configuration. It has no row groups, so write-through is off,
and tip records wrote 0 MiB in trial C. A conversation evicted to make room is adopted from its disk record in about
1 ms (`purging slot ... saved to the prompt cache`). Porting the HIP batched D2H and the pinned slabs to the CUDA path
would not shorten anything a DeepSeek user waits for today. It matters only once DeepSeek gets row groups. Not done.
### Mia's DeepSeek V4.1 setups (read 2026-12-20, sources cloned read-only)

TensorFold on 2x DGX Spark (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`, patches 0001-0074) and the
dsgx10 / pico engine on 4x Spark (x16 aggregate 299 tok/s, x4 167).

- DSpark width (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, patches 0024/0034/0052): one width W for the whole pass, the
  smallest of the slots' widths. W=5 only at 1-2 streams, 3 from 3 streams on. Utility = E[tok] / (draft_ms(S,W) +
  verify_ms(S, rows) + host) from calibrated tables (patch 0056), per-slot EMA of per-position acceptance, a 0.5%
  margin to move wider. Verify rows are then allocated per slot by marginal gain up to 16 rows. Same idea as
  `--spec-group-depth` here: one depth for the group, priced by a measured table.
- Copy drafting (`COPY_DRAFTER=1`, `COPY_FIRST=1`, patches 0071/0072): a trigram suffix index over prompt + output,
  matches extended to 64 tokens, priced by Bayesian length bands, first offer 8 rows, 15 after a full accept. With a
  priced copy the DSpark head is skipped for that stream. The OpenAI `prediction` field is tokenized and seeded into
  the index only (never the prompt). 95 -> 196 tok/s (2.07x) with an exact prediction at one stream; the 4x engine
  uses copy only in steps holding one request.
- OEA (`OEA=4,12,9`): each row keeps its own top 4 experts and fills its other 2 slots from its ranks 5-12,
  preferring experts already in the union of the call's top 4s; on only at 9+ rows from 2+ sessions. Changes math:
  MATH-500 L5 97.01 -> 97.76%, HumanEval 97.56 -> 96.95%, +8.7-16% tok/s at 16 streams.
- `EXPERT_TOPP=0.85`: drop a row's tail experts once 85% of its routing mass is covered, at least 3 kept. Changes
  math, no published delta.
- FP8 KV, 1,790 B/token: 448 nope dims FP8 E4M3 with UE8M0 scales per 64, 64 rope dims bf16, 584 B per row; 2.5
  global rows per token (layers 2, 8, 14 at ratio 2, layer 20 at 1) plus 132 B index keys per row. SWA is a per-slot
  ring. The 4x engine stores FP4 rows (890 B/token).
- 16 slots: one decode step holds every session's rows (up to 8 per session, 16 per body, wide buckets to 64 on the
  prefill GEMMs with one expert-union read). Verify rows are chosen on the GPU against a cost table. Prefill is not
  fused with decode: 512-row pieces while decoders run (patch 0077 cut a C=2 stall from 13.9 s to 0.64 s).

What this means for us:

- Shared draft depth: done as `--spec-group-depth`. Their per-slot verify-row allocation across a 16-row budget is
  the next step, but it only pays with many streams.
- Copy drafting: the fork already runs `ngram-*` drafters ahead of DSpark when both are in `--spec-type`. Two things
  are missing. First, a copy draft longer than DSpark's 3 needs verify rows and SWA/state rows sized for it. Second,
  the `prediction` field is not parsed. This is the next item for letibot edit workloads.
- OEA and `EXPERT_TOPP` change model math, so they can only be default-off flags with a KL/gate run and an operator
  decision. Not implemented.
- FP8 KV: by their layout about 44% of our KV bytes per token. Estimated from the 4th-seat trial (512 MiB of MoE
  cache freed one 256k seat), that is about one more 256k seat. Not measured, and not deployed, per the operator's
  ruling on KV quantization.

### Decisions

- Deployed `zz-fleet2.conf` on top of `zz-fleet.conf`: deploy-6 (`4f9aadb59`), `--spec-group-depth`, `--seq-relocate`.
  Rollback: remove `zz-fleet2.conf`, daemon-reload, restart.
- The 4th seat is ready as `zz-pf-p4m1536.conf.off`. Deploying it resets the disk cache (geometry key), so the operator
  decides.
- Left: a per-op nsys breakdown of the verify round at 1-4 streams (`--cuda-graph-trace=node`), CUDA MoE kernels for
  2-16 rows per expert, copy drafting with `prediction`, and longer verify windows for copy drafts.

## Seventh round: batching and parallelism on ik/ds-batch2 (2026-12-20)

Harness `/build/tmp/ds-batch2-bench` (`scaling2.py`, `edit.py`, `nsys_ops.py`, `kl/run.sh`, logs in `logs/`, traces in
`nsys/`). Trials on 8091 in windows with rollback, benches whenever requests_processing is 0. 4 x 256k seats
(`zz-seat4.conf`). Aggregate tok/s, per-stream in brackets, two reps.

The request field `speculative.n_max` is ignored by the server (its schema entry is `#if 0`), so earlier "DSpark
off" rows measured through `SPEC_OFF` were DSpark on. Off is measured through `LLAMA_SPEC_GROUP_FORCE_FILE` (depth 0).

### Per-op breakdown of a verify round (`nsys_ops.py`, production deploy-6 under `--cuda-graph-trace=node`)

ms per round, summed over GPUs, code prompts. nsys adds 0-25% to the round; the proportions hold.

| streams | round | MoE | dense | small kernels | DSpark draft | attention | no GPU busy | kernels |
|---|---|---|---|---|---|---|---|---|
| 1 | 28.3 | 8.9 | 8.2 | 6.1 | 2.2 | 1.3 | 5.7 | 2960 |
| 2 | 40.3 | 16.8 | 9.3 | 6.3 | 4.3 | 1.5 | 7.4 | 3330 |
| 4 | 64.3 | 31.7 | 9.7 | 6.6 | 8.4 | 2.8 | 10.7 | 4200 |

- The expert union is what each stream adds: +7.9 ms at 2 streams, +23 ms at 4. At 16 rows the experts go through
  MMQ at about 250 us per matmul on sm_120 (0.9 TB/s), 453 us on the 4080.
- The draft grows 2 ms per stream. Dense weights, the ~1720 small kernels and attention are nearly flat.
- No GPU busy (the CPU expert layers 37-39, sampling, scheduling) grows 1-1.7 ms per stream.

### Flags (all default off)

- `GGML_CUDA_MOE_GROUPED=1` (`_MIN_COLS` 2, `_MAX_COLS` 16): the HIP grouped MUL_MAT_ID ported to NVIDIA, up to 16
  token rows. One block row per distinct expert, its weights read once for every token routed to it, pairs taken in
  passes of 4/8/16. Past the per-pair MMVQ limit it replaces MMQ. test-backend-ops 68/68 on CUDA0 and CUDA2.
- `LLAMA_DFLASH_INJECT_BATCH=1`: one DSpark feature-inject pass for all sequences. No gain (draft 8.4 ms/round at 4
  streams either way); the draft pass itself is what scales.
- `--spec-copy`: copy drafter ahead of DSpark. Trigram index over the request's OpenAI `prediction` (now parsed:
  string or text parts) and, with `--spec-copy-prompt`, over prompt and reply. The candidate with the longest matching
  tail is copied; first offer 8, 16 after a full accept. A stream that generates alone may verify up to
  `--spec-copy-n-max` (16); past `n_rs_seq` the target checkpoint and replay handle the rollback. In a group the copy
  must fill the group's depth, and only the prediction is used. `LLAMA_SPEC_COPY_TEST=1` forces garbage copies: the
  tiny DS4.1 gives the same greedy text with and without at 1 and 4 streams.
- `LLAMA_MOE_OEA=keep,rank,min_rows`, `LLAMA_MOE_TOPP=p,min` (new op `MOE_ROUTE`, CPU + CUDA): Mia's OEA and
  EXPERT_TOPP for DeepSeek V4. A top-p dropped slot repeats the row's top expert with weight 0 (no new expert read,
  MoE cache safe); kept weights are scaled back to the full sum. OEA keys on rows only, not on sessions.

### Scaling (a = this branch with every flag off, b = grouped + batched inject, d = b + copy)

| | code 1 / 2 / 3 / 4 | prose 1 / 2 / 3 / 4 | mix 1 / 2 / 3 / 4 |
|---|---|---|---|
| production (deploy-6) | 135-142 / 195-199 / 208-223 / 235-255 | 91-101 / 126-127 / 139-146 / 160-163 | 143-146 / 151-152 / 128-140 / 156-164 |
| a | 132-149 / 137-138* / 164-167* / 221-225 | 94-101 / 126-131 / 132-154 / 166-170 | 141-149 / 144-148 / 132-135 / 157-167 |
| b | 129-152 / 137-139* / 219-249 / 255-263 | 95-106 / 127-134 / 155 / 164-175 | 144-149 / 141-144 / 127-148 / 160-169 |
| d | 133-146 / 200-217 / 234-243 / 240-250 | 89-100 / 125-136 / 149-155 / 153-172 | 136-140 / 146-150 / 137 / 161-167 |
| b, DSpark off | 69-70 / 109-112 / 139-146 / 174-175 | 65-70 / 108-109 / 130-136 / 150-164 | 62-69 / 90-93 / 112-116 / 113-118 |

\* two streams on split sequence ids (54 ms rounds). A fresh load reseats a weak LCP match (f_keep 0.008) on an id
that splits the running ones; `--seq-pack`/`--seq-relocate` do not catch it. Seen in 2 of 4 fresh loads, not caused
by these flags.

nsys with the grouped kernel (same capture as above): MoE 8.9 -> 8.2 (1 stream), 16.8 -> 14.3 (2), 31.7 -> 26.3 (4)
ms per round; round 64.3 -> 57.7 ms at 4 streams.

### Edit workloads (`edit.py`: a file plus "change X", the answer repeats the file; 1 stream, temperature 0)

| task (answer tokens) | DSpark only (b) | copy from prompt (d) | prediction = the file (d) |
|---|---|---|---|
| rename a class, lazy.py (3081) | 126-141 | 224-244 | 246-247 |
| docstrings, test_seq_pack.py (1349) | 129-142 | 187-196 | 217-219 |
| log prefix, check-requirements.sh (1348) | 130-142 | 221-230 | 237-240 |
| code chat, no prediction (600) | 139-150 | 135-146 (acceptance 0.90 vs 0.92) | - |
| 2 edits + 2 chats at 4 streams, aggregate | 146-162 | - | 184 |

DSpark alone already accepts 0.94-0.97 on these; copy wins by drafting 16 instead of 3. The first context-copy version
(any stream, match 6) cut code chat to 100-119 tok/s at acceptance 0.64; it now needs a lone stream, a 12-token match,
and backs off after a failed copy. Context copy changes the greedy text of normal chat run to run (verify shapes).

### OEA / EXPERT_TOPP accuracy (`kl/run.sh`: llama-perplexity, 12k tokens of llama.cpp docs, `-ub 16`)

| arm | mean KLD | 99% KLD | max KLD | same top | PPL ratio |
|---|---|---|---|---|---|
| A/A | 0.000000 | 0.000033 | 0.00006 | 100% | 1.0001 |
| OEA 4,12,9 | 0.0138 | 0.175 | 0.73 | 97.2% | 1.0051 +- 0.0027 |
| TOPP 0.85,3 | 0.0234 | 0.321 | 1.97 | 96.0% | 1.0145 +- 0.0036 |
| both | 0.0282 | 0.379 | 1.84 | 95.2% | 1.0145 +- 0.0038 |

Not enabled; the operator decides. Gate replies and speed with them on are not measured.

### Correctness

- gate caf87a5cbc6d and gate2 7dafc97b1cc7 with the same top-5 on a, b, c, d; 0 `failed to restore` on every load.
- restore-equivalence 14/14 on deploy-2. DSpark acceptance unchanged (code 0.88-0.94, prose 0.43-0.70).
- test-backend-ops perf for the DS expert shapes was dropped: it quantizes 384 random IQ2 experts on the CPU for
  every case (about 40 s each).

### Decisions

- Deployed `zz-sx-batch2.conf` (sorts after `zz-seat4.conf`, before the `zz-zb-*` trials): deploy-3 (`69cd7fd24`,
  this branch merged with glm-all `508c0d0ed`), `GGML_CUDA_MOE_GROUPED=1`, `--spec-copy` (prediction only; a request
  without `prediction` drafts as before). Trial e on deploy-3: gates as production, code 137-151 / 195-218 / 243 at
  1-3 streams, edits with a prediction 206-249, 0 `failed to restore`; production gates after install the same.
  restore-equivalence 14/14 on deploy-3. Rollback: remove `zz-sx-batch2.conf`, daemon-reload, restart.
- With a prediction the greedy text of one edit differed between two reps (verify shapes change the rounding).
- Default off and not deployed: `--spec-copy-prompt`, `LLAMA_DFLASH_INJECT_BATCH`, `LLAMA_MOE_OEA`, `LLAMA_MOE_TOPP`.
- FP8 KV not built (operator ruling).
- The eval subset was not run: the 12-19 quant eval ran 4 h, not cheap.

### `--seq-pack-all` (default off; deployed)

Fresh loads split 2 streams onto non-adjacent ids. A resident conversation matched weakly (f_sim 0.119, f_keep 0.008)
is re-seated on its own id, and the seat the second request gets by LRU keeps its id; `--seq-pack` only steers ids
that `seq_id_acquire` hands out, and `--seq-relocate` only the LCP-match path. `--seq-pack-all` checks the seated id
after every path and, when it splits the running ids, moves the task to a free id beside them (a finished
conversation on such an id goes to the prompt cache first; a sequence with state goes through the prompt cache).
`[seq-split]` logs the rounds whose generating ids are not consecutive (every 256th).

Six fresh loads of deploy-4 (`loads.sh`, alternating off/on, conc 2/3/4 two reps each, production flags):

| | code 2 / 3 / 4 | prose 2 / 3 / 4 | split rounds per load |
|---|---|---|---|
| off | 127-140 (51-58 ms rounds, 3 of 3 loads) / 169-250 / 242-278 | 120-138 / 135-160 / 169-179 | 257+ |
| on | 186-223 (32-40 ms) / 229-255 / 244-271 | 119-138 / 136-154 / 161-183 | 1 (a seat still prefilling) |

Gates as production on deploy-4, 0 `failed to restore`, restore-equivalence 14/14.

### Deployed

`zz-sx-batch2.conf` = deploy-4 (`488d046fa`, pushed to glm-all as a fast-forward), `GGML_CUDA_MOE_GROUPED=1`,
`--spec-copy`, `--seq-pack-all`. Production gates caf87a5cbc6d / 7dafc97b1cc7 with the same top-5, 0 `failed to
restore`. Rollback: remove `zz-sx-batch2.conf`, daemon-reload, restart.

### OEA speed (deploy-4 with the production flags plus `LLAMA_MOE_OEA=4,12,9`, one load)

| | code 1 / 2 / 3 / 4 | prose 1 / 2 / 3 / 4 | mix 1 / 2 / 3 / 4 |
|---|---|---|---|
| OEA | 108-133 / 176-192 / 225-236 / 231-255 | 79-87 / 118-120 / 140-142 / 146-179 | 128-140 / 139-143 / 125-142 / 164-174 |
| off (trial e, fresh loads with `--seq-pack-all`) | 137-151 / 186-223 / 229-255 / 244-271 | 89-100 / 119-138 / 136-154 / 161-183 | 136-140 / 146-150 / 137-148 / 161-178 |

No gain at 4 streams: a verify holds at most 16 rows, the union of their top-4s already covers most of what ranks
5-12 offer. Mia's +8.7-16% was at 16 streams. Gate replies change with OEA (88a65a63d27c and eefc29e3b214 on two runs
of the same prompt) and gate2's top-5 moves (`-` -0.0193, Here -4.54). Not enabled.

- Left: split sequence ids on fresh loads (`--seq-pack-all`, next), OEA speed, the eval subset (the 12-19 eval ran
  4 h, not cheap).

## Integration 2: strix-rel24 (2026-12-20)

`f76a17105` merges `ik/strix-mtp` `434a01c8e` (strix-rel24 plus the default-off MOE_SUM_IN_POST and PAD_SKIP work).
The merge was clean and touched only HIP-gated files under `ggml-cuda`. `1ca987a2e` (strix-mtp) fixes the CUDA build:
`dsv4-hc.cu` used a `_Float16` vector in device code. `glm-all` was fast-forwarded to `508c0d0ed`. The Strix text
gate against rel24 is identical (see `/build/tmp/strix-mtp/NOTES.md`, rel25 round).

After it, on `ik/fleet-int`, all default off:

- `e565055d3` adds `LLAMA_MTP_GROUP_EQUAL` (MTP drafts every sequence to n_max when several draft, so a hybrid verify
  stays one ubatch) and `LLAMA_UBATCH_STATS`.
- `2ee390152` adds `GGML_HIP_SKINNY_SPLIT`.

The DeepSeek CUDA paths are unchanged unless these are set.
## Eighth round: draft, small kernels and MoE at 16 rows (ik/ds-batch3, 2026-12-20/21)

Harness `/build/tmp/ds-batch3-bench` (`mx.py`, `mx-run.sh`, `night.sh`, `configs3.txt`, `mxsum.py`, `mkpairs.py`,
results in `results.jsonl`, the table in `/build/tmp/ds-batch3/flag-matrix.md`). One load per config on 8090, a
warm-up run per shape, two reps. A restart waits for 30 min without a request, and the first user request during a
trial ends the night (operator, 12-20 after nine restarts in 23 min).

### Where the round went (nsys, production deploy-4 at 4 streams, 57.7 ms)

- Draft, 8.5 ms: the DSpark context attends non-causally, so `llama_kv_cache_iswa::init_batch` split every batch
  with `split_seq`, one sequence per ubatch. Four streams ran the draft decode four times (kernels per round 247 at
  1 stream, 961 at 4) and the four inject passes too. This is also why `LLAMA_DFLASH_INJECT_BATCH` gained nothing:
  its one batch was split again. The draft never ran from CUDA graphs: its inject and decode graphs alternate, and
  it shares the target's compute buffers (d316259b1).
- Small kernels: the fused DSV4 HC pre was off for the whole model. Its probe saw layer 20's HC pre on CUDA0 (it
  reads layer 19's output) and disabled the op everywhere. Every layer ran each pre as 4 MUL + 3 ADD, twice:
  about 520 of the ~1,720 small kernels per round.
- Dense, per layer on one GPU at 16 rows: MMQ `mul_mat_q` 188 blocks 22 us (2 per layer), the F32 router on MMF
  with 12 blocks 34 us (0.23 TB/s), `mul_mat_q_few` 320 blocks 22-33 us, hc mixes on cuBLAS TF32 11 us x 2.
- Attention: 38 us per layer plus 29 us of `flash_attn_stream_k_fixup_general` (188 x 4 x 16 blocks): 188 stream-k
  blocks over 16 tiles round to 176 at 6.4% loss, over the fixed 5%.
- MoE (grouped, per layer on GPU0): gate 209 us, up 224 us, swiglu, down 399 us. Down reads 2304 columns, 9 quant
  blocks per row: about 0.8 TB/s against 1.3 for gate/up. Gate and up were never fused past the per-pair limit
  (7-8 rows), so a 16-row layer ran two grouped calls, two preps and a GLU.

### Flags (all default off)

- `LLAMA_EMBD_ALL_SPLIT_EQUAL=N`: a non-causal batch of single, equal-length sequences splits into ubatches of whole
  consecutive sequences, at most N tokens (1 = no cap). Needs `LLAMA_DRAFT_F32_MMVF` past 3 rows, see below.
- `LLAMA_DRAFT_F32_MMVF=1`: a DFlash/DSpark draft context runs its skinny F32 matmuls (hc mixes) as MMVF in 8-column
  chunks (FP32 instead of TF32). Without it, 6 or 12 draft rows reach cuBLAS mid-run, and `cublasCreate` on CUDA1
  failed with the card full (two crashes). Dropped on the way: `GGML_CUDA_CUBLAS_EARLY` (every context makes its
  handle at init: the target's pool then ran out in a 7k prefill) and `LLAMA_DRAFT_CUBLAS_EARLY` (the draft's
  handles only: the same OOM). `GGML_CUDA_LOG_CUBLAS=1` names each matmul shape that reaches cuBLAS.
- `LLAMA_MOE_CACHE_IF_REQUIRED=1`: no MoE cache for a model with every expert in device memory (the draft inherits
  `--moe-cache-mib`; a context with one keeps no width-cache graphs).
- `LLAMA_GRAPH_WIDTH_CACHE=16` on DeepSeek: 40 ms rounds at 1 stream instead of 25.5. The kept draft graphs share
  the compute buffers with the target, so each one reallocates. Not usable here.
- `GGML_CUDA_MOE_GROUPED_FUSE=1`: the gate/up + GLU of 9-16 rows is fused on the grouped kernel.
- `GGML_CUDA_MOE_GROUPED_NC=4|8`, `_RPB=4|8`, `_RPB_SHORTK=4|8`: pass width, weight rows per warp, rows per warp for
  matrices of at most 16 quant blocks per row (the down projection).
- `LLAMA_FUSED_HC_PRE_BOUNDARY=1`: the HC-pre probe accepts placement on the previous layer's device.
  `GGML_CUDA_HC_PRE_EXACT=1` rounds the fused sum like the MUL/ADD chain (no FMA), so fusing changes no bit.
- `GGML_CUDA_FA_SK_MAX_LOSS=<percent>`: the stream-k rounding loss that still takes the per-tile fixup.
- Existing, now measured on DeepSeek: `GGML_HIP_SKINNY_SPLIT=<MiB>` (9-32 column MUL_MATs as 8-column vector passes).

test-backend-ops: grouped MoE, fused chains and RPB variants 32/32 MUL_MAT_ID and 18/18 new MOE_FFN_CHAIN on CUDA0
and CUDA2; DSV4_HC_PRE 21/21 with and without exact; FLASH_ATTN_EXT hsk=512 41/41 at loss 5 and 25. The 8
MOE_FFN_CHAIN q8_0 reduce=1 failures are on the parent too. restore-equivalence 14/14 on deploy-11, flags off and on.

### Merged into ik/ds-batch3

- `ik/spec-policy` 1fc610448 (`LLAMA_SPEC_COPY_AGREE`, `LLAMA_SPEC_ADAPT`, `LLAMA_SPEC_CTRL`, `LLAMA_DSPARK_GREEDY_CONF`,
  `LLAMA_SPEC_COPY_WIDE`). test-spec-policy ok, test_spec_policy.py 9/9 on the CPU. The arms' cost pin
  `LLAMA_SPEC_CTRL_COST=14,2,4,1` fits the 1-stream round table (depth 0-3: 14/20/23/26 ms) exactly.
- `ik/mem-audit` 3b5f88dc0 (`--backend-sampling`, `GGML_CUDA_BATCH_COPY_REUSE`, `--slots-live-ms`, `--warmup-ubatch`).

### `--backend-sampling` and the idle sequence ids

common_init binds a default backend chain to every sequence id. The server binds and unbinds chains per seat, and
seats take ids as they need them, so an id that no task had bound kept the default chain. Under `-bs`, a greedy
request with logprobs came back with no top logprobs (`test_backend_sampling_idle.py`), and restore-equivalence
failed its concurrent-generation case (a top logprob moved 4.77). `LLAMA_SERVER_BS_UNBIND_IDLE=1` unbinds every id
at load: the new test fails at 0 and passes at 1, restore-equivalence 14/14 with `-bs`.

### Prefill variance (production deploy-4, from the log, a /proc sampler and 10 min of LLAMA_HOST_PROF)

- Engram reads are not the cause. The table is 194.6 GB with 4.1 GB cached, and the server takes 5-35k major
  faults per 2 s while busy, but 25 prefills since 21:32 saw 2-60 faults each and no tok/s pattern. The faults
  come from decode.
- A pass costs about 330 ms plus 0.48 ms per token at 84-95k depth (119 tok 386 ms, 464 tok 626 ms, 1450 tok 1032
  ms). Host phases take under 25 ms; the rest is compute. Past ~100 rows the MoE touches nearly every expert: the
  CPU layers 37-39 read about 11 GB from RAM per pass and the GPU layers fall back to MMQ.
- The near-end checkpoints cut a short turn into several passes. A 10-token turn ran as 4 passes (14210, 14211,
  14216, 14220), so turns of 10-500 tokens cost 400-900 ms. `LLAMA_SERVER_CKPT_SHORT_TURN=N` takes no near-end
  checkpoints below N uncached tokens. restore-equivalence 14/14. test_checkpoint_schedule: two placement asserts
  change by design, and `test_turn_start_checkpoints_survive_pressure` fails on production deploy-4 too.
- `LLAMA_PREFETCH_TOUCH=N`: N threads fault a batch's Engram rows in before the graph (same text on the tiny DS4.1).
- Task 4991 (915 tok at 70k in 7.6 s, nothing else in the log) predates the sampler. Not explained yet.

### Results (flag-matrix.md)

The night window (01:30-02:22, 30 quiet minutes before every restart) measured P and eas8m before the first user
request stopped it. Production deploy-4 was restored at 02:44.
- eas8m (`LLAMA_EMBD_ALL_SPLIT_EQUAL=8`, `LLAMA_DRAFT_F32_MMVF=1`): same gates and top-5, same acceptance. Aggregate
  at 4 streams 260/187/183 tok/s (code/prose/ru) against 253/170/179, 1 stream unchanged.
- `GGML_CUDA_MOE_GROUPED` off costs 4-17% at 4 streams.
- `LLAMA_GRAPH_WIDTH_CACHE=16`: 35-40% slower, and the gate2 top-5 moves at the 3rd decimal.
- Not measured yet: grouped fuse, NC/RPB/SHORTK, HC pre, FA stream-k loss, skinny split, inject batch, mem-audit
  arms, the prefill-variance row, the spec-policy arms, leave-one-out. `mx-run2.sh` / `night2.sh` wait 30 quiet
  minutes once and stop at any request, about 60 configs per night.

### Decisions

- Nothing deployed: eas8m is one run against a one-run band; it needs a repeat in the next window and the GPU-build
  restore-equivalence before production.
- Dropped, kept default-off: `GGML_CUDA_CUBLAS_EARLY`, `LLAMA_DRAFT_CUBLAS_EARLY`, `LLAMA_GRAPH_WIDTH_CACHE` for the
  DeepSeek draft.
- Left: CUDA graphs for the draft (inject and decode alternate in shared buffers), a skinny F32 kernel for the target's
  hc mixes (cuBLAS TF32, 77 calls per round), the inject pass per stream (unequal lengths), overlapping the GPUs' MoE
  (pipeline, not attempted), the 4080's own MoE tuning (453 us per matmul against 250 on sm_120, not attempted).

### Day window 2026-12-21 (port 8099) and the deploy

Results in `flag-matrix.md`. The deployed set is `zz-sy-batch3.conf`, deploy-19 b71d51d95:
- EAS 8 + draft F32 MMVF;
- HC pre boundary + exact;
- `-bs` with `LLAMA_SERVER_BS_UNBIND_IDLE`;
- `GGML_CUDA_BATCH_COPY_REUSE`;
- `LLAMA_SERVER_CKPT_SHORT_TURN=1024`.

Against the P band at 4 streams +9%, at 1 stream +3-6%, short turns -33%. Gates and top-5 are identical on trial
servers. Rejected because they change the gate: FA stream-k loss, the HC pre with FMA, skinny split (also 30-45%
slower), spec arms A1 and A3. Crashes found on the live model and fixed: the fused MUL_MAT_ID assert (ed81270a5) and
the skinny-split chunk reading its producer's convert scratch (b71d51d95). The RTX PRO 4000 dropped off the bus
(Xid 154) before its arms; they run tonight if it is back.

## strix-gdn-fuse: the GDN qkv GEMM with the conv in its epilogue (ik/strix-gdn-fuse, 2026-12-21)

Port of Gufo's `DenseF16SsmGemm` + `SsmConvBoundaryKernel` (pinned 8cfa8604, MIT, `docs/learned-from.tsv`) for darwin
(qwen4exp) prefill on gfx1151. Branch from `ik/strix-prefill` bcbd66bfe. Flag `GGML_HIP_GDN_INPROJ_CONV`, default off.

### What it costs today (node timing at ub 4096, lu3 sp-morning2, `results/srv-{R26-nt-n1-r26u4,B-nt-n1-bu4f}.log`)

Cumulative totals at the last dump of each log: 36 ubatches of 4096 tokens, 1,296 GDN layer-ubatches. Per 2048
tokens = ms/ea x 36 layers / 2.

| node | R26 ms/ea | strix-prefill ms/ea | ms per 2048 |
|---|---|---|---|
| qkv GEMM N 10240 K 2560 (`bk64-q8w`) | 6.966 | 7.194 | 125-129 |
| z GEMM N 6144 K 2560 (`bk64-q8w`) | 4.298 | 4.228 | 76-77 |
| state conv + silu `[10240,4096,1]` | 1.903 | 1.728 | 31-34 |

The qkv rows are 4096 x 10240 x 4 B = 168 MB per layer. The conv reads them and writes 168 MB of silu output: 336 MB
in 1.73-1.90 ms, 177-194 GB/s, so the conv pass is bandwidth bound.

The fusion saves the conv pass and nothing else: the GEMM still writes 168 MB, the silu output instead of the raw
rows, and the recurrence reads it. The ceiling is 31-34 ms per 2048 tokens (2.0-2.2% of the 1,520-1,580 ms wall per
2048 at 32k). The edge kernel (reads 6 and writes 3 rows of every 64, about 25 MB per layer) and the epilogue's
shuffles and silu come off that; both are unmeasured. The brief's -25 to -60 ms per 2048: the -60 end counted the
intermediate write, which stays.

### Design

- `kernel_bk64_q8w<true>` (dense-f16.cu): the same K loop as the production GEMM, so the accumulators are the values
  the unfused GEMM stores. A wave holds 64 tokens x 64 channels; lanes l and l+16 hold the even and odd tokens of one
  channel. Each lane takes its partner's values (`__shfl_xor` 16), convolves its own parity from registers, carries
  tokens 13-15 of each 16-token block into the next, and writes silu(conv) for every row whose window is in the span.
  Raw rows are written only for the first and last 3 of each span and the last 3 overall.
- `ssm_conv_edges_f32` (ssm-conv.cu): rows 0-2 of every span from the 3 raw rows before them, or from past for the
  first span (the column list for the replay history), and the cells, after the window is read (a cell may be the
  row past is read from).
- Both use `ggml_cuda_conv4_silu`, the tap order of `ssm_conv_state_f32` from a zero sum, so for finite inputs the
  result is bit-identical to the unfused GEMM + conv (the zero-weight taps of the 8-tap kernel add +0).
- Matcher (fusion.cu): MUL_MAT, then only no-op nodes, then the state-form SSM_CONV over a view of the matmul and its
  SILU; `ggml_can_fuse_subgraph_ext` rejects another reader (an in-pass snapshot reads x). The launcher declines
  unless the unfused matmul would run `kernel_bk64_q8w` (STRATA_DENSE + Q8ACT + DENSE_Q8W, N % 256, no W8A8 slot),
  the conv has 4 taps, one sequence, at most 3 cells and 64+ tokens. Each decline reason logs once
  (`[gdn-inproj-conv] declined: ...`), the first fusion once (`[gdn-inproj-conv] fused ...`).
- Graph order (qwen4exp.cpp): with the flag set, the conv's past, column list and cells are expanded before the
  silu, so the matmul, its reshape, the conv and the silu are adjacent. Same nodes, same math.
- `GGML_HIP_GDN_INPROJ_CONV=2` runs the unfused GEMM and conv into scratch first, then the fused path, and prints
  `[gdn-inproj-conv] compare ...` to stderr: values and bit patterns that differ, for the output and the cells.
  Synchronizes; diagnostic only, skipped while a graph is captured.

Not ported: Gufo's GEMM also produces z (m 16384, z tiles on a second stream); our GGUF keeps `wqkv` and
`wqkv_gate` separate. Ciru's `g4_gdn_fusion` also folds the q/k L2 norm.

### Status

- Built for gfx1151 on lab1x3. No GPU run yet (lubuntu1/3 bench queues, lubuntu2 production).
- Compiler resource report (`-Rpass-analysis=kernel-resource-usage`): `kernel_bk64_q8w<true>` uses 242 VGPRs, no
  scratch, 4 waves/SIMD and 55,296 B LDS, the same as `kernel_bk64_q8w<false>`. The epilogue adds no spills.
- The lane mapping and the edge coverage were checked by a host emulation (every row's window, every raw row the
  edge kernel and the cells read, for n_t 64-4099). Not a GPU result.
- `test-backend-ops -o GDN_INPROJ_CONV`: ub 4096 and 2048 with the replay history, 515 (a partial span), 130, 64,
  both past layouts, aliased and separate cells; two sequences and a 5-token ubatch must decline and still pass. The
  perf set has the ub 4096 case.
- Run script: `scripts/strix-gdn-fuse/run.sh` (staged by `stage.sh`): test-backend-ops off/on/compare, kernel perf,
  node timing at ub 4096 (R26/off/on), pp8k/pp32k/chat_32k over 3 interleaved loads, KL vs Q8 24 x 2048 (off/on/
  compare), and the r24dg depth checks.

# strix-hc-res (2026-12-21, ik/strix-hc-res from ik/strix-prefill bcbd66bfe)

Darwin's hyper-connection residual traffic in prefill. HC read is 207-232 ms/2048 at 32k against Gufo's 179
(strix-mtp NOTES). Nothing here is measured on a GPU yet: `scripts/strix-hc-res.sh` is the gate.

## Alloc deps and PAD_SKIP: the allocator was not at fault

- `test-alloc`: `test_graph_optimize_alloc_dep_small_view` keeps a 16-byte tensor, read later through a RESHAPE,
  allocated to a later node (the MOE_SUM_IN_POST router-weights shape), with and without a reserve first.
  `test_graph_optimize_alloc_dep_pad_source` keeps a PAD's source to the attention. Both pass, and both fail
  without the dep, so the check sees an overlap when there is one.
- `GGML_HIP_QSA_PAD_SKIP` repointed the views from their current `data`. llama reuses a graph without a new
  allocation (every same-shape ubatch, so chunks 2-24 of llama-perplexity's 24 x 2048), and each evaluation moved
  the views again by `source - pad`. That is KL 1.40, and the aborts with the other flags (the pointer leaves the
  buffer). `test-qsa-pad-skip` was red (eval 1 off by `source - pad`). The repoint now comes from `view_offs`
  (735a6c378), green. `test-backend-ops -o QSA_PAD_SKIP` computes the same graph twice on the GPU.
- Still open: MOE_SUM_IN_POST's router weights and gate are overwritten before the post. The same dep shape holds in
  test-alloc, so the cause is elsewhere. It is not found.

## Flags (default off, `[hc-res]`)

| flag | what |
| --- | --- |
| `GGML_HIP_HC_RES_DEFER=1` | prompt graphs (64+ tokens) give the FFN-side combine its own copy of the attention-side one. The fused attention-side kernel stops writing the residual its norm alone reads. The fused FFN-side kernel computes the copy in registers from the layer input. Exact by construction. Saves one 40 KB/token write per layer. |
| `GGML_HIP_HC_RES_BF16=1` (with DEFER) | the fused FFN-side kernel writes the layer residual as BF16 when only fused combines read it (Gufo `bf16_prefill_residual`). Halves the three 40 KB/token residual passes per layer. Changes numerics. |

Brief estimates, not measurements: DEFER about -16 ms/2048 at 32k, BF16 about -44 ms/2048.

## Tests

- CPU (lab1x3): test-alloc, test-qsa-pad-skip, test-backend-ops `-b CPU` for QSA_PAD_SKIP, HC_RES_DEFER,
  HC_RES_BF16.
- GPU, in the run script: `QSA_PAD_SKIP` (small, and darwin's 24/2 heads x 256 at 2048 tokens);
  `HC_RES_DEFER` / `HC_RES_BF16` (two layers of combines at 2560 x 4 streams, 64 and 4096 tokens, the same
  graph computed again); `HC_NORM_INJECT` with DEFER.

## Run

From lab2x1, `scripts/strix-hc-res-stage.sh lubuntu2` copies the lab1x3 build and the script. On the box:
`systemd-run --user --unit hc-res -p LimitMEMLOCK=infinity ~/darwin-fork/strix-hc-res/strix-hc-res.sh <tag>`.
Steps: tbo, kl, speed, nt, texts, depth. The summary goes to `~/darwin-fork/strix-mtp/results/hc-res-<tag>/summary.txt`.
Expected:
- KL off 0.027707 +- 0.000605.
- DEFER and PAD_SKIP give every KL statistic equal to off.
- rel26's llama-perplexity with PAD_SKIP is near 1.40 with graph reuse and near 0.0277 without it.
- D texts for DEFER equal the branch with the flags off.

## strix-qsa-sel: the QSA indexer score and top-k in one pass (ik/strix-qsa-sel, 2026-12-21)

Branch from `ik/strix-prefill` bcbd66bfe. Flag `GGML_HIP_QSA_SEL_FUSED`, default off. Nothing measured on a GPU yet:
the gate is `scripts/strix-qsa-sel/run.sh`.

### What the selection costs today

Node timing at ub 4096, `/build/tmp/strix-prefill-work/nt/ux2.log` (strix-prefill build, rel24-26 env), cumulative
at its last dump: 36 ubatches, 432 QSA layer-ubatches, 147,456 tokens. Per 2048 = total x 2048 / 147,456.

| node | ms/ea | ms per 2048 |
|---|---|---|
| LIGHTNING_INDEXER (WMMA), n_pool 1088 / 4160 / 8256 | 0.51 / 1.79 / 3.52 | 11.2 (all depths) |
| TOP_K `[512,4096]` (LDS radix) | 1.41 (mean over depths) | 8.5 |
| CUSTOM top_k_rows F16 mask / I32 lists | 1.00 / 0.72 | 10.4 |

The score is n_pool x 4096 x 4 B per layer (135 MB at n_pool 8256), written by the indexer and read back by TOP_K.
The fusion can remove TOP_K and that round trip; the indexer's WMMA work and the two list ops stay.

### Design

- `qsa_sel_fused_kernel` (qsa-sel-fused.cu): the WMMA indexer's tile (8 waves x 4 tokens x 4 heads, f16 hi + lo
  queries, f32 keys as hi + lo), with the same operations in the same order, so each score has the unfused bits.
  Instead of storing a score, each wave keeps per token a list of keys `(ordered score << 16) | (0xFFFF - column)`
  above a running threshold. These keys are distinct and sort the way TOP_K chooses (higher score, then lower
  column), so "the k best keys" is exactly TOP_K's set, ties included.
- Keys are scanned newest chunk first, so the threshold rises early. When a list could overflow in the next chunk it
  is cut to its k best by a wave radix select (8-bit digits, early exit when the chosen bin holds exactly the rank)
  and the k-th key becomes the threshold.
- The lists live in the score's own rows (n_pool/2 eight-byte entries per row). The QSA list ops read the score only
  at the picks, so the rest of the row is free.
- A block covers 32 tokens x one of up to 4 key splits (n_kv / 2048, fewer when a split's share of the row is under
  k + one chunk). `qsa_sel_merge_kernel` (one wave per row) selects the k best of the splits' lists, writes TOP_K's
  picks and each pick's score into the row.
- Matcher (fusion.cu): LIGHTNING_INDEXER followed by its TOP_K, and every other reader of the score is a
  `ggml_internal_top_k_rows` of that TOP_K (counted against the graph's use count). The launcher declines unless the
  unfused indexer takes the WMMA route (`GGML_HIP_INDEXER_WMMA`, 4 heads, 64+ tokens, f16/f32 keys) and TOP_K takes
  a route whose set is "above the k-th, then the lowest-column ties" (radix or LDS, not the bitonic sort under 1025
  columns); k <= 512, n_pool <= 65536, and a list must hold k + one chunk. The first ubatch of a prompt (n_pool
  1088) declines on that last rule. `GGML_HIP_QSA_SEL_FUSED=2` logs launches and declines.
- The picks come out in split order, not column order. Nothing downstream reads the order: the list kernels rank the
  picks by column.

### Proof

- Host emulation of the selection (admission, compaction, radix select with the early exit, split merge) against
  TOP_K's rule: 399 randomized rows, 0 differences, including all-tied rows, paired keys, rising scores and rows that
  see fewer than k keys. Not in the tree.
- `test-backend-ops -o QSA_SEL_FUSED`: the graph twice, A as the model builds it and B with a SCALE(1) after the
  indexer that no fusion matches; the output is A - B of the group lists and of the pick sets as membership masks.
  Zero on the CPU by construction, zero on the GPU only if the fused picks are the unfused ones. Keys repeat in
  pairs and every 37th query row is zero, so ties land on the k-th score. `GGML_TEST_QSA_DEPTH=1` adds ub 4096 at
  8k, 32k and 128k depth and a first ubatch, both key types. `GGML_HIP_QSA_SEL_FUSED_BREAK=1` moves one pick per row,
  and the test must then fail.
- `-o QSA_SEL` (perf only): the model's selection subgraph at ub 4096, 8k/32k/128k, for the flag's A/B.

Resource usage on gfx1151 (`-Rpass-analysis=kernel-resource-usage`): scoring kernel 240 VGPRs, 6 waves/SIMD, LDS
35,072 B, 4-6 VGPRs spilled outside the WMMA loop; merge kernel 114 VGPRs, 6 waves/SIMD, LDS 40,960 B. The unfused
WMMA indexer: 208-210 VGPRs, 6 waves/SIMD, LDS 34,816 B. The fused grid has a 32-token tile per block and 1-4 key
splits (128-512 blocks at ub 4096) where the unfused indexer has one block per 32 tokens per 1024 keys (1,152 blocks
at n_pool 8256): fewer, longer blocks, so the tail of the grid costs more. Whether that eats the saving is what the
perf and node-timing steps measure.

### Status

Built for gfx1151 on lab1x3. No GPU run yet: `scripts/strix-qsa-sel/stage.sh` (lab2x1) copies the build and
`run.sh` to a Strix box; `run.sh` runs test-backend-ops (exactness, the failing control, the replaced ops), kernel
perf, node timing at ub 4096, pp8k/pp32k/chat_32k over 3 interleaved loads vs rel26, KL vs Q8 at 24 x 2048 (the flag
cannot fire there: 576 pools at most), the r24dg depth checks (KL on vs off at 16k/32k must be 0, PPL, F texts, both
needles) and greedy texts. The saving is unmeasured.

# Shared-expert fusion race on Strix (ik/strix-shexp-race, 2026-12-21)

Branch `ik/strix-shexp-race` from `ik/strix-prefill` `bcbd66bfe`, worktree `/build/tmp/strix-shexp-race`, gfx1151
build on lab1x3 `~/strix-ports/ik/strix-shexp-race/build-hip`. No GPU run yet: everything below that is not a code
reading is for `scripts/strix-shexp-race.sh` to measure.

## What the strix-mtp NOTES had

- `GGML_HIP_MOE_SHEXP_ADD` (with `LLAMA_QWEN4EXP_SHEXP_FIRST`): -24 ms/2048 router + shared, KL 0.027478-0.027485 run
  to run, texts vary per request. Copying the sum's inputs aside (`=2`) does not change it.
- SHEXP_FIRST alone with GUFO_H16=1: 0.027638, 0.027635, 0.027634, 0.027634. With GUFO_H16=0: 0.027637 twice.
  Without SHEXP_FIRST (production, H16=1): 0.027634 every run.

## Code reading

- The H16 path is bit-identical to the H16=0 path when it works: the paired gate/up rounds its SwiGLU to f16 in
  LDS either way. `pair_kernel<.., false>` widens that half to the F32 GLU and the down's `moe_f16_cvt_q8<false>`
  narrows it back exactly. `kOutH` stores the half. So if H16=0 is repeatable (2 runs so far), every H16=1 run
  above that differs from its 0.027637 read rows that were not the ones its gate/up wrote, or read memory the
  run did not write.
- Within one stream the handoff is ordered. `fusion.cu`'s reader check and the down's dispatch agree (same
  range checks), the down's rows are the gate/up's slot rows (`sdst` = `sact` = `es + t * n_used`), and every
  routed row is written. Nothing found by reading explains run-to-run differences in a single context.
- Found, and fixed here: the stash was one buffer and one key per device (`moe_h16_for(device)`), shared by
  every backend context on that device. Each `llama_context` has its own `ggml_backend` and streams, so a
  second context interleaves with the first. Examples are the MTP draft context in the server, or a second
  thread. When that happens:
  - on the host, one context's gate/up finds the other's key pending (the assert) or takes over its key;
  - on the GPU, its gate/up overwrites rows that the first context's queued down has not read yet;
  - the growth path syncs only the caller's stream, then `cudaFree`s a buffer another stream may still read.
  The server overlaps the target and the MTP draft only through events (`ev_h_nextn_written`/`_read`), so
  whether production hit this is not established.
- Also found: a pending key was checked only at the next H16 gate/up. If a down took another route, it read the
  F32 GLU that was never written. The key then stayed set, and a later down whose GLU landed at the same
  address would read the old rows. Both cases are silent.
- Same per-device pattern, not changed here: `moe_sum_buf`/`moe_sum_buf_aux` (`MOE_SUM_IN_POST`,
  `SHEXP_ADD=2`), `dense_x_slot` (`HC_NORM_XF16`), the `HC_XN_SKIP` slot.

## Commits

- `3f053a2d5` `GGML_CUDA_DET_HASH=<path>`: an order-free hash of every computed node's output per graph. Diff
  two runs to get the first node whose output differs. Eager graphs only (`GGML_CUDA_DISABLE_GRAPHS=1`).
- `77f07e083` `tests/test-moe-h16-det.cpp`: four darwin MoE layers in the SHEXP_FIRST order, run N times, output
  hash compared. `--poison` refills the compute buffers between runs, so a read of unwritten memory changes the
  output. `--contexts 2` puts two backend instances on their own threads.
- `c34c5174e` the fix: one stash per stream (a mutex-guarded registry). The stash is keyed by the GLU tensor and its
  data. Any down that runs while rows are pending and is not their reader aborts, with names, and so does a
  graph that ends with rows pending. `GGML_HIP_MOE_GUFO_H16_SHARED=1` (diagnostic) restores the shared stash
  for the red control. With `GGML_CUDA_DET_HASH` the stash is hashed when written (`h16-stash-written`) and
  again just before the down reads it (`h16-stash-read`). Different hashes for one layer mean the rows were
  overwritten in between.

## Running it

Stage `~/strix-ports/ik/strix-shexp-race/build-hip/bin/{llama-server,llama-perplexity,test-moe-h16-det,*.so*}` from
lab1x3 into `~/darwin-fork/strix-shexp-race/bin` on lubuntu1. The preflight `ldd`s the server and warns when
libggml resolves outside that directory. Then run `scripts/strix-shexp-race.sh <tag>`. It stops darwin-fork and
starts it again on exit, as `gate.sh` does, and writes `~/darwin-fork/strix-mtp/results/shexp-<tag>/summary.txt`.
`OLD_PPL=<pre-fix llama-perplexity>` adds a red control to `det`.

## Red / green (to run, `scripts/strix-shexp-race.sh <tag>` step `unit`)

| case | expected |
| --- | --- |
| `test-moe-h16-det --contexts 2` with `GGML_HIP_MOE_GUFO_H16_SHARED=1` (the old layout) | red: abort or differing hashes |
| `--contexts 2`, `--runs 5`, `--poison` | green |
| `GGML_HIP_MOE_GUFO_H16=0` vs `=1` output hash | identical |

If `--runs 5` or `--poison` is red, or the 5 saved-logit perplexity runs (step `det`) differ, then the race
is in a single context and these fixes do not cover it. In that case step `hash` diffs two
`GGML_CUDA_DET_HASH` runs and names the first node that differs.

## Left

- Run the script on lubuntu1 (KL reference there). MOE_SHEXP_ADD ships only if `det` is bit-identical in 5
  runs and the KL matches the flag-off run within noise.
- The per-device buffers listed above, before `GGML_CUDA_SHEXP_STREAM` (Ciru T3) puts the shared expert on a
  second stream.
- The CUDA build of `det-hash.cu` and the `moe-f16.cu` stub is not compiled here (no builds on lab2x1).
