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
