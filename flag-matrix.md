# DeepSeek V4.1 flag matrix (lab2x1, 2026-12-20/21)

Harness `/build/tmp/ds-batch3-bench`: `mx.py` measures one config, `mx-run.sh`/`mx-run2.sh` run a list,
`mxsum.py` builds this table, `mkpairs.py` the pairwise phase. Raw records: `results.jsonl`.

One server load per config, on 8090. Each shape gets a warm-up run, then two reps at temperature 0.
- Decode: code/prose/ru at 1 stream (tok/s per stream) and 4 streams (aggregate, and per stream).
- Prefill: 36k tokens, no cache, two reps.
- Gates: gate.py (reply sha) and gate2.py (reply sha + first-token top-5).
- Acceptance: DSpark, at 1 stream.

Noise band: the range of every rep of the P baselines (deploy-11, production flags). A cell is bold +/- when the
config's mean leaves that band. Only one clean P ran in the night window, so the band is narrow. Treat single-config
moves under ~5% as unconfirmed.

## Status

The night window ran 01:30-02:22 (30 quiet minutes before every restart). It stopped at the first user request
(02:22, on the trial eas8m server). Production deploy-4 was restored at 02:44. The evening configs (18:02-18:45,
before the operator's no-restart rule) are included. Interrupted runs are not rows.

## Table

| config | code1 | prose1 | ru1 | code4 | prose4 | ru4 | code4 per | prose4 per | ru4 per | pf36k | acc code/prose/ru @1 | gates | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P band** (n=1) | 143-151 | 94-94 | 105-106 | 244-262 | 163-178 | 179-180 | 62-66 | 46-47 | 47-48 | 2758-3108 | | | |
| moe_grouped_off  | 144 | 90**-** | 99**-** | 235**-** | 142**-** | 162**-** | 59**-** | 40**-** | 43**-** | 2915 | 0.92/0.43/0.53 | same | prose1- ru1- code4- prose4- ru4- code4 per- prose4 per- ru4 per- |
| gwc  | 94**-** | 61**-** | 73**-** | 141**-** | 104**-** | 107**-** | 36**-** | 27**-** | 29**-** | 2973 | 0.93/0.43/0.52 | DIFF caf87a5cbc6d | code1- prose1- ru1- code4- prose4- ru4- code4 per- prose4 per- ru4 per- |
| P  | 147 | 94 | 105 | 253 | 170 | 179 | 64 | 46 | 47 | 2933 | 0.92/0.44/0.52 | same |  |
| eas8m  | 147 | 94 | 105 | 260 | 187**+** | 183**+** | 66**+** | 48**+** | 49**+** | 2902 | 0.92/0.43/0.52 | same | prose4+ ru4+ code4 per+ prose4 per+ ru4 per+ |

Notes on the rows:
- moe_grouped_off is deploy-1 (`GGML_CUDA_MOE_GROUPED` unset). Grouped MoE is worth 4-17% at 4 streams.
- gwc is `LLAMA_GRAPH_WIDTH_CACHE=16` + `LLAMA_MOE_CACHE_IF_REQUIRED=1` on deploy-3. It is 35-40% slower: the kept
  draft graphs share the target's compute buffers and reallocate. The gate2 top-5 also moves at the 3rd decimal.
  Not usable.
- eas8m is `LLAMA_EMBD_ALL_SPLIT_EQUAL=8` + `LLAMA_DRAFT_F32_MMVF=1`: draft blocks of two streams per ubatch. Gates
  and top-5 are identical, acceptance unchanged. +10% prose, +2-3% code/ru at 4 streams, 1 stream unchanged.

## Interrupted or crashed

- 2026-12-20 18:33:33 eas: KeyError('timings') (LLAMA_EMBD_ALL_SPLIT_EQUAL=1)
- 2026-12-20 18:48:54 eas8: KeyError('timings') (BIN=/build/tmp/ds-batch3/deploy-4/llama-server;LLAMA_EMBD_ALL_SPLIT_EQUAL=8)
- 2026-12-20 18:57:05 eas8e: before gate2.py (BIN=/build/tmp/ds-batch3/deploy-5/llama-server;LLAMA_EMBD_ALL_SPLIT_EQUAL=8;GGML_CUDA_CUBLAS_EARLY=1)
- 2026-12-20 19:14:29 eas8e: before gate2.py (BIN=/build/tmp/ds-batch3/deploy-5/llama-server;LLAMA_EMBD_ALL_SPLIT_EQUAL=8;GGML_CUDA_CUBLAS_EARLY=1)
- 2026-12-20 19:35:35 eas8e: before gate2.py (BIN=/build/tmp/ds-batch3/deploy-5/llama-server;LLAMA_EMBD_ALL_SPLIT_EQUAL=8;GGML_CUDA_CUBLAS_EARLY=1)
- 2026-12-20 19:52:45 diag_eas8: KeyError('timings') (BIN=/build/tmp/ds-batch3/deploy-6/llama-server;LLAMA_EMBD_ALL_SPLIT_EQUAL=8;GGML_CUDA_LOG_CUBLAS=1)
- 2026-12-20 20:00:47 eas8d: before gate2.py (BIN=/build/tmp/ds-batch3/deploy-7/llama-server;LLAMA_EMBD_ALL_SPLIT_EQUAL=8;LLAMA_DRAFT_CUBLAS_EARLY)
- 2026-12-20 20:12:19 eas8m: before conc (BIN=/build/tmp/ds-batch3/deploy-8/llama-server;LLAMA_EMBD_ALL_SPLIT_EQUAL=8;LLAMA_DRAFT_F32_MMVF=1)

The crashes: `LLAMA_EMBD_ALL_SPLIT_EQUAL` past 3 draft rows reached cuBLAS on CUDA1 for the draft's hc mixes, and
`cublasCreate` failed with the card full (eas, eas8, diag_eas8). Creating handles early for every context
(eas8e) or for the draft (eas8d) left the target's pool short in a 7k prefill. `LLAMA_DRAFT_F32_MMVF` (eas8m) fixes
it: no cuBLAS in the draft. The busy entries were real traffic.

## Not measured yet (next window, priority order)

eas1m d2_fuse eas8_fuse hcpre_exact hcpre_fma skinny64 skinny256 fa_loss10 r3_all d2_nc4 d2_rpb4 d2_rpb8 d2_short8 d2_short4 eas8_inject draft_mmvf inject_batch Pmem mem_bs prof_nsys_base pfvar pfvar_touch pfvar_short Psp sp_a1 sp_a2 sp_a3 sp_a3g sp_a3gc sp_a4 mem_bcr mem_slots group_depth_off pack_all_off fa_ncols_off offload_min_off b4096 tip_ub_off chunk_off share_off input_threads_off prefetch_off no_sliver_off hostprof_off pin_off tip_records_off ub_tail_off prefill_short_off defer_wake_off relocate_off pack_off copy_off copy_prompt adaptive_n_max key_shape no_warmup moe_if_req prof_nodetime prof_nsys_r3 oea topp

## Recommended production set

Nothing new is deployed. The only candidate with clean gates and a gain outside the band is eas8m
(`LLAMA_EMBD_ALL_SPLIT_EQUAL=8`, `LLAMA_DRAFT_F32_MMVF=1`, both on ik/ds-batch3). Its gain is one run against a
one-run band, and the deploy gates need restore-equivalence 14/14 on the GPU build plus post-deploy
`failed to restore` 0. It goes in only after the next window repeats it against two or more baselines.
