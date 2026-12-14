# Where a decode step's time goes as concurrency rises (Darwin 180B NVFP4, card 1)

Measurement only: no code changes, and the one commit is this report.

## The question

At about 115k tokens of conversation depth, one request decodes at about 163 tok/s and four requests
at about 81 tok/s each. One step is one `llama_decode` of every live sequence. What in a step grows
with the number of sequences, what is fixed, and where does the GPU wait for the host?

## Setup

- Card 1 only (`LLAMA_CUDA_DEVICES=1`), a RTX PRO 6000 Blackwell Max-Q (97,887 MiB). `darwin@1` is
  stopped for each measuring window and restarted from a trap on exit; `darwin@0` on card 0 is never
  touched, and nor are `/build/kvcache` or `/data/kvcache`.
- Model `/build/models/Darwin-180B-NVFP4/Darwin-180B-NVFP4-00001-of-00003.gguf`, a `qwen4exp`: 48
  blocks, 12 of them full attention (`full_attention_interval 4`), 24 heads / 2 kv heads, k/v length
  256, 512 experts with 10 used, ffn 640, embd 2560, ctx 262144, QSA indexer 4 heads x 128; plus the
  shared MTP head `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`.
- Server: `~/bin/qwen-next-server` on port 8190, `SPEC_NMAX=2` (MTP on),
  `GGML_CUDA_SCHEDULE=blocking`, `POOL=589824`, `SLOT_CTX=262144`, `SEQ_MAX_HEADROOM=2048`, fresh
  KVDIR under `/build/tmp/decode-profile/` - the environment `/build/tmp/nvfp4-ab/nmax-sweep.sh`
  uses. Two deviations, both load-bearing and explained where they matter: `CACHE_RAM=32768`
  instead of 16384, and a release build alongside the production ASan one.
- Depth: the four 115,220-token histories of the earlier harness (`/build/tmp/nvfp4-ab/depth/hist/`),
  seated once, then decoded with `cache_prompt`, so a window pays only its new tokens.
- Client: `bench.py` (the depth harness's ladder) plus `/metrics` deltas around every window, and
  `bench_depth.py` for the shallower depths.
- Profiler: `nsys` 2026.1.3, `--trace=cuda --cuda-graph-trace=node`, everything under `timeout`.

### Three harness facts that decide whether a window means anything

1. **The production binary cannot be profiled.** `build-asan-14/bin/llama-server` is ASan-linked, and
   CUPTI dlopens `libnvperf_host.so` with `RTLD_DEEPBIND`, which ASan aborts on:
   `You are trying to dlopen a libnvperf_host.so shared library with RTLD_DEEPBIND`. The kernel
   attribution is therefore from a **release build of the same tree** (`build-rel`, Release,
   sm_89+sm_120) - which is also the build the 163/81 numbers came from. Both binaries are measured
   end to end.
2. **Four 115k conversations do not fit on this card.** At 540,672 pool cells the pool refuses the
   fourth: `[pool] a cached conversation coming back: 107254 tokens do not fit and the pool cannot
   grow (540672 cells, 347232 held, 193440 free); it will be prefilled` - a *restore* asks about two
   cells per token where a prefill asks one, and VRAM sits at 95.1 of 95.6 GiB. Every 4-concurrent
   window at 115k re-prefilled one conversation (48-67 s) inside the window, so those rows are the
   capacity case, not throughput. The 4-way scaling is measured at 30k and 250-token depth, where
   four fit.
3. **A window's restore cost is visible in the response.** `prompt_ms` above ~2000 ms means the
   conversation came back from the disk tier; 50,000+ means a re-prefill. The ladders below ran in
   descending order (4,3,2,1) immediately after the seats so that no window had to restore.

## 1. Decode speed, 115k depth

Per-request figures are the server's own (`predicted_per_second`, which excludes prompt/restore
time). `decode` is `batch_decode_seconds_total / n_decode_total`: the time inside `llama_process`,
i.e. draft + verify + the `llama_synchronize`. `outside` is the rest of the step - sampling, batch
build, slot and cache bookkeeping. `period` is the step wall time implied by the per-request rate.

**Production binary (`build-asan-14`), ladder 4,3,2,1, round 1 (round 2 in brackets):**

| conc | per-req tok/s | tokens/step | ms decode | ms outside | step period |
|---|---|---|---|---|---|
| 1 | 118.3 (92.6) | 2.96 (2.97) | 15.4 (18.9) | 9.6 (13.1) | 25.0 (32.0) |
| 2 | 69.1 (56.3) | 5.69 (5.75) | 28.3 (31.0) | 12.9 (20.0) | 41.2 (51.0) |
| 3 | 48.1 (39.9) | 8.38 (8.36) | 37.2 (40.7) | 20.9 (29.2) | 58.0 (69.9) |
| 4 | 44.2 (45.6) | - | - | - | capacity case |

**Release build of the same tree (`build-rel`), same ladder:**

| conc | per-req tok/s | tokens/step | ms decode | ms outside | step period |
|---|---|---|---|---|---|
| 1 | 158.3 (151.0) | 2.96 (2.96) | 13.3 (13.8) | 5.4 (5.8) | 18.7 (19.5) |
| 2 | 96.9 (91.2) | 5.69 (5.75) | 22.7 (23.4) | 6.6 (8.1) | 29.3 (31.5) |
| 3 | 68.7 (70.8) | 8.61 (8.58) | 31.5 (31.4) | 10.2 (9.1) | 41.7 (40.5) |
| 4 | 41.9 (47.1) | - | - | - | capacity case |

Release conc=1 lands on the premise (158/151 against about 163), and the ASan production binary is
1.34x slower per step at conc 1. That whole difference is host: 2.1 ms more inside `decode`, 4.2 ms
more outside it.

## 2. The same ladder at 30k and at 250 tokens (release build)

Per-request tok/s, round 1 (round 2):

| conc | 115k | 30k | 250 tokens |
|---|---|---|---|
| 1 | 158.3 (151.0) | 169.4 (181.1) | 188.3 (190.4) |
| 2 | 96.9 (91.2) | 116.8 (122.8) | 143.2 (112.4) |
| 3 | 68.7 (70.8) | 74.2 (95.2) | 90.8 (108.0) |
| 4 | - | 77.5 (81.3) | 98.6 (98.0) |

With a 250-token context the per-request speed *still* halves from conc 1 to conc 4 (188 -> 98), while
aggregate throughput rises 164 -> 315 tok/s. Depth is worth only 15-28% of the step: at conc 1,
158 vs 188 tok/s; at conc 3, 69 vs 91.

## 3. Kernels inside a decode burst (nsys, release, 115k)

What the weights are, since the attribution below depends on it. Measured from the tensor tables of
the gguf files themselves (offsets, not estimates):

| file | type | kind | bytes |
|---|---|---|---|
| Darwin target, 3 shards | NVFP4 | routed experts (`ffn_{down,gate,up}_exps`) | 67.95 GB |
| Darwin target | Q8_0 | grafted R3 tensors on GPU (`attn_qkv`, `attn_q`, `attn_gate`, `attn_output`, `ssm_out`, `hc_attn_*`, shared ff) | 5.17 GB |
| Darwin target | Q8_0 | `per_layer_token_embd` (offloaded to CPU, row lookups only) | 54.40 GB |
| mtp head | Q8_0 | the whole draft model | 2.77 GB |

The target is **not** NVFP4 throughout: its NVFP4 is exactly the 512 routed experts, of which 10 are
read per token (about 1.33 GB of active expert bytes), while 5.17 GB of Q8_0 R3 tensors is read on
every token. So Q8_0 matmul time is mostly *target* work - the opposite of what an earlier version of
this section claimed, and the draft head is far too small to account for it.

Sync-bracketed decode bursts, GPU time per burst, with the burst time the same trace measures:

| | conc 1 | conc 2 | conc 3 |
|---|---|---|---|
| burst | 19.57 ms | 22.84 ms | 47.35 ms |
| GPU busy | 18.89 ms (97%) | 22.17 ms (97%) | 45.13 ms (95%) |
| attention (flash-attn + indexer + softmax) | 3.29 | 3.86 | 5.50 |
| matmul, NVFP4 weights (routed experts) | 4.77 | 5.72 | 13.46 |
| matmul, Q8_0 weights (target R3 tensors) | 5.35 | 6.21 | 13.95 |
| elementwise (norms, rope, quantize, row moves) | 2.26 | 2.59 | 5.58 |
| MoE expert selection (`mul_mat_vec_q_moe`, topk) | 0.47 | 0.50 | 0.73 |
| copies (incl. the per-step logits DtoH) | small | small | small |
| other | 2.08 | 2.52 | 4.18 |

The GPU is **95-97% busy inside a decode burst**: the step is not GPU-idle while the host works, the
host gap sits *between* bursts. Inside a burst the two matmul classes dominate - the target's Q8_0 R3
tensors (5.17 GB read per token) and the routed experts (about 1.33 GB of active bytes per token,
gathered 10-of-512).

Neither of them is anywhere near the card's bandwidth, which is where the headroom is:

| class | bytes per token | ms at conc 3 | effective GB/s |
|---|---|---|---|
| target Q8_0 R3 tensors | 5.17 GB | 13.95 | 371 |
| NVFP4 routed experts (10 of 512) | 1.33 GB | 13.46 | 99 |

(conc-3 burst, about 3 tokens per sequence; the card's HBM peak is roughly 1800 GB/s). The expert
matmuls are gather-bound at 99 GB/s, and the R3 matvecs at 371 GB/s are latency-bound at 1-3 tokens
per sequence; neither is limited by weight bytes alone, so 4-bit weights help both but are not a 4x
lever.

**The MTP draft is a small term, measured on its own.** The draft context decodes one token at a time,
so it shows up as its own burst type: 657 such bursts in this trace, each **1.76 ms with 0.73 ms of
matmul and 0.01 ms of NVFP4**, i.e. the Q8_0-only small burst. Counting every single-token kernel
(`mul_mat_vec_q<(ggml_type)8, (int)1, ...>` and `flash_attn_ext_f16<..., (int)1, ...>`) gives 34,762
kernels over 0.82 s, **0.6% of all GPU time in the trace**. At one to two draft passes per step that
is 2-3.5 ms of a step: about 15% of the 19.6 ms step at conc 1 and under 10% of the 47 ms step at
conc 3. What MTP actually costs is not the draft pass but the *verify* batch it creates: the target
then decodes 1 + accepted tokens per sequence instead of one, roughly tripling the target's own
per-sequence weight traffic.

Caveat, stated because it bounds what this table can claim: the burst segmentation separates GPU
work by gaps, and at this model's token counts a 512-token prefill microbatch and a 3-token decode
step are not cleanly separable by kernel class (both use the matvec path). The *per-step timings*
above are therefore taken from the server's own counters (section 1), which count `llama_decode`
exactly; the trace is used for the mix, for the GPU-busy fraction within a burst, and for the
draft's own bursts.

## 4. Host-side gaps

- Inside a burst the GPU is 95-97% busy: there is almost no GPU idle *within* a decode.
- Between bursts the GPU waits for the host: from the counters, 5.4 / 6.6 / 10.2 ms per step on the
  release build and 9.6 / 12.9 / 20.9 ms on the production ASan build, at conc 1 / 2 / 3. That is
  29% / 23% / 24% of the step on release and 38% / 31% / 36% on production. It is sampling, batch
  build and the per-sequence bookkeeping around `llama_decode`, all on the main thread, and it grows
  with the number of sequences because each sequence has its own tokens to sample and account for.
- The single `llama_synchronize` per step is inside `decode`, so it is part of the 13-31 ms there,
  not part of this gap.

## What explains the drop from ~163 to ~81 tok/s

Adding a sequence adds about three tokens to the batch (the verify batch plus two drafted tokens per
sequence), and a step's GPU time is close to proportional to the number of tokens in it:

- the step period grows 18.7 -> 29.3 -> 41.7 ms from one to three sequences (release), i.e. 2.2x for
  2.9x the tokens, so aggregate throughput creeps up (90 -> 118 tok/s) while per-request speed falls
  (158 -> 69);
- of the growth, GPU work inside `decode` accounts for 13.3 -> 31.5 ms and the host gap for 5.4 ->
  10.2 ms, so roughly three quarters of the rise is GPU;
- inside that GPU time, per-token weight traffic dominates: attention over each sequence's 115k KV is
  only 3.3-5.5 ms of an 19-47 ms burst, and it grows *sub*-linearly (1.7x for 3x the sequences),
  while the token matmuls grow with the batch (routed experts 4.8 -> 13.5 ms, Q8_0 R3 tensors 5.4 ->
  14.0 ms);
- the depth axis confirms it: at a 250-token context the same halving happens (188 -> 98 tok/s from
  conc 1 to 4), so the drop is not about KV depth at all.

In short: the drop is the cost of the extra tokens each sequence contributes per step, paid as weight
traffic in the target's own matmuls - its Q8_0 R3 tensors and its 10-of-512 routed experts - plus a
host gap that grows with the sequence count. Attention over the deep KV is a minor term, and the MTP
draft's own passes are a few percent (section 3).

## The two changes that would raise per-request speed at 4 concurrent

1. **Raise the arithmetic intensity of the two dominant matmul classes.** They are 27.4 ms of the
   47.35 ms conc-3 burst together, and both run far below the card's bandwidth: the target's Q8_0 R3
   tensors move 371 GB/s effective (5.17 GB per token in 13.95 ms) and the routed experts 99 GB/s
   (1.33 GB of active bytes in 13.46 ms). Evidence: the gguf tensor census in section 3 (666 Q8_0 R3
   tensors, 5.17 GB, against 67.95 GB of NVFP4 experts of which 10/512 are read per token - so the
   experts are a gather problem, and the R3 matvecs at 1-3 tokens are a latency problem, not a bytes
   problem) and the measured effective bandwidth of each class. The concrete directions differ by
   class: for the experts, tokens from more sequences that hit the same expert already share one
   read, so batching helps and gather efficiency is the lever; for the R3 tensors, fewer bytes (the
   NVFP4 path already in the graph) and better occupancy at small token counts.
   Two things this is *not*: it is not the MTP draft (its own passes are 1.76 ms each, 0.6% of GPU
   time - section 3), and it is not attention over the deep KV (3.3-5.5 ms).
2. **Close the host gap between steps.** It is 10.2 ms of a 41.7 ms step at conc 3 on the release
   build (24%) and 20.9 of 58.0 ms on the production ASan binary (36%), and it grows with the number
   of sequences because sampling and bookkeeping are per sequence. Evidence: the `decode` vs
   `outside` split in section 1, measured independently on both binaries; the launcher's own note
   that `--backend-sampling` is worth about +5 tok/s on sampled decode, and the ASan build showing
   that this part of the step is CPU-bound and therefore sensitive to how much host work sits
   between two `llama_decode` calls.

Neither change touches the structural limit found here, which is worth its own item: **four 115k
conversations do not fit on this card**, so at 4 concurrent deep conversations the fourth one is
re-prefilled (107k tokens, 48-67 s) instead of restored. Fixing the restore's cell accounting (two
cells per token) or the pool ceiling would matter more than either change above for that specific
case - but it is a capacity fix, not a speed fix.

## Caveats

- Absolute numbers are one card, one model, one MTP configuration, two rounds per level; the ladder
  moves a few percent between rounds (round 2 in brackets everywhere), and the production binary is
  1.3-1.4x slower than the release build for host-side reasons.
- The kernel attribution comes from a release build (section 3 explains why the ASan binary cannot be
  profiled) and from a trace taken without the level-2 disk tier, which does not change a decode
  step's kernels but does remove the write-through IO from the picture.
- The conc=4 rows at 115k in section 1 are the capacity case; they are reported so the limit is not
  mistaken for a throughput measurement.
- `nsys` adds overhead, so trace burst times are not used as the authoritative step timing.
- The draft head's cost is measured from its own single-token bursts in the trace (1.76 ms each, and
  0.6% of GPU time across all its kernels), not by subtracting one configuration from another; an
  MTP-off A/B would bound it from the other side.

## 5. Is the Q8_0 R3 growth a dispatch artefact? Measured ms vs n per type

The R3 matmuls grow 5.35 -> 13.95 ms from conc 1 to conc 3, while a weight read once per step should be
flat in the token count. Hypothesis: the batch crosses a dispatch threshold. It does, but the ladder is
not the plain MMVQ-to-MMQ one, and the two weight types want opposite sides of it.

### The ladder in this tree (sm_120 = cc 1200, Blackwell)

Plain `MUL_MAT`, in `ggml_cuda_mul_mat` (`ggml/src/ggml-cuda/ggml-cuda.cu:2325`), three gates in order:

| gate | condition | source |
|---|---|---|
| few-row MMQ first | `ggml_cuda_should_use_mmq_few`: type in a tuned list and `ncols` in `[min_ncols, MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS]` = `[min, 24]`, and `ne00 >= 8*QK_K` = 2048 | `mmq-few.cu:1358`, `quantize.cuh:30` |
| MMVQ | `ggml_cuda_should_use_mmvq(type, cc, n)`: `n <= MMVQ_MAX_BATCH_SIZE` = 8 (Q8_0 and NVFP4 both take the default on Blackwell) | `mmvq.cu:343`, `mmvq.cuh:3` |
| MMQ | `ggml_cuda_should_use_mmq`: on NVIDIA with FP16 MMA, `n < MMQ_DP4A_MAX_BATCH_SIZE` = 64 | `mmq.cu:462`, `mmq.cuh:10` |

`min_ncols` for the few-row path is per type (`mmq-few.cu`, tuned on an RTX 5090): Q8_0 = 5; NVFP4 is
not in the list, so it never takes it. So at k >= 2048:

- **Q8_0: MMVQ for n = 1..4, few-row MMQ for n = 5..24, MMQ from n = 25.**
- **NVFP4: MMVQ for n = 1..8, MMQ from n = 9.**

`MUL_MAT_ID` has its own thresholds: MMVQ to `get_mmvq_mmid_max_batch` (8 for both types), then the
few-row path from 9 (`ids` sets `min_ncols = mmid_max + 1`), then MMQ.

### Measured, at the real R3 shapes, on card 1 with `darwin@1` still serving

A 40-line bench (`bench_mm.cpp`, ggml C API, CUDA backend on card 1, 50 iterations per point, median of
5 runs, weight read once per call). ms per call and effective GB/s if the weight is read once:

| shape (k x n) | type | n=1 | n=3 | n=5 | n=8 | n=9 | n=12 | n=16 |
|---|---|---|---|---|---|---|---|---|
| attn_qkv 2560 x 10240 | Q8_0 | 0.014 | 0.014 | 0.017 | 0.018 | **0.023** | 0.023 | 0.023 |
| | NVFP4 | 0.013 | 0.016 | 0.018 | 0.023 | **0.018** | 0.018 | 0.018 |
| attn_gate 2560 x 6144 | Q8_0 | 0.011 | 0.012 | 0.014 | 0.014 | **0.017** | 0.018 | 0.017 |
| | NVFP4 | 0.011 | 0.013 | 0.015 | 0.018 | **0.016** | 0.016 | 0.017 |
| ssm_out 6144 x 2560 | Q8_0 | 0.011 | 0.012 | 0.012 | 0.012 | **0.014** | 0.014 | 0.014 |
| | NVFP4 | 0.011 | 0.013 | 0.014 | 0.018 | 0.019 | 0.019 | 0.019 |
| shexp_gate 2560 x 640 | Q8_0 | 0.009 | 0.009 | 0.010 | 0.009 | 0.009 | 0.009 | 0.009 |
| | NVFP4 | 0.009 | 0.009 | 0.010 | 0.011 | 0.014 | 0.014 | 0.014 |

Effective GB/s for attn_qkv Q8_0: 1990 at n=1, 1579 at n=8, **1213 at n=9**, flat thereafter - the step
costs 64% on the largest R3 shape and then nothing more up to n=16. NVFP4 at the same shape does the
opposite: MMVQ degrades monotonically to 641 GB/s at n=8 and the switch to MMQ at n=9 *improves* it to
829 GB/s. The Q8_0 few-row path (n = 5..8) sits between the two, which is why the Q8_0 curve looks like
two steps rather than one.

`MUL_MAT_ID` on the expert shape (512 experts, k=2560, n=640, 10 per token) has no such cliff - it is
gather-bound and grows with the number of distinct experts touched:

| type | n=1 | n=3 | n=5 | n=8 | n=9 | n=12 | n=16 |
|---|---|---|---|---|---|---|---|
| Q8_0 | 0.012 | 0.016 | 0.021 | 0.059 | 0.114 | 0.150 | 0.198 |
| NVFP4 | 0.012 | 0.014 | 0.019 | 0.027 | 0.039 | 0.043 | 0.089 |

Ten new experts per token means ten more expert weight slabs per token, so this term is linear in the
batch by construction - batching only helps where two tokens hit the same expert.

### Where a step lands

A step carries about 2.96 tokens per sequence (section 1), so with n_max 2:

| conc | tokens per step | Q8_0 R3 path | NVFP4 expert path |
|---|---|---|---|
| 1 | 3 | MMVQ | MMVQ |
| 2 | 6 | few-row MMQ | MMVQ |
| 3 | 9 | **MMQ (the cliff)** | **MMQ** |
| 4 | 12 | MMQ | MMQ |

Three sequences land exactly on the boundary: 3 x (1 + 2 drafted) = 9, one token past MMVQ. That is
where the Q8_0 R3 bucket's step comes from. It is a real defect but a bounded one: per layer the
artefact is about (0.023-0.014) + (0.017-0.011) + (0.014-0.011) = 0.018 ms, times 36 layers is
**about 0.65 ms of a 47 ms conc-3 burst**, roughly 1.5%. The rest of the bucket's growth is the expert
gather (above) and the per-token LM head (`output.weight`, Q8_0, 2560 x 248320, 0.68 GB read per output
token), not the threshold.

So the ordering of the two changes in the section above stands, with one correction of scale: raising
the few-row/MMVQ ceiling so that 9-12 columns stay off plain MMQ would recover ~0.65 ms per step, which
is worth having because it is a one-line change, but it is an order of magnitude smaller than the
per-token weight traffic it is often mistaken for.

## 6. The two buckets, kernel by kernel

Section 3 buckets a conc-1 burst into six groups. Two of them are the targets of kernel work: attention
(3.29 ms) and the GDN layers. Splitting them per kernel answers what is actually there to win.

**Provenance**: the existing `winprof2` trace (card 1, release build, `darwin@1`, 115k depth), window
`[164.096e9, 166.98e9]` ns trace-relative, which `winprof2.json` maps to the conc-1 round: 75 decode
steps, `cache_n` 115207, acceptance 0.808, 2.92 tokens per step. Sum of `CUPTI_ACTIVITY_KIND_KERNEL`
durations is **17.32 ms of GPU kernel time per step**, against the 18.89 ms GPU-busy burst of section 3 -
the difference is inter-kernel gaps and memops, neither of which is in the table.

| bucket | ms/step | share | launches/step |
|---|---|---|---|
| QSA mask round-trip | 1.626 | 9.4% | 23 |
| QSA select (indexer + top-k) | 0.606 | 3.5% | 149 |
| QSA kpool gather | 0.445 | 2.6% | 24 |
| attention math (sparse + MTP head + rope) | 0.879 | 5.1% | 84 |
| GDN (recurrence + prework) | 0.641 | 3.7% | 350 |
| norms | 0.579 | 3.3% | 231 |
| MoE (experts, select, reduce) | 2.762 | 15.9% | 195 |
| Q8_0 gemv (R3, ssm_out, LM head) | ~6.0 | ~35% | 770 |
| other state and elementwise | ~3.8 | ~22% | 1200 |

The first three rows are the QSA part of the section-3 attention bucket; add the rope and the MTP head's
dense attention over 115k and it is the 3.29 ms.

### The mask round-trip is the largest single item

| kernel | ms/step | launches/step | avg us |
|---|---|---|---|
| `flash_attn_mask_to_sparse_indices<1,false>` | 1.3154 | 11.7 | 111.98 |
| `top_k_mask_kernel<__half>` | 0.2305 | 11.9 | 19.36 |
| `top_k_radix_select<256,8>` (+ histogram, gather, init) | 0.4062 | 55.2 | 5.42 |
| `lightning_indexer_kernel_vec<8,64,128,4,0>` | 0.1951 | 11.7 | 16.61 |
| `flash_attn_ext_f16<256,256,1,8,...,sparse>` | 0.1995 | 11.7 | 16.99 |
| `k_get_rows_float<__half,float>` (kpool gather) | 0.4452 | 23.8 | 18.69 |

12 QSA layers, 3 queries per step. The graph builds the visible set as a **dense f16 row** (`fill(-inf)`
+ `top_k_mask` writing `n_sel` cells, 0.23 ms), and the attention kernel then **reads all 115207 columns
of that row back** to recover the `n_sel` cells the selection already named (1.32 ms). The ids exist before
the mask is built - `ggml_top_k` returns them at `qwen4exp.cpp:923` - and the mask base row is all zeros
(`keep`, `:934`), so it carries nothing the ids do not.

The scan is not just redundant, it is stranded: its grid is `(3,1,1)` blocks of 256 threads on 76 SMs,
each walking 115207 columns in 57 chunks of 2048 with two `__syncthreads` per chunk. 230 KB in 112 us is
2.1 GB/s from one block, with the rest of the card idle.

So **1.546 ms of a 17.32 ms step (8.9%) is the trip from ids to dense mask and back**, and the attention
math itself is only 0.20 ms. That puts SUSHI-SPEED item 4 at the top of its 0.5-1 ms estimate.

The fix is in the backend, not the graph: at the FA node, when the mask is a `TOP_K_MASK` node and the
tile is one query wide (`ncols1 == 1`), build the index list from that node's own `top_k` / `score` /
`blocks` / `extra` instead of scanning its row. The candidates, the visibility test and the ascending
order are the same, so the list is identical to the scan's; only the number of bytes touched changes
(`n_sel` ids instead of 230 KB of mask). `GGML_CUDA_QSA_SPARSE_IDS=1` enables it; off by default until
it is measured end to end.

What is in the tree (branch `pk/basalt-qsa-ids`):

- The list comes from `flash_attn_top_k_to_sparse_indices` (`ggml/src/ggml-cuda/fattn.cu`): one block per
  query, every cell of a live pick and every extra cell into shared memory, a bitonic sort, then one
  thread drops the repeats, so each selected column is written once, ascending, capped at `n_kv_max` and
  padded with -1 exactly as the scan does. The predicate is the mask kernel's, line for line.
- It is only taken when the base row the selection starts from is a `FILL` of 0: a cell that row hides is
  absent from the scan's list yet still a pick, so any other base row needs the scan.
- The attention then reads no mask bytes at all. A listed cell adds the base row's value, 0.0, so the
  sparse mask load writes a zero for a listed cell instead of reading one, and -inf for a padded entry
  (`fattn-mma-f16.cuh`). The output is bit-identical: the same list, the same adds, the same zeros.
- With the tree's own graph, `qwen4exp.cpp` marks a decode ubatch's selection `GGML_TENSOR_FLAG_IDS_ONLY`
  (one query per list: `sel->ne[1] <= 4`), and the backend then skips the mask write entirely
  (`top_k_mask_kernel`, 0.23 ms/step). Any dispatch that does not build its list from the ids writes the
  rows back before it reads them (`ggml_cuda_flash_attn_ext`), so a marked mask can never be read unwritten.
- `GGML_CUDA_QSA_SPARSE_IDS_DEBUG=1` builds both lists for every dispatch that takes the ids and compares
  them element by element, printing `IDENTICAL` or the first mismatch, like `GGML_CUDA_SPARSE_SCAN_DEBUG`.
  The sweep of shapes it is run over is `test_flash_attn_ext_top_k` in `tests/test-backend-ops.cpp`.

The step-saving is owed a measurement on a card-1 window: card 2 cannot run darwin, and the scan's cost
is latency rather than bandwidth, so only the share of the step transfers to sm_120.

### The GDN bucket

| kernel | ms/step | launches/step | avg us |
|---|---|---|---|
| `gated_delta_net_cuda<128,0,0,1,4>` | 0.2446 | 35.7 | 6.85 |
| `unary_op_kernel<&op_sigmoid>` (beta, and the MoE gates) | 0.1005 | 87.2 | 1.15 |
| `scale_unary_kernel<&op_silu>` (MoE `{SCALE, UNARY}`, not the conv) | 0.0906 | 103.9 | 0.87 |
| `unary_gated_op_kernel<&op_sigmoid>` (MoE shared gate) | 0.0760 | 50.5 | 1.50 |
| `ssm_conv_f32<apply_silu=1,128,4>` (conv + silu in one launch) | 0.0704 | 35.7 | 1.97 |
| `unary_op_kernel<&op_softplus>` (alpha + `ssm_dt`) | 0.0558 | 35.2 | 1.58 |
| `rms_norm_f32<float,32,1,1,0,0,1,float>` | 0.1507 | 71.4 | 2.11 |

36 GDN layers per step (48 blocks, `full_attention_interval=4`). The recurrence is 35.7 launches/step,
and everything at 35.7 or a multiple of it is GDN prework: the two q/k normalisations at 71.4 = 2 x 35.7,
the conv (whose silu is inside it), the beta sigmoid, the alpha softplus. Note that **`l2_norm_f32`
appears nowhere in the trace** - the q/k norms run on `rms_norm_f32` with a flag, so the `l2_norm` kernel in the SUSHI-SPEED
map is not what this tree dispatches.

The GDN prework a fused kernel can absorb is about **0.08-0.10 ms/step**, not 0.35-0.45: the conv+silu
pair and both q/k norm+scale pairs are already single launches, and `scale_unary_kernel<&op_silu>` is the
MoE `{SCALE, UNARY}` fusion (~2.9 launches per layer, grid `n_embd`) rather than the conv's silu. What is
left is the alpha gate: `{UNARY, MUL}` matches only when `ssm_a` has the same shape as the softplus, so
the gate is one launch at n_t=1 and three at the spec-verify widths (n_t 2-5). `GGML_CUDA_GDN_FUSE=1`
accepts the broadcast row and fuses `add -> softplus -> mul` into one launch - 72 -> 24 launches/step and
80.4 -> 27.3 us/step across 24 GDN layers on card 2. The `k_bin_bcast<op_add/op_mul>` rows
(0.39 ms/step) are shared with other nodes and are not attributable to GDN from this trace.

### Why these numbers come from card 1, and what card 2 can and cannot tell you

Step 0 asked for a fresh trace on card 2. The box is not symmetric: cards 0 and 1 are RTX PRO 6000
Blackwell (cc 12.0, 97249 MiB each) and card 2 is a GeForce RTX 4080 SUPER (cc 8.9, 15945 MiB). darwin's
GPU census is about 73 GB (67.95 GB NVFP4 experts + 5.17 GB Q8_0 R3), so card 2 cannot run it at all -
`darwin@1` holds 95.3 GB of card 1 and `darwin@0` 93.0 GB of card 0.

Card 2 is therefore *not* the same class as card 1: different architecture, different memory bandwidth,
and the sparse-attention decision itself is `cc`-dependent. What card 2 is good for is correctness
(`test-backend-ops`) and a relative A/B of a kernel whose cost is latency rather than bandwidth - which
the mask scan is: 230 KB in 112 us is 2.1 GB/s from one block on a card that can stream an order of
magnitude more, and it is one block per query on 76 SMs. The share of the step the round-trip occupies
transfers; the absolute microseconds do not. No card-1 window is on offer, so the absolutes are read off
the existing card-1 trace, the A/B is measured on card 2 at darwin's shapes, and the end-to-end number
comes from the deploy-time A/B on darwin@1 (flag off vs flag on), which the operator runs.

### What the split scan recovered, and why it is less than the round-trip is worth

`e0ca81da4` splits each row's columns across blocks instead of scanning all of them from one block, and
produces the same list: the per-chunk counts are prefixed to give a block's write offset, which is the
value `row_count` held at that point in the original loop. `GGML_CUDA_SPARSE_SCAN_DEBUG=1` compares the
two element by element and reports `IDENTICAL` at n_kv 8192 (n_kv_max 259 and 5, one and three queries)
and 16384 (n_kv_max 391, with a base mask that hides cells of its own), for 2, 4, 16 and 64 chunks — and at
the padded pool width n_kv 115200 (n_kv_max 259, one and three queries) for 15 chunks of 8192 columns and
**57 chunks of 2048**, which is the granularity darwin's depth would run at.

Measured on card 2 with nsys, aggregated over those cases (4 launches per arm; the chunk count is capped
by the width, 4 at 8192 and 8 at 16384, however large the request):

| arm | kernel | avg |
|---|---|---|
| off | `flash_attn_mask_to_sparse_indices<1,false>` | 3880 ns |
| 16 chunks | `..._emit_chunks` + `..._count_chunks` | 1880 + 1464 = 3344 ns |
| 64 chunks | `..._emit_chunks` + `..._count_chunks` | 1896 + 1480 = 3376 ns |

**About -14%, not -80%.** Reading the mask twice costs back most of what the extra blocks buy at these
widths; the spread does collapse (stddev 1088 ns to 55 ns). Scaled onto the card-1 row above - 111.98 us
per launch, 11.7 launches per step - that is **roughly -0.18 ms per decode step of the 1.3154 ms the scan
costs**, not the 0.5-1 ms SUSHI-SPEED attributed to removing the round-trip. The headroom at darwin's
width is real (57 chunks of 2048 columns instead of one block) and unproven: the chunk cap is what makes
8192 a poor proxy for 115207, and no measurement here shows the two-pass cost amortising.

One reason a card-2 measurement at the full depth is hard to get, worth recording because it is not a
performance fact: the sparse gather is only considered when `K->ne[1] % FATTN_KQ_STRIDE == 0`
(`FATTN_KQ_STRIDE` is 256, and `can_use_vector_kernel` in `fattn.cu` gates the whole branch, which also
needs `gqa_ratio > 4` and the `shall_use_sparse` conditions at `fattn.cu:506-509`). 115207 is 7 past a
multiple of 256, so a K that wide never reaches the sparse path on any card; darwin's cache sits in a
padded pool, and the test cases use the padded width 115200 for that reason.

