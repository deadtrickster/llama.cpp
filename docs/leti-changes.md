# leti changes

The fork's change history with commits and measurements, kept as written when each change landed.

## GLM-5.3-Flash serving changes (glm-all era)

This branch carries the GLM-5.3-Flash (`glm5next`) port plus the serving changes below.
Hardware is described only as "2 cards" (the two main GPUs), "3 cards" (plus a small third GPU over a slow link) and "CPU" (expert weights in host RAM).
Commit hashes are listed so any row can be bisected; each reason is one sentence about the mechanism.

| area | commits | why | effect |
|---|---|---|---|
| prompt-cache restore actually restores | `f86781985` `f7105d5d1` `1a5cc9b73` | disk restore dropped checkpoints so hybrid models re-prefilled everything; a failed save wiped the slot; `-1` meant a tighter limit | a restore costs the tail after the last checkpoint, not the prompt |
| KV state buffers | `362322b03` `c8af5f217` | pinned, pooled state buffers let the driver DMA directly; checkpoints are immutable, so share them copy-on-write | slot swaps at DMA speed, no duplicate checkpoint memory |
| cache save/load decisions | `e969bbcc9` `78bde7e63` `185f33458` `3e14258c5` | one `f_keep` boolean gated save and load and picked by list order; save on loss, always consult, longest prefix wins | similar conversations no longer destroy each other's tails |
| disk tier: durable, self-describing spill files | `28b747fe8` `b2393a9b9` `7bed071c3` `2b998a669` | files named by model key and token hash carry a header, so a restart or another process can index them | the cache survives a restart |
| disk tier: nothing lost on the way down | `f6e221927` `1597db29c` `427180c74` `3b7236a7d` `3c8b5b37a` | destructors, sleeps and router kills each lost the cache; spill explicitly, save live slots first, size the stop timeout | eviction, sleep and shutdown keep every conversation |
| disk tier: write-through mirror and reaping | `5547557c3` `e1046ea07` `c7834ad8d` `332ecdfd8` `5c3f2b860` `ccdb386d8` `bf91ea247` `1804d5374` | a timed write-through mirror survives a hard kill; superseded snapshots reap first; sleep only under RAM pressure (`1804d5374` untested draft) | a crash loses seconds, the disk holds one snapshot per conversation |
| speculative decoding around images | `04eccf41e` `13e4408f4` `7504bd2ef` `8dab9d5fb` `eb2165791` `99ac96151` `4ae930d8b` | the draft cannot consume an embedding batch and fell behind the target: HTTP 500 or silent acceptance collapse; resync it | image turns answer; acceptance recovers after the image |
| cache reuse with a projector loaded | `083c04652` `e8169aeb1` `4bb229414` `83d0527c6` | reuse was gated on "projector present" instead of "prompt has media", so text turns on a vision server never reused | text turns reuse; media prompts keep exact-prefix matching |
| decode preemption | `1b0d23781` `1ac1b607e` `7571942dc` `7bc92d229` `20ad100d4` `4a9d9a1b9` `55e6b39bf` `23abf9f04` | run-to-completion let one deep reasoning turn hold a seat for minutes; slots suspend at a quantum and resume | a cheap turn no longer waits behind a long one |
| one elastic KV pool | `5a29b50f9` `052b09c8f` `76691521c` `f62ac65c6` `1f613518e` `e0dd42e00` `a6696fffd` `a23b7f524` `86894272d` `076a53244` `981be4145` `906f84951` `f52da8fc4` `c78a7f531` | cells, sequence ids and seats drew on one memory but cells were fixed; the pool now resizes, seats follow residency | no pre-sizing; whatever fits is resident and batched |
| pool under pressure | `fb106a81a` `fcef1d130` `1397b97d8` `978b4c46e` `a62668208` | a full pool purged conversations unsaved and failed every slot; now one spills, shrinks keep restore room, restores ask first | pressure degrades one conversation instead of losing several |
| memory fit | `257de77d2` `042ea80ea` `ad616d9e4` `0f81548c1` `d936f654c` `783128be7` | user placement made the fitter refuse, the recurrent cache allocated under `no_alloc`, test models could not exercise placement | the fitter sizes the context around whatever the user pinned |
| recurrent state is not a function of position | `ae86607ed` `0a78ba758` `666038904` `31737f195` `675068409` | shifting cells left SSM state stale; invalidate by content instead, checkpoint on a schedule, thin exponentially away from the tip | correct reuse on hybrid models; checkpoints stop dominating the cache |
| streaming and metrics | `ffec7c4fb` `bdb23b440` | a token ending in a partial UTF-8 character emitted no frame; throughput gauges read 0 until a generation ended | every token reaches the client; live rates while generating |
| experts of three MoE layers moved from CPU to the third card | (config) | only activations cross the slow link; the CPU was the bottleneck, not the two cards | decode 45.3 → 72.1 t/s |
| reuse the decode graph | `bf374b4b2` | the pooled-indexer input never answered `can_reuse`, so every step rebuilt, re-allocated and re-captured the graph | 72.1 → 76.7 t/s |
| kernels: split-K, concat, batched gate fusion, hc-coefficient fusion | `950de14d1` `fd7a9c0f1` `b90dc6e66` `bd8ec7021` `655ab8cc0` | a 16384→24 projection ran 12 blocks; a concat idled 250/256 threads; shared expert never fused; four launches per 12 floats | 76.7 → 78.0 → 83.8 t/s (split-K last) |
| memoize the pooled-indexer scan | `5b8f3d874` | the cell→pool scan rescanned the whole pool extent every step (7% of the thread); memoized on a cells generation counter | host work per step no longer grows with pool occupancy |
| checkpoints where conversations actually branch | `50dc7e8c1` `ce4938254` `69c5e707d` | thinning left holes wider than a re-prefill; a restore landing above the branch point re-prefilled the whole tail; MTP entries refused a draft-less server | a branch re-prefills its own tail, not the shared preamble |
| three conversations on one pool | `9b3adc72c` `8cd0a4508` `f72e89d7e` `050163efa` `48ad98b2a` | under pressure a lone generation got a 500 and slot files, split draft groups, recurrent shrinks and newcomers lost state | pressure suspends and restores, never answers 500 |
| a cached conversation comes back beside a running one | `364a6eccb` `f5a82a91e` `5e8cf9f05` | a restore prefilled 115k tokens instead of suspending as the batch did; a resume's id was shrunk away, server aborted | restore in seconds instead of prefill in minutes, no crash on resume |
| a second model: Qwen3.8-Flash-Next (`qwen4exp`) | `a213bfcc4` | the indexer cache did not follow the elastic pool, so the model asserted at load | loads and serves on the same server build |
| pin the lazy-read table | `be988ee34` | 22 rows of a 54 GB host table were disk reads mid-step; the uploaded GPU weights held the page cache | warm decode 103 → 114 t/s (2 cards, Qwen) |
| the draft context re-captured its CUDA graph every step | `8178a5594` `ac5348ebd` | catch-up and draft graphs shared one cache key; pipelined input copies alternated its first node's address | 2 captures per step gone; mean step 17.4 ms baseline |
| hyper-connection glue fusions | `295905d9f` `ab99e3bf6` `0d4d9e699` | scale→unary→scale, repeat→mul→add and the stream mean were 14 launches per layer on a few kilobytes | 4584 → 3654 launches, 17.40 → 16.52 ms/step |
| pipelined CUDA graph launch | `13bae0325` `eeecf9452` | `cudaGraphLaunch` costs the host 0.13 µs per node while the device waits; launch the split in norm-aligned chunks | 16.47 → 15.95 ms/step; GLM idle decode 83.8 → 85.9 t/s |
| quantize activations once per graph | `8dd776b5f` `a23f63d5d` | the same block input was quantized to q8_1 for each mat-vec that read it; one buffer per tensor per compute, in its own pool | Qwen −118 launches/step, device busy −0.26 ms; bit-identical |
| batched top-k for the sparse indexer | `e56af5620` | one CUB top-k per row was 120k launches per 5k-token prefill; the multi-row radix select with a deterministic gather (the atomic one gave different continuations per run) | GLM 33k prefill 705 → 848 t/s |
| a fusion that was not bit-exact | `1db055c23` | `-use_fast_math` rounds a fused `a * sigmoid(b)` differently from the two kernels on GLM; reverted for 0.04 ms | greedy output identical again |

Decode figures: 33k-token prompt, 200 generated tokens, n=6, idle server, 3 cards; they are this box's numbers, the mechanisms are not.
Qwen figures: 2 cards, MTP draft with 2 drafted tokens (the launcher default; 5 measured 92.8 t/s against 104 at 2 or 3), backend sampling, `--load-mode mmap+mlock`;
"mean step" is the nsys-measured wall time of one verify+draft cycle, which does not depend on what was sampled. Qwen end to end: warm decode 92.8 → 116–120 t/s, 4.65 → 3.9 s/turn.
Every kernel change is checked against the CPU reference in `test-backend-ops` (new MUL_MAT, CONCAT, AFFINE_SIGMOID and MUL_MAT_VEC_FUSION cases).
With split-K disabled (`GGML_CUDA_DISABLE_MMVQ_SPLIT_K=1`) temperature-0 output on the reference prompt is byte-identical through every commit;
split-K changes the summation order, so it is judged on the distribution:

| wikitext-2 test, 4096-token chunks, 8-token ubatches (the mat-vec path) | PPL |
|---|---|
| split-K on, 10 chunks | 2.9700 ± 0.0396 |
| split-K off, 10 chunks | 2.9657 ± 0.0394 |
| paired per-chunk ΔNLL, 10 chunks | +0.0014 ± 0.0031 nats/token (t = 1.49) |
| split-K on, 50 chunks | 3.2292 ± 0.0196 |
| split-K off, 50 chunks | 3.2291 ± 0.0196 |
| paired per-chunk ΔNLL, 50 chunks | +0.00003 ± 0.00061 nats/token (t = 0.05; 23 chunks up, 27 down) |

For scale, the same first-token measurement puts the CPU→third-card expert move at a larger perturbation (max Δlogprob 0.44 over the top-50) than split-K (0.33).

The batched top-k changes the order the selected keys are summed in, so it is judged the same way, prefill-shaped (`-ub 512`, the indexer's 512-row case):

| wikitext-2 test, 4096-token chunks, 512-token ubatches | PPL |
|---|---|
| radix top-k, 50 chunks | 3.2347 ± 0.0197 |
| per-row CUB top-k, 50 chunks | 3.2345 ± 0.0197 |
| paired per-chunk ΔNLL, 50 chunks | +0.00006 ± 0.00010 nats/token (t = 0.63; 34 chunks up, 10 down) |

### Before and after, all three models

Same benches throughout: "idle" is a 33k-token prompt on an idle server (prefill and decode), "warm" is four ~35k-token turns of a live conversation, "short" is a 300-token sampled chat answer. "Before" is the launcher default of the morning of the Qwen work (GLM: the row above it); "after" is the pushed build with the launcher defaults it left (n_max 2, CPU sampling, `--load-mode mmap+mlock` for the lazy table).

| model | prefill t/s | idle decode t/s | warm decode t/s / s per turn | short sampled t/s |
|---|---|---|---|---|
| GLM-5.3-Flash, 3 cards | 703 → 848 | 83.8 → 86.8 | (turn-to-turn noise ±15 on this model) | — |
| Qwen3.8-Flash-Next, 2 cards | 1411 → 2243 | ~105 → 129 | 92.8 / 4.65 → 114 / 3.78 | ~80 → 111–118 |
| Qwen3.8-27B dense, 2 cards | 3044 → 3167 | 81.3 → 86.0 | 77.2 / 5.16 → 99 / 4.32 | 57 → 76–88 |

Backend sampling (`--backend-sampling`) is off in the launchers: it buys ~5 t/s of sampled decode and costs 17–25% of prefill on both Qwen models (a sampler graph rides along with every prompt microbatch: Flash 2243 → 1863, dense 3167 → 2364).


## RAM-first prompt cache (ik/cache-ram-first)

| area | commits | why | effect |
|---|---|---|---|
| RAM tier is the home, disk is power-loss insurance | `638b04752` (revised on the branch) | the idle clock wrote every conversation idle 60 s and let its RAM go, so production held 0 of 45 entries in a 64 GiB budget and every return read NVMe | `--cache-ram-first`: entries stay resident beside their record; a slow periodic checkpointer per class (interactive 600 s, batch 3600 s); one LRU with batch evicted first and written, never dropped by default; the budget shrinks while the host is under 20 GiB available |
| durable record order | `638b04752` | a record was renamed before its data was synced and the directory was never synced, so a power loss could leave a name over a partial file | tmp, `fdatasync`, rename, directory `fsync`; records written `O_DIRECT` |

CPU workload (`tools/server/bench/ram_first_wear.py`, DeepSeek V4.1 test model, 8 conversations of which 3 batch, 8 rounds, idle clock 2 s, interval 20 s), today -> RAM-first:

| RAM tier | written before stop | records | returns from disk / RAM (of 56) |
|---|---|---|---|
| 1024 MiB (no eviction) | 4.99 -> 0.91 MiB | 54 -> 5 | 47 / 9 -> 0 / 56 |
| 64 MiB (evicting) | 5.42 -> 4.40 MiB | 57 -> 39 | 50 / 6 -> 33 / 23 |

With `--cache-batch-drop` at 64 MiB the tier wrote 0.91 MiB, and 13 batch returns re-prefilled instead of restoring.


## 2026-12-24 merge: night window fixes and default-off ports

Merged into leti on 2026-12-24 after the night test window. The first six rows ran in production that night: DeepSeek V4.1 on lab2x1 from build `ik/window-1224-ds-b` 7727325f5, the halos (darwin on gfx1151) from `ik/halo-h1-1224` plus its scratch fix. The rest are off unless an environment variable or flag turns them on, apart from the two RDNA3.5 kernels, which are always on. Measurements are from that window; "1 stream" and "4 streams" are concurrent generations on one server, tok/s is per server unless marked per stream.

| area | commits | why | effect |
|---|---|---|---|
| DeepSeek V4.1 stale window mask | `805bc2018` | `gather_mask_of` cached the window mask with the selected compressed rows and was cleared only when the ubatch was sliced, so layers after the last KV source read a stale mask (port of ggml-org/llama.cpp#34914) | test model, last ubatch of 16 tokens: NMSE 1.2e-3 without the fix, 5.2e-6 with it (`test-llama-context --test skipped_rows`); production weights: logits identical with and without on the probe prompts |
| DeepSeek V4.1 gather path for verify steps | `233a1159a` | a speculative verify with several seats (n_stream x (1 + draft) rows) took the dense path over all compressed rows; select the top-k rows per stream instead (upstream 8efcf7269). `LLAMA_DSV4_GATHER_ROWS` caps rows per stream, default 32, 0 is the old condition | 4 decoding seats at 120k-400k: 54.4-65.8 -> 105.7-131.0 tok/s, verify step p50 129.6 -> 79.3 ms, GPU power 233-278 -> 154-188 W; 1 stream unchanged (it already gathered); needles at 111k, 219k, 480k pass |
| RAM-first prompt cache | `638b04752` `9f3ca30cd` `8c978fa3e` `a46ba570f` | see the RAM-first section above; `--cache-ram-first`, off by default | DeepSeek production since 04:19 with a 100 GiB RAM tier: returns of 20k-token conversations restored in 57-88 ms against ~7.1 s cold, 0 failed restores; not on the halos (about 20 GB available beside GTT, under the 20 GiB min-free default the budget would be zero) |
| stop inside an accepted draft | `ed0619cb1` | accepted draft tokens entered the slot cache before `process_token`, so a stop at one of them left the stop token and the tokens after it in the cache; remove them and trim memory once at the final position | in both production builds; no regression in draft acceptance (DeepSeek 252/345 after deploy, halos never 0.000) |
| `n_cmpl > 1` with a split batch | `604ccb925` | child slots copied the parent's cells before the end of the parent's prompt was decoded (port of ggml-org/llama.cpp#35577); the fork does not halve batches today, so this is a guard | in both production builds; `test_ncmpl_split.py` |
| HIP F32 split scratch | `33a78aaba` (cherry-picked from `ik/halo-f32split-scratch`) | `ggml_cuda_mul_mat_f32_split` freed and reallocated its persistent scratch when a larger M arrived, while captured graphs still held the old pointer; replaying one wrote freed memory (`split_f32_to_f16x3`, illegal memory access) | a json_schema/tool workload with logprobs faulted on 4 of 4 loads of the unfixed build and of rel26-cc; with the fix 0 faults in 2 loads x 3 reps; halos run it since 05:48 |
| DeepSeek V4.1 attention chunking | `41216e373` `db19453e5` | `LLAMA_DSV4_ATTN_CHUNK=C` runs the indexer scores, the top-k mask and the attention for C query rows per stream at a time, so the temporaries are depth x C instead of depth x ubatch. The first version was on by default and its views of the host inputs were copied whole per layer (180 GB reserve on CUDA0 in production, abort at load); its off path was also not the base graph (logprobs moved by up to 1.13). Now default 0, the off graph is the base graph node for node, and a chunk is one stream's rows with contiguous input views | prompt reserve at 4 x 524288, -ub 2048: 9795 -> 5691 MiB at C=256 (measured on the first version); off by default, not GPU-measured in this form |
| layer yield inside a long prefill | `b644b2316` `bc8e0153d` `3f3af6a86` `669ea961a` `79650210e` `67dbb45a6` `30c8270fd` `c5c38f786` `c7406c75e` `105ca385c` `b4358da13` `bf4bbab0d` `04589422a` | a long prefill ubatch held the decoders for its whole run; `--prefill-yield-layers N` stops it every N layers and steps the generating slots in the pause (design in `docs/layer-yield-design.md`). Off by default | DeepSeek, 3 decoders beside a 100k prefill, backend sampling off: decoder max gap 1844 -> 743 ms, gaps over 1 s 72 -> 0, prefill rate unchanged. Measured on the earlier `30c8270fd`: with backend sampling on the server held decoders while the context refused to pause (one 45 s stall each), fixed in `c7406c75e`; prefill logits are not bit-identical with yield on (max 0.75 logprob on the first token, greedy text identical), so it stays off |
| loop guard | `cfe9bf521` | a generation stuck in an exact loop held a seat until max_tokens; `LLAMA_SERVER_LOOP_GUARD=1` checks periods 1-512 every 64 tokens past 1536 and stops with finish_reason length (idea from FastAsFuck 128805e, reimplemented) | on in halo production since 01:14; 0 hits in the first 29 min on lu1 (48 requests) |
| L2 warm on sm_120 | `593a515b4` | small latency-bound ops between two large matmuls leave DRAM idle; `GGML_CUDA_L2_WARM` reads the next 4 MiB+ dense weight into L2 on a side stream (after Strata, MIT) | DeepSeek, 1 stream 90.9-95.5 vs 92.8 tok/s, 4 streams 129.2-135.8 vs 132.2 at settings 1/20/41/64; within the ±4% noise of the runs, output identical. Keep off |
| P2P link probe | `e24ec6d69` | with `GGML_CUDA_P2P` set, every peer pair gets 64 KiB both ways at startup; a pair whose words come back different has peer access turned off (after Basalt and Strata, MIT) | lab2x1: disables exactly the pair between the two USB4-docked RTX PRO 4000s (16384 of 16384 words wrong); the TP pair and the 6000-4000 pairs pass. Production does not set `GGML_CUDA_P2P` |
| all-reduce timeout | `d10f63b48` | the two-GPU chunked all-reduce spins on the peer's arrival token forever; `GGML_CUDA_AR_TIMEOUT_MS` ends the wait, resets the ring and hands the call to the generic reduction (after Basalt, MIT) | inert in the DeepSeek layout: NCCL does the TP reduction, and with `GGML_CUDA_ALLREDUCE=internal` and P2P on the reset path was still not reached. Not exercised |
| disk cache key per build | `66d9a3316` `9d34715e6` | `LLAMA_CACHE_KEY_BUILD` puts the build identity into the disk cache key, so records another build wrote are not read (after Super Roc, MIT); off because a rebuild then starts cold | `test_cache_build_key.py`; not measured on a deploy |
| long-term host pin | `d78e0a112` | amdgpu evicts every user queue while a page the GPU maps is migrated; `GGML_HIP_LONGTERM_PIN` pins host buffers with FOLL_LONGTERM through io_uring fixed buffers (after Gufo, MIT) | halo, 3 x 1500-token decodes: VmPin 1.30 GiB, 0 queue evictions with and without, 36.0-38.3 vs 38.4-38.9 tok/s, max gap 86-192 vs 77-125 ms. No stall to remove at this load. Keep off |
| QSA indexer skip | `14b79f169` | while every pool fits in the indexer's top-k the indexer selects everything, so `LLAMA_QSA_ALL_POOLS` leaves out its projection, scores and top-k (port of ggml-org/llama.cpp#33873) | halo: top-20 logprobs bit-identical over 12 prompts (1387 tokens), 45.3 / 49.7 vs 45.3 / 49.6 tok/s at 1 stream. Correct, no gain at these shapes |
| MTP suffix | `a2d3ae0dd` | after a model drafter drafts, the chain's tail is looked up in the copy drafter's index and the text that followed it is appended without a draft pass (after Strata, MIT); needs `--spec-copy` | halo code-edit workload: aborts at the first request, `GGML_ASSERT(add_ok)` in `handle_last_sampled_token` - the extension (2226 tokens) is not capped by the verify batch (2048). Do not enable until capped |
| spec-ctrl outlier cap | `ca1b7249f` | one slow verify round (cold read, page fault) moved the spec-ctrl cost fit; `LLAMA_SPEC_CTRL_OUTLIER` caps a sample at a multiple of the prediction unless the median of the last five is above it too (after sushi) | `test-spec-policy`: 2 spikes of 59.3 ms/row among 15 rounds of 8 ms/row fit 11.7 ms/row unguarded, 9.1 guarded; a lasting 20 ms/row is followed. Only matters with `LLAMA_SPEC_CTRL`, off in production |
| exact two-stage LM head | `72b9a84b3` | the two-stage head could pick a token outside its shortlist; `LLAMA_LM_HEAD_2STAGE_GUARD` clears a row only if its top-k lie above a bound on every unlisted logit and computes the full head otherwise (after FastAsFuck and Gufo) | `test_lm_head_guard.py`: greedy equals the full head with a q2_K screen that changes the output unguarded. On darwin the two-stage head never engaged (no screen line with or without the guard), so no GPU verdict |
| DSpark drafter expert pruning | `11651f8da` | `scripts/dspark-prune-experts` writes a drafter with the top-K routed experts per layer (after Basalt, MIT); scripts only | DeepSeek drafter K=32: 7.6 -> 2.4 GiB, exact against the masked full drafter; 1-stream acceptance 0.60 vs 0.71 on chat and 0.65 vs 0.81 on code against the full drafter. Production keeps the full drafter |
| sampling defaults by thinking mode | `4cf8f0db0` | `LLAMA_SERVER_MODE_DEFAULTS` fills unset temperature/top_p/top_k/presence_penalty from Qwen's published sets per thinking mode (after Ciru) | darwin non-thinking, 6 answers: repeated 4-gram share 0-0.018 with the flag vs 0-0.010 without. No repetition problem to fix; keep off |
| RDNA3.5 GQA 6 padding | `9bdd388ab` | pads GQA 6 to 8 columns for small batches at long context on RDNA3.5 (upstream PR) | always on. gfx1151 `test-backend-ops`: FLASH_ATTN_EXT 4570/4570 (7 new cases), MUL_MAT 3815/3815. Decode with both RDNA3.5 rows: 71.1 vs 70.0-72.3 ms/step at 32k, 82.0 vs 84.1-87.1 at 127k (one run) |
| RDNA3.5 MMVQ 4 warps | `0b3a30bdd` | few-row single-column mat-vec with long K uses 4 warps per block on RDNA3.5 (upstream PR) | always on; measured together with the row above |

Not merged, kept as branches: `ik/port2-gufo-grammar-draft` (grammar-forced drafts, -8% decode on json_schema output on darwin, no change on tool calls) and `ik/port2-ciru-think-guard` (bans token 198 "\n", the first token of darwin's "\n</think>", so the guard does not stop "</think>").


## 2026-12-24 upstream sync: cache-tier flags renamed

Upstream (#32303) added its own disk prompt cache under `--cache-disk PATH` / `LLAMA_ARG_CACHE_DISK`, the name of the fork's disk budget. Upstream keeps its names; the fork's 69 cache-tier flags move under `--cache-tier-` and their env vars under `LLAMA_ARG_CACHE_TIER_`, and the old spellings are refused at startup with the new name (`--cache-disk N` with a number says to use `--cache-tier-disk-mib`). Upstream's disk cache itself is refused by this server. No behaviour change: same options, same defaults, same records on disk. Launcher migration table: `~/Projects/hands-off/fleet/windows/2026-12-24/results-upstream-sync.md`.

| old | new |
|---|---|
| `--cache-disk N` (MiB), `LLAMA_ARG_CACHE_DISK` | `--cache-tier-disk-mib N`, `LLAMA_ARG_CACHE_TIER_DISK_MIB` |
| `--cache-X`, `--no-cache-X` (every fork-only cache flag) | `--cache-tier-X`, `--no-cache-tier-X` |
| `LLAMA_ARG_CACHE_X` (their env vars) | `LLAMA_ARG_CACHE_TIER_X` |
| `--cache-ram`, `--cache-reuse`, `--cache-type-*`, `--cache-prompt`, `--cache-idle-slots`, `--cache-list`, `--cache-disk-max-size`, `--cache-disk-min-tokens` | unchanged (upstream's) |

