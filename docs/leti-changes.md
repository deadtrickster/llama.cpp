# leti changes

The fork's change history with commits and measurements, kept as written when each change landed.

Sections are grouped by theme, rows newest first. A flag named in a row is off by default unless the row says it is deployed or on.
Where the figures come from:

- DeepSeek: DeepSeek V4.1 UD-Q2_K_XL on two RTX PRO 6000 Max-Q, with some experts on smaller cards and in host RAM (docked RTX PRO 4000s since 2026-12-21). Temperature 0, one load per arm, two reps. Concurrent figures are aggregate tok/s with the stream count stated.
- Darwin: qwen4exp 180B with the MTP draft, on one RTX PRO 6000 Max-Q unless the row says Strix Halo or DGX Spark.
- "Gate identical" means the same greedy reply and the same first-token top-5 logprobs as the build before.

## Scheduling and batching

| area | commits | why | effect |
|---|---|---|---|
| soft-realtime decode scheduler (`--rt-sched`) | `ed870f49a` | Deep generations and background prompts sit out steps while an interactive sequence is behind its rate, and short sequences ride the deep step at its marginal cost. | DeepSeek, 230k background prompt + 2 chats, 3 paired runs: chats 8-9 → 46-49 tok/s each, inter-token gap p95 291 → 37-39 ms, total 27-31 → 78-90 tok/s, background 11-13.5 → 3.5-4.4 tok/s. Deployed. |
| one draft depth for the group, returning conversations relocated (`--spec-group-depth`, `--seq-relocate`) | `2d82a8f53` `135d60e9e` `0c82319ce` `7a24e1618` `4f9aadb59` | Unequal draft depths and non-adjacent sequence ids split the verify ubatch, so every generating sequence drafts to one priced depth and a returning conversation moves beside the running ids. | DeepSeek, 3 x 256k seats, prose: 3 streams 134 → 151-154 tok/s, 4 streams 121-122 → 134. Code unchanged. Deployed. |
| sequence ids kept adjacent (`--seq-pack`, `--seq-pack-all`) | `969017d4a` `e5f997f27` `488d046fa` | A DeepSeek V4 ubatch holds only consecutive sequence ids, so streams on ids 0 and 2 ran as two ubatches. | DeepSeek, fresh loads, code at 2 streams: 127-140 → 186-223 tok/s. Split rounds per load 257+ → 1. Deployed. |
| short turns skip near-end checkpoints (`LLAMA_SERVER_CKPT_SHORT_TURN`) | `07619efa5` | Each near-end checkpoint is a pass of its own, so a 10-token turn ran as 4 passes. | DeepSeek, 500-token turn at 32k-70k depth: 970-997 → 640-659 ms alone, 1628-1858 → 1199-1250 ms beside 3 decoding streams. 2k and 8k turns unchanged. Deployed. |
| two requests waiting on one disk read (`--defer-wake-all`) | `7951b8408` | A finished read woke one deferred task, so the second request on the same record waited for a seat release. | The second request starts 72-73 ms after the first instead of 292-346 ms (test fixture). Deployed. |
| prefill capped while another sequence generates (`--prefill-chunk`) | `d18a81200` `b7cf946a4` `37b5484c8` | An uncapped prefill pass held the batch, so a generating stream got one round per pass. | Darwin, 106k prefill beside a 35k decode, chunk 1024: the reader's p99 gap 610 → 290 ms, its decode 51 → 59 tok/s, prefill within 2%. DeepSeek, chunk 4096 with `--decode-share-ms 500`: decode during a 30k prefill 2.6-3.4 → 15-17 streamed chunks/s, max gap 2.5-2.8 → 1.5-1.7 s. |
| sequential split ordered by sequence id | `3fc545f93` | The server batched slots in slot order and ids arrived as 3,2,1,0, which the sequential split cut into one ubatch per sequence. | Darwin, 4 streams: MTP off 106 → 258 tok/s, MTP on 170 → 305. 1 stream unchanged. |
| KV pool admission before decode | `ac2b7dd23` `f0f07c1fd` | A failed decode halved `n_batch` below a speculative group, and the sampler read a logits row that was never decoded. | The GLM sampling aborts in 101k-224k generations are gone. A slot the pool refuses waits for the next step. |

## Speculative decoding

| area | commits | why | effect |
|---|---|---|---|
| copy drafter with the OpenAI `prediction` field (`--spec-copy`) | `b84f7a09e` `9911d2202` | A reply that repeats a file can draft 16 tokens from the prediction where the DeepSeek draft head drafts 3. | DeepSeek, 1 stream, edit replies: 126-142 → 217-247 tok/s. A request without `prediction` drafts as before. Deployed. |
| draft state after a restore | `9bbe0d986` `f9e4aa64d` `d0d9ad0f4` `07dd174d0` | A record without draft state restored over a shorter seated prefix left the seat's draft KV stale, so every draft was rejected. | Before: 93 tasks at acceptance 0 in 30 minutes of production. The restore now drops the stale draft KV. `LLAMA_SERVER_DRAFT_HEAL` also drops a draft whose acceptance falls under 5% over 64 tokens. |

## Parallelism

| area | commits | why | effect |
|---|---|---|---|
| hybrid split, tensor-parallel groups inside a layer split (`--tp-devices`) | `e09d5d594` `ee3d4673c` `01b76a306` `a0d9a0753` `f46453bc0` `1d119e824` `4be92935f` | A group of devices becomes one meta device at its first member's position, so a TP pair can run every layer beside plain layer-split devices. | DeepSeek, layout B (TP pair for all layers, `-ub 2048`): decode at 32k 64-67 → 75-78 tok/s, 4 streams 164 → 173-175 tok/s, prefill at 32k ~3.0-3.5k → 3.6-3.8k tok/s. Deployed. |
| meta backend keeps the subgraphs of several graphs | `994ca70e6` | The meta backend kept only the last graph's subgraphs, so alternating verify and draft graphs rebuilt them on every switch and RPC sent them again. | An LRU of 8 graphs (`GGML_META_GRAPH_CACHE`) keeps them. Not measured on its own. |
| grouped MoE for few-row batches (`GGML_HIP_MOE_GROUPED`, `GGML_CUDA_MOE_GROUPED`) | `36309aec9` `4f0842428` `ce46547a5` `d39af878e` `7c57a4b19` `ed81270a5` | A MUL_MAT_ID of up to 16 token rows reads each distinct expert once for all the rows that use it. | DeepSeek, 4 streams: 4-17% above the flag off. Deployed. |

## Long context

| area | commits | why | effect |
|---|---|---|---|
| DeepSeek compressed-attention reserve | `ed9979bfc` | The [window, comp] K concat was built before the top-k mask, so the indexer scores sat beside two copies of every stream's compressed rows. | 2M pool (4 x 524288, `-ub 2048`) compute reserve 11898 → 9795 MiB, 2.1 GB less per RTX PRO 6000. The per-step whole-pool K copy that dense verify steps paid is gone: 4 deep seats + drafter ~4 → 10-14 tok/s per seat. |
| DeepSeek ubatch depth cap (`LLAMA_DSV4_UB_DEPTH`) | `aa956b121` `f7221971a` | Past depth D a ubatch halves until tokens x depth fits `n_ubatch` x D, so the prompt reserve is sized for D instead of the full window. | 2M pool (4 x 524288) at D = 262144: needles at 128k, 256k and 480k pass, 4/4 thinking answers correct, draft acceptance 72%. Deployed. |
| Darwin QSA decode from the selection's ids (`GGML_CUDA_QSA_SPARSE_IDS`) | `61123fa1d` `e70da4ce4` `b2563a067` `95d207797` | The attention built its sparse list by scanning back the n_kv-wide mask row the selection had written. | Kernel 59.0 → 21.1 us per layer at 122k depth, greedy output identical. Idea from Basalt. Deployed. |

## Memory

| area | commits | why | effect |
|---|---|---|---|
| Darwin QSA reserve sized per seat | `15c74dc50` | A ubatch scores only its own sequences' pools, but the reserve sized the indexer score, pool mask and re-pool list for the whole pool. | 1.8 GiB less GPU memory at 2 x 256k seats. Deployed. |
| host RAM bounds | `570cb0b3f` `49e861ac3` | Freed mlocked slabs stayed pooled up to 32 GiB because 2.5-4 GiB sequence copies rarely matched a later request, and a client that left without a cancel kept its suspended copy in RAM. | The slab pool is capped at 1/8 of MemAvailable and the lock at 1/2. An abandoned copy goes to disk after 600 s. `[mem]` trims glibc and shows shmem. |
| Engram and PLE rows off the page cache (`LLAMA_ENGRAM_DIRECT`) | `640c2ef4d` `ac2947822` `c72581c68` `99bd0d2b1` `8716154ba` | A row gather through mmap faulted a 4 KiB page plus readahead per row, so the host table filled the page cache. | DGX Spark reader: 5.6x fewer device bytes, cold 1-token batch 4.21 → 0.37 ms. Darwin on Strix Halo: page cache held by the table 268-1115 → 0-12 MiB, prefill within 1%. Design from Mia's two-Spark setup. Deployed on one DGX Spark. |
| one ceiling over the cache and suspended generations (`--host-ram-budget-mib`) | `5e168bfe8` `fbe3d9364` `b24310988` `778cd8986` `bf17c4e88` | A suspended generation copied its whole state to RAM with nothing bounding the sum, and `--cache-ram` kept RAM that a disk record already held. | Before: one Darwin replica copied 396 GiB in 74 suspends over 194 minutes, another held 31.6 GiB under a 16 GiB `--cache-ram`. A copy over the ceiling now goes to disk, and suspended generations reach the disk tier at shutdown. |
| allocations per token | `c82f82a38` `6d0a7a2de` `7a0391db1` | `prepare()` snapshotted every cell, the `/slots` fallback JSON was rebuilt every loop pass, and the mask fill built two maps per call. | CPU, tiny model, `--slots-live-ms 250`: 441 → 85 allocations per token at 1 stream, 153 → 38 at 4 streams. Greedy output identical. |
| KV pool grows without copying rows (`--kv-vmm`) | `27da00db1` `6d8d629f4` `97999f188` `e8d6f31fc` `5dce12766` | A grow built new KV tensors and copied every live row into them: 477 new cells took 6.4 s on Darwin. | A grow extends the buffers behind the same addresses. Test model: attention grow 15.1 → 4.2 ms, 0 bytes moved. |
| state-buffer slabs | `18c8d42fe` `9d8761c7f` `25ec05fe0` `46f9276f3` `7c10faaa4` `c8fc46afc` | The slab pool reused first-fit up to 2x, rounded every request to 64 MiB and was capped by count, so freed and oversized slabs held RAM outside the cache figure. | Before: RSS rose 74 → 92 GB with the cache flat, and each checkpoint mapped ~128 MiB (~4 GB per conversation at 32 checkpoints). Slabs are best-fit within 1/8, capped in bytes, small ones in 2 MiB units, and `[mem]` names where RSS is each minute. |

## Prompt cache tiers

| area | commits | why | effect |
|---|---|---|---|
| `--cache-disk` counts every file | `34544fd01` `ea879f5eb` | Files in the cache directories under stale keys were not charged to the budget. | The directory stays under `--cache-disk` and stale keys are reaped (CPU test). |
| disk tier across devices, replicas and boxes | `cf45cc68e` `592cebac3` `84f2f416b` `b98e08c2e` `07fbc72a4` `b824fc6f4` `295e9a04f` `f37e53de5` | A conversation was cached only on the replica and the device that served it, so a failover paid a full prefill. | `--cache-dir` spreads packs over devices and reads them in parallel. `--cache-disk-peer` and `--cache-peer-url` restore read-only from another replica or box. DeepSeek records restore across boxes, layouts and layer splits (tests). |
| restore installed in slices (`--restore-install-slice-ms`) | `7143c92d6` `b2461ca8c` | A grouped restore was one call on the loop, so the other seats stopped decoding for 753 ms p50 and 6.5 s p99 per restore. | CPU fixture: the generating seat waits 18.8 ms for its next token instead of 305 ms. |
| disk writes of state the store already held (`--cache-ckpt-trail-keep`, `--cache-ckpt-interval-names`, `--cache-record-at-tip`) | `3b8fd65a6` `5b66e2c28` `cc05b854e` `6c26de8c9` `bc686b9c5` | The tier rewrote whole prefixes at each release and checkpoint states that a superseded record had already written. | Replay of a 37-minute production window: 124.6 → 71.8 GiB/h (-42.4%). The covered release (on by default) removed 5-8 GiB per turn of one growing conversation. With the default flags a resident conversation writes nothing. |
| restore reads | `42a63842e` `bc77945cc` `ebbb57c76` `28083b744` `c971888f0` | Packs were read by one thread through the page cache at 2.2 GB/s from a drive that reads 7.5-11.7 GB/s. | O_DIRECT reads, four in flight per pack, on a mover thread, installed as they land. CPU harness: 7.20 → 13.79 GB/s. |
| cache keys carry the model file and the state geometry | `a8d66b0bb` `be19f4488` `a08ee8c7e` | Two GGUFs of one shape shared records, and a changed draft depth reshaped the rows under existing files, so every restore failed and the restore script deleted the files. | A record of another model or geometry is skipped and left on disk. |
| KV row groups in append-only packs | `ad5278f1d` `1f8a5e9fa` `9664a1216` `894119026` `3daaab51d` | A record was the whole state, written again for every divergence. | Content-addressed row groups: a diverging conversation writes only its new groups (0.048 MiB against a 0.931 MiB whole state on a test model). |

## DeepSeek V4.1 prefill and decode

| area | commits | why | effect |
|---|---|---|---|
| draft pass and boundary kernels (`LLAMA_EMBD_ALL_SPLIT_EQUAL`, `LLAMA_DRAFT_F32_MMVF`, `LLAMA_FUSED_HC_PRE_BOUNDARY`, `GGML_CUDA_HC_PRE_EXACT`, `GGML_CUDA_BATCH_COPY_REUSE`) | `8adc52c85` `6f81f9339` `9e56b1778` `d8199d3d5` `732f55941` `b154584c6` | The draft decoded one sequence per ubatch, so its pass ran once per stream, and the HC pre ran unfused at device boundaries. | Deployed set, with short-turn checkpoints: 4 streams 281/178/191 against ~257/173/174 tok/s (code/prose/ru, +9%), 1 stream +3-6%, slot save 2.7x faster. Gate identical. |
| idle sequence ids lose the default sampling chain (`LLAMA_SERVER_BS_UNBIND_IDLE`) | `e0836898a` | Under `--backend-sampling` a seat whose id kept the default chain returned no top logprobs. | Logprobs return on every seat. Deployed. |
| `-b 8192` with the tip cuts of `-ub` (`--checkpoint-tip-ubatch`) | `c5456617f` | The host-expert layers run once per batch, and a larger `-b` moved the near-end checkpoint cut and with it the ubatch partition. | 36k prefill 2853 → 3172 tok/s, 142k 2382 → 2587. Gate identical. Deployed. |
| host time at the ubatch boundary (`LLAMA_INPUT_THREADS`, `LLAMA_PREFETCH_ASYNC`, `--checkpoint-no-sliver`) | `1fae9a1a1` `07b84119d` `7a5fbf151` `6a9b07b4e` | `set_inputs` filled the masks on one thread and issued the Engram readahead inline while every GPU waited. | `set_inputs` 78-100 → 8-20 ms per 4096-token ubatch. 36k prefill 2705 → 2853 tok/s, 142k 2270 → 2382. Gate identical. Deployed. |
| flash attention D=512 with 16 Q heads per K/V tile (`GGML_CUDA_FA_D512_NCOLS2=16`) | `04748a878` | 64 Q heads share one K=V head, so 16 heads per tile halve the K/V reads and start the sparse gather at half the K length. | 36k prefill 2209-2350 → 2365-2571 tok/s. Greedy reply identical, lower top-5 ranks move by up to 0.35. Deployed. |

## Backends

| area | commits | why | effect |
|---|---|---|---|
| skinny split reads one quantized copy | `289d961b2` | Every column chunk was a stack copy of src1 at the same address, so the q8_1 cache returned the rows of an earlier tensor. | Darwin at 4 streams no longer emits garbage or an early EOS through the equal-width verify. |
| DGX Spark: split-K reduce waits under PDL | `ca4b2e716` `46f5bd427` | The reduce launched with programmatic serialization never waited for the split kernel, so it could sum partial slabs before they were written. | Intermittent wrong MUL_MAT results on GB10 are gone. The new test failed every run before. |
| Strix Halo: dense matmuls off MMQ and BLAS (`GGML_HIP_DENSE_F16`, `GGML_HIP_DENSE_DOT`) | `9d52e39ed` `bf32f6fc3` | MMQ reached ~23 TFLOPS on the dense Q8_0 projections where an f16 WMMA GEMM reaches ~40, and BLAS tiled the tiny-N inject and router as ordinary GEMMs. | Darwin, 8k prompt: prefill 595 → 652 tok/s. Outputs move by ~1e-3 relative. |
| Strix Halo: MoE ids helper on long prompts | `c9cca9e3d` `fcf8a23e8` | The ids helper sized its LDS store by n_tokens and scanned the ids once per expert, so occupancy fell to 1 block per CU at 8192 tokens. | Helper 2.0x faster at 4096 tokens and 4.0x at 8192. Output bit-identical. |

## Ports from other engines

Engines we read are pinned in `docs/learned-from.tsv`. `scripts/learned-from-diff.sh` lists what changed since each pin.

| area | commits | why | effect |
|---|---|---|---|
| vLLM `reasoning` on replayed turns (Mia 0047) | `12a7a4879` | Gateways that drop `reasoning_content` send the thinking back as `reasoning`, which changed the prompt and missed the cache. | Replayed thinking renders as before and the prefix hits. |
| DSML string arguments that hold DSML (Mia 0100, 0116) | `5ecd4ac5d` | A string argument holding DSML markup ended at its first closer. | Balanced markup inside a value stays text. A parameter without `string=` reads by its schema. |
| MoE cache near-miss credit and cycle shift (Gufo) | `778ba7312` | Experts the router ranks just past top-k were evicted shortly before they were needed. | Not measured yet. |
| L2 evict-first weight loads (Mia 0110, build option `GGML_CUDA_L2_EVICT_FIRST`) | `e1fc66485` | A decode mat-vec reads each weight once per token and pushes activations and KV out of L2. | Values unchanged. Not measured yet. |
| `--tool-none-strip` (Mia 0124) | `bdbae120d` | With `tool_choice=none` the tools stay in the prompt for the cache prefix, and a DSML call block the model still wrote came back as content. | The DeepSeek parser drops the block and keeps the prose. |
| `--drop-cut-calls` (Mia 0086) | `218b5a6ad` | A reply cut by `max_tokens` inside a tool call came back as a call with truncated arguments. | A non-streamed reply drops the call and keeps its text. |
| draft policies from superroc, fastasfuck, halogen and ciru | `94c142a89` `f7e4e5682` `1fc610448` | Copy agreement, an adapt switch, a draft-length controller and priced wide copies, each behind its own flag. | DeepSeek: copy agreement lifts edits without a prediction 136-143 → 194-229 tok/s but cuts code chat 144-148 → 104-121 and changes the gate reply. Adapt costs 8% and the controller 7-10% on prose at 1 stream. All kept off. |
| Strix Halo: RDNA multi-column MoE GEMV (Strata, `GGML_HIP_RDNA_KQ`) | `20a27e9dd` | One wave per weight row accumulates up to 8 token columns per weight read. | Darwin decode +32%. Quality check not run. |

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

