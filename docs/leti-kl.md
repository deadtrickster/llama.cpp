# Logit drift: upstream changes and our patches

The rule (operator, 2026-12-27): our patches are KL 0 against the same base without them, with default flags, at 2k,
32k and 128k. Upstream changes that move KL are triaged, written down here and accepted. We follow upstream and do not
revert them for KL. Production flags that only reorder floating-point sums (TP layout, attention KV split, chunking) are
accepted as a class. Lossy-by-design flags are allowed in production but must be listed with their number.

Numbers are mean KLD, measured 2026-12-27 against leti of 2026-12-20 ("WEEK") unless a row names another base.

## Summary

| model | runtime | our commits checked | ours KL 0 with default flags (2k / 32k / 128k) | compared against |
|---|---|---|---|---|
| DeepSeek V4.1 Flash 1214 UD-Q2_K_XL | CUDA sm_120, 2x RTX PRO 6000 + 2x RTX PRO 4000 | `488d046fac..e52145952c` | yes: 0 / 0 / 0 | pure upstream `0fd7adf8e9` (the upstream side of the 12-24 merge) |
| GLM-5.3-Flash UD-Q4_K_XL | CUDA sm_120, 3 GPUs | `488d046fac..e52145952c`, `19eeadbbcb` | yes: 0 / 0 / 0 | WEEK `488d046fac`. `glm5next` is fork-only. Upstream's own `glm5-next` graph disagrees (see the table) |
| darwin, Qwen3.8-Flash-Next (`qwen4exp`) | HIP gfx1151, Strix Halo | `80151a107e..e52145952c`, `8fbf75f11c` | yes: 0 / 0 / 0 (32k and 128k with #32741 reverted) | WEEK `80151a107e` |
| qwen4, Qwen4-35B-A3B UD-Q4_K_XL | HIP gfx1201, 2x R9700 | `07619efa5d..d78f40ce33` | yes: 0 / 0 / not run (32k with #32741 reverted) | WEEK `07619efa5d` |
| Mia, DeepSeek V4.1 Flash on TensorFold (not leti) | DGX Spark GB10, TP2 over two boxes | Mia patches 0264-0275 | teacher-forced yes: 0 / 0 / 0. Chat: no, 0264 and 0271 move where a prompt is cut | Mia BASE image, none of ours |

Only DeepSeek was checked against pure upstream. For the other leti models the base is leti of 12-20, so the check
covers everything that landed since then, ours and upstream. Our older patches on those models are not yet checked
against a pure upstream build.

## How this is measured

`llama-perplexity --kl-divergence` with the tail patch `d24543e157` (`LLAMA_PPL_TAIL=1024`, branch
`ik/leti-gate-ppl-1227b`, not in leti): only the last 1024 positions of each chunk keep logits, so a 128k chunk needs
1024 x n_vocab x 4 B of host RAM instead of 128k x n_vocab. Every arm reads the same chunks of the same corpus
(`corpus-mixed.txt`, sha256 `7443826125c8...`, qwen4 used the gate corpus `d2fb35f6...`). Depths are 2k, 32k and 128k,
because DSA and QSA sparse attention only start selecting past 2k: a 2k gate misses depth changes. Every arm sits next
to an A/A rerun of its base build. KL 0 means every statistic equals the A/A: mean 0.000000, p99 about 3.5e-5, max about
7e-5, the rounding floor of the base logit file. A nonzero arm is attributed by bisect, first by commit (the build with
one upstream commit reverted must equal the base bit for bit), then by flag, singly and in the pairs production uses.
Every arm is one line in the KL ledger (lab2x1 `~/kl/ledger.jsonl`). Method, classes and the operator's rulings:
the `logit-drift` skill in hands-off. Raw results: hands-off `fleet/windows/2026-12-24/results-kl-*.md`.

Classes used below: **intent** (an upstream change that moves logits on purpose, lossy or lower precision),
**reorder** (same arithmetic, different summation order), **lossy flag** (our opt-in approximation), **cut placement**
(logits depend on where a prompt is split into segments), **separate implementation** (two graphs for one model),
**our bug**.

## DeepSeek V4.1 Flash, CUDA (lab2x1)

WEEK = `488d046fac`. NOW = leti `d78f40ce33` (equal to `e52145952c` for this tool). Upstream = `0fd7adf8e9`. Stock =
clean env, `-ts 17,17,3,4` layer split. Rows against WEEK stock unless noted. KL then same-top-1 %.

On this model any bit change that touches every position lands near 0.007-0.008 at 2k: the indexer top-k and MoE
routing are discrete, so a 1-ulp difference flips a few selections and the flips carry forward. KL size does not tell
a lossy change from a reorder here. Only bit identity and the bisect do.

| change | PR | what | KL 2k / 32k / 128k | class | PR's own claim | accepted |
|---|---|---|---|---|---|---|
| `18e1bd7e51` + `9a618ae3ff` | #35243, #35307 | CUDA MMQ re-quantizes IQ2_XS and IQ2_S to Q8_0 on load (DeepSeek `ffn_gate/up_exps` in 12 layers) | 0.008208 / 0.008393 / 0.011705, top-1 97.0 / 97.1 / 95.9 | intent, lossy for speed | Llama 3 8B KLD vs FP16: IQ2_XS 0.576342 -> 0.578906, IQ2_S 0.344695 -> 0.345235. pp2048 on RTX 5090 +7 to +23 % at batch 32-512 | yes. Exact path kept on `ik/leti-kl0-cuda-1227` (`03c21c1950`), not merged |
| every other upstream commit in the 12-24 merge | - | - | 0 / 0 / 0 (NOW with the exact IQ2 path vs WEEK) | - | - | - |
| `fc811bad2d` | #34768 | few-row MMQ for MXFP4, <= 24 columns | not in prefill KL. Op hashes differ at decode shapes n=9/16 | intent | "without lowering decode activation precision", perf only | yes |
| `f863e43135`, `ca6e2e460e` | #35103, #35144 | Q2_K re-quant and Q3_K upcast to Q8_0 on load | no such tensors in our models. Op hashes differ (Q2_K 10 cases, Q3_K 12) | intent | Q2_K: Llama 3 8B KLD 0.424912 -> 0.424935. Q3_K: "losslessly", our op difference not explained | yes |
| ours, default flags | - | all leti commits `488d046fac..e52145952c`, incl. the merge resolution | **0 / 0 / 0** vs pure upstream `0fd7adf8e9`, max 5.8e-5 / 6.3e-5 / 5.6e-5, equal to the upstream A/A in every digit | - | - | - |

Production layout and flags (opt-in, not default). Build `03c21c1950` (IQ2 exact, so stock equals WEEK bit for bit), 2k:

| flag or layout | origin | KL 2k | class | note |
|---|---|---|---|---|
| TP layout `--tp-devices CUDA0,CUDA1 -ts 34,3,4` | ours `--tp-devices`, on upstream TP #19378 and the internal all-reduce #22299 | 0.007869 | reorder | all-reduce order over two GPUs. Accepted 12-27: TP comes from the hardware |
| same, FP32 all-reduce (`GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_BF16_THRESHOLD=0`) | upstream #22299 switches | 0.007604 | reorder | the BF16 wire is a small part. Order alone gives 0.0076 |
| `GGML_CUDA_FA_D512_NCOLS2=16` | ours | 0.006995 | reorder | 16 heads per FA tile changes the tile count, so the stream-k split of the KV range |
| `LLAMA_DSV4_ATTN_CHUNK=256` | ours | 0.007360 | reorder | fewer rows per FA call, again another KV split |
| `LLAMA_DSV4_INDEX_TP_SHARD=1` | ours | 0.000060 direct (shard on vs off, TP + prod env), p99 0.0018, top-1 99.942 | reorder | only chunks of 32+ rows shard |
| `LLAMA_FUSED_HC_PRE_BOUNDARY=1` alone / with `GGML_CUDA_HC_PRE_EXACT=1` | ours | 0.007300 / 0 | lossy alone, exact as production pairs them | production sets both |
| `GGML_CUDA_MOE_GROUPED`, `GGML_CUDA_HC_PRE_EXACT`, `LLAMA_DSV4_UB_DEPTH`, `BATCH_COPY_REUSE`, `GRAPH_WIDTH_CACHE_MAX`, vars 14-25 of the production env except `INDEX_TP_SHARD` | ours | 0 | exact | not tested singly: `GGML_OP_OFFLOAD_MIN_BATCH`, `LLAMA_INPUT_THREADS`, `LLAMA_PREFETCH_ASYNC`, `LLAMA_STATE_BUF_PIN_MIB` (exact on WEEK), `LLAMA_EMBD_ALL_SPLIT_EQUAL` |
| all 25 production vars, layer split | - | 0.007352 | reorder | |
| production, TP + 25 vars, vs stock | - | 0.007946 / 0.008638 / 0.013751 at 2k / 32k / 128k | reorder | WEEK with its own 6 production vars was already 0.006995 at 2k |
| NOW and production `533d881078` (re-quant + TP + flags) | - | 0.007953 / 0.008616 / 0.013761 | - | re-quant and reorder do not add up |

Production flags list: lab2x1 `/build/tmp/kl-drift-ds/env-prod.txt`.

## GLM-5.3-Flash, CUDA (lab2x1)

WEEK = `488d046fac`, NOW = leti `d78f40ce33`. Production placement in every arm. `glm.service` sets no kernel env, so
stock and production are the same command line. The model has no IQ2, Q2_K or Q3_K tensors.

| change | PR | what | KL 2k / 32k / 128k | class | PR's own claim | accepted |
|---|---|---|---|---|---|---|
| 12-24 merge `f69ebd0079` (upstream `0fd7adf8e9`, 341 commits) | - | everything, incl. the CUDA MMQ re-quants | 0 / 0 / 0 | - | - | - |
| upstream `glm5-next` graph (`src/models/glm5-next.cpp`) vs our fork-only `glm5next` | - | two implementations of one model, same weights | 0.020021 / 0.255905 / not run, top-1 95.32 / 89.99. PPL 3.2660 / 7.9323, ours 3.2658 / 7.8066 | separate implementation | - | open: a reference logit check (HF or vLLM) decides which is right |
| ours, default flags | - | `488d046fac..e52145952c` | **0 / 0 / 0** vs WEEK, max 6.6e-5 / 6.4e-5 / 5.5e-5 | - | - | - |
| ours, `19eeadbbcb` (kpool stale-mark fix) | - | vs its parent `1c2a8e7ed4` | **0 / 0 / 0** | - | - | - |

The WEEK A/A ran at 2k only. The 128k A/A was dropped for time.

## darwin, Qwen3.8-Flash-Next (`qwen4exp`), HIP gfx1151 (Strix Halo)

WEEK = `80151a107e`. NOW = leti `d78f40ce33`. Default = no launcher env. Prod = the production launcher env plus
`GGML_HIP_INDEXER_GATHER=2`. Rows are default flags vs WEEK unless noted. KL then same-top-1 %.

| change | PR | what | KL 2k / 32k / 128k | class | PR's own claim | accepted |
|---|---|---|---|---|---|---|
| `9eb67f8fea` | #32741 | sparse tile FA enabled on RDNA2/3/4 with a new mask-to-list kernel. QSA prompt attention moves from the masked MMA kernel (f32 accumulators) to the tile kernel (half2 accumulators). The list holds every visible key (checked) | 0 / 0.009181 / 0.011267, top-1 100 / 97.68 / 96.58 | intent, lower-precision accumulation | perf only (MI100, 7900XTX, R9700 logs), no numerics | yes |
| `7b6f97fc53`, `d2413cefa0`, `79513e8fbb` | #33180, #33995, #35118 | FA MMA indexed bias, Q-head grouping for it, output gate on the strided view | 0 / 0 / 0 (darwin has no indexed bias, the gate change is exact) | - | #33180: KLD 0.001962 vs master on V100, HIP not built. #33995: KLD 0.0086, equal to master's own `-ub` noise. #35118: "same values as master at every chunk" | yes |
| `20dfac5658` | #34174 | `--kv-offload-dir`: expands the QSA selection between `k_cur` and `cpy_k` in `qwen4exp.cpp` | default 0. Prod 0.012093 at 2k, +0.0035 / +0.0047 over production line c5a at 32k / 128k | reorder, intended. With our `GGML_HIP_FA_KV_ROWS` it broke the fused K store: our bug | KLD flag on vs off, Qwen4-35B-A3B 8K: 0.011, model noise floor 0.013 | yes. `8fbf75f11c` (in leti) keeps the reorder only with `--kv-offload-dir`: prod 2k back to 0 |
| ours, default flags | - | `80151a107e..e52145952c` + `8fbf75f11c` | **0** at 2k (NOW and `8fbf75f11c`). **0 / 0** at 32k / 128k with `9eb67f8fea` reverted | - | - | - |

Production flags (opt-in):

| flag | origin | KL 2k / 32k / 128k | class | note |
|---|---|---|---|---|
| `GGML_HIP_FA_KV_ROWS=1` vs `=0`, rest of prod env | ours | 0.014360 (top-1 96.36) / 0.009233 on WEEK, 0.010731 on `8fbf75f11c` / not run | lossy flag | a group of queries attends the union of its selections. Same 2k number on WEEK and on the fix |
| strix-line production kernels (merged 12-21), prod env vs WEEK prod env | ours | 0 / 0.005765 / 0.008171 | not bisected | equals the c5a production line to six digits. Accepted as current production numerics |
| `LLAMA_QSA_SEL_CHUNK=512` vs 0 | ours | - / 0 / - | exact | |
| prod env minus `FA_KV_ROWS`, `8fbf75f11c` vs WEEK | ours | 0 / 0.009041 / - | 32k presumably #32741 again | not bisected |
| whole prod env vs default flags, WEEK vs itself | - | 0.016358 / - / - | lossy flag plus the above | |

Not run: 128k A/A with default flags (the prod 128k A/A is 0). Open: whether the fused or the unfused K store is
closer to exact. Turning the fusion off moves 0.0128 at 2k with default flags.

## qwen4, Qwen4-35B-A3B, HIP gfx1201 (2x R9700)

WEEK = `07619efa5d`. NOW = leti `d78f40ce33`. Production sets no `GGML_HIP_*` kernel flag. The production env and an
env with every optional path off give identical numbers, so there are no flag rows.

| change | PR | what | KL 2k / 32k / 128k | class | PR's own claim | accepted |
|---|---|---|---|---|---|---|
| `9eb67f8fea` | #32741 | sparse tile FA on RDNA4, new mask-to-index kernel, combine loop changed on HIP | 0 / 0.000138 (top-1 98.58) / not run | intent | perf only | yes |
| ours, default flags | - | `07619efa5d..d78f40ce33` | **0 / 0** / not run. 32k with `9eb67f8fea` reverted. Production `443f2ca223` (12-27) = WEEK at 2k and 32k | - | - | - |

Against a Q8_0 reference at 32k, the Q4 quantization error is 0.000355 and NOW vs Q8 is 0.000379 (inside one sigma):
the #32741 drift is about 40 % of the quantization error with no direction toward or away from Q8. The same drift
shows on the Q8 model (0.000164).

## Mia, DeepSeek V4.1 Flash on TensorFold (DGX Spark TP2, not leti)

Not this codebase: Mia runs TensorFold. Upstream there = Mia recipe v1.6.1 + #316/#317/#318, TensorFold `83b5b7f1`,
AmPLIfy patches 0201-0263. Ours = patches 0264-0275. BASE image `mia-klbase-96a382` has none of ours. Teacher-forced
scoring over top-20 logprobs, 2k x 8, 32k x 2, 128k x 1 chunks (212,992 rows), plus greedy chats with a pinned draft
price table, so the method differs from the leti tables.

| change | whose | KL | class | evidence or claim | accepted |
|---|---|---|---|---|---|
| AmPLIfy switches 0201-0263, Mia exact switches, `DS_HEAD2`, `LAYER_TURNS`, all on vs all off | upstream | 0 (2k/32k, 0 of 81,920 rows, 15/15 chat turns equal) | - | - | yes |
| `PF_DENSE_FP8=1` vs 0 (prompt dense layers in FP8) | upstream recipe default | 2k read 1.22e-2, 32k read 2.56e-2, 32k write 1.28e-2, top-1 95.6-98.2 | intent, lossy | NLL at 32k: FP8 1.0504, FP16 1.0571 (FP8 lower) | yes |
| `EXPERT_TOPP=0.85` vs off | upstream recipe default | write windows 3.4e-6, read 0 | intent, lossy | | yes |
| resumed prompt vs the same prompt cold | upstream engine | follow-ups 2.0e-3 to 4.3e-2 (2k-4k) | cut placement | exact when the resume lands on a 2048-row cut the cold read also makes | yes |
| ours 0264-0275, teacher-forced, prod flags | ours | **0** at 2k / 32k / 128k, 0 of 212,992 rows | - | | - |
| ours 0264 keep-reply (`SESSION_KEEP_REPLY=1`) | ours | follow-up vs BASE's resumed follow-up 5.8e-3 (2.9e-3 to 7.9e-3) | cut placement | resumes after the written reply instead of re-reading it | kept (operator 12-27, for the reuse gain) |
| ours 0271 system marks (`SESSION_MARKS=1`) | ours | cold chats 1.3e-2 mean, first token up to 0.37 nats | cut placement | adds cuts BASE does not make. Neither patch changes a kernel | kept (operator 12-27) |
| ours 0265-0270, 0272-0275 | ours | 0 | - | | - |

Canonical cuts (`TF_DSV41_CANON_ROWS=2048`, TensorFold `ik/mia-canon-1227`) make resumed equal cold bit for bit at
2k to 300k and cost 0.4-0.6 s of re-read per resume. Parked: the general fix is batch invariance in leti once Mia
moves to it.
