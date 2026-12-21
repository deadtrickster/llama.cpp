# DeepSeek V4.1 flag matrix (lab2x1, 2026-12-20/21)

Harness `/build/tmp/ds-batch3-bench`:
- `mx.py` measures one config.
- `mx-run2.sh` runs a list.
- `mxsum.py` builds the table below.
- Raw records: `results.jsonl`.
- Config lists: `configs5.txt` (day), `configs7.txt` (tonight).

One server load per config, warm-up per shape, two reps at temperature 0.
- Decode: code/prose/ru at 1 stream (tok/s per stream) and 4 streams (aggregate, and per stream).
- Prefill: 36k tokens, no cache.
- Gates: gate.py (sha) and gate2.py (sha + first-token top-5).
- Acceptance: DSpark at 1 stream.

Noise band: the range of every rep of the P baselines (deploy-11, production flags; 7 runs). A bold +/- means the
config's mean leaves the band. 4-stream aggregates swing about ±6% run to run, 1-stream about ±2%.

The day window (2026-12-21 09:16-14:09) ran on port 8099, out of reach of LibreChat and letibot. `prod4` is the
production binary (deploy-4): same gates and top-5 as the P baseline.

## Decode, prefill and gates

| config | code1 | prose1 | ru1 | code4 | prose4 | ru4 | code4 per | prose4 per | ru4 per | pf36k | acc code/prose/ru @1 | gates | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P band** (n=6) | 143-152 | 86-97 | 104-108 | 242-272 | 163-183 | 156-180 | 61-68 | 44-47 | 46-48 | 2742-3120 | | | |
| moe_grouped_off  | 144 | 90 | 99**-** | 235**-** | 142**-** | 162 | 59**-** | 40**-** | 43**-** | 2915 | 0.92/0.43/0.53 | same | ru1- code4- prose4- code4 per- prose4 per- ru4 per- |
| gwc  | 94**-** | 61**-** | 73**-** | 141**-** | 104**-** | 107**-** | 36**-** | 27**-** | 29**-** | 2973 | 0.93/0.43/0.52 | DIFF caf87a5cbc6d | code1- prose1- ru1- code4- prose4- ru4- code4 per- prose4 per- ru4 per- |
| P  | 147 | 94 | 105 | 253 | 170 | 179 | 64 | 46 | 47 | 2933 | 0.92/0.44/0.52 | same |  |
| eas8m  | 147 | 94 | 105 | 260 | 187**+** | 183**+** | 66 | 48**+** | 49**+** | 2902 | 0.92/0.43/0.52 | same | prose4+ ru4+ prose4 per+ ru4 per+ |
| P  | 147 | 92 | 108 | 254 | 176 | 175 | 64 | 45 | 47 | 2956 | 0.92/0.43/0.51 | same |  |
| prod4  | 147 | 93 | 108**+** | 252 | 170 | 172 | 64 | 45 | 47 | 2943 | 0.92/0.43/0.53 | same | ru1+ |
| eas8m  | 148 | 94 | 106 | 273**+** | 181 | 182**+** | 69**+** | 47**+** | 49**+** | 2947 | 0.92/0.43/0.52 | same | code4+ ru4+ code4 per+ prose4 per+ ru4 per+ |
| d2_fuse  | 148 | 92 | 107 | 252 | 174 | 170 | 64 | 46 | 47 | 2950 | 0.92/0.43/0.52 | same |  |
| eas8_fuse  | 148 | 94 | 106 | 267 | 180 | 187**+** | 68 | 46 | 51**+** | 2906 | 0.92/0.43/0.52 | same | ru4+ ru4 per+ |
| d2_nc4  | 146 | 91 | 103**-** | 274**+** | 176 | 171 | 69**+** | 47 | 48 | 2908 | 0.92/0.42/0.51 | same | ru1- code4+ code4 per+ |
| d2_rpb4  | 145 | 92 | 104**-** | 246 | 171 | 170 | 62 | 44 | 45**-** | 2918 | 0.92/0.43/0.51 | same | ru1- ru4 per- |
| d2_rpb8  | 142**-** | 86 | 102**-** | 289**+** | 175 | 176 | 73**+** | 46 | 47 | 2937 | 0.92/0.41/0.52 | same | code1- ru1- code4+ code4 per+ |
| d2_short8  | 147 | 93 | 105 | 260 | 170 | 176 | 66 | 45 | 47 | 2950 | 0.92/0.44/0.52 | same |  |
| d2_short4  | 148 | 95 | 108**+** | 264 | 173 | 167 | 67 | 46 | 45**-** | 2921 | 0.92/0.44/0.53 | same | ru1+ ru4 per- |
| P  | 148 | 94 | 107 | 270 | 167 | 157 | 68 | 45 | 46 | 2955 | 0.92/0.43/0.52 | same |  |
| hcpre_exact  | 151 | 97 | 110**+** | 264 | 171 | 185**+** | 66 | 46 | 48**+** | 2985 | 0.92/0.43/0.51 | same | ru1+ ru4+ ru4 per+ |
| hcpre_fma  | 154**+** | 96 | 112**+** | 263 | 172 | 175 | 66 | 44 | 48 | 3000 | 0.93/0.42/0.52 | DIFF caf87a5cbc6d | code1+ ru1+ |
| hcpre_exact  | 152 | 96 | 109**+** | 263 | 180 | 180**+** | 67 | 47 | 48 | 2976 | 0.92/0.43/0.53 | same | ru1+ ru4+ |
| hcpre_fma  | 155**+** | 96 | 111**+** | 254 | 168 | 177 | 64 | 43**-** | 48 | 3001 | 0.93/0.42/0.53 | DIFF caf87a5cbc6d | code1+ ru1+ prose4 per- |
| fa_loss10  | 149 | 90 | 109**+** | 258 | 172 | 180**+** | 65 | 45 | 48 | 2940 | 0.91/0.41/0.52 | DIFF b16cfd3eb428 | ru1+ ru4+ |
| skinny64  | 148 | 94 | 105 | 175**-** | 132**-** | 164 | 51**-** | 46 | 46 | 2966 | 0.93/0.44/0.51 | DIFF 119d09ef971d,cf81a975b9e3 | code4- prose4- code4 per- |
| skinny256  | 151 | 91 | 106 | 138**-** | 147**-** | 138**-** | 40**-** | 46 | 41**-** | 2868 | 0.93/0.42/0.52 | DIFF 119d09ef971d,cf81a975b9e3 | code4- prose4- ru4- code4 per- ru4 per- |
| P  | 149 | 91 | 106 | 256 | 172 | 172 | 65 | 44 | 46 | 2908 | 0.92/0.42/0.52 | same |  |
| r3_all  | 151 | 92 | 106 | 273**+** | 177 | 190**+** | 69**+** | 46 | 49**+** | 2988 | 0.92/0.41/0.51 | same | code4+ ru4+ code4 per+ ru4 per+ |
| eas1m  | 147 | 95 | 109**+** | 250 | 176 | 174 | 63 | 47 | 50**+** | 2927 | 0.92/0.44/0.53 | same | ru1+ ru4 per+ |
| eas8_inject  | 147 | 94 | 105 | 262 | 176 | 178 | 66 | 47**+** | 49**+** | 2933 | 0.92/0.43/0.52 | same | prose4 per+ ru4 per+ |
| draft_mmvf  | 149 | 94 | 106 | 254 | 174 | 180 | 64 | 45 | 47 | 2925 | 0.92/0.43/0.52 | same |  |
| inject_batch  | 147 | 94 | 100**-** | 261 | 175 | 174 | 66 | 46 | 48 | 2930 | 0.92/0.44/0.52 | same | ru1- |
| P  | 148 | 93 | 105 | 258 | 170 | 175 | 65 | 45 | 48 | 2916 | 0.92/0.43/0.52 | same |  |
| Pmem  | 144 | 94 | 105 | 262 | 170 | 179 | 66 | 44 | 47 | 2911 | 0.92/0.44/0.51 | same |  |
| mem_bs  | 150 | 95 | 107 | 261 | 177 | 171 | 66 | 45 | 47 | 2944 | 0.92/0.44/0.52 | same |  |
| prof_nsys_base  | 139**-** | - | - | 249 | - | - | 63 | - | - | - | 0.92/-/- | - | code1- |
| mem_bcr  | 149 | 95 | 108 | 264 | 169 | 175 | 67 | 45 | 48 | 2948 | 0.92/0.44/0.51 | same |  |
| mem_slots  | 149 | 95 | 108 | 255 | 175 | 178 | 65 | 45 | 47 | 2914 | 0.92/0.44/0.51 | same |  |
| pfvar  | - | - | - | - | - | - | - | - | - | - | -/-/- | - |  |
| pfvar_touch  | - | - | - | - | - | - | - | - | - | - | -/-/- | - |  |
| pfvar_short  | - | - | - | - | - | - | - | - | - | - | -/-/- | - |  |
| P  | 147 | 93 | 106 | 258 | 179 | 171 | 65 | 46 | 47 | 2947 | 0.92/0.43/0.52 | same |  |
| cand  | 151 | 96 | 109**+** | 276**+** | 183**+** | 192**+** | 70**+** | 47**+** | 50**+** | 2982 | 0.92/0.43/0.52 | same | ru1+ code4+ prose4+ ru4+ code4 per+ prose4 per+ ru4 per+ |
| Psp  | 148 | 91 | 104 | 261 | 166 | 169 | 66 | 44 | 45**-** | 2937 | 0.92/0.42/0.51 | same | ru4 per- |
| sp_a1  | 116**-** | 92 | 103**-** | 265 | 176 | 176 | 67 | 45 | 47 | 2860 | 0.70/0.42/0.51 | DIFF 43223e139685 | code1- ru1- |
| sp_a2  | 146 | 84**-** | 106 | 260 | 176 | 172 | 65 | 46 | 46 | 2918 | 0.92/0.41/0.52 | same | prose1- |
| sp_a3  | 147 | 85**-** | 95**-** | 269 | 177 | 168 | 68 | 45 | 46 | 2939 | 0.92/0.50/0.59 | DIFF 43223e139685,adcea9c4df3a | prose1- ru1- |
| c3full  | 151 | 97**+** | 112**+** | 281**+** | 178 | 191**+** | 71**+** | 48**+** | 51**+** | 2987 | 0.92/0.43/0.53 | same | prose1+ ru1+ code4+ ru4+ code4 per+ prose4 per+ ru4 per+ |
| pfvar_c3  | - | - | - | - | - | - | - | - | - | - | -/-/- | - |  |

## Prefill variance (ms for the new turn, solo or beside 3 decoding streams; 36k/70k cached prefix)

| decoders / depth / new tokens | pfvar | pfvar_touch | pfvar_short | pfvar_c3 |
|---|---|---|---|---|
| 0 / 32k / 500 | 970 | 958 | 659 | 670 |
| 0 / 32k / 2000 | 1714 | 1781 | 1800 | 1930 |
| 0 / 32k / 8000 | 3445 | 3884 | 3783 | 3847 |
| 0 / 70k / 500 | 997 | 966 | 640 | 657 |
| 0 / 70k / 2000 | 1326 | 1367 | 1349 | 1321 |
| 0 / 70k / 8000 | 3861 | 3929 | 3876 | 3833 |
| 3 / 32k / 500 | 1858 | 1796 | 1199 | 1226 |
| 3 / 32k / 2000 | 2772 | 2411 | 2536 | 2484 |
| 3 / 32k / 8000 | 5372 | 4771 | 5147 | 4991 |
| 3 / 70k / 500 | 1628 | 1656 | 1250 | 1285 |
| 3 / 70k / 2000 | 1711 | 1458 | 1577 | 1604 |
| 3 / 70k / 8000 | 5866 | 5267 | 5530 | 5576 |

- pfvar is production deploy-4. pfvar_touch adds `LLAMA_PREFETCH_TOUCH=32`.
- pfvar_short adds `LLAMA_SERVER_CKPT_SHORT_TURN=1024`.
- pfvar_c3 is the deployed set.
- Short turns (500 new tokens) drop from 970-1000 ms to 640-670 ms solo, and from 1630-1860 to 1200-1290 with
  decoders. 2k and 8k turns are unchanged, as designed. Depth (32k vs 70k) barely matters.

## Spec-policy arms (ik/spec-policy, deploy-12; edit.py and code/prose chat)

- A1 `LLAMA_SPEC_COPY_AGREE=3`:
  - edits without a prediction 194-229 tok/s against 136-143;
  - code chat 104-121 against 144-148 (acceptance 0.63-0.76);
  - code at 1 stream 116;
  - the gate reply changes (sha 43223e139685). Rejected.
- A2 `LLAMA_SPEC_ADAPT=1`: gates same, prose at 1 stream -8%, edits unchanged. Rejected.
- A3 `LLAMA_SPEC_CTRL=1`: the gate reply changes; prose and ru at 1 stream -7-10%. Rejected. The A3 variants with
  `LLAMA_DSPARK_GREEDY_CONF` and the pinned cost (14,2,4,1), and A4 `LLAMA_SPEC_COPY_WIDE=127`, are in tonight's queue.

## Rejected and crashed

- fa_loss10 (`GGML_CUDA_FA_SK_MAX_LOSS=10`): the gate reply changes (stream-k partition).
- hcpre_fma (without `GGML_CUDA_HC_PRE_EXACT`): the gate2 top-5 moves.
- skinny64/256 (`GGML_HIP_SKINNY_SPLIT`): the gate reply changes (tip batches of 9-32 rows take the vector path),
  and 4-stream aggregates drop 30-45%. The CUDA crash it first hit (a chunk reading its producer's convert scratch)
  is fixed in b71d51d95.
- gwc (`LLAMA_GRAPH_WIDTH_CACHE=16`): 35-40% slower, and the top-5 moves.
- The fused MUL_MAT_ID gate/up crashed the live model on an assert the test cases never reached (fixed in ed81270a5).
  Fused it is neutral (d2_fuse).
- MoE knobs NC4, RPB4, RPB8, SHORTK 4/8, and eas1m, eas8_inject, inject_batch, draft_mmvf alone: gates same, inside
  the noise. RPB8 lifts code at 4 streams to 289 but costs 3-6% at 1 stream.

## Deployed 2026-12-21 14:10 (operator approved)

`zz-sy-batch3.conf`, deploy-19 (b71d51d95, glm-all fast-forwarded to 097e795fe):
- `LLAMA_EMBD_ALL_SPLIT_EQUAL=8`, `LLAMA_DRAFT_F32_MMVF=1`;
- `LLAMA_FUSED_HC_PRE_BOUNDARY=1`, `GGML_CUDA_HC_PRE_EXACT=1`;
- `LLAMA_ARG_BACKEND_SAMPLING=1`, `LLAMA_SERVER_BS_UNBIND_IDLE=1`;
- `GGML_CUDA_BATCH_COPY_REUSE=1`;
- `LLAMA_SERVER_CKPT_SHORT_TURN=1024`.

On 3 GPUs: the RTX PRO 4000 dropped off the bus at 13:30 (Xid 154) before its arms could run. As c3full against the
P band:
- 1 stream 151/97/112 against 147/93/106 (+3-6%);
- 4 streams 281/178/191 against ~257/173/174 (+9%);
- short turns -33%;
- slot save 2.7x faster (37 ms per 36k seat);
- gates and top-5 identical, acceptance unchanged.

Checks: restore-equivalence 14/14 with these flags (deploy-19, the harness runs CPU-only), `test_backend_sampling_idle`
3/3, test_checkpoint_schedule 4/5 (the 5th, `test_turn_start_checkpoints_survive_pressure`, fails on deploy-4 too).
After the deploy: gate sha caf87a5cbc6d / 7dafc97b1cc7, failed to restore 0 of 7 restores, acceptance 133/193.

The live gate2 top-5 reads `-` -0.0214, Here -4.4522, against -0.0213 / -4.4412 on every fresh trial server. Deploy-4
in production showed the same kind of drift (-4.4471 on 12-20), so it tracks server state (restored seats), not the
flags.

Rollback: remove `zz-sy-batch3.conf`, daemon-reload, restart (back to deploy-4).

## Tonight (2026-12-22 01:00, timer `ds-night`, `tonight.sh`)

`zz-testport.conf` goes in, and `configs7.txt` runs on 8099 with no quiet wait and no stop on requests:
- the RTX PRO 4000 arms if the card answers;
- the rest of the spec arms;
- mem_bcr/mem_slots;
- leave-one-out;
- profiling;
- OEA/top-p.

By 07:40, the testport drop-in comes out and production comes back on 8090 (smoke, failed to restore).
