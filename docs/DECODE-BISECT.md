# Decode regression bisect 3b6db2910..b2501b66f: there is none

Measurement only. One worktree at `/build/tmp/decode-profile/bisect/wt`, one Release build dir
(`build-bisect`, sm_89+sm_120, nvcc 13.3, incremental `-j 4`). Card 1, port 8390, production env
(`SPEC_NMAX=2`, `GGML_CUDA_SCHEDULE=blocking`, `POOL=589824`, `SLOT_CTX=262144`, `CACHE_RAM=16384`,
no `--prefill-chunk`), `darwin@1` stopped under a trap that restarts it. Decode is judged on the
server's own `predicted_per_second`; draft acceptance is recorded but does not decide a step.

## Verdict

**The two endpoints measure the same, so there is no bad step in the range to bisect.** At 115k and
at the production depth of ~230k, `3b6db2910` and `b2501b66f` are within 2.5% of each other with
identical acceptance:

| case (1024 tokens decoded) | 3b6db2910 (good) | b2501b66f (bad) | delta |
|---|---|---|---|
| 115k context, run 1 | 154.9 t/s, acceptance 0.7555 | 153.1 t/s, acceptance 0.7555 | -1.2% |
| 115k context, run 2 | 157.5 t/s | 156.9 t/s | -0.4% |
| ~230k context, alone (production shape) | 139.8 t/s, acceptance 0.7884 | 136.4 t/s, acceptance 0.7884 | -2.4% |
| ~490-token context | 197.2 t/s | 194.5 t/s | -1.4% |

(An intermediate arm at ~149k on the bad build gave 136.3 t/s at acceptance 0.809, consistent.)

No commit was tested past the endpoints, because a bisect needs a step that is reproducibly bad, and
none of the 34 commits can be reached that way: the range contains nothing that changes this
workload's decode rate.

## Why the production 43-54 t/s is not a commit regression

Acceptance explains it arithmetically. At 230k with acceptance 0.788 the batch carries about
1 + 2*0.788 = 2.58 tokens per step; with acceptance 0 it carries exactly 1. Same step time, so:

    136.4 t/s / 2.58 = 52.9 t/s

which is inside the reported 43-54 band. That is the signature of **MTP draft acceptance collapsing
to zero**, not of extra work: the GPU keeps doing a full step (hence "GPU 89% busy, CPU idle") and
emits one token per step instead of 2.6.

And the collapse is not from this range: production saw acceptance 0.00 on the **good** build too
(task 1487, reported during this session). So the acceptance-zero condition is pre-existing and
belongs to the state of that particular conversation, not to a commit between `3b6db2910` and
`b2501b66f`. That is the thing worth chasing next, and it needs the task's own log next to a
`/metrics` read of `spec_decode_num_draft_tokens_total` and acceptance while it happens.

## Does `--prefill-chunk 1024` make acceptance worse on top?

Two arms on the bad build, each a 33k conversation streaming a generation while a fresh ~100k prompt
prefills on another slot:

| arm | prefill | prefill tok/s | decode worst gap | decode p99 gap | decoding stream's acceptance |
|---|---|---|---|---|---|
| `--prefill-chunk 0` (off) | 45.4 s | 2370 | 936 ms | 619 ms | 0.7845 |
| `--prefill-chunk 1024` | 44.3 s | 2432 | 644 ms | 289 ms | 0.7601 |

The cap costs 3% of acceptance, which is inside the spread this workload shows between arms
(0.755-0.809 across the runs above), and it more than halves the reader's p99 gap (619 -> 289 ms) at
no prefill cost. It does not make acceptance worse in any way that matters.

## Caveats

- One card, one model, one seeded history per depth; the same history and the same prompts were used
  for every step, so acceptance is comparable across them.
- The ~230k depth is a concatenation of the harness histories; the prompt the server saw was 230,220
  tokens (reported as `prompt_n`), against a `SLOT_CTX` of 262,144.
- Two arms per endpoint where the numbers are quoted as ranges; the rest are single arms.
- The harness measured with the streaming/JSON API; a step here is one server decode, so the
  arithmetic above (tokens per step from acceptance) is exact rather than estimated.
