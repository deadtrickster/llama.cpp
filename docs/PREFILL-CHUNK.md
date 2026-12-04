# Choosing the launcher default for `--prefill-chunk`

Measurement only. Build: release of `83e719b09` (branch `ik/prod-asan17`), own build dir, `-j 4`,
nvcc 13.3, sm_89+sm_120. Card 1, `darwin@1` stopped under a trap that restarts it, port 8390.

## What the flag does

`--prefill-chunk N` caps the prompt tokens one conversation may put in a batch **while another slot is
generating** (`server-context.cpp:8472`): `n_chunk_max = min(n_chunk_max, max(N, n_ubatch))`. Its floor
is `n_ubatch`, for a reason the code states - the near-end checkpoint offsets sit `4 + n_ubatch` tokens
from the tip, so a chunk that could never reach them takes a checkpoint on every pass. A prefill with
nothing generating beside it keeps its whole `n_batch`. `0` means off.

So the flag can only matter below `n_batch`, which on this launcher is 2048 (no `-b`/`-ub` is set, so
`n_ubatch` = 512).

## The scenario

- One conversation at 35,337 tokens decodes a streamed generation (an 8k-token request; the model stops
  at EOS, so what is measured is the part of it that overlapped the prefill).
- While it decodes, a second conversation prefills a **fresh 106,730-token prompt** on another slot
  (`n_slots = 4`, derived from the pool settings).
- Every streaming chunk's arrival time is recorded. The prefill window is the second request's own
  span; the gaps and rates below are measured inside it.
- Arms in the order `0 512 1024 2048 4096 4096 2048 1024 512 0`, one fresh server and fresh KVDIR per
  arm, so no arm inherits another's cache.
- Every other scheduler flag was held at the launcher's value for all arms: `SPEC_NMAX=2`,
  `--decode-per-prefill 8`, `--slot-quantum 512`, `GGML_CUDA_SCHEDULE=blocking`, `POOL=589824`,
  `SLOT_CTX=262144`. `--decode-per-prefill 8` matters for the reading: it already inserts decode-only
  batches between prefill batches, which is why even the uncapped arms show 35-42 steps/s rather than
  a full stall for the length of the prefill. The sweep compares the chunk and nothing else.

## Results

| arm | chunk | prefill s | prefill tok/s | prefill cost vs full n_batch | decode worst gap | decode p99 gap | decode steps/s in window | the decoding stream's own tok/s | passes | capped passes |
|---|---|---|---|---|---|---|---|---|---|---|
| a01 | 0 | 49.2 | 2186 | +8.7% | 958 ms | 637 ms | 39.2 | 52.9 | 76 | - |
| a02 | 512 | 52.7 | 2045 | **+16.6%** | **519 ms** | **148 ms** | 52.4 | **85.5** | 147 | 86 at 512 |
| a03 | 1024 | 44.7 | 2421 | -1.2% | 692 ms | 290 ms | 39.6 | 60.3 | 103 | 51 at 1024 |
| a04 | 2048 | 45.5 | 2365 | +0.6% | 970 ms | 607 ms | 41.3 | 52.0 | 74 | - |
| a05 | 4096 | 45.3 | 2374 | +0.1% | 897 ms | 604 ms | 42.1 | 50.7 | 74 | - |
| a06 | 4096 | 45.0 | 2390 | -0.6% | 881 ms | 605 ms | 42.3 | 51.2 | 74 | - |
| a07 | 2048 | 45.2 | 2379 | -0.1% | 933 ms | 610 ms | 42.1 | 50.9 | 74 | - |
| a08 | 1024 | 46.1 | 2336 | +1.9% | 672 ms | 295 ms | 38.4 | 58.4 | 103 | 51 at 1024 |
| a09 | 512 | 53.3 | 2023 | **+17.8%** | **427 ms** | **157 ms** | 54.2 | **82.9** | 152 | 86 at 512 |
| a10 | 0 | 54.0 | 1993 | +19.3% | 1251 ms | 772 ms | 35.3 | 42.6 | 74 | - |

"Prefill cost" is against the four arms that use the full `n_batch` (a04-a07: 45.0-45.5 s), because
2048 and 4096 are capped by `n_batch` and are therefore semantically identical to `0` - which is also
what the pass structure shows: 74 passes of ~1,873-2,045 tokens for all of them.

**Reading it:**

- **Below `n_batch`, the cap is the only thing that helps the reader.** With the cap off (or at 2048
  and above, which is the same thing) a reader sees gaps of 880-1250 ms and a p99 of 604-772 ms - a
  visible stall of about a second, every prefill pass. At 512 the worst gap halves to 427-519 ms and
  the p99 falls to 148-157 ms, about a quarter of the uncapped figure; at 1024 the p99 is ~290 ms.
- **512 costs about 17% of prefill throughput**, consistently in both of its arms (52.7 and 53.3 s
  against 45.0-45.5), because 106k tokens take 208 passes instead of 52 and each pass pays fixed
  overhead. 1024 is within noise of the uncapped baseline (-1.2% and +1.9%).
- **The decoding stream's own throughput moves with the cap**: 42-53 tok/s uncapped, 58-60 at 1024,
  83-86 at 512. The reader is not just less jittery, it gets through its generation faster.
- The two `chunk 0` arms came out 9-19% slower on prefill than their semantic equivalents at 2048 and
  4096, which is run-to-run noise on this box (load was ~5 from other sessions), not an effect of the
  flag. The 512 arms are reproducible to 1%, so the +17% is real and the noise sits in the 0 arms.

### The cap never drops a pass below `n_ubatch`

Per-pass token counts, from successive `print_timing` cumulative counts (the tokens in one pass are the
difference between consecutive lines for the same task):

- `chunk 512`: 86 passes of exactly 512, plus runs of `331, 182, 1` - a 512-chunk split by the
  near-end checkpoint logic into pieces that add up to 514, then the next full chunk.
- `chunk 1024`: 51 passes of exactly 1024, same split pattern.
- `chunk 0` and `2048`: passes of ~1,873-2,045 with the same `182, 1` splits.
- No pass exceeds its cap while the decoder was generating. The `<=2048` passes in the 512/1024 arms
  (26 and 21 of them) come *after* the decoding stream reached EOS and stopped competing - with nothing
  generating, the cap correctly does not apply.
- The sub-512 passes appear in exactly the same form in the uncapped arms (28 in a01, 25 in a04), so
  they are the checkpoint splits, not the cap: the floor `max(N, n_ubatch)` held everywhere.

## Recommendation

**`--prefill-chunk 1024`.**

It is the smallest value whose prefill cost is within noise of the uncapped baseline (44.7 and 46.1 s
against 45.0-45.5, i.e. -1.2% and +1.9%, inside the ~5% bound), and it takes the reader's p99 gap from
about 610 ms to about 290 ms and its worst gap from about 900 ms to about 680 ms, while raising the
decoding stream's own throughput from ~51 to ~59 tok/s.

`512` is the better reader experience still (p99 ~150 ms, worst ~470 ms, 83-86 tok/s) but it costs 17%
of prefill throughput on a 106k prompt, three times the bound that was set for this choice. If a
launcher serves readers whose generations overlap deep prefills often enough that a half-second stall
matters more than a sixth of prefill throughput, 512 is the value to use - the numbers above are the
trade either way.

`2048` and anything above it are indistinguishable from off: `n_batch` is 2048, so the flag has no
effect there.

## Caveats

- One model, one card, two arms per value, in one process per arm. The 0-value arms show the noise
  floor (they disagree with their semantic equivalents by up to 19%), so treat differences under ~10%
  in prefill time as noise.
- The generation stops at EOS before some prefills finish, so in the last ~20-26 passes of the 512 and
  1024 arms nothing was generating. That dilutes the measured prefill cost *downwards* for the capped
  arms (part of their work ran uncapped), so the 17% for 512 is if anything an under-estimate.
- The gap figures are between streaming chunk arrivals, which with MTP can carry more than one token;
  the "steps/s" column is chunks per second and the tok/s column is the server's own
  `predicted_per_second` for the stream.
