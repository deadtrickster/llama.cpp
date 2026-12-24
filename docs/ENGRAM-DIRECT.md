# Engram / PLE rows off the page cache (`LLAMA_ENGRAM_DIRECT`, `[engram-direct]`)

DeepSeek V4.1's Engram table and darwin's (qwen4exp) PLE n-gram table are lookup tables too large to keep in RAM:
209 GB (`per_layer_token_embd.weight`, Q8_0 x 256, 272-byte rows, 768M rows) and 28.8 GB (IQ4_NL x 160, 90-byte
rows, 320M rows). Every token gathers a few dozen rows at hashed, effectively random positions. This flag reads
those rows with O_DIRECT into a bounded row cache instead of through the page cache. Default off.

Design after Mia TensorFold's DeepSeek V4.1 Engram reader (`docs/learned-from.tsv`, patches 0046 and 0057); the
code is ours.

## How rows are found and read without the flag

- DeepSeek V4.1 (`src/models/deepseek41.cpp`). Two Engram modules, 24 heads each: every token hashes its 4-gram
  history into 24 row ids per module (`engram_hash`: rolling XOR of token ids times per-layer multipliers, modulo
  a per-head prime, plus the head's offset). `set_input` hashes both modules, calls `llama_prefetch_rows` on all
  48 x n_tokens ids (`madvise(WILLNEED)` per row, on a worker with `LLAMA_PREFETCH_ASYNC=1`, or N touching threads
  with `LLAMA_PREFETCH_TOUCH=N`), then sets the ids. The graph gathers with `ggml_get_rows` on the mmapped table
  (`--ple FILE` names the shard; `-ot per_layer_token_embd.weight=CPU` keeps it on the host), so the gather runs on
  the CPU in the first split and every row not yet resident is a major page fault inside it. A row costs a 4 KiB
  page plus readahead, and the pages stay in the page cache next to the mmapped CPU experts.
- qwen4exp (`src/models/qwen4exp.cpp`). 16 ids per token (3-gram, 8 heads per shift, `qwen4exp_ple_ids`). With
  mmap the path is the same as above. With `--load-mode none` (darwin on the Strix Halos) the file is never mapped:
  `llama_pread_rows` (`src/llama-pread.cpp`) sorts and dedups the ids, merges adjacent rows, reads single rows
  with buffered `pread` (spans of 64 KiB and more through an O_DIRECT bounce), optionally announces them with
  `POSIX_FADV_WILLNEED` (`LLAMA_PREAD_WILLNEED`), splits the sorted list over threads (`LLAMA_PLE_GATHER_SORTED`),
  and dequantizes into an F32 input that replaces the `get_rows`. `LLAMA_PLE_PREFETCH_NEXT` gathers the next
  chunk's announced rows while the current graph runs; `LLAMA_PLE_VERIFY_HINT` announces a verify batch during the
  draft. The buffered reads still fill the page cache.

## With the flag

`llama_engram_cache` (`src/llama-engram-cache.{h,cpp}`):

- The model opens the table's file with O_DIRECT (alignment from `statx(STATX_DIOALIGN)`, probed down to 4 KiB)
  and wraps an anonymous `MAP_NORESERVE` slot array in a host tensor of the table's type (`ple_cache_t`).
- `set_input` hands the ubatch's ids to `map()` (DeepSeek: both modules in one call). Each id is looked up in an
  open-addressing table; hits are rewritten to their slot, misses get a slot and are deduplicated.
- Misses are sorted by offset, coalesced into aligned reads (adjacent rows share a block, up to 128 KiB), and
  submitted as one io_uring batch, `LLAMA_ENGRAM_QD` in flight (raw syscalls, no liburing). Where io_uring is
  refused (seccomp, `io_uring_disabled`) a pool of `LLAMA_ENGRAM_THREADS` pread threads runs the same list. A short
  or failed direct read is retried with buffered `pread`; a row that cannot be read aborts with its offset.
- Rows are copied from the aligned staging into their slots, and the graph's `get_rows` reads the slot tensor. Same
  CPU kernel over the same bytes, so the output is bit-identical by construction.
- Two LRU lists. A ubatch of more than `LLAMA_ENGRAM_DEMAND_TOKENS` tokens is bulk (prefill): its new rows enter
  the bulk list, which keeps at most `LLAMA_ENGRAM_BULK_PCT` of the cache and is evicted first. Decode rows enter
  the demand list, and a decode hit promotes a bulk row. So a long prefill cannot flush the decode working set.
- The slots of the current and the previous `map()`, and of warm reads in flight, are pinned. The slot array is
  sized for the cache plus four batches of `LLAMA_ENGRAM_MAX_UBATCH` tokens; graph build refuses a larger ubatch.
- Warm (`LLAMA_ENGRAM_WARM`, on with the cache): `llama_ple_hint` (the server's next prompt chunk, the draft's
  verify batch) queues the announced ids; after the current batch's map they are read on a worker with its own
  io_uring into bulk slots marked pending. A map that finds a pending row waits for it. Warm never evicts a pinned
  row and queues at most one batch. Wired for qwen4exp, where the hint already exists; DeepSeek has no hint yet,
  so its reads stay synchronous in `set_input`.
- `LLAMA_ENGRAM_KEEPALIVE_MS`: while batches keep arriving (250 ms hold), one 4 KiB O_DIRECT read whenever the
  device has been idle that long, so NVMe APST does not put it to sleep between decode steps.
- The consumer is the CPU `get_rows`, so the slots are plain host memory. Pinning them would only help a device
  gather, which neither model uses.
- One INFO line at load, one a minute while reading, one at exit:
  `[engram-direct] stats: maps, ids, hit %, rows read, reads, MiB, evicted, resident, ms reading, rows warmed`.

| env | default | meaning |
|---|---|---|
| `LLAMA_ENGRAM_DIRECT` | 0 | 1 = on (deepseek41, qwen4exp) |
| `LLAMA_ENGRAM_CACHE_ROWS` | 524288 | rows kept between batches |
| `LLAMA_ENGRAM_CACHE_MIB` | - | the same in MiB, converted per table; overrides rows |
| `LLAMA_ENGRAM_BULK_PCT` | 25 | share of the cache prefill rows may keep |
| `LLAMA_ENGRAM_DEMAND_TOKENS` | 32 | a ubatch of more tokens is bulk |
| `LLAMA_ENGRAM_IO` | auto | `uring` or `pool` |
| `LLAMA_ENGRAM_QD` | 128 | io_uring reads in flight |
| `LLAMA_ENGRAM_THREADS` | 32 | pread pool size (4 when io_uring works, for retries) |
| `LLAMA_ENGRAM_WARM` | 1 | read announced rows ahead (qwen4exp) |
| `LLAMA_ENGRAM_KEEPALIVE_MS` | 0 | keepalive interval, 0 = off |
| `LLAMA_ENGRAM_MAX_UBATCH` | 8192 | largest ubatch the slots can pin |

Memory: 524288 rows are 136 MiB of DeepSeek rows (45 MiB of darwin rows), plus about 20 bytes of bookkeeping per
slot. The batch slots are address space and only become resident when a batch that large runs.

## Tests

- `test-llama-engram-cache` (ctest, behavior): Q8_0 tables of 272- and 170-byte rows behind unaligned headers,
  300 random batches per arm (duplicates, adjacent rows, the table's last rows), io_uring and pread, caches of 0,
  3000, 50000 and 524288 rows. Every slot equals the file bytes, the previous batch's slots survive the next map,
  CPU `get_rows` over the slots equals `get_rows` over the table, no decode row is re-read after 60000 prefill rows,
  and the file has 0 pages in the page cache afterwards.
- `scripts/engram-direct/e2e.sh` (run on the Spark CPU build): synthetic deepseek41-moe and qwen4exp-moe
  from `test-llama-archs`. Perplexity logits and a 64-token greedy completion are byte-identical to the mapped table
  for every arm; a copy with the table zeroed changes the logits.
- `scripts/engram-direct/server-warm.sh`: llama-server on the synthetic qwen4exp at `-b 16`, so every prompt
  chunk announces the next; greedy text equals the mapped table with warm on and off, and warm reads rows ahead.
- `bench-engram-cache`: the reader alone on a real table, mmap faults vs `madvise(WILLNEED)` vs the cache.

## Reader measurements

### DGX Spark, DeepSeek V4.1 Engram shard (209 GB, 272-byte rows, internal NVMe, 512-byte blocks)

`bench-engram-cache`, 48 ids per token (2 modules x 24), uniform random rows (no reuse inside a pass), 16 copy
threads. Every arm starts with the shard dropped from the page cache. Pass 1 is cold; pass 2 replays the same ids
(warm). mmap = page faults at `MADV_RANDOM`, as the lazy table runs today; willneed = `madvise(WILLNEED)` per row
first, synchronously, then the copy; direct = the row cache, io_uring qd 64 (the default is now 128, see the qd
table), 524288 rows, bulk 25%. p50 per batch:

| batch | ids | mmap cold | willneed cold | direct cold | mmap warm | direct warm | device MiB mmap / direct |
|---|---|---|---|---|---|---|---|
| decode, 1 token | 48 | 4.21 ms | 0.38 ms | 0.37 ms | 0.006 ms | 0.002 ms | 80 / 14 (400 batches) |
| verify, 4 tokens | 192 | 2.05 ms | 0.98 ms | 1.22 ms | 0.26 ms | 0.27 ms | 240 / 42 (300) |
| 4 streams x 4 | 768 | 7.24 ms | 3.24 ms | 3.64 ms | 0.55 ms | 0.29 ms | 637 / 113 (200) |
| prefill 512 | 24576 | 261 ms | 97 ms | 109 ms | 0.41 ms | 108 ms | 2030 / 360 (20) |
| prefill 4096 | 196608 | 2015 ms | 794 ms | 833 ms | 2.1 ms | 822 ms | 4838 / 863 (6) |

- A row costs 4 KiB plus readahead through mmap, 512-1024 bytes direct: 5.6x fewer device bytes, no page cache.
- Cold, direct at qd 64 is 1.7-11x faster than faults and trails synchronous WILLNEED advice by 5-24% (except at
  1 token). At qd 128 the prefill batches take 718 and 97 ms, against WILLNEED's 794 and 97. The device tops out
  near 270k reads/s.
- Warm prefill passes miss in the cache by design: 20 x 24576 ids is past the 131072-row bulk share. mmap warm is
  the page cache holding 2-5 GB of the shard. Under a 4 GiB memory limit (`systemd-run -p MemoryMax=4G`) mmap's
  warm 4096 pass reads the 4.8 GB again (2102 ms); direct is unchanged (823 ms).

io_uring queue depth, cold (`spark-qd.sh`), p50 per batch:

| ids | qd 32 | 64 | 128 | 256 | 512 | 1024 | pread pool 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| 196608 | 1259 ms | 830 | 718 | 722 | 723 | 729 | 878 | 739 |
| 24576 | 163 ms | 109 | 97 | 97 | 97 | 98 | 114 | 99 |
| 768 | 5.1 ms | 3.8 | 3.6 | 3.8 | 3.8 | 3.7 | 5.8 | 5.9 |

Keepalive, 48-id cold batches after an idle gap (APST on, `default_ps_max_latency_us` 100000): 200 ms gap, p50
2.29 ms without and 0.54 ms with `LLAMA_ENGRAM_KEEPALIVE_MS=25`; 30 ms gap 0.53 / 0.48; no gap 0.39 / 0.39.

### lubuntu3 (Strix Halo), darwin's PLE table (28.8 GB, 90-byte rows, LUKS root NVMe)

Reader alone (`lu3-bench.sh`, 16 ids per token, production stopped, cold pass, p50 per batch): 1 token 3.10 ms mmap,
0.34 willneed, 0.34 direct; 512 tokens 101 / 69 / 97 ms; 2048 tokens 366 / 241 / 250 ms. The drive serves about
130k random reads/s in short bursts and drops to about 20k/s in long ones (4096-token batches: willneed and direct
3.3-3.7 s), so on this box what matters is how many rows reach the device at all.

Server A/B (`lu3-run.sh`, `lu3-run-w.sh`): production flags from the launcher (`--load-mode none`, so arm A is the
pread gather with `LLAMA_PLE_PREFETCH_NEXT`, `LLAMA_PREAD_WILLNEED`, `LLAMA_PLE_GATHER_SORTED=8`,
`LLAMA_PLE_VERIFY_HINT`), `--cache-ram 0 --cache-tier-disk-mib 0`, the PLE shard dropped from the page cache before each
load, `client.py` pp and decode modes, arms interleaved, 2 loads each, medians.

| request | A pread | E cache, no warm | W cache + warm | F W, 8 GiB cache, bulk 100% |
|---|---|---|---|---|
| pp8k first (cold) | 1021 / 1259 | 1127 | 1199 | 1280 |
| pp8k second | 1285 / 1334 | 1349 | 1313 | 1325 |
| pp32k first | 1334 / 1338 | 1259 | 1335 | 1335 |
| pp32k second | 1328 / 1337 | 1235 | 1320 | 1332 |
| chat_32k prefill | 1295 / 1284 | 1204 | 1288 | 1300 |
| decode chat_short | 44.1 / 45.9 | 45.1 | 47.7 | 48.3 |
| decode chat_8k | 45.0 / 44.8 | 47.3 | 42.6 | 43.5 |
| decode chat_32k | 41.8 / 38.3 | 34.0 | 51.3 | 52.5 |
| decode exact_32k | 51.1 / 50.3 | 48.7 | 49.4 | 50.6 |

Prefill in tok/s, decode in tok/s per stream with MTP. A has two figures, from the E window and the W/F window.

- Without warm the cache lost 5-7% at 32k (the reads sat on the critical path that prefetch-next hides). With warm
  it is at parity; F is within 1% of A or above it in every prefill row.
- Page cache held by the PLE shard after a load: A 268-1115 MiB, W and F 0-12 MiB.
- W read 619 MiB from the device per pp load (93.5% of ids hit, 928k rows warmed ahead); F 159 MiB (97.7% hit).
- RssAnon: A 5.0-5.2 GB, W 5.0-5.3, F 8.1-8.3. F's extra 3 GB was bookkeeping sized for the 95M-slot capacity,
  fixed afterwards (8716154ba); the A/B binaries predate that fix.
- decode: within the ±5% noise except chat_32k, where W and F run 51-52 against A's 38-42 in both windows. Two
  loads per arm, so this is a lead, not a result.
- Greedy texts: exact_32k is the same text in every arm. exact_short and exact_8k already give two different texts
  across A's own two loads (MTP and batching), so they cannot compare arms; bit-exactness rests on the synthetic
  tests above.

## Deployed: darwin on spark2 (2026-12-21)

`LLAMA_ENGRAM_DIRECT=1 LLAMA_ENGRAM_WARM=1 LLAMA_ENGRAM_CACHE_MIB=2048 LLAMA_ENGRAM_BULK_PCT=100` on
`--load-mode none` (`scripts/engram-direct/spark2-start.sh`; the box has about 11 GB available, so 2 GiB rather than
lubuntu3's 8). Fresh chat requests (`ttft.py`, random nonce), two each:

| prompt | before: TTFT / prefill | after |
|---|---|---|
| 8k | 6.06-6.41 s / 1429-1464 tok/s | 6.01-6.09 s / 1454-1455 tok/s |
| 32k | 22.78-22.98 s / 1464-1469 tok/s | 23.08-23.22 s / 1455-1458 tok/s |

Both needles answer correctly. The PLE byte range of shard 2 holds 0 MiB of page cache after the runs (`pcached.c`).
RssAnon 4.46 GB.
