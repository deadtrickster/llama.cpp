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
