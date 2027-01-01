# Host memory ledger, lu1 darwin-fork, 2027-01-01 21:00

Live reading of the production server on `lubuntu1`, read-only: `pid=$(systemctl --user show -p MainPID --value
darwin-fork)` = 3728490 (s26 5424fc4c67), `/proc/pid/smaps`, `smaps_rollup`, `/proc/meminfo`,
`/sys/class/drm/card0/device/mem_info_*`, and `http://127.0.0.1:18091/metrics`. Nothing on the halos was
restarted; no environment was printed.

## Summary

| | kB | GiB |
|---|---|---|
| Rss (smaps_rollup) | 6162832 | 5.88 |
| Pss / Pss_Anon / Pss_Shmem | 6158398 / 4930352 / 1212468 | |
| Shared_Clean + Shared_Dirty | 4880 | 0.005 |
| Locked | 3407872 | 3.25 |

`/proc/meminfo`: MemTotal 129461924, MemFree 1196260, **MemAvailable 3610456 (3.44 GiB)**, Cached 4257628,
Mlocked 3409940, Unevictable 3475476, Shmem 1280848, AnonPages 5174488, KReclaimable 630140 (SReclaimable),
SUnreclaim 341852, CmaFree 0.

`/sys/class/drm/card0/device`: **mem_info_gtt_used 119768915968 (111.54 GiB)** of 128849018880 (120 GiB),
mem_info_vram_used 208359424 (0.19 GiB) of 2147483648 (2 GiB).

Class totals (765 mappings, 6162840 kB Rss): mlocked pools 3328.0 MiB (3 mappings); `/dev/zero (deleted)` shmem
1024.1 MiB (93, ROCm `hipHostMalloc` pinned host); `/memfd:llama-ingest-ring` 160.0 MiB Rss / 320.0 MiB VA
(10, 5 rings); `[heap]` 838.9 MiB; anon plain 541.5 MiB Rss / 891.5 MiB size (54 = glibc mmap'ed chunks
708.6 MiB by `mallinfo2 hblkhd` + three non-main arena heap blocks 180.3 MiB); anon `MADV_DONTFORK` 91.7 MiB (5);
thread stacks 7.4 MiB Rss / 840.4 MiB VA (24 VMAs, merged); file libs 26.8 MiB (222); `/dev/dri/renderD128`
0 Rss / 114208.2 MiB VA (340, the GTT BOs); `/dev/accel/accel0` 64 MiB; PROT_NONE 3917.7 MiB.

## Mappings with Rss over 16 MiB (32 mappings, 5763.6 MiB Rss)

`Shared` is Shared_Clean + Shared_Dirty: every mapping but the libraries is private to the process.

| address range | perms | kB size | Rss kB | MiB | Locked kB | Shared kB | name | owner |
|---|---|---|---|---|---|---|---|---|
| `766380000000-766400000000` | rw-p | 2097152 | 2097152 | 2048.0 | 2097152 | 0 | [anon: mlocked] | state arena (`common.cpp` `state_buf_pool`, mmap+POPULATE+mlock); gauge `state_arena_cap_bytes` 2147483648, 670 MiB in use, peak 2044 |
| `5de95b7b2000-5de9bbcef000` | rw-p | 1578228 | 858984 | 838.9 | 0 | 0 | [heap] | glibc main arena (brk); in use 839.2 MB, free 791.2 MB (`glibc_heap_*`) |
| `764728200000-764758200000` | rw-p | 786432 | 786432 | 768.0 | 786432 | 0 | [anon: mlocked] | row prefetch arena, `cache_buf_pool(region_t, 768 MiB)` from `[mem-static] row prefetch arena: 768 MiB, one region, prefaulted and locked`; gauge 805306368, 0 in use, peak 766.6 |
| `764f7c800000-764fa4c24000` | rw-s | 659600 | 659600 | 644.1 | 0 | 0 | /dev/zero (deleted) | **token_embd.weight** in ROCm0's pinned host buffer: 675430400 B = 2560x248320 Q8_0; `LLM_TENSOR_LAYER_INPUT` -> `cpu_buft_list` whose first buft is `ggml_backend_dev_host_buffer_type` (`llama-model.cpp:2024`, `1394`) -> `ggml_cuda_host_malloc` (`ggml-cuda.cu:224`) |
| `766360000000-766380000000` | rw-p | 524288 | 524288 | 512.0 | 524288 | 0 | [anon: mlocked] | l2 group-read region, `cache_buf_pool::make_shared_static(8 x 64 MiB)`; gauge cap 536870912, 131.8 MiB in use, 380.3 idle, peak 496 |
| `76471d800000-76472582f000` | rw-s | 131260 | 131260 | 128.2 | 0 | 0 | /dev/zero (deleted) | pinned host 128.2 MiB, **unnamed**: no host-buft site in the tree produces it (the four are token_embd 644, CPU compute 108.4, `buf_output` 23.0, moe-cache off) |
| `764711400000-76471806b000` | rw-s | 111020 | 111020 | 108.4 | 0 | 0 | /dev/zero (deleted) | CPU-backend compute/input buffer on the device host buft (`llama-context.cpp:729-735`); plan line "context, fixed, host (compute, outputs) 108.3 MiB" |
| `7647073fe000-76470c3ff000` | rw-p | 81924 | 81924 | 80.0 | 0 | 0 | [anon] | glibc mmap'ed chunk 80 MiB (request path; did not exist 15 min earlier) |
| `76635c85f000-766360000000` | rw-p | 56964 | 56940 | 55.6 | 0 | 0 | [anon] | glibc mmap'ed chunk 55.6 MiB |
| `76487d6b3000-764883fb6000` | rw-p | 107532 | 40728 | 39.8 | 0 | 0 | [anon] | glibc mmap'ed chunk 105 MiB, 39.8 MiB touched (new since 20:45) |
| `764f76ffe000-764f79400000` | rw-p | 36872 | 36872 | 36.0 | 0 | 0 | [anon] | glibc mmap'ed chunk 36 MiB |
| `766413e00000-766415e00000` | rw-s | 32768 | 32768 | 32.0 | 0 | 0 | /memfd:llama-ingest-ring (deleted) | ingest receive ring 1 of 5, lo half populated (`server-ingest.cpp`, `[admit] 5 receive rings of 32 MiB`) |
| `766417e00000-766419e00000` | rw-s | 32768 | 32768 | 32.0 | 0 | 0 | /memfd:llama-ingest-ring (deleted) | ingest ring 2 of 5 |
| `76641be00000-76641de00000` | rw-s | 32768 | 32768 | 32.0 | 0 | 0 | /memfd:llama-ingest-ring (deleted) | ingest ring 3 of 5 |
| `76641fe00000-766421e00000` | rw-s | 32768 | 32768 | 32.0 | 0 | 0 | /memfd:llama-ingest-ring (deleted) | ingest ring 4 of 5 |
| `766423e00000-766425e00000` | rw-s | 32768 | 32768 | 32.0 | 0 | 0 | /memfd:llama-ingest-ring (deleted) | ingest ring 5 of 5 |
| `7647defff000-7647e0c00000` | rw-p | 28676 | 28676 | 28.0 | 0 | 0 | [anon] | glibc mmap'ed chunk 28 MiB |
| `764850dc2000-7648529c3000` | rw-p | 28676 | 28676 | 28.0 | 0 | 0 | [anon] | glibc mmap'ed chunk 28 MiB |
| `764890c54000-764892800000` | rw-p | 28336 | 28336 | 27.7 | 0 | 0 | [anon] | glibc mmap'ed chunk 27.7 MiB |
| `764777512000-764778e00000` | rw-p | 25528 | 25528 | 24.9 | 0 | 0 | [anon] | mmproj CPU compute buffer 24.93 MiB (`mtmd_context: CPU compute buffer size = 24.93 MiB`, plain CPU buffer type) |
| `766528000000-76652a753000` | rw-p | 40268 | 24724 | 24.1 | 0 | 0 | [anon] | glibc non-main arena heap: committed part of a 64 MiB block (tail `76652a753000-76652c000000` PROT_NONE 25268 kB) |
| `764872600000-764873cf9000` | rw-s | 23524 | 23524 | 23.0 | 0 | 0 | /dev/zero (deleted) | `buf_output` on the host buft (`llama-context.cpp:4517`), `n_outputs_max` 6 x vocab 248320: logits + logits/probs + candidates ~ 23.8 MB |
| `76488dfeb000-76488f414000` | rw-p | 20644 | 20644 | 20.2 | 0 | 0 | [anon] | glibc mmap'ed chunk 20.2 MiB |
| `764885fba000-7648873bb000` | rw-p | 20484 | 20484 | 20.0 | 0 | 0 | [anon] | glibc mmap'ed chunk 20 MiB |
| `764887bbc000-764888fbd000` | rw-p | 20484 | 20484 | 20.0 | 0 | 0 | [anon] | glibc mmap'ed chunk 20 MiB |
| `76488a3be000-76488b7bf000` | rw-p | 20484 | 20484 | 20.0 | 0 | 0 | [anon] | glibc mmap'ed chunk 20 MiB |
| `764f74000000-764f75256000` | rw-p | 18776 | 18776 | 18.3 | 0 | 0 | [anon: MADV_DONTFORK] | **unknown**: 5 equal 18.3 MiB private mappings with `dc`; no `madvise(MADV_DONTFORK)` anywhere in the tree, so a library (ROCm) owns them |
| `764f7aa00000-764f7bc56000` | rw-p | 18776 | 18776 | 18.3 | 0 | 0 | [anon: MADV_DONTFORK] | same, 2 of 5 |
| `764fa5a00000-764fa6c56000` | rw-p | 18776 | 18776 | 18.3 | 0 | 0 | [anon: MADV_DONTFORK] | same, 3 of 5 |
| `766404400000-766405656000` | rw-p | 18776 | 18776 | 18.3 | 0 | 0 | [anon: MADV_DONTFORK] | same, 4 of 5 |
| `766405a00000-766406c56000` | rw-p | 18776 | 18776 | 18.3 | 0 | 0 | [anon: MADV_DONTFORK] | same, 5 of 5 |
| `766400000000-766402562000` | rw-p | 38280 | 17440 | 17.0 | 0 | 0 | [anon] | glibc non-main arena heap: committed part of a 64 MiB block (tail `766402562000-766404000000` PROT_NONE 27256 kB) |

There is a third non-main arena heap just under the 16 MiB Rss line: `766534000000-76653a7a0000` 106112 kB
committed, Rss 15920 kB, tail `76653a7a0000-76653c000000` PROT_NONE 24960 kB (a 128 MiB block). The three arena
heaps hold 106112 + 40268 + 38280 = 184660 kB (180.3 MiB) committed, 65.8 MiB resident.

## Mappings over 16 MiB of size with Rss under 16 MiB (VA only, or sparse)

- amdgpu BOs (`/dev/dri/renderD128`, 0 Rss): 82640896 kB (78.8 GiB), 22020096 (21.0 GiB), 5505024 (5.25 GiB),
  1835008, 884736, 772096, 667648, 458752, 368640, 256000, 151552, 143360, 102400 x2, 86016, 83968, 73728,
  38912 x2, 32768 x3, 26624, 24576, 22528, 20480 x2, 16384; plus one 65536 kB `/dev/accel/accel0` BO.
- glibc mmap'ed chunks, touched part only: 102380 kB size / 11916 Rss, 33256 / 9136, 24836 / 7976, 16636 x2 / 136
  and 252 (reserve-graph meta buffers).
- thread stacks (`gu`): 213096 kB / 2352 Rss, 106548 / 780, 81960 / 664, 49176 / 580, 40980 x2 / 440 and 280,
  32784 x3, 24588 x3, 16392 x7 - 840 MiB VA for 7.4 MiB resident.
- PROT_NONE: 3906944 kB `nr` reservation plus the arena tails above (27256, 25268, 24960) and 22748 kB inside
  libhipblaslt.
- ingest rings: the five `hi` halves, 32768 kB each, not populated.
- ROCm libraries: librocroller 105132 + 38864, libLLVM 66988 + 40092, libclang-cpp 51584, libggml-hip 120032 +
  19656, libamdhip64 21124, librocblas 16428 (r-xp code/data, 0-2 MB resident each).

## What the server's own lines and gauges say at the same moment

`[mem]` (pid 3728490, uptime 969 s): `rss 5.8 GiB | state bufs in use 0.7 GiB in 22 | staging 0.0 | glibc heap
in use 0.8, free 0.8, mmapped 0.7 GiB | anon 4.7, shmem 1.2, locked 3.2, swap 0.0 GiB | gpu runtime 0.6 GiB
(pool 0.4)`; state arena `670 of 2048 MiB in use, peak 2044`; `snapshot planes: 359.4 MiB`; `l2 reserve: 8 MiB,
0 in use`.

`[mem-plan]`: device `weights 78.81, state 29.17 (33.34 KiB per cell over 917504 cells), compute 0.55 GiB (vision
0.27)`; `host buffers 0.75 GiB` (= token_embd 644.1 + CPU compute 108.3); `MemAvailable now 3.47, lowest 3.12 GiB
2100 s ago (rss 6.00 then) | at a 2048 MiB margin: +32768 cells, -c 950272 | floor predicted 3.88, lowest 3.12
(-0.75)`. Startup lines that fix the rest: `[mem-static] state arena 2048, group-read region 512, direct-write
buffers 6 x 8 MiB`; `server buffers at their caps: row prefetch 768.0, http bodies 256.0, media store 256.0,
mmproj 24.9 host + 1130.9 device`; `kept graphs, host 184.4 (target 8 x 22.5, mtp 8 x 0.6)`;
`device graph map ROCm0 140.0 (target 8 x 17.1, mtp 8 x 0.4)`; `host spares 128.0`; `PLE row prefetch 80.0`;
`KV cells' bookkeeping, host 322.4 (368 B per cell)`; `request path growth (arenas, stacks) 512.0`;
`device runtime pools 631.8`; and the graph map in use: `cuda-graph-stats: ... map 64 (63 captured)` (log) with
`graph_map_entries 64` of a 64 cap - the plan prices 8 captured graphs a context, the map holds 63.

Gauges: `graph_kept_bytes` target 66543933 (63.5 MiB), draft 51444925 (49.1 MiB), caps 64 MiB each, 3 graphs each
now; `graph_map_bytes 563040` (0.54 MiB) of a 64 MiB cap; `media_store_bytes 0` (cap 256 MiB, peak 120.6);
`media_embd_hot_bytes 51548160` (49.2 MiB of 64 MiB, 4 entries); `ple_prefetch_bytes 16640960` (peak 56.2 of 80);
`http_admitted_bytes 0` (peak 1.5 MiB); `glibc_heap_in_use_bytes 879987088`, `free 829630064`,
`mmapped 743018496`; `process_rss_bytes 6259187712`, `process_anon_bytes 5005635584`.

## The kernel side that counts against MemAvailable

- **GTT 111.54 GiB** — the process's 340 `renderD128` mappings are 114208 MiB VA, i.e. the GTT is all of this
  process. On a unified halo GTT is system RAM. Named by the server: weights 78.81 + KV state 29.17 + compute
  0.55 + mmproj device 1.13 + runtime pools 0.63 + checkpoint snapshot planes 0.36 + graph map 0.14 = 110.8 GiB;
  residue ~0.7 GiB (hipBLASLt/rocBLAS workspaces and the load-time warm-up's uncounted growth).
- **Mlocked 3.25 GiB** (3409940 kB box-wide) = the three `lo` pools (3407872 kB) + 2 MB elsewhere.
  Unevictable 3475476 kB.
- **Shmem 1251 MiB** box-wide (1280848 kB), this process `RssShmem` 1212468 kB = 1024.1 pinned host buffers +
  160.0 ingest rings. No swap, so not reclaimable.
- The process therefore holds ~111.5 (GTT) + 3.25 (mlocked) + 1.18 (shmem) = 116 GiB of the 123.5 GiB RAM;
  its Rss (5.88 GiB) is only what is mapped into it.

## Ranked cuts (excluding the glibc heap and the fixed pools)

MiB as measured or as the server's own gauge, and how each would be done. Siblings hold the glibc free heap
(free 791.2 MB) and the fixed pools (arena 2048, row prefetch 768, read region 512, media 256, http 256,
media-embd hot 64, PLE prefetch 80, l2 reserve 8), so none of those is listed.

1. **mmproj vision tower resident for text traffic — 1155.8 MiB (1130.9 device + 24.9 host).** The projector is
   loaded at start (`load_model: loaded multimodal model`) into device buffers plus the 24.93 MiB CPU compute
   buffer, and `media_store_bytes` is 0 with `media_embd_bytes` on disk: no image has been served since the
   start. How: load the mmproj on the first request that carries an image and unload it after an idle window
   (mtmd has no unload path today; the least invasive form is a second, image-only process or a lazy mtmd init
   behind the existing `--mmproj` flag). Largest single cut on the box; a feature, not a small change.
2. **KV cells' bookkeeping — 322.4 MiB host (368 B/cell over 4 cells objects, a plan line only).** The pieces:
   `pos` 4 B + `ext` ~8 + `shift` 4 + `seq` `std::bitset<LLAMA_MAX_SEQ>` 8 + `used_bits` 0.125 + `seq_bits` per
   live id + **`seq_pos` slab 40 B/cell per object** - a `std::set` node for an 8 B `(pos, cell)` pair, allocated
   for `n_cells` nodes in `llama_kv_node_pool::grow`. How: replace the seq_pos sets with a compact sorted array
   of `(pos, cell)` pairs (8 B an entry) or a per-seq bitset + position, ~30 B/cell x 4 objects = **~110-140 MiB**;
   `seq` as one byte when `n_seq_max <= 8` another **~29 MiB**. Hot path, not small.
3. **Kept graphs, host — 112.6 MiB by the gauge (target 63.5 in 3 graphs = 22.2 MiB each, draft 49.1 in 3 =
   17.1, at a 64 MiB cap each); the plan prices the cap, target 8 x 22.5 + mtp 8 x 0.6 = 184.4 MiB.** How:
   `LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB=16` (two contexts -> 32 MiB, **~80 MiB**), or `LLAMA_GRAPH_WIDTH_CACHE_CTX`
   to leave the MTP context out (**~49 MiB**), or `LLAMA_GRAPH_WIDTH_CACHE_MAX=2` (**~39 MiB**). Each costs a
   graph rebuild when a width comes back; tokens unchanged. No code change; I did not set a new default (a perf
   call for the deploy).
4. **checkpoint snapshot planes — 359.4 MiB (GTT/RAM), a plan line "measured after the last run" (479.2 MiB at
   20:45).** Lazy: a run holds the columns its decodes asked for. How: cap the planes or the snapshot depths
   taken per pass (server ckpt config), or stop asking for snapshots on turns that are not checkpoints.
5. **device graph map — priced 140.0 MiB (GTT/RAM, target 8 x 17.1 MiB + mtp 8 x 0.4 hipGraphExec), but the
   map holds 64 entries, 63 captured** (log `map 64 (63 captured)`, `graph_map_entries 64` of a 64 cap,
   `GGML_CUDA_GRAPH_MAX=64`, `GGML_CUDA_GRAPH_KEEP_S=10`; node properties are only 0.54 MiB,
   `graph_map_bytes 563040`). Either the small-width execs are far smaller than the warm-up's 17.1 MiB graph or
   the plan under-prices the map by up to ~0.9 GiB - the GTT residue after every named line is 0.75 GiB, which
   bounds what the map and the runtime really hold. How: lower `GGML_CUDA_GRAPH_MAX` (8-16 entries) and/or
   `GGML_CUDA_GRAPH_KEEP_S`; an evicted entry costs one re-capture when that width returns. Fix the plan to
   price the measured captured count, not the warm-up's 8, so the number is visible on the next start.
6. **load-time pinned staging — ~250-600 MiB transient.** `llama-model-loader.cpp` allocates 4 x (64 MiB +
   alignment) upload host buffers when `--load-mode none` and a whole-tensor staging buffer: VmHWM is above Rss
   for this reason and the lowest MemAvailable of a start pays it. How: 4 -> 2 buffers (`n_buffers`), or a
   smaller `LLAMA_DIRECT_IO_BUFFER_SIZE`; only the start's trough moves.
7. **5 x 18.3 MiB private anon with MADV_DONTFORK — 91.7 MiB.** Owner unknown (no `madvise(MADV_DONTFORK)` in
   the tree). How: name it first, with `tools/server/bench/alloc-live.c` or an mmap/madvise interposer on a CPU
   build of the same model; if it is ROCm's, nothing to cut.
8. **ROCm runtime pinned host — 119.9 MiB in 88 mappings** (4 MiB x13, 8 MiB x2, the rest small) plus the
   unnamed **128.2 MiB** pinned mapping. Runtime-owned; not cuttable from our side.

Not a cut: **token_embd.weight in pinned host memory, 644.1 MiB.** Pinned host and GTT are the same RAM on a
unified halo, so `--no-host` moves the 644 MiB from shmem/RSS to GTT and frees no MemAvailable. It is listed so
nobody counts it twice.

## Landed in this work

`8d985b951f` (branch `pk/02781628/mem1m-anon`): `GGML_CUDA_GRAPH_SPARE_MB` default 64 -> 8 MiB a map, in
`ggml/src/ggml-cuda/graph-cache.h` and the plan's matching default in `common/common.cpp`. The plan prices the
host spares at the cap (128 MiB over two maps, the plan's "device graph map, host spares" line), the resident is
`graph_map_bytes` 563040 B:
**112 MiB of margin back (~3400 cells), 0 MiB of Rss**. `GGML_CUDA_GRAPH_SPARE_MB=64` restores it.

## Not verified

- The live snapshot is one moment (21:00:19); the brk heap, the glibc mmap'ed chunks and the ROCm BO churn move
  minute to minute (an 80 MiB and a 105 MiB chunk appeared, a 150 MiB one went, in the 15 minutes before it).
- Ownership of the large glibc mmap'ed chunks (80, 55.6, 105, 36, 28 x2, 27.7, 20.2, 20 x3 MiB) is not named:
  `mallinfo2` gives the total (708.6 MiB) and the sizes are consistent with kept-graph / graph-meta / PLE
  scratch / prompt-index buffers, but which is which needs the tracer on a CPU build.
- The 128.2 MiB pinned host mapping and the 5 x 18.3 MiB DONTFORK mappings are unidentified, as above.
- The device graph map's real size: 63 captured graphs at the warm-up's 17.1 MiB each would be ~1.05 GiB, but
  the GTT residue is 0.75 GiB; which entry costs what needs a HIP build with the map printed.
- The 112 MiB plan effect of `8d985b951f` is read from the code, not observed: the plan's "host spares" line
  prints only with a CUDA/ROCm graph-map device and lab1x1 is a CPU build. CPU tests: pytest on
  `test_mem_residuals.py`, `test_mem_static.py`, `test_mem_plan.py` 18 passed, 1 failed
  (`test_plan_counts_the_request_path`, lab1x1 MemAvailable fell 3.5 GiB between its two starts); the four
  C++ `test-cuda-graph-*` tests pass.
