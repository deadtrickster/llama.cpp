# Blog notes: STL containers, pinned memory and a RAM leak in an inference server

Raw material for a post. Claims, numbers with their source, minimal snippets, pitfalls, and experiments
where there is no number yet. "unmeasured" means unmeasured. Source keys:

- `mem:<name>` - `~/.claude/projects/-home-dead/memory/<name>.md`
- `NOTES.md:<line>` - NOTES.md at the root of glm-all (DeepSeek V4.1 prefill round, lab2x1 NVIDIA)
- `strix-mtp NOTES` - `/build/tmp/strix-mtp/NOTES.md` (lubuntu boxes, gfx1151 Strix Halo, ROCm)
- `strix-dec2 NOTES` - `/build/tmp/strix-dec2/NOTES.md`
- a 9-hex SHA - a commit on glm-all

Hardware differs per number. Never put two of them in one ratio unless they share a box.

## 1. STL containers in an inference server

**Claim.** The hot path of a server is a decode step of a few ms. The containers that hurt are not the
ones that look slow - they are the ones that touch memory the step did not need: a `std::vector<uint8_t>` that
zero-fills a GB it is about to overwrite, or a free list that keeps what it was given.

**Measurements.**

- Write-through staging of a 32k conversation, 1678.7 MiB staged in 667 ms: "vector zero-fill + page faults
  134 ms", cell walks 125 ms, D2H copy 190 ms (strix-mtp NOTES, rel22 Item 1). After moving into pooled slabs and
  one cell walk per cache: 250-260 ms cold, 165-176 ms repeat (same table; f135f853a).
- Checkpoints deep-copied into the cache: 2.33 GiB for one 57.6k conversation. Shared copy-on-write instead:
  slot swap at 87k 0.49 s -> 0.45 s (218f03dde).
- Host share of a speculative draft step: 0.23-0.3 ms of ~2.2 ms, graph reused, `set_inputs` 0.01 ms
  (strix-dec2 NOTES, round 3). The host containers are not the bottleneck there.
- DeepSeek V4.1 prefill boundary: `set_inputs` 78-100 ms per 4096-token ubatch, of which 44-65 ms are one
  `madvise(WILLNEED)` per row range; graph build 0.8 ms, sched alloc 1.8 ms (NOTES.md:185-199).
- Candidate list on the GPU, sorted vector vs bitmap: 43.86 us -> 16.67 us at 2051 candidates, same list
  (95d207797).
- `unordered_map` lookup cost on any of our hot paths: unmeasured.
- `std::list` / `std::deque` cost in our server: unmeasured. They sit in the prompt cache and job queues, off
  the per-token path.

**Snippet.** What the fork replaced (`std::vector` zero-fills and faults on first touch) and what it uses:

```cpp
// before: every page is zeroed, then faulted, then overwritten by the D2H copy
std::vector<uint8_t> buf;
buf.resize(n);                                   // memset n bytes, n/4096 page faults
ggml_backend_tensor_get(t, buf.data(), 0, n);

// after: a pooled slab, already resident and locked
common_state_buf buf;
buf.resize(n);                                   // reuse: no fault, no lock, no memset
ggml_backend_tensor_get(t, buf.data(), 0, n);
```

Copy-on-write for immutable checkpoints (`common/common.h:1642`):

```cpp
const uint8_t * data() const { return buf_ ? buf_->ptr : nullptr; }
uint8_t *       data()       { detach(); return buf_ ? buf_->ptr : nullptr; }  // a writer gets its own copy
```

**Pitfalls.**

- A non-const call on a COW buffer copies. Hashing checkpoints through `data()` memcpy'd every state once per
  hash; const access fixed it (dadc5f27a).
- `reserve` avoids regrowth, not the zero-fill. `resize` still writes every byte.
- A container's `size()` is not its RSS. `clear()` keeps capacity by design; that is the leak in section 7.
- `getenv` in a hot function is a libc scan of the environment every call; the fork reads each flag once into a
  function-local static (`ggml/src/ggml-cuda/fusion.cu:39`). Cost per call: unmeasured.

**Experiments.**

- Per-token `unordered_map` cost: time `ggml_cuda_shexp_stream_regions` (`ggml-cuda.cu:3885`) with a flat
  vector indexed by node position vs the map, at verify widths 1-8, nsys mean step.
- Zero-fill alone vs page faults alone: `resize` a vector over a `MAP_POPULATE` region via a custom allocator,
  to split the 134 ms.

## 2. Pinned vs pageable vs registered memory

**Claim.** The page state of the host buffer, not the copy API, decides host-device copy speed. On ROCm a plain
`mlock` reaches registered speed. On NVIDIA it does not - you need `cudaHostRegister`.

**Measurements.**

ROCm, lab2x1 at the time (2x R9700 gfx1201, PCIe 5.0 x16), 1299 MiB D2H in 128 chunks (mem:pinned-memory-is-the-4x):

| host memory | GiB/s |
|---|---|
| cold pageable (`std::vector`) | 6.17 |
| `mmap + MAP_POPULATE` | 11.06 |
| `mmap + MAP_POPULATE + mlock` | 24.94 |
| `hipHostRegister` on the same pages | 25.46 |
| `hipHostMalloc` | 24.78 |

Ceiling: 26 GiB/s per card, ~45 GiB/s both cards at once (same source). Slot swap at 87k: 1.60 s -> 0.49 s,
6.96 -> 22.91 GiB/s (b6f15aa0a). The "4x" is 6.17 -> 24.94.

NVIDIA, lab2x1 now, H2D, 64 MiB chunks, one link (NOTES.md:31-38):

| host memory | per link | both links |
|---|---|---|
| pageable malloc | 14.6-15.0 GB/s | 16.4 GB/s total |
| mmap'd model file | 12.9-14.1 | - |
| mlock'd malloc | 13.9-14.3 | - |
| `cudaHostRegister` / `cudaMallocHost` | 28.6-28.9 | 43.0 total |

In the server, host expert uploads with layer 37 on host: 28.7 GB/s pinned vs 15.9-19.3 GB/s from the mmap
(NOTES.md:19-23).

gfx1151 (Strix Halo, unified memory), D2H 1536 MiB into mlocked host, `hipMemcpyAsync` per copy
(strix-mtp NOTES, rel23 Step 1):

| copy size | mlocked | hipHostRegister'd | one batch kernel into the mapped slab |
|---|---|---|---|
| 16 KiB | 2.2 GB/s | 5.8 | 104 |
| 64 KiB | 6.0 | 12.0 | 104 |
| 256 KiB | 12.0 | 29.8 | 102 |
| 1 MiB | 14.5 | 50.4 | 101 |
| 4 MiB | 63.5 | 60.9 | 99 |

Write-through at 32k, second write (slabs pooled): 190.4-197.5 ms -> 99.9-103.3 ms with pinned slabs plus the
batch kernel (same source; aa7714384, 613025fbf).

Registration cost:

- HIP on gfx1151: 17-20 ms per 256 MiB, unregister ~0, no GTT or MemAvailable change (strix-mtp NOTES).
- CUDA on lab2x1: `cudaHostRegister` 53-124 ms/GiB, `cudaHostUnregister` 200-390 ms/GiB
  (`src/llama-kv-cache.cpp:2042`). A batched copy that registered per call ran 1.97 vs 3.04 GiB/s.

**Snippet.** Registering a slab with the GPU backend once, through a proc address so `common/` has no CUDA
dependency (`common/common.cpp:2593`, `ggml/src/ggml-cuda/batch-copy.cu:71`):

```cpp
auto * pin = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_pin_host_buffer");
if (pin && pin(p, cap)) { /* device reads land here at registered speed */ }

// inside the CUDA backend
cudaHostRegister(host, size, cudaHostRegisterPortable | cudaHostRegisterMapped);
cudaHostGetDevicePointer(&dev, host, 0);         // a kernel can write straight into host memory
```

**Pitfalls.**

- The vendor gap: mlock alone is 24.94 GiB/s on ROCm gfx1201 but 13.9-14.3 GB/s on NVIDIA, no better than
  pageable. On gfx1151 mlocked-but-unregistered stays at 13 GB/s for per-tensor copies (strix-mtp NOTES rel22).
- `cudaHostRegister` of a read-only file mapping fails on the NVIDIA open kernel module ("operation not
  supported", NOTES.md:40). Pinned weights need a second copy.
- Register per call and the registration eats the gain (53-124 ms/GiB on, 200-390 ms/GiB off). Register once,
  at allocation.
- Unregister before `munmap`. The device mapping must not outlive the pages (`common/common.cpp:2771`).
- `cudaHostRegister` is process-global and not ref-counted; two owners of one range need a shared registry
  (`src/llama-moe-cache.cpp:814`).
- Small copies are latency-bound, not page-bound: 2.2 GB/s at 16 KiB even when locked. Batch them into one
  kernel or one large copy.

**Experiments.**

- The same 1299 MiB D2H table on the current NVIDIA cards, so both vendors have the full five rows on one shape.
- Pinned vs pageable in a full slot save on NVIDIA end to end (the ROCm 1.60 -> 0.49 s has no NVIDIA twin):
  unmeasured.

## 3. Prefaulting and first-touch page faults

**Claim.** A fresh anonymous mapping costs a fault per 4 KiB page on first touch. If a DMA engine or a decode
step is the first toucher, the fault is on the critical path.

**Measurements.**

- `MAP_POPULATE` alone: 6.17 -> 11.06 GiB/s D2H (mem:pinned-memory-is-the-4x).
- First 32k write-through of a load maps its slabs: ~70 ms of 250-260 ms (strix-mtp NOTES rel22); 88 ms plain,
  97 ms pinned in the next round (rel23).
- A lazily read 54 GB table on the decode path: 22 major faults per step, 1.2-2.6 ms of a 19 ms step. Resident:
  103-104 -> 112-114 t/s (2635c013c).
- One `madvise(WILLNEED)` per row range at prefill: 44-65 ms per ubatch (NOTES.md:190). With the advice on a
  worker thread (`LLAMA_PREFETCH_ASYNC`, 7a5fbf151) plus `LLAMA_INPUT_THREADS=8`, `set_inputs` fell to 8-20 ms and
  warm 36k prefill rose +5.4%, same gate replies (NOTES.md:229-236). The split between the two flags: unmeasured.

**Snippet.** (`common/common.cpp:2782`)

```cpp
void * p = mmap(nullptr, need, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
```

**Pitfalls.**

- `MAP_POPULATE` makes the mapping cost RSS at once. A pool of populated slabs is resident memory no owner
  counts (section 7).
- On a file mapping, `MAP_POPULATE` reads the whole file. The model loader skips it when lazy ranges exist
  (`src/llama-mmap.cpp:724`).
- The page cache will not keep a lazy table resident on its own: after load, 106 GB of just-uploaded GPU weights
  sit ahead of it in the LRU (2635c013c).
- `mmap(0)` is EINVAL. Round-up-then-retry with the same zero aborted the process (`common/common.cpp:2850`).

**Experiments.**

- Prewarm the slab pool at load so the first 32k write does not pay ~70-90 ms (strix-mtp NOTES rel23 open item).
- Fault cost per GiB on each box (`perf stat -e page-faults` around a `memset` of a fresh mapping): unmeasured.

## 4. mlock

**Claim.** `mlock` buys registered DMA speed on ROCm without a backend dependency, and keeps lazy data resident.
It is capped, because locked memory is taken from everyone else.

**Measurements.**

- 11.06 -> 24.94 GiB/s on top of `MAP_POPULATE` (mem:pinned-memory-is-the-4x).
- `mlock` of a range under `MADV_RANDOM`: 0.34 GB/s cold, one 4 KiB fault per I/O; under `MADV_NORMAL`: 5.8 GB/s
  (`src/llama-mmap.cpp:819`).
- On NVIDIA: no speedup for H2D (13.9-14.3 vs 14.6-15.0 GB/s pageable, NOTES.md:35-37).

**Snippet.** (`common/common.cpp:2792`)

```cpp
if (locked_total + need <= LOCKED_CAP && mlock(p, need) == 0) {
    locked_total += need;
}
// refused or over the cap: still valid and prefaulted, ~11 GiB/s instead of ~25
```

**Pitfalls.**

- An ssh shell has an 8 MiB memlock limit. Bench servers launched from it ran unlocked and measured the wrong
  thing; run under `systemd-run --user -p LimitMEMLOCK=infinity` (strix-mtp NOTES rel23).
- A failed lock must not fail the load: the lazy pin stops with a warning on RLIMIT_MEMLOCK (2635c013c).
- `LOCKED_CAP` is 24 GiB per process (`common/common.cpp:2634`). Locked pages cannot be reclaimed or swapped.
- Swap does not respect your intent for the unlocked rest: a replica with 90 GB free was pushed 14.5 GB into swap
  on the LUKS root by page cache pressure, and crawled. Replicas run with `MemorySwapMax=0`
  (mem:darwin-swap-off).

**Experiments.**

- `mlock` on gfx1151 unified memory vs registered: only the registered column exists for small copies.
  Full-range D2H, mlocked vs not, on lubuntu: unmeasured.

## 5. Huge pages

**Claim.** None we can make yet. Nothing in glm-all uses `MADV_HUGEPAGE` or `MAP_HUGETLB` in our code.

**Measurements.**

- Effect of THP on slab DMA, on fault time, or on TLB misses in decode: unmeasured.
- The one deliberate use: the `engram-direct` branch (not on glm-all) marks its sparse 208.9 GB `MAP_NORESERVE`
  mirror `MADV_NOHUGEPAGE`, so a 770-byte row read does not back a 2 MiB page
  (`/build/tmp/engram-direct/NOTES.md:35`). No number for the alternative.

**Snippet.** What an experiment would try on a slab:

```cpp
void * p = mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
madvise(p, need, MADV_HUGEPAGE);                 // before the first touch
madvise(p, need, MADV_POPULATE_WRITE);           // then fault it in as huge pages
mlock(p, need);
```

**Pitfalls.**

- A sparse mapping with THP backs 2 MiB per touched row: RSS explodes.
- `MAP_POPULATE` on a mapping without the advice yet faults 4 KiB pages; the advice must come first.
- `hipHostRegister` / `cudaHostRegister` on THP-backed memory: behaviour on our drivers unmeasured.

**Experiments.**

- Slab D2H at 1299 MiB: 4 KiB vs THP, both mlocked, per vendor. Also time to populate.
- Decode step with model weights on host (`--n-cpu-moe`) with THP on vs off, nsys mean step.
- Check `/sys/kernel/mm/transparent_hugepage/enabled` on each box first; current settings: unrecorded.

## 6. Slab allocators

**Claim.** For GB-scale state, one `mmap` per buffer, populated and locked once and recycled whole, beats `malloc`
and `std::vector`. The rounding and the reuse policy decide how much memory it costs.

**Measurements.**

- Slab reuse is the "4x" path: a re-saved conversation fits its old slab and pays no fault, lock or memset
  (`common/common.cpp:2850` reuse branch).
- 64 MiB rounding of a few-MB checkpoint blob mapped ~128 MiB per checkpoint, ~4 GB per conversation at 32
  checkpoints. Rounding to 2 MiB under 256 MiB fixed it (25ec05fe0).
- Mapping a fresh 32k set of slabs: ~70-97 ms (strix-mtp NOTES rel22/rel23).

**Snippet.** Rounding and reuse (`common/common.cpp:2877`, `:2653`):

```cpp
const size_t unit = n >= (256ull<<20) ? (64ull<<20) : (2ull<<20);
cap = ((n + unit - 1) / unit) * unit;

// take(): best fit, never much bigger than asked
const size_t floor       = need >= (256ull<<20) ? (256ull<<20) : (2ull<<20);
const size_t waste_bound = need + std::max<size_t>(need / 8, floor);
```

**Pitfalls.**

- Coarse rounding is waste times count. Fine rounding breaks reuse for a buffer that grows a little each turn.
  The fork uses both, split at 256 MiB.
- A slab carries its flags (locked, registered). Pool lookups prefer a slab of the asked kind
  (`common/common.cpp:2653`).
- A slab pool hides memory from every owner-side accounting. Report pooled and live bytes separately (46f9276f3).

**Experiments.**

- Distribution of requested sizes in production (checkpoints, conversations, staging) to set the 256 MiB split
  from data: unmeasured.
- A size-class pool (per power of two) vs best-fit with slack: unmeasured.

## 7. The RAM leak from the state-buf free list

**Claim.** The prompt cache's `--cache-ram` bounded only what entries reported. The process held 2.5x that,
in a free list designed to make saves fast. Four defects nested, each hidden by the previous fix.

**Measurements** (lab2x1, Qwen3.8-27B, 262144-token conversations, 185 GB box):

1. Count cap 12, first fit. A slab is ~24 GB, so the pool could hold ~290 GB; a 300 MB checkpoint took and kept
   a 24 GB slab. Cache reported 45 GB, process held 134 GB anonymous, OOM kill at 174 GB (18c8d42fe;
   mem:state-buf-pool-was-the-ram-leak). Fix: 32 GiB byte cap, best fit.
2. Best fit allowed reuse up to 2x the request. RSS climbed 74 -> 92 GB outside the cache in fifteen minutes,
   then 150 GB, behind a flat 55.5 GB cache (9d8761c7f). Fix: slack of an eighth, cache line prints mapped bytes.
3. Second OOM at 163 GB with the cache at 36.2 GB used / 36.7 GB mapped. ~100 GB unowned, growing with requests
   (635 in 2.5 h). A once-a-minute `[mem]` line was added to name it (46f9276f3). It named context checkpoints:
   ~180-330 MiB each, up to 32 per conversation, ~40 GiB across residents (mem:state-buf-pool-was-the-ram-leak);
   bounded by `--ctx-checkpoints 8` in the launcher.
4. `shrink_to_fit()` was a no-op, and every cache release path does `clear(); shrink_to_fit()` meaning "free".
   "other" grew 3.9 -> 15.5 GiB in 28 minutes after a restart (7c10faaa4); 52.8 GiB on the previous instance
   (mem:state-buf-pool-was-the-ram-leak).
5. Side effect of the 2 MiB rounding: twelve tiny slabs filled the count cap, every conversation slab (12-17 GB)
   was unmapped on release and remapped on save. `[mem]` read "pooled 0.3 GiB in 12" next to a 9.5 s stall in a
   request's start (c8fc46afc). Fix: a full pool evicts its smallest slab for a bigger one.

**Snippet.** The give() rule after all fixes (`common/common.cpp:2678`):

```cpp
if (pooled_total + cap > pool_cap) { unmap(p, cap, pinned); return; }   // byte cap
if (slabs.size() >= MAX_SLABS) {                                          // count cap
    auto smallest = std::min_element(...);
    if (smallest->cap >= cap) { unmap(p, cap, pinned); return; }          // newcomer no bigger: drop it
    // else evict the smallest, keep the newcomer
}
```

And the free that was not one (`common/common.h:1669`):

```cpp
void clear() { size_ = 0; }                       // keeps the slab for next turn's re-save
void shrink_to_fit() { if (size_ == 0) buf_.reset(); }   // was {}: released entries kept 24 GB each
```

**Pitfalls.**

- Bounding what owners report does not bound RSS. Sample RSS and RssAnon against the cache line per minute, and
  read `/proc/PID/smaps` - a VMA flagged `lo` is a locked slab (mem:state-buf-pool-was-the-ram-leak).
- Each fix moved the leak, not removed it: count cap -> byte cap exposed 2x slack, slack exposed unbudgeted
  checkpoints, finer rounding filled the count cap. Read the allocator before the owners.
- A no-op "free" in a pooled allocator hides exactly the memory the accounting is supposed to show.
- The OOM was not always clean: the systemd unit's slot-restore post-start blocked behind prefills past
  `TimeoutStartSec` and took the healthy server down (mem:state-buf-pool-was-the-ram-leak).
- Tests: every step above landed with a red test in `tests/test-state-buf.cpp` first.

**Experiments.**

- Replay a day of request sizes against `state_buf_pool` offline and plot pooled bytes vs RSS for count-cap,
  2x, 1/8 and size-class policies. Unmeasured.
- Peak RSS per resident conversation with `--ctx-checkpoints 8` vs 32 on the current release: no recent number.
