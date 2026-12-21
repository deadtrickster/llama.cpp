# House C++ style for the glm-all fork

What our own commits on `glm-all` do (`git log origin/master..origin/glm-all`, authors i.khaprov /
deadtrickster and Claude co-authored). Upstream code keeps upstream's style - this applies to code we add or
own. Every rule has one line of why and one pointer into this tree. Where a rule says "unmeasured", nobody has
a number yet; don't invent one.

Upstream's `CONTRIBUTING.md` still applies for formatting (4 spaces, `void * p`, `snake_case`, brackets on the
same line, `<class>_<method>` names). The deviations are listed in [Deviations from upstream](#deviations-from-upstream).

## Naming and layout

- **Prefix by module, upstream style.** `llama_*` in `src/`, `common_*` in `common/`, `server_*` in
  `tools/server/`, `ggml_cuda_*` in `ggml-cuda`. Why: grep by prefix finds every owner. Ex: `common_state_buf_pool_trim`
  (`common/common.h:1699`).
- **A new kernel family gets its own `.cu`.** Why: keeps `ggml-cuda.cu` merges small at each upstream rebase.
  Ex: `ggml/src/ggml-cuda/batch-copy.cu`, `dense-f16.cu`, `moe-f16.cu`.
- **Process-wide state goes in an anonymous namespace with one accessor.** Why: one definition, lazy construction,
  no static-init order. Ex: `state_buf_pool & pool()` (`common/common.cpp:2802`).
- **A feature has one bracketed tag used in help text, log lines and comments.** Why: `grep '\[seq-pack\]'`
  finds the flag, the log and the code together. Ex: `[state-buf-pool]` (`common/arg.cpp:2729`), `[mem]`
  (`tools/server/server-context.cpp:2489`), `[seq-split]` (488d046fa).
- **Commit subject: `area: what changed`, as a sentence about behaviour.** Why: the log reads as a changelog; no
  PR numbers exist in the fork. Ex: c8fc46afc "common: a full slab pool evicts its smallest slab for a bigger one
  instead of dropping the newcomer".
- **Commit body: the measurement and the test.** What broke, the number, the red test, the suite result. Why: the
  body is where the evidence lives, the code comment is not. Ex: 18c8d42fe, 7c10faaa4.

## Feature flags and env vars

- **Every new behaviour ships default off.** Why: production launchers opt in per release, and an A/B needs the
  old path in the same binary. Ex: 3f41559ef (a default-on rule aborted production GLM; made opt-in).
- **Dropped experiments stay committed, default off, with their result in NOTES.md.** Why: a later change can
  move the bottleneck and make them pay. Ex: `GGML_HIP_HC_UPMIX_PREFETCH` (3ee20369d, "measured slower, default
  off").
- **Names: `LLAMA_<FEATURE>` in `src/` and `common/`, `GGML_CUDA_<FEATURE>` for both vendors in ggml-cuda,
  `GGML_HIP_<FEATURE>` for HIP-only paths, `LLAMA_ARG_<FLAG>` for a CLI flag's env twin.** Why: the prefix says
  which binary layer reads it. Ex: `LLAMA_STATE_BUF_PIN_MIB`, `GGML_CUDA_GDN_FUSE`, `GGML_HIP_D2H_BATCH`,
  `LLAMA_ARG_SEQ_PACK`.
- **Units in the name.** `_MIB`, `_MS`, `_S`. Why: `LLAMA_STATE_BUF_POOL_MIB=32` cannot be misread as bytes.
  Ex: `common/common.cpp:2643`.
- **Read once, into a function-local `static const`, through a lambda.** Why: `getenv` per call is a libc scan
  on the hot path, and a value that changes mid-run makes an A/B meaningless. Ex: `ggml_cuda_gdn_fuse()`
  (`ggml/src/ggml-cuda/fusion.cu:39`), `llama_prefetch_async()` (`src/llama-impl.cpp:26`).
- **Parse with `atoi(e) != 0`, never `getenv(...) != nullptr`.** Why: `FOO=0` must mean off. Ex: 95d207797
  ("`GGML_CUDA_QSA_SPARSE_IDS_DEBUG` ... 0 was taken for on"). Existing presence-only checks
  (`src/llama-graph.cpp:1775`) are debt.
- **The comment above the reader says what values mean and the default.** One line. Ex:
  `src/llama-graph.cpp:2161` ("share of the experts computed by the first GPU (default 0.5)").
- **Server behaviour gets a CLI flag with `.set_env("LLAMA_ARG_...")`; kernel and graph knobs stay env-only.**
  Why: launchers pass flags; kernel A/Bs flip env in a drop-in without touching the command line. Ex:
  `--seq-pack` (`common/arg.cpp:1767`).
- **A diagnostic flag logs the first dispatch and why a fusion declined.** Why: a flag that is set and does
  nothing is otherwise a mystery. Ex: `strata_moe_fused_no` (`ggml/src/ggml-cuda/fusion.cu:886`), 3ec656747,
  24c514b64.
- **A profiling switch can be a file path.** Why: turn timing on and off in a running production server. Ex:
  `LLAMA_OFFLOAD_PROF=<path>` (88aef24cc, NOTES.md "Flags").

## Errors and asserts

- **`GGML_ASSERT` only for programmer invariants inside one function's contract.** Why: an abort under systemd
  can hang bound to the port and never restart. Ex: the GLM abort that hung (3f41559ef body).
- **Anything that comes from a file, a request, the pool, or the OS degrades.** A miss, a fallback path, a
  warning. Ex: 1b0a81eb4 (a corrupt cache header is "a miss, not the server"), bf17c4e88 (over the host ceiling
  the copy is taken, never refused), 3617f4169 (a failed draft decode drops speculation, not the request).
- **Optional speedups fail soft.** `mlock`, pinning and registration return false and the slower path runs. Why:
  RLIMIT_MEMLOCK and driver support vary by box. Ex: `state_buf_pool::fresh` (`common/common.cpp:2782`),
  `try_pin`, `ggml_cuda_pin_host` (`ggml/src/ggml-cuda/batch-copy.cu:71`).
- **"Cannot happen" at load time is a load error, not an abort.** Why: an abort in seat logic is still an abort.
  Ex: b6a867c07.
- **When an abort stays, it names everything.** Tensor, address, buffer base and size, offset. Why: the crash
  site of a use-after-rebuild is not the bug. Ex: a0030cc36.
- **Guard zero before rounding.** Why: `mmap(0)` is EINVAL, and the retry used the same 0. Ex:
  `common_state_buf::resize` (`common/common.cpp:2850`).
- **The sync and async variants of a callback handle the same cases.** Why: the async path asserted on split
  layouts the sync path served, and the crash surfaced as a vision bug. Ex: `ggml_backend_meta_get_tensor_async`
  still asserts `n_segments == 1` (`ggml/src/ggml-backend-meta.cpp:2188`); dcbd2fd80 fixed the sync side.
- **Cap anything a file sizes.** Check every length against what the file has left before allocating. Ex:
  1b0a81eb4.

## Logging

- **Never log tokens, token text, prompts, completions or tool arguments.** Log counts, depths, ids, hashes and
  times. Why: logs are shared with agents and kept for weeks; conversation text is not ours to copy. Ex: c6017ba1a
  (cache miss logs lcp, f_keep, f_sim - no text). Upstream's `SLT_DBG(... "prompt token ...")` dumps
  (`tools/server/server-context.cpp:11602`) are upstream's; don't add more.
- **Compare outputs by hash.** Why: a gate needs identity, not content. Ex: text md5s in gate tables
  (`exact_32k 43f37f61`, /build/tmp/strix-mtp/NOTES.md "Step 1").
- **Rate-limit recurring warnings.** Once a second, or once per state change. Why: a 512 MiB log fails the test
  harness (a71d74bb0) and buries the one line that matters. Ex: bf17c4e88 ("a once-a-second warning"), a71c38644
  ("says a stall once, not every pass").
- **Periodic health lines name where memory is.** Why: an unowned 100 GB is only findable if a line splits RSS by
  owner. Ex: the `[mem]` line (46f9276f3).
- **A refusal says what refused and why.** Ex: 912dfd0da, 83e5e8990 ("a full re-prefill says why").
- **Debug output that tools filter goes to stderr.** Ex: eefd589c3 (llama-perplexity filters the info log).

## Comments

- **2-3 lines, why not how.** The code says how. Ex: `state_buf_pool::default_pin_cap` (`common/common.cpp:2580`).
- **No history.** No "used to", "before this fix", dates, SHAs, report names. That belongs in the commit body.
  Why: a reviewer believes the narrative instead of reading the code. Ex of debt to cut on next touch: the
  20-line `stage_arena` comment (`src/llama-kv-cache.cpp:2030`) and the dated measurement in `default_pool_cap`
  (`common/common.cpp:2637`).
- **Keep invariants and ordering constraints.** Ex: `unpin_fn(p); // before the pages go: the device mapping must
  not outlive them` (`common/common.cpp:2771`).
- **One measurement may stay when it is the reason for a non-obvious choice.** Ex: MADV_NORMAL around `mlock`,
  0.34 vs 5.8 GB/s (`src/llama-mmap.cpp:819`).
- **Deslop before review.** Ex: 079f119ba ("the budget tests' docstrings say why, without hosts or
  measurements").

## Ownership and RAII

- **Every OS or driver resource has one owner whose destructor releases it.** Why: early returns and exceptions
  are everywhere in the server loop. Ex: `common_state_buf::payload::~payload` returns the slab to the pool
  (`common/common.cpp:2831`).
- **Resource holders delete copy.** Ex: `stage_arena` (`src/llama-kv-cache.cpp:2051`).
- **Immutable shared state is `shared_ptr` copy-on-write; a writer detaches.** Why: the cache and the slot
  shared one checkpoint instead of copying 2.33 GiB per conversation. Ex: 218f03dde, `common_state_buf::detach`.
- **Call the `const` accessor when reading a COW buffer.** Why: non-const `data()` detaches and memcpy's the
  payload. Ex: dadc5f27a (checkpoint hashes through const access; before, every hash copied).
- **"Free" must free.** A `clear(); shrink_to_fit()` that keeps the slab is a leak with good accounting. Ex:
  7c10faaa4.
- **Release in reverse acquisition order: unregister, munlock, munmap.** Ex: `state_buf_pool::unmap`
  (`common/common.cpp:2769`).
- **Threads a subsystem starts are joined before what they read is freed.** Ex: 2635c013c (the lazy-pin thread
  joins before the mappings go).

## Containers

- **`std::vector` with `reserve` is the default.** Why: contiguous, one allocation, predictable. Ex:
  `llama_prefetch_rows` reserves `n_rows` (`src/llama-impl.cpp:67`).
- **Don't size a large byte buffer with `std::vector<uint8_t>::resize`.** Why: it zero-fills pages the copy
  overwrites, and every page faults on first touch: "vector zero-fill + page faults 134 ms" of a 667 ms 32k
  staging (/build/tmp/strix-mtp/NOTES.md, rel22 Item 1). Use `common_state_buf` (`common/common.h:1638`).
- **Fixed arrays for small known bounds.** Why: no heap, no indirection. Ex: `ggml_backend_t parts[2]`
  (`src/llama-graph.cpp:2214`), `static const char * seen[12]` (`ggml/src/ggml-cuda/fusion.cu:891`).
- **Small-buffer containers: none in tree.** Use a fixed array plus a count when the bound is known. A
  small-vector type would need a measurement first (unmeasured).
- **Keep containers across calls instead of rebuilding them per token.** Members cleared with `clear()` keep
  capacity. Ex: graphs kept per width (56958a764).
- **`unordered_map` is fine per graph build, not per node per token.** Why: a hash per lookup plus a node
  allocation per insert. The ggml-cuda maps (`ggml/src/ggml-cuda/ggml-cuda.cu:3894`, `:4044`) are built once per
  graph optimize and `reserve(n_nodes)` first. Cost on our hot paths: unmeasured. [mem-audit] Count: the mask
  fill built two maps per stream per ubatch, ~16 allocations per 4-stream round, now arrays (7a0391db1). The draft host step is 0.23-0.3 ms of 2.2 ms

  graph optimize and `reserve(n_nodes)` first. Cost on our hot paths: unmeasured. The draft host step is 0.23-0.3 ms of 2.2 ms
  (/build/tmp/strix-dec2/NOTES.md round 3), so measure before optimising one.
- **Prefer a bitmap over a sorted candidate list on the device.** Ex: 95d207797 (16.67 vs 43.86 us, same list).
- **`std::list` only where an iterator must survive other inserts and erases.** Upstream's prompt cache holds
  `std::list` iterators across install phases (`tools/server/server-slot-sched.h:313`). Don't add new ones on a
  per-token path. Why: one heap node per element, pointer chasing.
- **`std::deque` only for job FIFOs off the decode path.** Ex: `l2_queue` (`tools/server/server-slot-sched.h:386`).
- **Free-lists: cap by bytes and count, best-fit, bounded slack, evict smallest.** Why: the count-capped
  first-fit pool held ~290 GB potential and OOM-killed the server at 174 GB RSS while the cache reported 45 GB
  (18c8d42fe). Then 2x reuse slack still grew RSS to 150 GB behind a flat 55.5 GB cache (9d8761c7f). Then twelve
  tiny slabs filled the count cap and every save mapped afresh (c8fc46afc). Current rule:
  `state_buf_pool::take/give` (`common/common.cpp:2653`, `:2678`).
- **A free-list reports what it holds.** Pooled bytes, live bytes, mapped capacity behind each owner. Why: RSS
  follows capacity, not `size()`. Ex: "(Y MiB mapped)" in the cache line (9d8761c7f).
- **A free-list has a trim path called from a periodic pass, never from take/give.** Ex:
  `common_state_buf_pool_trim` (`common/common.h:1699`), 96d6da62d.
- **Round small allocations finely.** Why: 64 MiB rounding of few-MB checkpoint blobs mapped ~4 GB per
  conversation. Ex: 25ec05fe0 (2 MiB unit under 256 MiB).

## Memory

- **Host buffers that the GPU reads or writes are pinned.** Why: cold pageable D2H 6.17 GiB/s vs mlocked 24.94 on
  gfx1201 (memory pinned-memory-is-the-4x); slot swap 1.60 s -> 0.49 s (b6f15aa0a). Ex: `common_state_buf`.
- **On ROCm, `mmap + MAP_POPULATE + mlock` reaches registered speed. On NVIDIA it does not.** Why: lab2x1 NVIDIA
  H2D mlock'd malloc 13.9-14.3 GB/s, same as pageable; only `cudaHostRegister`/`cudaMallocHost` give
  28.6-28.9 (NOTES.md:31). Register on CUDA.
- **Register once, at allocation, and keep it.** Why: `cudaHostRegister` 53-124 ms/GiB and unregister
  200-390 ms/GiB per call made the batched copy slower than plain DMA (`src/llama-kv-cache.cpp:2042`). Ex:
  `LLAMA_STATE_BUF_PIN_MIB` registers a slab once in the pool (aa7714384).
- **For many small D2H copies into a registered range, one copy kernel beats per-copy DMA.** 16 KiB copies:
  2.2 GB/s mlocked, 5.8 registered, 104 batch kernel (gfx1151, /build/tmp/strix-mtp/NOTES.md rel23 Step 1). Ex:
  `GGML_HIP_D2H_BATCH` (aa7714384, 613025fbf).
- **The read-only model mapping cannot be registered on the NVIDIA open kernel module.** Pin a copy (`-lm none`
  or `-lm mlock`). (NOTES.md:40)
- **mlock is capped and refused gracefully.** Why: locked memory competes with the page cache on a shared box;
  an ssh shell has an 8 MiB memlock limit. Ex: `LOCKED_CAP` (`common/common.cpp:2634`); bench under
  `systemd-run -p LimitMEMLOCK=infinity` (/build/tmp/strix-mtp/NOTES.md rel23).
- **`mlock` a lazily read range under MADV_NORMAL, then restore MADV_RANDOM.** 0.34 vs 5.8 GB/s. Ex:
  `src/llama-mmap.cpp:819`.
- **Prefault buffers that a copy fills: `MAP_POPULATE`.** Why: 6.17 -> 11.06 GiB/s from prefaulting alone
  (memory pinned-memory-is-the-4x). Ex: `state_buf_pool::fresh`.
- **Pin a lazily read table in the background after load.** Why: 22 major faults per decode step cost 1.2-2.6 ms
  of 19 ms; resident, 103-104 -> 112-114 t/s (2635c013c).
- **Huge pages: not used in our code.** Effect on our buffers is unmeasured. Don't add `MADV_HUGEPAGE` without a
  number.
- **Slabs: one mapping per buffer, from a pool, never `malloc` for GB-scale state.** Why: a slab can be locked,
  registered and handed back whole. Ex: `common_state_buf`.
- **Async copies are not a speedup by default.** `_async` + one sync measured -1.0% (memory pinned-memory-is-the-4x).
  Page state and registration are the levers; add async only with a measurement.
- **Replica services run with swap off.** Why: swap on the LUKS root stalled a live replica with 90 GB free
  (memory darwin-swap-off). Unbounded RAM tiers then OOM instead of crawl, so every RAM tier has a budget (5e168bfe8
  `--host-ram-budget-mib`).

## Hot loop

- **No allocation per token.** No `new`, no growing vector, no pool scratch in a per-token kernel. Ex: 0b9fd21ac
  ("pool churn slowed the dense GEMMs", persistent scratch), 8295183e1 ("no pool scratch").
- **Reuse graphs; keep one per small shape.** Ex: `LLAMA_GRAPH_WIDTH_CACHE` (56958a764),
  `GGML_CUDA_GRAPH_KEY_SHAPE` (9e38d06a6). Prefill reuse is not worth it: build+alloc under 3 ms of a 1.3 s ubatch
  (NOTES.md:199).
- **Nothing in a captured stream may sync or allocate on the host.** Ex: 95d207797 (the comparator skips while
  capturing).
- **Fewer launches is a means, the mean step is the metric.** Why: a fusion that cut 104 launches made the step
  0.35 ms slower (memory nsys-mean-step-is-the-metric). Judge by nsys mean step, not t/s.
- **Host work that can overlap the GPU runs before the sync or on a worker.** Ex: `LLAMA_PREFETCH_ASYNC`
  (7a5fbf151), `LLAMA_PLE_VERIFY_HINT` (dbae25cd0), the response sent before write-through staging (6239a962c).
- **Build only the graph inputs a graph reads.** Why: an unread input loses its memory to the allocator and its
  `set_input` overwrites a neighbour (memory fork-dynamic-seq-max-vs-upstream). Ex: 1583bb1e4.
- **Nothing sized once from `n_seq_max`.** Why: the fork grows it at runtime; six crashes past sequence 4 in the
  12-01 rebase (memory fork-dynamic-seq-max-vs-upstream). Ex: b41935086.

## Threads and locking

- **One mutex per subsystem; never hold it across a syscall that can block.** Ex: `unmap()` runs outside the pool
  mutex (18c8d42fe), `give()` unlocks before `unmap` (`common/common.cpp:2684`).
- **One-time resolution through `std::call_once`.** Ex: `resolve_pin` (`common/common.cpp:2593`).
- **Worker threads are bounded and owned.** At most 8 for hashing, one advice batch in flight. Ex: 34b8aa9a6,
  `llama_prefetch_worker` (`src/llama-impl.cpp:35`).
- **Wait, don't spin.** Ex: b6f8fcdd4 (a sliced install waits 200 us), 35e746c61 (a resume the pool cannot seat
  waits instead of spinning every pass).
- **Per-graph state never lives in a per-backend context.** Why: each width's kept graph replayed another width's
  stream context. Ex: fe4a52076.
- **Driver-global registries are process-wide and not ref-counted; guard them.** Ex: `g_pinned_mtx`
  (`ggml/src/ggml-cuda/batch-copy.cu:67`), `src/llama-moe-cache.cpp:814`.

## Measured by the memory audit [mem-audit]

New on `ik/mem-audit`; numbers and runs in `docs/mem-audit.md`.

- **Count allocations per token, not per request.** Run the server under `tools/mem-audit/memcount.so` and take
  (delta at N2 tokens - delta at N1) / tokens; stacks say who. Why: per-request setup hides the loop. Ex: base
  441.4 allocations per token at 1 stream, 418 of them per round from one JSON snapshot.
- **A snapshot for an endpoint is rate-bounded, not rebuilt every pass.** Why: `publish_live` built every
  slot's JSON after every loop pass (~100 allocations per slot). Ex: `--slots-live-ms` (6d0a7a2de).
- **A recovery snapshot copies the cells it moves, not the container.** Why: `llama_kv_cells` carries
  `LLAMA_MAX_SEQ` sets and vectors, 43,381 bytes per copy, built per ubatch per stream. Ex: c82f82a38.
- **Per-ubatch bookkeeping keyed by sequence id is an array of `LLAMA_MAX_SEQ`, or thread-local scratch.**
  Why: input filling can run on several threads and an `unordered_map` per call allocates per call.
  Ex: 7a0391db1.
- **A host step per sampled row costs O(vocab); price it with the rows.** 0.26-0.44 ms per row at 248,320
  vocab, 0.14-0.28 ms at 129,280 (lab2x1 microbench). A 4-stream verify round at n_max 3 samples up to 16 rows.
  Backend sampling or rows on workers before more drafts.
- **On UMA a staging copy is a real copy.** `integrated` is off for every device (`ggml-cuda.cu:463`), so
  gfx1151 copies inputs and logits within the same DRAM. Count them before calling a path zero-copy.
- **Register once applies to batch copies too.** A copy into a range already in `g_pinned` borrows that
  registration. Ex: `GGML_CUDA_BATCH_COPY_REUSE` (b154584c6), default off until the GPU gate.
- **A state write-back CPY after a fused op is a full state copy unless the fusion matches.** Check the fusion
  log on each arch. Ex: GDN `new_state` -> cache, 3 MiB per layer per sequence on darwin.

## Tests and gates

- **Red first.** The commit body quotes the failing assertion. Ex: 18c8d42fe, 25ec05fe0, c90a0a8ed ("red test for
  lazy PLE reads without mmap").
- **Every new op or kernel path gets `test-backend-ops` cases at the production shapes.** Ex: b74d2f922
  (MOE_ROUTE, DeepSeek V4.1 shapes), 32730d795 (GDN gate row at verify widths), 0bd22ce1f.
- **Opt-in perf shape sets behind an env var.** Ex: `GGML_TEST_MOE_DARWIN` (9035168bb).
- **Allocator changes get a unit test of the policy.** Ex: `tests/test-state-buf.cpp`,
  `tests/test-state-buf-pool.cpp`.
- **Cache and restore changes pass `gate-restore-equivalence.sh`.** Restored output must match a fresh prefill.
  Why: "the restore ran" proves nothing (memory zero-draft-acceptance-means-corrupt-state). Ex:
  `tools/server/tests/gate-restore-equivalence.sh`, 56b1fd333.
- **Sparse attention, indexer, selection and long-context changes pass a depth gate.** Why: KL at 24x2048 never
  goes sparse; rel16 passed it and lost 32k recall (memory kl-gate-misses-sparse-attention).
- **After a deploy, count `draft acceptance 0.000` per lifetime.** Exactly 0 means corrupt state (memory
  zero-draft-acceptance-means-corrupt-state).
- **Concurrent load past the startup sequence ceiling before a rebase lands.** Ex: memory
  fork-dynamic-seq-max-vs-upstream.
- **Server tests own their temp files and port.** Ex: 18f1f7907 (temp files off /tmp), b6a867c07 (port wait).
- **A test that needs a GPU skips with 77 when there is none.** Ex: dcbd2fd80 (`test-kv-resize-tensor`).

## Deviations from upstream

| upstream CONTRIBUTING | ours | why |
|---|---|---|
| `<module> : <title> (#PR)`, squash-merge | `area: behaviour sentence`, full history kept | no PRs; the bisect needs each step |
| new model/feature: CPU first | production backend first, CPU via `test-backend-ops` | we ship to our own GPUs |
| env vars are rare | default-off env flags for every experiment | A/B in one binary, launcher opts in |
| delete what does not pay | keep dropped experiments default off | a later change can move the bottleneck |
| perplexity + llama-bench | KL gate + depth gate + restore gate + nsys mean step | t/s is +-5%, KL misses sparse paths |
| "avoid fancy STL" | lambdas for once-read statics, `call_once`, COW `shared_ptr` | they remove per-call cost and copies |
| `getenv` presence as on | `atoi != 0` | `FOO=0` must mean off |
| bug-fix needs a regression test | every behaviour change needs a red test | same, applied wider |
