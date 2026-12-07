# The shared RAM tier: one host budget for both replicas

Two replicas of one model on one host keep their host-side KV state in private, mlocked anonymous memory. Production read darwin@1 at `pooled 30.3 GiB in 12 | sequence copies 27.3 GiB` and darwin@0 at `pooled 0.7 GiB in 7` the same minute: one replica holds the host's RAM and the other cannot reach it. The disk tier is already shared (CACHE-POOL.md, CACHE-PEERS.md); this is the RAM tier above it.

One byte budget for both: state one replica parks - a cache entry's sections, a checkpoint, a freed slab - is installable by either straight from RAM. Every entry is a copy of a record on disk, so what this tier loses costs a disk read, not a conversation.

## Backing

`--cache-ram-shared NAME|PATH` names the region: a bare NAME is `/dev/shm/llama-NAME`, a PATH is that file. It is `ftruncate`d to its budget under an `flock`, mapped `MAP_SHARED`, `madvise(MADV_HUGEPAGE)`d and `mlock`ed in a background thread - `mlock` measured 428-501 ms per GiB, and 60 GiB of it does not belong at startup.

A tmpfs file, not `memfd_create` (no path a second process can open) and not hugetlb (`HugePages_Total` is 0). A tmpfs directory of disk-format records costs a parse, a walk, CRCs and a copy per read and an fsync per write - what `--cache-disk-peer` on tmpfs already does. What this tier adds is the payload under the disk record's *name*, so one entry means the same thing in both tiers.

`mlock` and `cudaHostRegister` are separate acts for separate reasons. `mlock` keeps the tier out of swap - the disk tier is the spill target, the kernel is not - and is the 4x the state-buffer path measures: 6.17 -> 24.94 GiB/s copy-in against 3.00 unpinned. Registration makes the same bytes a direct DMA source, but on card 2 that was 3.06 GiB/s H2D against 3.01 unregistered (two processes registering one range both got it), and the server registers through ggml, whose read-only ask this card's driver refuses even with `GGML_CUDA_REGISTER_HOST=1`. Either can fail; the tier works, slower, and says so once.

## Layout and index

Links are offsets from the region base, never pointers: processes map at different addresses. The region is a 4 KiB header (geometry, budget, robust pshared mutex, LRU and free-run heads, host budget and floor, 8 attach slots), 1024 hash buckets, 4096 128-byte entries, 4096 32-byte free runs kept sorted, and the payload from 2 MiB so an aligned run sits on a huge page.

Kinds are the record's own section ids plus `SLAB` - a buffer given back, holding no data, so the first thing evicted - and above them `ROWS`, `ROWS_DFT` and `CKPT_STATE`: a grouped record's row groups and its shed checkpoint states, keyed by the content hash the pack store already gave those bytes rather than by the record's name, so two replicas agree with no second identity scheme and a group never answers for a section. A named key is 128-bit `hash()` over the disk record's basename, which already carries model, geometry and tokens: two replicas land on one key for one conversation.

Locking is one `PTHREAD_PROCESS_SHARED | PTHREAD_MUTEX_ROBUST` mutex in the header, held for allocation, index and LRU bookkeeping only. Payload reads take none: a published entry is immutable until `refs` reaches zero, so a reader holds it only to bump `refs`, then copies at its leisure.

Publishing is copy-then-publish under a seqlock: run and slot go in with `seq` odd - present, not visible - and `seq` goes even after the copy, so a kill anywhere in it leaves nothing observable. Recovery, at attach and on `EOWNERDEAD`, drops a dead slot's leases, reclaims every entry still odd and re-derives every index from the entry table: **the entry table is the truth, everything indexing it is derived**, so a crash mid-update costs a rebuild and not the region. A slot is dead when `(pid, start_time)` no longer matches `/proc/<pid>/stat` field 22. The file outlives every replica; removing it resets the tier.

## Host budget

The region's budget bounds the region, not the host - the failure this box had: at 00:1x `MemAvailable` hit 11 GiB with 97 GB `Mlocked`, one replica at 62 GiB of anon (30 GiB of pooled slabs, 20 GiB of sequence copies), and nothing in the tier had a reason to give it back.

The header therefore carries a second pair both replicas see: `--cache-ram-host-mib` is what the tier may cost the host in total, and `--cache-ram-host-floor-mib` the `MemAvailable` it never goes under (default `min(25 GiB, MemTotal/4)`; 0 turns that half off). Against them count the region's own pages - `st_blocks`, not `used_bytes`: the keeper pins the whole region, so an empty region is still its size in RAM and two replicas mapping one page are charged once - plus each live slot's private bytes: the slabs the pool had to `mmap` for itself, reported into the slot as they change, and the server's sequence copies, which are `std::vector` and not region slabs.

One thread per process looks once a second: under the floor or over the budget it sheds the deficit, and when there is room again - the floor met *plus* 4 GiB, and the budget able to take that much back - it re-`mlock`s what this process punched. The margin keeps a shed that landed exactly on the budget from being undone next pass and shed again after it.

The shed order is the eviction order: empty slabs, then published entries by LRU, skipping anything leased or mid-copy. Each reclaimed run is `munlock`ed then punched (`FALLOC_FL_PUNCH_HOLE|FALLOC_FL_KEEP_SIZE`) under the same lock hold, so no peer can take it between the free and the punch; only 4 KiB-aligned runs are punched, since a misaligned punch takes a neighbour's bytes. `MADV_DONTNEED` is not used - on a shared tmpfs mapping it leaves the page in the page cache, which is the memory the floor is about.

A resident cache entry or a suspended generation is the server's to spill: when a shed cannot cover the deficit, `pressure_deficit()` carries the number and the `[shm]` line says so, at most once per 30 s.

## Where it slots in

1. **The pool draws its slabs from the region**: `fresh` asks the region first and falls back to a private `mmap`, and `give` hands a pointer the region `contains()` back instead of unmapping it. This is the 30.3 GiB - a slab darwin@1 retires is one darwin@0 takes on its next save.
2. **A record publishes its sections after the rename onto its name**, on the writer thread: the region is never the only copy of a state, and the copy is the writer's cost, not the request's. A shed checkpoint state publishes whole under `CKPT_STATE`, and one larger than the free room evicts LRU entries on its way in - a sizing problem for the operator, not a correctness one.
3. **The read side asks the region before the file**: in `unspill_meta`'s `block()`, a section whose length matches the manifest's is copied out in the units the file read uses, the lease held only for the copy. The restore line gains `+ N MiB of it came out of the shared RAM tier, no file read`.
4. **`/v1/cache/probe` offers a `shm` tier** beside `ram`/`disk`/`peer`, and for a grouped record only when every group it names is parked - a partial answer would price the whole depth and then read the packs for the rest. The `[shm]` line rides the `[mem]` cadence - the region's budget belongs to no process.
5. **Eviction is one global figure**: the LRU takes an entry nobody has a lease on, empty slabs first. A foreign entry is dropped, not spilled - its writer wrote the file first, so the tier below has those bytes.
6. **A grouped record - what production runs - publishes its row groups as the writer parks them**, every group in the batch: a deduped one only says the disk had those bytes, nothing about the region. A read asks the region in one lock which groups it holds, takes the rest from the packs, and installs the two in the record's own order, because a span is a position. Each copy is re-hashed against the key it was fetched for, so a publisher wrong about what it had costs a disk read, not a wrong sequence.
7. **A suspended generation's state is parked under a lease** for the life of the suspension, and the vector it used to live in is given back. It is the largest thing a replica holds outside the pool (27.3 GiB on darwin@1 against 0.7 on darwin@0 the same minute) and the one copy no other process could price. The key names the process, the task and the half rather than the content: these bytes are on no disk, so there is nothing for a second replica to agree with, and a state found under a key an earlier incarnation of the same pid had left would be installed for a generation nobody asked for. The lease is the promise that the keeper never hands these bytes back behind a live generation - only the server lets go, and only after the state has been written down (the deficit ladder, next section).

Not wired yet: publish by adoption - an entry naming the run its writer already holds, so a publish costs an insert, not a copy. The pool already draws those buffers from the region, so the memory is shared where the content is not. A mid-flight task stays in one process: a peer installs a *state at a position*, so a parked generation's copy is for its own process to resume from and for nobody else to read.

## Flags

- `--cache-ram-shared NAME|PATH` and `--cache-ram-shared-mib N` - the region and its budget at creation; after that the file's size is the budget for everyone, and a differing request is logged, not honoured. An empty name is off.
- `--cache-ram-host-mib N` and `--cache-ram-host-floor-mib N` - what the tier may cost the host in total, and the `MemAvailable` it sheds to stay above. 0 in either turns that half off; the default floor is a quarter of the host, capped at 25 GiB.

## Tests

`tests/test-shared-ram.cpp` (Linux, `LABEL behavior`, peers are fork+exec, not threads) covers the budget, the LRU, cross-process read and replace, crash recovery and the slab handoff. Three are the host budget's: private bytes move `host_used` and back to zero when reported; a shed takes every empty slab and unleased record, skips the lease, and drops the file's blocks and this process's locked bytes by the same amount; and a 2 GiB region under a 600 MiB budget brings itself under it while `MemAvailable` rises. `unit/test_cache_shm_tier.py` runs servers on one region with `--cache-record-shape whole`: B restores what A spilled from the region and says how many MiB it read from no file. A third case runs the pair with `grouped`, where B restores A's record's *row groups* and prints the MiB that cost no pack read; the C++ file's `holds()` case checks that a whole key list is answered by kind, counts no hit and leases nothing. A fourth case drives a real pool wall (two sequences on one pinned pool): the generation the ladder yields is parked under a lease, its resume says it read the state out of the region, and its completion is the one the same run produces with no region at all.
