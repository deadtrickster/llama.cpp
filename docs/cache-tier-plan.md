# Prompt cache tier: write-through, planned restore, grid snapshots

Plan for reworking the fork's prompt cache (`tools/server/server-slot-sched.{h,cpp}`) after the
ideas in sushi's prefix cache (beamivalice/sushi, `docs/engine-prefix-cache.md`). Branch
`ik/cache-tier-writethrough`, off `ik/glm-all-rebase-20261130`.

## Why

Measured on lab2x1 serving Darwin (qwen4exp: GDN recurrent layers, QSA attention layers, MoE),
2026-12-02:

- Spills are monolithic and happen at eviction: `spilled 166194 tokens (4997 MiB) in 1637 ms`.
  The cache is on disk only after RAM pressure forced it there.
- A restore that needs the KV pool to grow is refused, and the conversation is prefilled again:
  `166194 tokens do not fit and the pool cannot grow ... it will be prefilled` (55 s), and a 243k
  one the same evening. Fixed in part by 0889574a3 (compute-cost bound); the restore still decides
  "fits" late, after reading the file.
- The cache ladder (`server_prompt_cache::degrade`) thins checkpoints under pressure. Its port lost
  its size guards and corrupted the heap (a969f985c). The ladder decides what survives at eviction
  time, from whatever checkpoints happen to exist.
- After a restart, entries on disk come back only through the spill path, and only when the pool
  can be grown in one step.

## What sushi does that we lack

1. Write-through: each finished prefill chunk (1024 tokens) is queued to one writer thread while
   the request runs; the rest of the record lands after the reply is sent. Staged host bytes are
   bounded by a permit (RAM/128, 128 MiB..1 GiB). Eviction only drops memory.
2. Content-addressed storage: KV rows in 256-token groups keyed by absolute position, other
   tensors in fixed blocks, append-only packs, a journal, no fsync, hole punching to reclaim.
   Shared prefixes are stored once; a later turn writes only its new rows.
3. Recurrent snapshots on an absolute grid (every 8192 tokens) plus prompt end minus 30 and reply
   end. Matches are ranked by the deepest restorable snapshot. Re-prefill is bounded by the grid.
4. Planned restore: destinations allocated first, then reads in pack order in fixed units
   (256 MiB) with decode of other requests in between. A restore refused for memory keeps its
   entry; only corruption removes it.
5. Restart-safe index: a stat-based model fingerprint as namespace, a versioned manifest written
   last, tokens re-verified on restore, salvage of the valid prefix of a damaged record.

## Phases

Each phase lands on its own, keeps the existing flags working, and is proven by a test that fails
before it.

### 1. Write-through with one bounded writer

- Reuse the existing writer thread (`poll_writes`). Add a per-slot write-through cursor: after a
  prefill chunk completes and at least `--cache-wt-tokens` (default 4096) new tokens exist past
  the last written point, queue the new KV rows for the slot's entry.
- A byte permit bounds staged host memory (default RAM/128 clamped to 128 MiB..1 GiB). When the
  permit is exhausted, write-through skips that chunk; it never blocks decode.
- At eviction, an entry whose rows are already on disk frees memory without a spill.
- Test: a server test with a dummy qwen4exp model (`test-llama-archs -o`) checks that a prefill of
  N chunks produces disk writes before the request finishes, and that an eviction afterwards
  writes nothing new.

### 2. Planned restore

- Split restore into plan and execute. The plan finds the entry, computes the cells needed,
  grows or frees the pool (the existing `pool_room_for` ladder) and only then reads.
- A plan refused for memory leaves the entry intact and logs the costs compared.
- Read in fixed units (`--cache-restore-unit-mib`, default 256) and yield to decode between units.
- Test: restart the server with a long conversation spilled, send the next turn, and assert
  `cache_n` covers the prompt and no full prefill runs. Repeat with the pool at its floor.

### 3. Grid snapshots for recurrent state

- Take recurrent-state checkpoints at absolute positions (every `--checkpoint-grid`, default 8192)
  and at prompt end minus 30. Keep the newest two in RAM; older ones exist only on disk.
- Rank cache matches by the deepest restorable checkpoint, not by raw token match.
- Remove the ladder's checkpoint thinning (degrade levels 0 and 1); keep level 2 (drop draft state).
- Test: a 3-turn conversation where turn 3 diverges mid-history re-prefills at most one grid
  span.

### 4. Content-addressed row groups

- Store KV rows in 256-token groups keyed by absolute position, hashed (XXH3), in append-only
  packs with a journal. Records reference groups; a shared prefix is stored once.
- Reclaim dead groups with `fallocate(FALLOC_FL_PUNCH_HOLE)`.
- Test: two conversations sharing a 100k-token prefix store it once (bytes on disk grow by the
  divergent part only).

### 5. Restart-safe index

- Namespace the cache directory by a stat-based fingerprint of the model files and the state
  layout; version the manifest and write it last; re-verify tokens at restore; salvage the valid
  prefix of a damaged record at scan.
- Test: corrupt the tail of a record; restart; the valid prefix restores.

## Out of scope

- Cross-server cache sharing. The llama-router keeps each conversation on the server that holds
  its cache.
- Any change to the RAM tier's budget accounting beyond what phase 1 needs.

## Decisions

Recorded as each phase lands.

### Phase 1: write-through with one bounded writer

**Where the cursor lives**: on the seat, `server_slot::wt_n_tokens` - the number of prompt tokens whose KV
rows have been handed to the writer and accepted. It is the seat's, not the cache entry's, because during
prefill the conversation has no cache entry: the KV lives in the pool and the seat is the only thing that
knows how far it has gone. The submitter advances it when the submit is accepted (not when the write
lands), so a chunk skipped for the permit is retried against the same cursor at the next boundary and two
submits never cover the same rows. Set to the restored prompt's length when a state is loaded into the
seat, reset to 0 with the seat.

**What is written**: one whole state snapshot of the sequence at `n_tokens` prompt tokens, taken with
`llama_state_seq_get_data_ext` right after the `decode()` that placed those rows, through the existing
L2 format. Not incremental rows - those are phase 4. The file is named by the hash of its tokens as every
spill file is, so the snapshot of a prefix is the same file a later save of that prefix would write, and a
restart finds it through `index_disk()` with no new format.

**Which writer queue**: the one that exists. `l2_write_job` gains a `through` flag; the thread, the queue,
`poll_writes()` and the disk budget are unchanged. A write-through job holds a *copy* of the state (the
seat keeps its KV), so unlike a spill it hands nothing back to the entry when it lands.

**The entry**: created at submit as a disk-only index entry (tokens resident, `resident = false`,
`writing = true`, no buffers) so that `poll_writes()` can apply the landed file by uid, a prefix match can
find it immediately, and `pool_room_for_restore` can plan for it. A failed write erases the entry; the
cursor is not rewound, because a whole-state snapshot at the next boundary covers these rows anyway. It
costs no RAM-tier budget: `size()` counts buffers and the entry has none.

**The permit**: `wt_permit_bytes`, charged with the size of the staged buffers at submit and released in
`poll_writes()` when the job's result is applied (the buffers die there, for a landed write and a failed
one alike). Checked at submit only, never waited on: when it is exhausted the chunk is skipped and logged,
and the request keeps running. Default `RAM/128` clamped to `128 MiB..1 GiB` over `_SC_PHYS_PAGES`,
`--cache-wt-permit-mib` overrides it. `--cache-wt-tokens` (default 4096) is the minimum distance past the
cursor; 0 disables write-through. With no `--slot-save-path` there is no disk tier and write-through is
inert, so the default changes nothing for a server that does not use the disk cache.

**Eviction of rows already on disk**: `prompt_state_save` asks the cache to adopt a write-through file
before it copies the KV: if the seat's cursor says it wrote exactly this prompt length and an entry holds
those tokens on disk, the entry takes the seat's prompt metadata (checkpoints, pins, turn starts) and
stays disk-only. The RAM tier never sees those bytes and the eviction writes nothing new. Adoption is
narrowed to the cursor match on purpose - the file is trusted only for the prefix the seat itself
submitted.
