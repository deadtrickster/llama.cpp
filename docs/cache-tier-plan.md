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
seat.

It is not cleared when the request ends. The written point describes the conversation, and the conversation
outlives the request: the rows are on disk whether or not the seat is still busy. It goes to 0 when the
prompt goes (prompt_clear, a lora change, a child or stateless task releasing its seat) and when the rows
move out from under it (context shift, which rewrites the token list and shifts the positions). When a seat
hands its sequence over, the cursor travels with the prompt - into the sequence record on `seat_release()`,
back on `seat_acquire()` - so an idle conversation evicted much later is still known to be on disk.

**When it writes**: every `--cache-wt-tokens` past the cursor, checked after a `decode()` that succeeded, so
the snapshot is of rows the context has placed and not of a half-applied batch; and once more, forced,
when the reply ends. The forced write is what makes the property worth having: the generated rows are part
of the conversation the next turn restores, and a snapshot taken only at the end of the prompt would leave
them to be written by the eviction after all.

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
`--cache-wt-permit-mib` overrides it. `--cache-wt-tokens` is the minimum distance past the cursor; 0 disables
write-through. With no `--slot-save-path` there is no disk tier and write-through is inert, so the default
changes nothing for a server that does not use the disk cache.

**The default is 0 - write-through is off.** What it costs is not the request path but the disk: each snapshot
is the whole state, so a prefill of N tokens with `wt = --cache-wt-tokens` writes N/wt snapshots whose sizes
run from one chunk to the full state - `(N/wt + 1)/2` times the final state in bytes. Measured at `wt=32` over
a 231-token conversation: writes of 0.217, 0.266, 0.314, 0.362, 0.417 and 0.518 MiB, 2.1 MiB total for a
0.52 MiB state (4.1x, the formula's 4.1). At the 4096 that was written here first, a 100k-token conversation
is ~12.7x its state - tens of gigabytes of NVMe written per long conversation, which is not a default anyone
should ship. Off also keeps the cache's existing behaviour: with write-through on, the entry a conversation
ends at covers its generated reply and the mirror pass finds the rows already on disk, and several tests of
the ladder and of slot save/restore read those older shapes. The mechanism is complete and tested (the phase
1 tests pass `--cache-wt-tokens` explicitly); **phase 4 - content-addressed row groups, which write only the
rows that are new - is what flips this default on.**

**Eviction of rows already on disk**: `prompt_state_save` asks the cache to adopt a write-through file
before it copies the KV: if the seat's cursor says it wrote exactly this prompt length and an entry holds
those tokens on disk, the entry takes the seat's prompt metadata (checkpoints, pins, turn starts) and
stays disk-only. The RAM tier never sees those bytes and the eviction writes nothing new. Adoption is
narrowed to the cursor match on purpose - the file is trusted only for the prefix the seat itself
submitted.

The save settles the write queue first, and waits for that entry's own snapshot if it is still on its way
out. Waiting looks like the thing phase 1 promised not to do, but the promise was about the request path:
nobody is blocked behind a write-through job while it generates. An eviction is the opposite moment - the
conversation is finished, the alternative is copying the same megabytes out of the pool a second time, and
the spill path already waits for its own write for the same reason. The server thread is what applies a
landed write and it does not run while every slot is idle, so without this the file of a conversation that
ended two seconds ago is invisible to the eviction that wants it.

**The flush adopts too**: `flush_prompt` saves a sequence with its own cursor (`seq_wt_written`), not with 0.
Idle sleep and shutdown are the two moments a file has to be complete before the process or the model goes,
and the flush is where the adoption matters most. Passing 0 there cost more than a duplicated write: the
flush saw a disk-only entry as "not cached" (`contains()` looks at resident entries, deliberately), created a
second entry for the same conversation, and the first entry went with it - so when the seat's snapshot landed,
`poll_writes()` found no entry for its uid, applied its orphan rule and unlinked the file. The file a
write-through snapshot writes and the file the flush writes for the same tokens are the *same path* - the name
is the hash of the tokens - so the orphan rule deleted the state the flush had just written. Measured, one
shutdown: `adopted the write-through file of 231 tokens (0.518 MiB), nothing to spill`, then
`dropping the orphaned file of 171 tokens, its entry went: l2p-...-171-...spill`. Adoption is now on the
flush path, one entry per conversation, and the sleep/wake test's conversation comes back.

**`release_superseded` releases strictly shorter entries.** An entry with the same token count and the same
tokens names the same file, so releasing it unlinks the state the entry that just landed is pointing at.

**Every path that deletes a spill file says so.** `erase()` and the orphan rule in `poll_writes()` were
silent, and a cache that loses bytes without a line in the log costs a minute of guessing per hypothesis;
both now name the token count and the path.

**What the entry covers**: the conversation as it ended - prompt and the reply generated from it. A follow-up
that re-sends that history is served from the file; a request that re-sends only the prompt (a regeneration)
finds nothing, because the entry is longer than the request and a prefix match needs the entry to be the
shorter side. Before write-through that case sometimes hit a mid-conversation entry the eviction had left
behind; the snapshot ladder keeps only its newest file precisely so that disk usage stays bounded, so the
regeneration pays the prefill. This is the trade, made on purpose.

### Phase 2: planned restore

**The plan is asked before the file is opened.** `pool_room_for_restore` prices the entry that `find()` would
pick - the same `find_better` `load()` uses, so the plan and the restore cannot disagree about which entry is
being talked about - runs the existing ladder for it, and its answer is now acted on: a refusal skips the
read. Before this the ladder ran for the restore and its answer was thrown away, with a comment saying a
restore that could not have its cells should be attempted anyway "so that its failure is the KV cache's own
line in the log". It got that line, and paid for it with the whole read: the file came into host buffers,
was handed to `state_seq_set_data`, was refused there, and the turn prefilled anyway. Now the answer is a
boolean the load obeys, and a refused restore costs one warning line.

**What a refusal says**: both prices, in the units each is measured in - the bytes the read would have taken
and the tokens the prefill will take at the rate the server has actually measured (`metrics.prompt`), with
"no rate measured yet" on a server that has served nothing. The entry stays on disk. Measured, the first
request of a fresh server against a 255-token entry and a static 256-cell pool:

```
[pool] a cached conversation coming back: 255 tokens, 1 more cells than the pool has free
[pool] a cached conversation coming back: 255 tokens do not fit and the pool cannot grow (256 cells, 0 held, 256 free, 256 reachable); it will be prefilled
[pool] restore refused: reading 0.555 MiB vs prefilling 255 tokens with no rate measured yet; the entry is kept on disk
```

and no `L2: restored` line, because nothing was read.

**The units**: `--cache-restore-unit-mib` (default 256, 0 = read it in one go). The payload of a spill file
is a length prefix and two blobs; each blob is read in units of N MiB and each unit runs inside
`queue_tasks.yield_to_queue`. The phase said "yield to decode between units" and there is no decode to yield
to: one server thread runs the loop, so nothing is decoding while a restore reads. What the yield does buy is
the thing the same call buys the decode loop - the queue worker drains tasks while the server thread is busy,
so a cancel, a `/slots` or a `/metrics` scrape is answered in the middle of a long read instead of after it.
While yielding, `process_single_task` accepts only `METRICS` and `SLOT_GET`, which is also what makes the
yield safe: `unspill()` holds a reference into `states` for the length of the read, and no task that could
insert, erase or spill an entry runs. The buffers are resized before the first unit, so a reader that walks
the cache during a unit sees a stable entry with its final size. `yield_to_queue` asserts that it is not
nested; a completion task never reaches `get_available_slot` while another yield is in flight, because the
worker declines every task but those two while a yield is active.

**Test hooks**: `LLAMA_SERVER_RESTORE_UNIT_BYTES` and `LLAMA_SERVER_RESTORE_DELAY_MS`, the pair of
`LLAMA_SERVER_L2_WRITE_DELAY_MS`. With 64 KiB units and 60 ms per unit, an 18 MB test model's state is a
few hundred milliseconds of yield windows, which is what `test_a_long_restore_leaves_the_queue_moving`
measures: the scrape returns while the request that triggered the restore is still running.

**One constraint the tests found**: the spill file name carries a fingerprint of the model *and* of `n_ctx`
and `kv_unified` (`build_prompt_cache_model_key`), so a server started with a different context size or a
different pool layout does not see the previous run's entries at all - they are another layout's files, and
the ladder never prices them. That is the right verdict - a state saved for another layout is not this pool's
to read - and worth knowing for phase 5, where the namespace is made explicit instead of being hashed
together with the model.

**A state that lives in one position resumes only past the tip it was written at.** Measured on the
pre-write-through server with a 231-token entry (a 168-token prompt plus its reply) on the recurrent test
model, and on the hybrid `pos_min` rule (`llama_memory_hybrid::seq_pos_min` is the *max* of its parts, so the
recurrent part governs):

| the request | read? | reused |
|---|---|---|
| the conversation plus one new token | yes | **199 of 200** |
| the identical conversation | yes | **0 of 199** - full prefill |
| a regeneration (its first 168 tokens) | yes | **0 of 168** - full prefill |

The next turn of a conversation is the first shape, and it works. The other two have nowhere to resume: a
recurrent state has already consumed its tip, and re-evaluating an earlier token on top of it would consume
the tip a second time. (Both still answered exactly what a server with an empty cache answered, so the read
was cost and not corruption.) A full-attention KV cache has no such limit - it drops the extra cells and
reuses the common prefix, which is why the same tests on the attention preset reuse at any request length.

`server_prompt_cache::load()` now refuses the read before opening the file for those two shapes - spilled,
no checkpoints, model with recurrent state, request not longer than the entry - and says so; the entry stays
for a request that does go past its tip. That is the planner answering the second question, not only the
first: whether an entry can be *hosted* and whether it can be *served from*.

What the live slot has and the disk tier does not is a state **below** the tip: a regeneration inside a slot
that never lost its conversation reuses 164 of 168, because the slot holds context checkpoints and a
checkpoint is a state at a depth. `index_disk` reads those checkpoints' metadata out of a spill header and
then discards it (`server-slot-sched.cpp`, the `// checkpoints are not spilled` comment) - their state bytes
were never written. **Phase 3's grid is what closes this**: snapshots at a depth grid, so a restored
conversation has a resume point below its tip and the two shapes above reuse instead of prefilling. Until it
exists, the restore tests re-send the conversation as the token ids the spill file's own header carries, which
is the one handle both sides agree on (and the reply's text re-tokenizing to a different id count on the test
model shows why a text handle would not do).
