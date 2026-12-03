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

**3a is done** - a spill file carries the state of an entry's newest context checkpoints, so a conversation
that comes back from a file resumes below its tip instead of only past it (see *Phase 3a* in the Decisions).
**3b is done** - `--checkpoint-grid` puts those depths at absolute positions (3b-1), a match ranks by the
deepest restorable one (3b-2), and the ladder no longer thins checkpoints (3b-3). Two things are still open:

- keep the newest two checkpoints in RAM and let older ones exist only on disk;
- the phase's test - a 3-turn conversation where turn 3 diverges mid-history re-prefills at most one grid
  span. Measured in *3b-3* and not met: by that point the retry has taken the entry into the slot, so the
  in-slot regeneration path owns it and is not offered the checkpoint states the slot arrived with.

### 4. Content-addressed row groups

- Store KV rows in 256-token groups keyed by absolute position, hashed (XXH3), in append-only
  packs with a journal. Records reference groups; a shared prefix is stored once.
- Reclaim dead groups with `fallocate(FALLOC_FL_PUNCH_HOLE)`.
- Test: two conversations sharing a 100k-token prefix store it once (bytes on disk grow by the
  divergent part only).

**The design, as read from the tree (2026-12-03).** Three facts from the serializer decide the shape:

- `llama_kv_cache::state_write` (src/llama-kv-cache.cpp:2927) selects cells with an inline predicate over the whole pool and emits them in
  ascending **cell index**, not by position; the absolute position is in the per-row meta (:3254) and the stream prologue carries the source
  `seq_id` (src/llama-context.cpp:4210). So the bytes of a set of rows depend on the pool's allocation history and on which seat held the
  conversation - hashing the blob as it stands today would key the same KV to different groups. A group write has to select a position window
  and emit the rows sorted by position.
- The read side empties the destination first - `seq_rm(dest_seq_id, -1, -1)`, src/llama-kv-cache.cpp:3385 - and takes positions from the
  stream. Assembling a record out of N groups therefore needs a read that does not wipe.
- This model family's memory is three sections (src/llama-model.cpp:3511): attention KV, the recurrent state, and the QSA indexer KV.
  Attention and indexer rows are one per token; the recurrent state is one row per sequence (src/llama-memory-recurrent.cpp:997) and cannot
  be grouped at all. It is already what a context checkpoint carries (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`), so a record is groups for the row
  sections plus a checkpoint state for the recurrent one - phase 3a's payload, unchanged.

So:

- **Group** - the rows of one section whose absolute positions are in `[g*256, (g+1)*256)`, in ascending position order, in the existing
  meta+data framing (K row-contiguous, V as the transposed writer lays it out). Keyed by `(model_key, section, pos_lo)`; the identity of the
  bytes is `XXH3-128` over the data section, which is seq-id-free, while the positions live in the store header. A record reuses a group only
  when the key and the hash both match - that is what makes a shared prefix one copy on disk.
- **Pack** - an append-only file of group payloads, 4 KiB-aligned, with one journal record per append: `(group key, hash, pack, offset, size)`.
  The index is rebuilt from the journals at start. Nothing is ever written back, so a crash costs a torn journal tail and not a corrupt middle.
- **Record** - what a spill file is today (the v4 header: tokens, checkpoints, pins, turn starts) plus the list of `(group key, hash)` it needs
  and the checkpoint state for the recurrent part. v4 files stay readable, and a record with no groups is a v4 file.
- **Reclaim** - when the last record referencing a group goes, `fallocate(FALLOC_FL_PUNCH_HOLE)` over its range. The pack is the unit of the
  file, the group is the unit of the hole.

One consequence of the SWA mask: `state_write` skips SWA-masked cells (:2957), so for a sliding-window cache a window below the live window
selects no rows at all. Those groups simply do not exist for such a model and its record leans on its checkpoint state - which is what the
record already carries.

Items, in the order they can be landed and each one tested:

- **4a** - the position-windowed row serializer, in the library: `llama_state_seq_get_data_span()` / `llama_state_seq_set_data_span()` in
  `src/llama-ext.h` (the staging header - no public-API churn), backed by a `state_write_span` / `state_read_span` pair on `llama_memory` that
  **refuses by default**, so no backend can silently emit the wrong bytes. Implemented for `llama_kv_cache` (window, position order, a read
  that does not wipe) and forwarded by the hybrid memories to their row sections only. Test: a `test-llama-context` case that moves a
  conversation's rows through a span buffer - whole, and in two halves inserted in reverse order - and matches the baseline logits; a model
  with no row sections skips with a reason.
  - **As landed.** `llama_state_seq_span_supported` / `_get_size_span` / `_get_data_span` / `_set_data_span` in `src/llama-ext.h`, over
    `state_span_supported` / `state_write_span` / `state_read_span` on `llama_memory_i`; the two serializers `GGML_ABORT` there, so a backend
    that has not said yes cannot produce a group of the wrong bytes and callers use the probe. `llama_kv_cache` implements them (window,
    ascending absolute position, a read that does not wipe, a failed attempt giving back only the cells it allocated), and `llama_kv_cache_iswa`,
    `llama_kv_cache_dsa`, `llama_kv_cache_dsa_iswa`, `llama_kv_cache_msa`, `llama_memory_hybrid`, `llama_memory_hybrid_idx` and
    `llama_memory_hybrid_iswa` forward to their row sections in `state_write()`'s order. `llama_kv_cache_dsv4` keeps the refusal: its state is a
    compressed summary plus a magic/version/mode header, and hashing summaries and calling them KV is not what a group is for. A span stream
    carries neither `io_magic` nor a `seq_id`, so it is not a `llama_state_seq_*` stream - see the header comment. Ties (a model with more than
    one row per position) break on cell index, so such a group round-trips but may fail to dedup; the code says so where it sorts.
- **4b** - the pack store in `tools/server`: append, look up by key, journal, rebuild the index at start, punch holes. Test: storing the same
  group twice grows the pack by nothing, and two records that share a prefix share their groups.
  - **As landed.** `tools/server/cache-pack.{h,cpp}`, in `server-context`: `cache_pack_store` over
    `pkp-<model_key>-<seq6>.pack` with one `.log` journal per pack, keyed by `(model_key, pos_lo, n_window)` and
    identified by `XXH3-128(payload)`. A group is one span blob for one window - the library frames the sections, so
    the store never parses KV bytes and `section` is not in the key; and since a span stream carries no `seq_id`
    (4a), hashing the whole blob is safe, which supersedes this plan's "hash the data section only". Journal records
    are fixed 64 bytes (`magic, type, pos_lo, n_window, model_hash, hash_hi, hash_lo, offset, size, crc`, the last
    an XXH64 of the others) appended **after** the payload is flushed, so a record is proof that the bytes are there.
    A bad CRC, another model's hash, an impossible record or a record naming bytes past the pack's end ends the
    replay - a torn write shifts what follows rather than removing it - and the count surfaces as
    `stats().n_torn_records`. Ranges are 4 KiB aligned and zero-padded: Linux punches only fully covered blocks, and
    a 5120-byte range at an unaligned offset was measured reclaiming nothing. Refcounts live in RAM and are the
    caller's; `reclaim()` is explicit (never from `unref()`, never at `open()`) and `mark_seeded()` gates it, because
    at startup every group looks unreferenced and a store that punched on that would delete a working server's
    conversations. A dead tail - payload written, record lost - comes back via `truncate` to the cursor, which needs
    no punch support, and the next append reuses that space because appends seek to the cursor rather than appending.
    `verify = true` on read recomputes the hash and fails as a lost group: restoring rows that are not this
    conversation's is worse than a miss, and one pass measured 245 us per 6 MiB (26 GB/s, and 6 MiB is a
    256-token group on the Darwin arch) against a disk read of the same bytes. Packs rotate at `pack_max_bytes`
    (1 GiB, floored at 1 MiB) and only the newest is appended to. Where `FALLOC_FL_PUNCH_HOLE` is missing the
    store still dedups and reclaim is a no-op.
  - **Test.** `tests/test-cache-pack.cpp` (ctest `test-cache-pack`, `LABEL behavior`, no model, no server, ~0.1 s):
    seven cases, 46 checks - the same group twice grows the pack by nothing; a record continuing another adds one
    group and reuses the shared ones; a byte flipped inside a group's own range fails verification while the
    unverified read shows the patch reached the file; the index comes back from the journals with the cursor where
    the index says; a journal cut 20 bytes from the end loses that last group and keeps the four before it; punching
    the middle of three groups returns its space, keeps the pack's apparent size, and leaves both neighbours reading
    as themselves; a 42-byte dead tail is reported, returned, and then written into.
  - **Failing before.** Two, both caught by these cases rather than argued. The first draft opened the pack with
    `ofstream(out|ate)`, which truncates on open, so every append deleted the groups before it (6 of 46 checks).
    And with `ALIGN` dropped to 1 the punch reclaims nothing (`16384 before, 16384 after`), which is the padding's
    whole reason for existing.
- **4c** - write-through writes groups. The seat's cursor becomes a group boundary and a snapshot writes only the groups past it, which ends
  the `(N/wt + 1)/2` cost recorded in phase 1. Test: the one this phase was written for - two conversations sharing a prefix, bytes on disk
  growing by the divergent part only (scaled to the test model: a shared prefix of several groups).
  - **As landed.** `--cache-group-tokens N` (default **0 = off**, `LLAMA_ARG_CACHE_GROUP_TOKENS`). A grouped snapshot writes the whole windows
    past the seat's written point into the 4b store and then a **v5** record, whose header gains `u32 n_groups` and then
    `i64 pos_lo, i32 n_window, u64 hash_hi, u64 hash_lo` per group - the list is the whole list from window 0, in order, and it is also the
    cursor. The payload keeps the target context's `PARTIAL_ONLY` non-row state, the draft state and the carried checkpoint states, and loses
    the whole-state `main`: the rows are the groups. `L2_SPILL_VERSION` stays 4 and `L2_SPILL_VERSION_GROUPS = 5` is what a group record
    carries; `l2_read_header` accepts 2..5 and parses the list. A window that comes back with no bytes is named with hash 0, which says
    "nothing here" rather than "not covered".
  - **An intermediate landing, and what survived it.** While restore was 4d's work, every read path refused a v5
    record rather than reading half a state, and packs were not counted in `disk_size()` or budgeted. The refusal
    that is still there is `adopt_disk_copy()`'s - an adopting seat would inherit a group list it did not compute.
    A store that will not open stays a warning and not a failed start: "write-through keeps whole states".
  - **The seat's cursor becomes a group boundary**: `n_snap = (n / group) * group` is what the distance test sees and what a snapshot covers,
    and `wt_n_tokens = n_snap` on success, so a record never claims rows it did not write. The rows between the boundary and the tip stay in
    the seat. Hashing happens on the server thread (`append_id` - the caller already holds the bytes); the payload write and the journal record
    happen in `l2_worker`, and the groups are appended **before** the record file, so a record cannot name rows the store does not hold. The
    group bytes are charged to the write-through permit and given back in `poll_writes`.
  - **Groups are windows of positions and the record cuts tokens by index**, so the two line up only while a position is a token index. That
    holds for a text prompt and fails for a multimodal one, where one chunk occupies several positions - those keep whole states. It is not the
    sliding window that breaks it (see Failing before), and `n_window` in the record is the store's window, which `append` refuses anything
    else about.
  - **The group list must never survive into another conversation.** `prompt_load()` clears it along with moving `wt_n_tokens`, and
    `prompt_write_through_slot()` drops it whenever `wt_groups.size() * group_tokens != wt_n_tokens` - the two cursors describe one written
    point, and a list carried over from a state the seat did not extract would name another conversation's rows at these positions. 4d seeds
    it from the record's own list instead. Dropping it costs a re-extraction and not a write, because the store dedups byte-identical rows.
  - **Test.** `tools/server/tests/unit/test_cache_groups.py` (3 cases, the qwen4exp dummy, CPU, 2 MiB RAM tier): a prefill with the flag puts
    the rows in a `pkp-*` file and says so on the log, and with the flag at 0 no pack file exists at all; two conversations sharing 134 of
    their 166 tokens grow the pack by the divergent window only and by well under a third of what the same pair costs with the flag off; and a
    grouped server still serves, still restores a whole-state record, and reports a grouped one as "recorded as row groups" instead of
    restoring half a state.
    Measured on that model, two 169-token conversations sharing 134: **with groups** the pack holds 319,488 bytes for both - A wrote 5 groups
    (0.242 MiB of payloads) and B added **1 group, 0.048 MiB**, against a 0.931 MiB whole state - and 5.46 MiB was written in total (5.22 MiB
    of records + 0.24 MiB of rows). **Without groups** the same pair wrote 7.55 MiB and left 1.95 MiB on disk. The divergent conversation
    therefore costs 0.048 MiB of rows instead of 2.84 MiB of whole-state snapshots. The residual 0.169 MiB per record is the recurrent GDN
    state and the checkpoint states, which a span does not carry; 4e reports write amplification per run.
  - **Failing before.** Three, all of them the test's doing rather than an argument. The guard for "positions run
    from 0" was `llama_memory_seq_pos_min(...) == 0`, and on the qwen4exp dummy that returned **31**, so no pack
    file was created at all: a sliding-window cache legitimately reports its lowest retained row at 31 while the
    conversation still runs from 0. Then the shared-prefix test failed `266560 -> 266560`, because `prompt_load()`
    moved `wt_n_tokens` and not `wt_groups` - the visible symptom was B writing nothing, the real one that a longer
    B would have written a record naming A's rows for the window where the two diverge. And a loaded regression run
    reported `growth 213248 over A's 106624`: the measurement was racing the asynchronous writer, and it now reads
    the directory only after it has been quiet for 0.6 s.
- **4d** - restore: assemble a record's groups into the seat, then the checkpoint state; the eviction and adopt paths take the same shape.
  Test: restart, and a conversation that diverges mid-history resumes at a group boundary.
  - **As landed.** `install_groups()` puts a grouped entry into a sequence: it empties the sequence with
    `llama_memory_seq_rm(mem, seq_id, -1, -1)` first (neither read does it, and a seat that still held its last
    conversation would keep those rows under the new ones), installs the record's `PARTIAL_ONLY` payload, then the
    groups in window order with `llama_state_seq_set_data_span`, then the record's tail block. The order is the
    design: `state_read_sinfo` empties the destination, so the partial has to come first; `state_read_span_sinfo`
    never empties, so spans land on top of it. Every group is read with `verify = true` - one that does not hash to
    what the record says is not this conversation's rows - and a failure rolls the sequence back to empty and gives
    up the restore rather than installing half. `load()` publishes `prompt_cache.loaded_groups` so the seat's cursor
    becomes the record's own list, which is what 4c's invariant then checks.
  - **Grouping is refused for a model whose `PARTIAL_ONLY` state carries rows.** New library probe
    `llama_state_seq_partial_has_rows()` over `llama_memory_i::state_partial_has_rows()`: `llama_kv_cache` answers
    true when `swa_type != LLAMA_SWA_TYPE_NONE` (its partial *is* the window's own rows), the recurrent memory
    answers false (one slot per sequence, no token rows to overlap), iswa answers true if either half does, and the
    interface default is true - the safe answer is the one that declines the optimisation. For a sliding-window
    model the record's payload and the groups it names would overlap and installing both puts two cells at one
    position, attention over a row twice; it is also the case where grouping buys nothing, because for such a model
    the whole state *is* the window.
  - **A conversation's tip is a grouped record (v6).** Without this the release wrote a v4 whole state, which
    supersedes and deletes the shorter grouped records of the same conversation - so groups paid only while both
    conversations were alive, and after a restart nothing used them. v6 is v5 plus one block after the checkpoint
    states: the rows between the last whole window and the tip, read and installed as a span like any other. They
    ride in the record because no group names them - the store refuses a window that is not its own, and two
    conversations of different lengths would not share a short last window anyway. The version says the block is
    there, rather than a flag or a remainder a reader has to infer, and a v5 record reads unchanged;
    `l2_read_header` accepts 2..6. The seat's cursor invariant became `groups.size() == wt_n_tokens / window` (the
    floor, not equality) because the cursor can now sit past the last boundary, and after a restore it is the length
    of the state that came back.
  - **A record's group list carries no model key, so the store owns it** (`cache_pack_store::own()`, applied at every
    index lookup and insert): the journal indexes a group under the store's fingerprint, while an id read back from a
    record header carries an empty one. Before that, a group written by one process was never found by the next
    ("no group for /0+0").
  - **Each header field is written as the type it is read back as.** `w.put((int64_t) g.key.pos_lo)` against
    `r.get(g.key.pos_lo)` - `llama_pos` is 32 bits - desynced every entry after the first; see Failing before.
  - **The refcounts and the budget.** A group list changes hands in one place, `set_entry_groups()` - called when a
    grouped write lands in `poll_writes()` and by `index_disk()` - and is dropped in `erase()`. `mark_seeded()` runs
    right after `index_disk()`, because until every record has said which groups it names, every group looks free and
    a punch on that would delete a working server's conversations. `reclaim_packs()` is driven only by `trim_disk()`,
    when the budget is over and nothing is left to drop, and a store that cannot punch returns 0 there so the loop
    ends instead of spinning. `disk_size()` adds `packs->stats().bytes_payload`: a group two conversations share is
    one copy on disk and is charged once.
  - **`main_is_partial`** is set as soon as a grouped record's payload is read, and it blocks `spill()`, `mirror()`
    and `can_degrade()`: the ladder's stale-mirror dance would write that partial out behind a v4 header that
    promises the whole KV. `adopt_disk_copy()` still skips grouped records - an adopting seat would inherit a list it
    did not compute - while the restore side reads them fine.
  - **A grouped entry re-reads its own header on restore.** Records are named by their tokens, so a differently
    encoded record of the same prompt lands on the same path; if the group list or the tail flag on disk no longer
    matches the entry in RAM, the entry is a miss rather than a double install.
  - **Test.** `test_grouped_server_restores_from_row_groups` and `test_damaged_pack_prefills_instead_of_answering_wrong`
    in `tools/server/tests/unit/test_cache_groups.py` (now 4 cases, the qwen4exp dummy, CPU). Measured: after the
    first run of two 169-token conversations sharing 134 tokens, the directory holds two **v6** records of 369,669
    bytes each and one pack of 6 groups / 0.29052 MiB (A wrote 5 windows, B added 1). A second server process
    indexes both, answers both byte-identically at temperature 0, logs
    "restored 169 tokens as 5 row groups (0.242 MiB of rows) plus 0.169 MiB of non-row state" for each, and writes
    "+ 0 of 5 row groups new" at its own releases - nothing new. Against the 0.931 MiB whole state per conversation
    that phase 1 measured, the pair now leaves ~1.0 MiB on disk in total where the ungrouped path left 1.95 MiB.
  - **Failing before.** Three: the `pos_lo` width desync above (restoring a record the same process had just
    written answered `no group for /0+0`); then the model_key gap, the same line from a second process whose index
    had been replayed under the store's fingerprint; and a failed grouped install that reported "nothing taken, the
    slot is untouched" after it had already emptied the sequence - the next request landed on an empty sequence in
    a seat that believed it held a conversation, and the server aborted in `pre_decode`. That last one is what
    `test_damaged_pack_prefills_instead_of_answering_wrong` pins (truncate the pack's payloads, ask for A then B):
    before the fix the second request died with `RemoteDisconnected` instead of prefilling.
- **4d-2** - a dead group is punched whether or not there is a disk budget.
  - **As landed.** `trim_disk()` reclaims when the tier holds dead groups and `--cache-disk 0` (the default):
    the budget was the only thing that asked for a punch, so with no budget an entry that aged out or was
    dropped left its windows in the pack for the life of the directory. Once per death, not once per poll -
    `reclaim()` drops what it punched from the index, so the next pass sees nothing, and a store that cannot
    punch returns 0 there.
  - **A group is dead only after it lived.** `refs == 0` cannot tell a dead group from one that is mid-write:
    the store indexes a group when its payload is appended, and the server takes the reference only when the
    write lands in `poll_writes()`, so every brand-new group sits at zero references for a moment and a punch
    on that would delete a conversation being written right now. New `entry::lived`, set by `ref()` and by
    `mark_seeded()` for whatever is still at zero when the caller finishes naming what it holds - which is
    also what makes the dead groups of a previous process punchable again after a restart.
    `bytes_reclaimable()` and `reclaim()` both skip a group that never lived.
  - **Test.** `test_a_reaped_conversation_gives_its_row_groups_back` in `test_cache_groups.py` (now 5 cases):
    `--cache-reap-seconds 1 --cache-disk 0`, two conversations sharing a prefix, then a third to give the
    scheduler a pass. The verdict is `st_blocks`, not the file size: the blocks fall, the apparent size does
    not (a punch keeps the size, so the offsets the records name stay valid), the log says so, and both
    conversations still answer as themselves - a punch that clipped a neighbour would show there.
  - **Failing before.** The same test against a binary built from the committed tree: `the pack still holds
    319488 of the 319488 bytes it held before the reap: nothing was punched`, with the reaps in the log and no punch
    line at all. A hand run of the pre-change server showed the same shape - `0.048 MiB reclaimable` at the reap,
    `size=266240 blocks=520` before and after - the store knew what it could give back and had no reason to.
- **4e** - flip `--cache-wt-tokens` to a measured default with the write amplification recorded per run (bytes written per conversation over
  the size of the state it describes), plus the phase's regression.
  - **What was measured, first.** One 166-token conversation on the qwen4exp dummy, CPU, each configuration in a
    fresh directory; the bytes are the L2 writer's own log lines (the record it wrote plus the group payloads it
    appended), and the yardstick is one whole-state snapshot of the same conversation (0.362 MiB). The sweep is
    the script `wa-sweep.py` (its table is in the run's `wa-sweep.json`):

    | `--cache-wt-tokens` | window | snapshots | record MiB | rows MiB | total MiB | x the state |
    |---|---|---|---|---|---|---|
    | 32  | whole state | 2 | 0.483 | -     | 0.483 | 1.33 |
    | 64  | whole state | 2 | 0.628 | -     | 0.628 | 1.73 |
    | 32  | 32          | 5 | 1.183 | 0.240 | 1.423 | 3.93 |
    | 64  | 32          | 2 | 0.338 | 0.194 | 0.532 | 1.47 |
    | 128 | 32          | 1 | 0.169 | 0.194 | 0.363 | 1.00 |
    | 64  | 64          | 2 | 0.338 | 0.194 | 0.532 | 1.47 |

  - **The finding that decides the default: the rows are already 1x.** Whatever the cadence, the pack holds one
    copy of each window (0.194-0.240 MiB here) - the seat's cursor is the group list, so a window is never
    written twice. Everything above 1x is the record's non-row part - the state a span does not carry, the draft
    state and the checkpoint states - rewritten at every boundary: 0.17-0.24 MiB per snapshot on this model. So
    the question is not whether to write through but how far apart the boundaries are, and its answer is a ratio
    of the model's own sizes: 1.5 KiB of rows per token against a 0.17 MiB state here, about 24 KiB per token
    against a 112 MiB recurrent state (plus the checkpoint states it carries) on the production shape. A constant
    that is near 1x on one shape is far from it on the other.
  - **As landed: the default is a measurement.** `--cache-wt-tokens` is **-1 = auto**, and auto prices the
    boundary at the first grouped snapshot from the bytes that snapshot is about to write -
    `WT_AUTO_RATIO * bytes_record / row_bytes_per_token` - so the repeated part of a write is at most half the
    total, an amplification of `1 + 1/ratio` = 1.5, on any model's numbers. Measured on the dummy at a 64-token
    window: `write-through boundary set to 256 tokens: a snapshot writes 0.387 MiB of rows and rewrites 0.169
    MiB of state a span cannot carry` - 1.44x, against 3.9x for a boundary at every window. The result is aligned
    up to the window (a snapshot between windows would name rows its record cannot) and clamped to
    [window, 1048576 tokens].
  - **Auto is grouped-only, which is the conservative half of the change.** A model whose state cannot be
    grouped - sliding window, multimodal, a store that would not open - writes nothing, exactly what
    `--cache-wt-tokens 0` did, rather than getting the whole-state snapshot phase 1 measured at 12.7x.
    `write_through()` refuses while auto is unsettled and `prompt_write_through_slot()` returns before it decides
    a form, so there is no path from the default to a whole-state snapshot.
  - **`--cache-group-tokens` now defaults to 256**, the window the store was designed around. The dummy's
    256-token context cannot exercise a 256-token window - the whole conversation is one window - so the test
    prices at 64 and the default stays a production-scale number.
  - **Test.** `test_the_default_server_writes_through_at_a_boundary_it_prices`: with `--cache-wt-tokens` at its
    default, a prefill leaves a pack and a v5-or-v6 record (never a v4), the priced boundary is a multiple of the
    window, and the conversation re-asked in the same server answers identically. Failing before: the default was 0
    and the cache directory stayed empty. Two companions: `test_a_boundary_shorter_than_the_window_lands_on_the_window`
    pins what the flip makes load-bearing - with `--cache-wt-tokens 32` and a 64-token window the
    snapshots land at 64 and 128, never between windows (it documents rather than fails-before: the grouped path
    has done this since 4b, and the line a test can read is the *submit*, because the completion is the reaper's).
    `test_auto_writes_no_whole_state` - auto with the store closed writes nothing, and proves the cache was running
    by hitting the RAM tier on a repeat, so the negative says "no snapshot" and not "nothing happened".
  - **What the flip cost the tests already there.** `test_cache_writethrough.py` and `test_cache_restore.py` had
    pinned the whole-state form and now pass `--cache-group-tokens 0` explicitly - that is the form they are about,
    and the grouped form has its own file. `test_shared_prefix_grows_the_pack_by_the_divergent_part_only` measured
    the whole-state side as a *delta of the directory*, and that path erases each snapshot as the next supersedes
    it: the same test read +0.9 MiB on one run and -1.0 MiB on another. It measures B's tip record now, which is
    what B costs in that form.
  - **Regression (phase 4e).** `unit/test_cache_ladder.py test_cache_persist.py test_cache_sleep.py
    test_recurrent_cache_reuse.py test_slot_save.py test_slot_preempt_lifecycle.py test_cache_writethrough.py
    test_cache_restore.py test_cache_groups.py`: **52 passed, 7 failed**, and every failure is a known one -
    `test_a_spill_does_not_stall_a_running_generation` and `test_prompt_cache_swa_window` (both flaky on the
    branch and on HEAD) and the five `test_slot_save.py` image cases, which fetch their media from
    huggingface.co and fail with a name-resolution error on a box that has no network. Everything the default
    flip actually touches is green: the four write-through cases, the whole restore file, and the seven
    row-group cases. What the run is really testing is that these defaults turn write-through
    on for *any* server test that passes `--slot-save-path` and can group, which is the exposure a production
    server will have too.
  - **What the default costs.** A server with `--slot-save-path` now writes during every prefill where grouping
    works. The disk budget is unchanged (`--cache-disk 0` is still "no limit"), so the cache directory grows as
    it already grew at eviction - only earlier, and with the rows shared instead of copied. The write-through
    permit still bounds the host bytes the writer stages, and a skipped chunk costs a retry at the next boundary.

### 5. Restart-safe index

- Namespace the cache directory by a stat-based fingerprint of the model files and the state
  layout; version the manifest and write it last; re-verify tokens at restore; salvage the valid
  prefix of a damaged record at scan.
- Test: corrupt the tail of a record; restart; the valid prefix restores.

- **5a** - the fingerprint carries the file, not only its shape.
  - `build_prompt_cache_model_key()` hashed everything about a state buffer's *shape* - the architecture desc,
    `n_embd`/`n_layer`/`n_vocab`, `n_params`, `n_ctx`, the KV element types, `kv_unified`, the draft model's desc -
    and the path the model came from. Two GGUFs of the same architecture, geometry and quantization are
    indistinguishable by every one of those and unrelated in meaning: a rebuild, a re-download, a different
    fine-tune of the same base. Their KV is not interchangeable, and the comment above that function already says
    what that costs - *a foreign KV blob passes the size checks in `llama_state_seq_set_data_ext` and then decodes
    as garbage, with no error*. The key now also carries `|file=<size>:<mtime_ns>` for the model and, when one is
    attached, for the draft.
  - **What it costs.** A model file that is re-copied rather than changed - a plain `cp`, a re-download of the
    same bytes, anything that rewrites the timestamp - loses its disk cache and prefills again. That is the only
    direction this check can err in, and it is the cheap one: erring the other way costs the answer. Nothing in
    the running server touches the model file's mtime, so within one process the key is stable, including across
    a sleep/wake reload.
  - **Test.** `test_a_replaced_model_file_starts_a_new_cache_namespace`: three servers, one model file at one
    path, one cache directory. A conversation on the first; `os.utime` moves the file's mtime by an hour with the
    bytes untouched; the second must not read what the first wrote (and must write under a key of its own); the
    third, with the original stamp put back, must. Failing before, on a build of the committed tree: the second
    server indexed the first one's record and restored 171 tokens of it, serving the follow-up turn with
    `cache_n: 171, prompt_n: 8`. Two things the test had to learn: a re-send of the *same* prompt is refused for
    this model (its recurrent state sits at the entry's tip, so only a turn that goes past the tip reads it), and
    the timestamp has to be restored in nanoseconds - the fingerprint carries the filesystem's resolution, so a
    float-seconds round trip moves it by itself.
  - **`test_a_truncated_record_is_a_miss_and_not_a_wrong_answer`** is the phase's corrupt-the-tail test: half of a
    whole-state record is removed, a server starts over the directory and asks for a turn past the entry's tip.
    The header is read at scan and the payload only at restore, so the file is indexed as though it were whole and
    the failure surfaces mid-read - the worst place for it, with the seat already committed. It must be a miss:
    the read refuses with `truncated payload`, nothing is restored, `cache_n` is 0, and the answer is identical to
    the same turn against an empty cache.
  - **Regression (5a).** The same nine cache/slot files: **51 passed, 9 failed**, and the nine are the known ones
    - the five `test_slot_save.py` image cases (they fetch their media, and this box has no network),
    `test_a_spill_does_not_stall_a_running_generation`, `test_prompt_cache_swa_window`, and both
    `test_suspended_task_survives_shutdown` variants, which pass alone.

- **5b** - the payload becomes sections, and the manifest is written last.
  - A grouped record's payload was a walk - length, bytes, length, bytes - and "did the write finish" was answered
    by reaching the end of the file and finding the arithmetic honest. Two failures come of that. A file that lost
    its last bytes is indexed as though it were whole, because the header is read at scan and the payload only at
    restore, so the shortfall surfaces mid-read with the seat already emptied. A file whose bytes are simply
    different - a page the driver handed back changed, a write that landed somewhere else - fails nothing at all:
    the lengths agree, the state has the right shape, and it decodes as a conversation that never happened.
  - **v7**: the payload is `main`, `drft`, `ckpt` and `tail`, each one `{u64 len, bytes, u64 crc}`, and the file
    ends with a manifest naming them with their offsets, carrying the record's total length and a checksum of
    itself, plus a 12-byte trailer. The manifest is last because nothing written before it can say the file is
    finished: a scan that finds no trailer has found an unfinished write, the conversation prefills, its file is
    left alone, and the scan says how many records were in that state. Whole-state records stay v4 - there are no
    groups to name in one, and `test_cache_restore.py` reads that shape directly. Version 6 stays reachable
    through `LLAMA_SERVER_L2_RECORD_VERSION` so the reader for the envelope this one replaced can be tested at
    all; a checked-in fixture cannot, because the model key carries the model file's size and mtime (3743fbf46).
  - **The checksum is one XXH64 over the whole section**, not a streaming pass: the vendored `xxhash.h` declares
    `XXH64_state_t` opaque, so the streaming API is not usable from that header - and one pass at 20 GB/s is not
    what a restore costs. It is also what the salvage wants: a section either verifies as a whole or is not there.
  - **Two bugs, both reading as "no restore at all".** The manifest checksum's length was recomputed by hand in
    the reader and missed the trailing `u64 record_bytes`, so *every* v7 record was refused
    (`manifest of ... does not match its checksum`) - the fix takes the length from the reader's own cursor rather
    than from a second formula for the same bytes. And `has_tail` must come from the manifest, not from
    `spilled_tail.size() > 0`: an empty `std::vector` is not a zero-length section.
  - **Test.** `test_a_v7_record_with_one_wrong_byte_is_a_refusal` is the case a length cannot see: one byte
    flipped in the middle of the largest section of every record in the directory, file size unchanged, so the
    manifest parses and every section is exactly the length its manifest entry names. The read refuses with
    `checkpoint section of ... does not match its checksum`, nothing is restored, `cache_n` is 0, and the answer
    matches the same turn against an empty cache. `test_a_v6_record_still_restores_after_the_format_changed` is
    the other half: records from before the change restore under this reader with the same answer, and the same
    directory goes on taking v7 records beside them. `record_sections()` walks a record the way the writer lays it
    out and asserts the walk ends at the end of the file, which is what catches a writer and a reader drifting one
    field at a time.
  - **Regression (5b).** The nine cache/slot files: **55 passed, 9 failed**, and the nine are the known set above
    - nothing new by test id.

- **5c** - salvage: a record whose manifest never landed is read as the whole windows its row groups hold.
  - The manifest says the file is finished; it does not say the part that landed is useless. Everything needed to
    read that part is in what landed: the header names the row groups, the pack store says which of them it holds,
    and each section carries a length and a checksum of its own. So the scan keeps the leading groups
    `packs->exists` returns true for, cuts the entry's tokens to that boundary, and gives up the tail (past the cut
    by definition) and the checkpoint states (behind bytes nothing has verified). `unspill()` then walks the
    sections from the start of the payload instead of asking the manifest where they are, and its group-list check
    accepts an entry that is a prefix of its own record.
  - **A recurrent model is refused.** Its state is one value for the whole sequence, so a prefix of the rows is a
    different conversation rather than a shorter one. The grouped form of a model with per-token rows is where a
    prefix is exactly what it looks like, and there `n_ckpt` is 0 with the shipped defaults.
  - **Test.** `test_a_record_that_lost_its_manifest_still_gives_up_its_whole_windows`: a 235-token record naming
    seven 32-token windows is truncated halfway through its tail section - the manifest and its trailer go with it
    - and every other record in the directory is removed, so nothing else can answer. Measured:
    `salvaged ...: the record is read as the 224 tokens its 7 whole row groups hold, of 235 - no tail, no
    checkpoint states`, then `restored 224 tokens as 7 row groups (0.140 MiB of rows) plus 0.000 MiB of non-row
    state`, and the turn past the boundary answers identically to the same turn against an empty cache. Failing
    before: `no manifest trailer`, the record not indexed, `cache_n 0` and the whole 279-token prompt processed.
  - **Regression (5c).** The same nine files: **57 passed, 8 failed**, and the eight are a subset of the known set
    above (only `test_suspended_task_survives_shutdown[False]` of the two shutdown variants) - nothing new by test
    id.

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
should ship. (Those figures are the state alone: since phase 3a each snapshot also carries the state of the
checkpoints it reached, so at `wt=32` over the same conversation the 231-token snapshot is 1.194 MiB rather than
0.518 MiB and the run's total is 5.9 MiB. It makes the argument for waiting for phase 4 stronger, not weaker.)
Off also keeps the cache's existing behaviour: with write-through on, the entry a conversation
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
checkpoint is a state at a depth. `index_disk` used to read those checkpoints' metadata out of a spill header
and then discard it - their state bytes were never written. Phase 3a writes them (see *Phase 3a* below): a
spill file now carries the state of an entry's newest checkpoints, the two shapes above reuse instead of
prefilling, and the refusal in `load()` is left for the files that carry none. The restore tests still re-send
the conversation as the token ids the spill file's own header carries, which is the one handle both sides agree
on (and the reply's text re-tokenizing to a different id count on the test model shows why a text handle would
not do).

### Phase 3a: the checkpoint states a restored conversation resumes from

**What a file carries** (format v4). After the entry's own state, the states of the entry's newest context
checkpoints, concatenated in the order the header lists them. Each checkpoint's header record gained one `u64` -
how many of its bytes follow the payload - so a reader that only indexes headers still knows which checkpoints
it *could* restore from and which are metadata alone. `--cache-spill-checkpoint-mib` is the per-entry budget
(default 512 MiB; 0 = the old metadata-only file) and at most 8 checkpoints are carried. Newest first, and the
first one that does not fit stops the walk: a regeneration diverges near the end of a conversation, the reuse
loop lands on the deepest checkpoint at or below where it diverges, and an older checkpoint is a worse resume
point rather than a way to spend what is left of the budget.

**Metadata without state is a trap, not a fallback.** `common_prompt_checkpoint::load_tgt()` returns true for an
empty buffer, so a checkpoint object with no bytes - picked by the reuse loop, trusted by the loop - makes it
skip those tokens and leave the state wherever it was: a wrong answer, served with a 200. So `index_disk` keeps
only the checkpoints whose carried size is non-zero, and `load()`'s refusal looks at the spilled metadata as
well as the live checkpoints: an entry whose file holds nothing restorable is still refused before it is
opened.

**`id_task = -1` on a checkpoint materialised from a file.** The prompt loop calls `GGML_ABORT` when a
checkpoint belonging to a task fails to restore; state read back from a file another process wrote can fail
legitimately (truncated, or written for a pool layout that no longer matches), and the loop's fallback - rebuild
from the beginning - is only taken for `id_task == -1`.

**Cost, measured** on the recurrent test model (qwen4exp hybrid, a 231-token entry whose own state is 0.518
MiB): a checkpoint state is **173 KiB** - a partial snapshot, about a third of the entry's state, not a whole
copy of it. The writer carried 4 checkpoints (at 65, 130, 136 and 164 tokens) and the file went from 0.518 MiB
of state to **1.195 MiB** (2.3x). Two dials bound it: the count cap and the byte budget - for a model whose
recurrent state is larger, the budget is what decides how deep a conversation stays resumable. The file's whole
payload (state plus carried checkpoints) is what `spill_bytes` reports, so the disk budget, the write-through
permit and the write-through log all count the same number.

*Since 3b* the same entry carries a fifth (65, 130, 136, 138, 164 - the extra one is the prompt-end-30 checkpoint
the grid's tail offset adds) and the file is 1.37 MiB: one more 173 KiB state, which is the per-checkpoint cost
above, not a change in it.

**What it buys**, same entry of 231 tokens, same requests, the tree before and after:

| the request | metadata only | 4 checkpoint states carried |
|---|---|---|
| the conversation plus one new token | 231 reused, 1 processed | unchanged - the tip is a valid resume point |
| the identical conversation | refused, 231 processed | **164 reused, 67 processed** |
| a regeneration (its first 168 tokens) | refused, 168 processed | **164 reused, 4 processed** |

164 is the depth the live slot reused in the measurement that opened this thread, which is the point: the entry
that comes back from a file now has the reach the seat had. `test_a_regeneration_after_a_restart_resumes_below_the_tip`
asserts the counts *and* the answer - each shape's text is compared with the same turn on a server that cached
nothing, because a state restored at the wrong depth returns 200 and text exactly like a working one.

**Write-through snapshots carry them too**, so a conversation written through during prefill is resumable after
a restart and not merely readable. It is also part of why write-through stays off by default until phase 4: the
same 231-token snapshot went from 0.518 MiB to 1.194 MiB, and every boundary writes a whole snapshot.

**Not done here**: ranking matches by the deepest restorable checkpoint (done in 3b-2, below), and retiring the
ladder's checkpoint thinning. 3a carries the checkpoints the slot happened to take and 3b puts their depths on a
grid; only with the depths predictable does "deepest restorable" become something the cache can be ranked on
rather than stumbled into.

### Phase 3b: the grid, and what it makes the depths mean

**`--checkpoint-grid N` (default 8192) places checkpoints at absolute positions.** The rule before it measured
from the previous checkpoint (`break the batch when n > last + checkpoint_min_step`), so a chain of them drifted
one token per step - measured on the recurrent test model at 65, 130, 136, 164 - and nothing about a conversation
read back from disk said how far below the point a request diverged the nearest state happened to be. The prefill
now also breaks at multiples of N, so the mid-prompt checkpoints are 8192, 16384, 24576... and the depth a reader
can resume at follows from the token count. Two details decide whether it actually works:

  - a grid point passes the *checkpoints too close together* test on `>=` rather than `>`:
    `--checkpoint-min-step` is 8192 by default as well, and a strict test drops every other grid point
    (`16384 > 8192 + 8192` is false).
  - the grid **adds** a tail checkpoint instead of replacing one. The tail offsets gain `prompt end - 30` beside
    `{4 + n_ubatch, 4}`: the tip checkpoint sits *above* a request that diverges inside the last few tokens of a
    prompt, so without it the deepest thing such a request can resume at is the last grid point. The first version
    of this change wrote the new offset over the `4` instead of beside it, and the entry lost its prompt-end-4
    checkpoint - `test_a_restored_conversation_has_a_resume_point_on_the_grid` asserts all five depths, which is
    how that was caught.

Measured on the recurrent test model (a 168-token prompt, an entry of 231, `--checkpoint-min-step 64`), the entry
carries **64, 128, 136, 138, 164** where it carried **65, 130, 136, 164**: two exact grid points one span apart,
the prompt-end-30 resume point, and the prompt-end-4 one still there. One more carried state (173 KiB here),
so the file went 1,224 KiB -> 1,397 KiB.

**3b-2: a match ranks by the depth it can serve from.** `find_better` scored every entry on
`f_keep = lcp / entry_len` and *ordered* on it too: an entry had to preserve a larger fraction of itself than the
incumbent to be considered at all. For a model whose state is per-token rows that ordering costs nothing, because
the common prefix **is** the depth the entry can be restored at. For a recurrent or hybrid model it answers the
wrong question - the entry says "how much of me survives", the request wants "how much of you is already
computed". `l2_restorable_depth()` answers the second one: the entry's tip when the request passes it, otherwise
its deepest checkpoint - live, or carried by its file - at or below where the request diverges, and 0 when it
holds no state there. Ordering is on that depth, with the old overlap as the tie-break.

The case it fixes is a tier that outlived 3a, which is every tier written before this lands:

```
before  L2: restore refused: the entry holds a recurrent state at the end of 175 tokens and the request is 168
        cache_n 0, prompt_n 168                                     <- the whole request prefilled
after   L2: restored 5 checkpoint states with the entry (231 tokens), the newest at 164 tokens
        cache_n 164, prompt_n 4
```

Both entries are the same conversation; the 175-token one was written with `--cache-spill-checkpoint-mib 0`, so it
carries no checkpoint state at all. It won the match because 168/175 beat 168/231, and `load()` then refused it.
Two consequences worth writing down:

  - the keep ordering also decided which of two disagreeing entries was seen first, so the winner depended on the
    order the directory was read in (`index_disk` inserts oldest-mtime first). Ranking on depth makes that choice
    the same whichever order the entries arrive in.
  - the `f_keep < 0.25` floor stays: it is what keeps a 200k-token entry from being spent on a 1k request that
    shares a preamble with it. What changed is that clearing the floor is now enough - an entry's size is no
    longer held against it afterwards.

`load()`'s refusal for an entry with nothing below the tip is unchanged and still reachable: such an entry ranks
at 0, so it wins only when there is no alternative, and the refusal stays the line that says why. The change is
gated on the model class (`state_recurrent`): an attention cache keeps the old rule verbatim, because for it the
depth and the overlap are the same number and re-ordering would buy nothing that a test could see.

**3b-3: the ladder no longer thins checkpoints.** It had four rungs - full, middle checkpoints dropped, only
the newest kept, draft state dropped - and the two in the middle are gone (`DEGRADE_MAX` is 1, `degrade()`
sheds `data.drft` and nothing else). They were written when a checkpoint was a rollback convenience: freeing
66.8 MiB of a 72 MiB entry looked like a cheap win. Since 3a and the grid a checkpoint is the only state an
entry has below its tip, so thinning is not a cheaper rollback - it is the deletion of the conversation's
resume points, measured on the ladder's own tier:

```
before  cache ladder: degraded entry (1610 tokens) level 0 -> 1, freed 66.811 MiB; checkpoints kept at [65 1603]
        cache ladder: degraded entry (1610 tokens) level 1 -> 2, freed  2.672 MiB; checkpoints kept at [1603]
        an 807-token regeneration of that conversation: cache_n 0, all 807 tokens processed
after   (no degrade line: the entry goes to disk whole, with every checkpoint it had)
```

It was worse than the RAM figures suggest: `degrade()` also drops the entry's mirror, because the file holds the
entry as it was written and the RAM copy no longer agrees with it - so thinning deleted the resume points from
the disk copy too. That is also why the production bug the ladder test records (`checkpoint count mismatch`,
four 240k-token conversations prefilled from zero) existed at all; with no checkpoint rung there is no path to
it, and the test's guard stays for whatever rung comes next.

What memory pressure does now: shed the draft state if the entry has one, then spill. The gradation for a
server *without* a disk tier is gone - it goes from holding an entry to dropping it, which is what it did before
the ladder existed and what `--cache-ram` is for. With a disk tier (the configuration this whole branch is
about) the entry lands on disk intact and the next turn reads it back, which is strictly better than a thinned
entry in RAM: `test_a_spilled_conversation_still_resumes_below_its_tip` pins exactly that turn.

**Grid x budget, measured for the production box** (POCKET-Darwin-180B - the same `qwen4exp` arch as the test
model, read out of the GGUF metadata; the 8180 server's log is not reachable from this session and the server was
not touched): 48 layers with `full_attention_interval = 4`, so 36 recurrent; `ssm.inner_size 6144`,
`ssm.state_size 128`, `ssm.conv_kernel 4`, `ssm.group_count 16`. A checkpoint copies its state with
`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` - the part of the memory that cannot be rolled back, i.e. the recurrent
state - so its size does not grow with depth:

```
n_embd_r + n_embd_s = (conv_kernel - 1) * (inner + 2 * groups * state) + state * inner
                    = 3 * (6144 + 2 * 16 * 128) + 128 * 6144 = 817,152 elements = 3.12 MiB f32 per layer
36 recurrent layers                                            -> ~112 MiB per checkpoint
```

(The same formula on the test model predicts 137 KiB against the 173 KiB measured - the difference is the PLE conv
row - so 110-140 MiB is the honest range for Darwin.)

| `--cache-spill-checkpoint-mib` | `--checkpoint-grid` | carried (at ~112 MiB each) | resume depth below the tip |
|---|---|---|---|
| 512 (default) | 8192 (default) | 4 - the 5th does not fit and stops the walk | 32,768 tokens |
| 512 | 32768 | 4 | 131,072 tokens |
| 3,584 | 8192 | 8 - the `spill_ckpt_max` cap binds before the budget | 65,536 tokens; all 32 grid points of a 262,144-token context would need the cap raised too |

So at the defaults a regenerated 262k conversation on Darwin re-prefills at most ~33k tokens instead of
everything below wherever the relative chain happened to have landed, for 448 MiB added to an entry whose whole
state on that box is already 3.2-8 GB (169 files, 525 GB against `--cache-disk 512000`). At 112 MiB a checkpoint
is 2-3% of an entry: the byte budget is the dial that decides how deep a conversation stays resumable, not the
count cap.
