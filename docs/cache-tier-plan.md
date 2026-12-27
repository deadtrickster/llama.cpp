# Prompt cache tier (L2)

The disk tier of `tools/server`'s prompt cache (`server-slot-sched.{h,cpp}`, `cache-pack.{h,cpp}`). A
conversation's KV rows and sequence state reach NVMe while the seat keeps its RAM: an eviction writes nothing
new, a restart finds what the previous process wrote, and a request that continues a conversation resumes from
a stored depth instead of prefilling.

The shape comes from sushi's prefix cache (beamivalice/sushi, `docs/engine-prefix-cache.md`). Three pieces:
write-through during prefill, content-addressed row groups, and a restore that is planned before it is read.

## Flags

| flag | default | what it does |
|---|---|---|
| `--slot-save-path DIR` | off | the disk tier. Without it every flag below is inert |
| `--cache-tier-wt-tokens N` | 0 | write a snapshot once N tokens exist past the seat's written point. 0 = off, -1 = price the boundary from this model's sizes (grouped mode only) |
| `--cache-tier-group-tokens N` | 256 | write snapshots as content-addressed row groups of N tokens into the pack store. 0 = whole-state snapshots |
| `--cache-tier-wt-permit-mib N` | 8192 | host MiB the writer may stage at once. Past it a chunk is skipped, never waited on - and a deep conversation's rows are gigabytes, so a permit under them refuses its grouped record and a whole-state copy nothing reads is written instead. 0 = RAM/128 clamped to 128..8192 MiB |
| `--cache-tier-restore-unit-mib N` | 256 | read a spilled state in units of N MiB, yielding to the task queue between them. 0 = one read |
| `--cache-tier-spill-checkpoint-mib N` | 512 | how much checkpoint state one record may carry. 0 = metadata only |
| `--checkpoint-grid N` | 8192 | take context checkpoints at absolute multiples of N tokens. 0 = relative placement only |
| `--cache-tier-disk-mib N` | 0 | disk budget in MiB; 0 = no limit. Over budget, LRU records are dropped and dead groups punched |

Not flags: at most 8 checkpoint states per record (`spill_ckpt_max`), a 1 GiB pack rotation, 4 KiB pack
alignment, `WT_AUTO_RATIO = 2` and `WT_AUTO_START = 4096`. Test hooks: `LLAMA_SERVER_L2_RECORD_VERSION`,
`LLAMA_SERVER_L2_WRITE_DELAY_MS`, `LLAMA_SERVER_RESTORE_UNIT_BYTES`, `LLAMA_SERVER_RESTORE_DELAY_MS`.

## On disk: the record

`l2p-<alias>-<model fingerprint>-<n_tokens>-<token hash>.spill`. The name is a hash of the tokens, so a
snapshot of a prefix and a later save of that prefix are the same file. The fingerprint
(`build_prompt_cache_model_key`) covers the state's shape, `kv_unified`, the draft window and the model's content
(GGUF headers and sampled tensor bytes, or a `.cache-id` sidecar) plus the `--shard` files and the draft's. The
default `--cache-tier-model-key portable` leaves out the path, `n_ctx` and the slot count. `path` adds them, with
`|file=<size>:<mtime_ns>`; records and slot files under the path key stay readable in the other modes. A reader accepts
versions 2..7 (`l2_read_header`).

| v | shape |
|---|---|
| 4 | whole state: header (tokens, checkpoints, pins, turn starts), then `main`, `drft`, then each checkpoint's carried state |
| 5 | groups: header gains `u32 n_groups` then `i64 pos_lo, i32 n_window, u64 hash_hi, u64 hash_lo` per group; the payload keeps the `PARTIAL_ONLY` non-row state, the draft state and the checkpoint states, and the rows are the named groups |
| 6 | v5 plus a tail block after the checkpoint states: the rows between the last whole window and the tip |
| 7 | v6's payload as sections `{u64 len, bytes, u64 crc}` (ids 1 main, 2 drft, 3 ckpt, 4 tail), a manifest at the end, and a 12-byte trailer |

The v7 manifest, found from EOF: `u32 'L2MF' | u32 version | u32 n | (u32 id, u64 offset, u64 len, u64 crc) x n
| u64 record_bytes | u64 crc`. Each crc is one `XXH64` (seed 0) over the whole section, not a streaming pass. A
scan that finds no trailer has found an unfinished write: the conversation prefills, the file is left alone, and
the scan logs how many records were in that state. Whole-state records stay v4 - there are no groups to name in
one. The group list in a header carries no model key; the store's own fingerprint is applied at every lookup and
insert (`cache_pack_store::own()`).

## On disk: the pack store

`pkp-<model_key>-<seq6>.pack` with one `.log` journal per pack, beside the records. A group is the rows one
sequence holds for one window of absolute positions, emitted in ascending position order by the span
serializer, keyed by `(model_key, pos_lo, n_window)` and identified by `XXH3-128(payload)`.

- Append-only: nothing is written back. A 64-byte journal record (`magic, type, pos_lo, n_window, model_hash,
  hash_hi, hash_lo, offset, size, crc`) is appended after the payload is flushed, so a record is proof that the
  bytes are there.
- Replay stops at a bad CRC, another model's hash, an impossible record, or one naming bytes past the pack's
  end - a torn write shifts what follows rather than removing it - and the count surfaces as
  `stats().n_torn_records`.
- Ranges are 4 KiB aligned and zero-padded, because Linux punches only fully covered blocks.
- Reclaim is `fallocate(FALLOC_FL_PUNCH_HOLE)`: explicit, never from `unref()` and never at `open()`.
  `mark_seeded()` gates it - until every record has said which groups it names, every group looks free. It is
  driven by `trim_disk()`, and a store that cannot punch returns 0 so the budget loop ends instead of spinning.
- A group is dead only after it lived (`entry::lived`, set by `ref()` and by `mark_seeded()` for whatever is
  still at zero references): a brand-new group sits at zero references until its write lands.
- Reads verify the hash by default: restoring rows that are not this conversation's is worse than a miss. A
  missing or mis-hashing group rolls the sequence back to empty and gives up the restore.
- Where `FALLOC_FL_PUNCH_HOLE` is missing the store still dedups and reclaim is a no-op.

## Writing

- The cursor is on the seat (`wt_n_tokens`, with `wt_groups` beside it): during prefill the conversation has no
  cache entry, and the seat is the only thing that knows how far it has gone. It advances when a submit is
  accepted, not when the write lands, so a chunk skipped for the permit retries against the same cursor.
- In grouped mode the cursor is a group boundary, so a record never claims rows it did not write. The two
  cursors describe one written point and must agree; a mismatch drops the group list, which costs a
  re-extraction and not a write.
- The cursor is not cleared when the request ends - the written point describes the conversation, which
  outlives the request. It goes to 0 when the prompt goes or the rows move out from under it (a context shift),
  and it travels with the prompt through `seat_release()` and `seat_acquire()`.
- A snapshot is taken after a `decode()` that succeeded, and once more, forced, when the reply ends: the
  generated rows are part of what the next turn restores.
- Groups are appended before the record file, so a record cannot name rows the store does not hold. Hashing
  happens on the server thread, which already holds the bytes; the payload write and the journal record are the
  writer's.
- A write-through entry is created at submit as a disk-only index entry, so a prefix match finds it and the
  planner can price it. It costs no RAM budget: `size()` counts buffers and it has none.
- The permit is charged at submit and released in `poll_writes()` for a landed and a failed write alike.
- Eviction adopts a file the seat's cursor says is exactly this prompt's length, taking the seat's metadata
  with it. `adopt_disk_copy()` skips grouped records - an adopting seat would inherit a group list it did not
  compute - while the restore path reads them fine.
- `release_superseded` releases strictly shorter entries: equal length and equal tokens name the same file, so
  releasing one unlinks the state that just landed.
- Every path that deletes a spill file logs the token count and the path.

## Reading back

- The plan is asked before the file is opened. `pool_room_for_restore` prices the entry `find_better` would
  pick - the same call the load uses, so plan and restore cannot disagree - and a refusal skips the read. The
  refusal names both prices: bytes the read would have taken, and tokens the prefill will take at the rate the
  server has measured. The entry stays on disk.
- A match is ranked by `l2_restorable_depth()`: the entry's tip when the request passes it, otherwise its
  deepest checkpoint at or below where the request diverges, and 0 when it holds no state there. Gated on
  `state_recurrent`; an attention cache keeps the old overlap rule, where depth and overlap are one number.
- A recurrent or hybrid entry that holds no state below its tip is refused before it is opened.
- A span carries no recurrent state, so a grouped restore installs the record's `PARTIAL_ONLY` payload first,
  then its groups in window order, then its tail (`install_groups`). The sequence is emptied first because
  neither read does it.
- Grouping is refused for a model whose `PARTIAL_ONLY` state carries rows
  (`llama_state_seq_partial_has_rows()`, whose default is the answer that declines): a sliding-window record's
  payload and the groups it names would overlap and put two cells at one position.
- Grouping is refused for a multimodal prompt: the record cuts tokens by index and groups cut positions, which
  agree only while a position is a token index.
- `main_is_partial` blocks `spill()`, `mirror()` and `can_degrade()` on a grouped entry: writing that payload
  behind a v4 header would promise the whole KV.
- A restore reads in units inside `yield_to_queue`, where only `METRICS` and `SLOT_GET` are accepted. That is
  also what makes it safe: `unspill()` holds a reference into `states` for the length of the read, so nothing
  that could insert, erase or spill an entry runs.
- Salvage: a record whose manifest never landed is read as the leading whole groups `packs->exists()` confirms,
  with its tokens cut to that boundary and the tail and checkpoint states given up. Refused for a recurrent
  model, where a prefix of the rows is a different conversation rather than a shorter one.

## Decisions

- Write-through is on by default only in grouped mode. A whole-state snapshot is `(N/wt + 1)/2` times the final
  state - about 12.7x at wt=4096 over 100k tokens - while the rows in a pack store are already 1x.
- Auto prices the boundary as `WT_AUTO_RATIO * bytes_record / row_bytes_per_token`, from the first grouped
  snapshot's own bytes, aligned up to the window and clamped to [window, 1048576]. Rows per token and state size
  differ by two orders of magnitude between a test model and a production one, so no constant is right for both.
- The library refuses a span by default: `state_write_span` / `state_read_span` abort on `llama_memory_i` and
  callers use the `state_span_supported` probe, so no backend can silently emit the wrong bytes.
  `llama_kv_cache_dsv4` keeps the refusal - its state is a compressed summary, not KV.
- A new `llama_memory_i` virtual must be forwarded by every wrapper (`llama_kv_cache_iswa`, `_dsa`, `_dsa_iswa`,
  `_msa`, `llama_memory_hybrid`, `_hybrid_idx`, `_hybrid_iswa`) or every model reports "not supported".
- A span emits rows in ascending absolute position, because the pool emits them in cell order and hashing that
  would key the same KV to different groups. Ties (more than one row per position) break on cell index: such a
  group round-trips but may fail to dedup.
- `common_prompt_checkpoint::load_tgt()` returns true for an empty buffer, so a checkpoint object with no state
  makes the reuse loop skip tokens it never computed - a wrong answer served with a 200. `index_disk` keeps only
  checkpoints with a non-zero carried size, and `load()` refuses an entry with nothing restorable.
- A checkpoint materialised from a file gets `id_task = -1`, so the prompt loop takes its rebuild-from-zero
  fallback instead of `GGML_ABORT`: state written by another process can fail legitimately.
- The model fingerprint carries the model file's size and mtime. Two GGUFs of the same shape are unrelated, and
  a foreign blob passes the size checks and decodes as garbage with no error. A re-copied model file loses its
  cache - the only direction this can err in, and the cheap one.
- The ladder sheds only the draft state (`DEGRADE_MAX = 1`). A checkpoint is the only state an entry has below
  its tip, so thinning deleted a conversation's resume points - and, because `degrade()` drops the entry's
  mirror, deleted them from the disk copy too.
- Grid points pass the "checkpoints too close together" test on `>=`, not `>`: `--checkpoint-min-step` defaults
  to the same 8192, and a strict test drops every other grid point.
- The grid adds a `prompt end - 30` checkpoint rather than replacing one: the tip checkpoint sits above a
  request that diverges inside the last few tokens, so without it the deepest resume point such a request has is
  the last grid point.
- The save and the flush settle the write queue and wait for their own entry first. An eviction is the moment
  where copying the same bytes twice is avoidable, and the server thread is what applies a landed write, so a
  file written seconds ago is otherwise invisible to the eviction that wants it.
- An entry covers the conversation as it ended - prompt plus the reply generated from it - so a regeneration
  that re-sends only the prompt finds nothing. Deliberate: the snapshot ladder keeps only its newest file, which
  is what bounds disk use.
- A group list must never survive into another conversation: it is cleared on `prompt_load()` and re-seeded
  from the record's own list after a restore.
- A grouped entry re-reads its own header on restore. Records are named by their tokens, so a differently
  encoded record of the same prompt lands on the same path; if the group list or the tail flag no longer matches
  the entry, that is a miss and not a double install.
- `disk_size()` charges the pack's payload bytes once, so a shared prefix is billed once.

## Measured

- Write amplification, one 166-token conversation on a recurrent test model: whole-state snapshots cost 1.33x at
  wt=32 and 1.73x at wt=64; grouped with a 32-token window 3.93x, and 1.0x at a 128-token boundary. Auto priced
  a 256-token boundary at 1.44x where a boundary at every window cost 3.9x.
- Two 169-token conversations sharing 134 tokens, with groups: the pack holds 319,488 bytes and the second
  conversation adds one group (0.048 MiB) against a 0.931 MiB whole state; 5.46 MiB written in total where the
  ungrouped path wrote 7.55 MiB and left 1.95 MiB.
- A checkpoint state on that model is 173 KiB - a partial snapshot, about a third of a 231-token entry's
  0.518 MiB state. Carrying 4 took that file to 1.195 MiB, and the grid's fifth point to 1.397 MiB.
- On the production arch (48 layers, 36 recurrent, `ssm.inner 6144`, `state 128`, `conv_kernel 4`, `groups 16`)
  a checkpoint is about 112 MiB and does not grow with depth. At the defaults (512 MiB, grid 8192) a record
  carries 4, so a regenerated 262k conversation re-prefills at most about 33k tokens, for 448 MiB on an entry
  whose whole state is already 3.2-8 GB.
- Ranking by restorable depth: a 168-token request against a tier holding a 175-token entry with no checkpoint
  state and a 231-token entry with five went from `cache_n 0, prompt_n 168` to `cache_n 164, prompt_n 4`.
- Carrying checkpoint states, same 231-token entry: the identical conversation went from "refused, 231
  processed" to 164 reused, and a 168-token regeneration to 164 reused and 4 processed.
- Verifying a group costs about 245 us per 6 MiB (26 GB/s), and 6 MiB is a 256-token group on the production
  arch, so a verified read is not what a restore costs.
- Salvage: a 235-token record truncated through its tail section reads back as the 224 tokens its 7 whole
  groups hold.

## Out of scope

Cross-server cache sharing - the llama-router keeps a conversation on the server that holds its cache - and any
change to the RAM tier's budget accounting beyond what the tier needs.
