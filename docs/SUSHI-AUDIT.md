# Sushi bug-hunt rounds against glm-all 9020bbff6

Read-only audit, 2026-12-04, of sushi (beamivalice/sushi at cb40382) rounds #409 (R3S), #404 (R2S), #401 (N109), #414 (R5B), #387 (L-58) and #437 against our cache tier. Nothing built or run. sched = tools/server/server-slot-sched.cpp, ctx = tools/server/server-context.cpp.

Skipped: R3S-08 (test fix), R3S-09 (MLX), R2S-06 (updater), N109-01/03/04/05/06/08/09 (ledger, iOS, vision, BPE respelling), R5B-01..07 (multi-model ledgers, model bills, prefetch credit), #437 Metal-pool part.

| bug | sushi's bug | verdict here |
|---|---|---|
| R3S-01 | corrupt spec metadata (step > int) panicked restore | PRESENT |
| R3S-02 | grown segment keys not checked for completeness | UNCLEAR (with R3S-04) |
| R3S-03 | mismatched-dtype chunks accepted | ABSENT - per-layer type/row-size checks src/llama-kv-cache.cpp:3641-3727, per-group hash in cache-pack.cpp read_many |
| R3S-04 | all-empty chunk files restored as success | UNCLEAR |
| R3S-05 | early return dropped extensions that didn't grow kv_len | PRESENT (perf) |
| R3S-06 | failed commit left held points | ABSENT - refs taken only on landing (poll_writes -> set_entry_groups); failed jobs orphan() their writes (sched:2985-2997) |
| R3S-07 | stream logprob counter stale after slot switch | ABSENT - counters move with the sequence (ctx:1137, 1224) |
| R3S-10 | failed sidecar write destroyed prior entry's data | PRESENT |
| R3S-11 | idle park starved periodic re-checks | PRESENT (low) |
| R2S-01 | cancelled slot released before commit | ABSENT - release keeps the sequence resident, seq_evict asserts !mid_flight, write-through uses min(pos_max+1, n_tokens) |
| R2S-02 | hard-linked files double-counted in disk bytes | PRESENT (shared-path variant) |
| R2S-03 / L-58 | unlink failures ignored, orphan files, wrong accounting | PRESENT for record files (low); ABSENT for packs (cache-pack.cpp:1545-1562 drops the id only after the punch succeeds) |
| R2S-04 | writer published what it should have aborted (fence race) | PRESENT (two paths) |
| R2S-05 | cut entry kept kv_len past its persisted chunks | ABSENT - l2_salvage_grouped trims to whole groups (sched:951-990) |
| N109-02 | admitted past protected entries, failed mid-stream | ABSENT - pool_admit waits, room-making ladder evicts or suspends (ctx:4534) |
| N109-07 | prompt >= n_ctx admitted | ABSENT - ctx:8133 |
| #437 wt copy | unaccounted full copy per write-through chunk | ABSENT - wt_permit_bytes bounds staging (sched:1661) |

## PRESENT, by severity

1. R3S-01: a corrupt record header crashes the server, in a loop. l2_read_header sizes buffers straight from file fields: std::vector<char> hdr(header_bytes) sched:542, groups.reserve(n_groups) / draft_groups.reserve(n_draft) sched:635/663, v.resize(n) sched:764/1021 (v4-v6 and salvaged sections, n bounded by no manifest length). index_disk() runs from load_model (ctx:2594) with no try/catch and scans peer dirs too: bad_alloc/length_error aborts startup, and every restart repeats it while the file exists. load() -> unspill on the loop is not caught either (only the mover catches). Trigger: bit-rot or a stray l2p-<key>... file. A torn write cannot cause it (header_bytes is in the first 16 bytes).

2. R2S-04a: a record lands over a failed chunk and then evicts the good records. Chunk job C enqueued, pins g1..gk, seat's list advances. Next pass's record job R treats pinned ids as present (pin_missing, cache-pack.cpp ~1327) and stages only gk+1... C fails (ENOSPC/EIO). R writes its file and lands with status 1. set_entry_groups logs "that record will not restore" (sched:1230) but keeps R indexed, then release_superseded(state) (sched:2961) erases the conversation's shorter valid records. R is unrestorable (install_groups fails, load() returns false and does not erase it) and is the deepest match, so every request for that conversation evicts residents for room, fails the install and prefills in full. The conversation is lost from disk until a longer record supersedes R. Disk full is a realistic trigger.

3. R2S-02 / R3S-10 / R2S-04b: two entries with the same tokens share one path. Record paths are named only by tokens. A write-through entry and a spill of the same tokens coexist (sched:3054), and alloc() keeps a spilled entry with identical tokens as disk-only. Writes are in place (std::ofstream, sched:2729), no temp+rename. Effects: disk_size() counts spill_bytes once per entry (budget evicts early); erase() unlinks spill_path without checking other entries (sched:1270), leaving the other a dead entry; a failed rewrite unlinks the path (sched:2778), destroying the other's good file (the R3S-10 analogue); poll_writes orphan cleanup checks spill_path == path only among landed entries, so an in-flight job to the same path can have its file unlinked mid-write and then land naming a missing file (narrow race).

4. R2S-03 / L-58: dead entries are never dropped. erase() ignores unlink_own's result (sched:1270): bytes leave the budget, the file stays until the next restart re-indexes it. A record whose file is gone fails "cannot reopen" (sched:3169), classed TRANSIENT, so the entry is kept with t_last_used untouched; it wins find_better on every request, which also runs the eviction ladder in pool_room_for_restore, until the reap timer or the disk budget removes it.

5. R3S-05 (perf): release falls back to a whole-state save for nothing. The early return at sched:1861 ignores rec->n_recorded. If chunk passes already cover every window (no record yet) and n_tokens is an exact multiple of group_tokens, the release tail returns 0 and prompt_state_save (ctx:380) saves the whole state, copying rows the packs hold. ~1 in group_tokens conversations.

6. R3S-11 (low): finished writes are not applied while idle. The idle wait (server-queue.cpp:468) times out every second but never calls update_slots, and the writer (sched:2809) does not wake the loop (only the mover has fetch_wake). Until the next task: poll_writes does not run (spill buffers stay mapped, RSS not returned), and trim_disk, the reap timer and chunk-failure handling do not run.

## UNCLEAR

- R3S-02/R3S-04: no post-install check that the KV covers the record. install_groups (sched:3489-3507) skips zero-hash windows and returns true without comparing seq_pos_max+1 to n_tokens. A full-attention seat that produced a window with no rows would restore with holes (wrong answers). Settle: prove get_size_span never returns 0 for a full-attention model with pos_max past the window, or add the pos_max check.
- R3S-10 second half: a whole-state entry indexed at startup does not re-read its header at restore (only grouped entries do, sched:3180) and slices the checkpoint blob with the old header's offsets. A rewrite with a different checkpoint set could install a checkpoint at the wrong depth (wrong answers on recurrent models). Store-held checkpoints are fetched by hash and safe. Settle: do production v9 records ever carry inline checkpoint bytes?

## Decisions

Checked against glm-all 9020bbff6 before anything was changed. Two commits carry the work: `72aa0619f` (R3S-01)
and `44a1b73b8` (the rest), because the crash below had to land first and the rest were verified after it.

| bug | verdict | fix | test |
|---|---|---|---|
| R3S-01 | confirmed | `72aa0619f` | `test_a_record_with_an_impossible_header_is_quarantined_not_a_crash_loop` |
| R2S-04a | confirmed | `44a1b73b8` | `test_a_record_that_names_rows_the_store_lacks_is_not_a_match` |
| R2S-02 / R3S-10 | confirmed | `44a1b73b8` | `test_a_record_under_its_final_name_is_always_complete` |
| R2S-03 / L-58 | confirmed | `44a1b73b8` | `test_a_file_that_could_not_be_removed_is_not_silent`, `test_a_record_whose_file_is_gone_is_dead_not_transient` |
| R3S-05 | refuted as stated | none | `test_a_release_whose_windows_are_all_in_the_store_still_writes_a_record`, dropped |
| R3S-11 | confirmed | `44a1b73b8` | `test_a_finished_write_is_applied_while_the_server_is_idle` |

**R3S-01.** `hdr(header_bytes)`, `groups.reserve(n_groups)` and `draft_groups.reserve(n_draft)` were sized from
the file, and nothing caught the exception in `index_disk`, which runs from `load_model`. The baseline dies with
return code -6 on a record whose header length is set to 2^40. Each length is now bounded by the bytes the file
has left and the header by any header this format writes; a file that still cannot be read is renamed to
`.corrupt` (a peer's is never renamed) and the on-loop read catches its own failure as the mover already did.

**R2S-04a.** Confirmed in the code: `set_entry_groups` warns and carries on, the entry stays indexed as the
deepest match, and `release_superseded` then erases the shorter records that do read. Staging the original race -
a chunk failing while the record behind it is in flight - did NOT reproduce it here: the poll that sees the chunk
fail also runs the seat's self-heal before any later record is submitted, even with the writer delayed 2 s, so
every record that landed named a restarted list. The fix is therefore pinned at the decision instead: a record
whose header names rows the store does not hold is `broken` - `find_better` skips it, it releases nothing, and
`index_disk` marks it the same way. Test: a record copied in whose group hash was flipped is not taken, and the
conversation restores from the record under it.

**R2S-02 / R3S-10.** Confirmed: paths are named by tokens only, the writer truncated the target in place, and a
failed write unlinked the path another entry could be reading. The record is written to `.tmp` and renamed onto
its name, `erase()` keeps a path another entry names, and `disk_size()` charges one file once. The test watches a
record land under a 3 s writer delay and asserts no file under a final name is incomplete (no manifest trailer).

**R2S-03 / L-58.** Confirmed: `erase()` ignored `unlink_own`'s answer, and a file that is not there opened as
"cannot reopen" without the corrupt bit, so it classed TRANSIENT and its entry kept winning the match. The unlink
is checked and said; a missing path sets `corrupt`, so the entry goes on the first read (test: two requests cost
one "cannot reopen", and the line says it is gone).

**R3S-05.** Refuted as stated. With `--cache-record-tokens 4096`, a 128-token conversation (an exact multiple of
the group, every window in the packs) does take the early return at the release, but `prompt_state_save` adopts
the disk copy before it ever reaches the grouped path (`adopt_disk_copy` answers true when the rows are on disk),
so no whole state is copied. Measured: the release wrote no record and no whole-state file; the entry adopted the
96-token record. What the early return does cost is small and different: the tip's last whole window is named by no
record, so nothing holds its rows against a punch. No fix, no test - the change I had written could not be shown
to alter any observable.

**R3S-11.** Confirmed. The writer never woke the loop: `poll_writes` runs on an update only, and the idle wait goes
back to waiting without one. `write_wake` is wired where `fetch_wake` is and called when a job is handed back; the
test shows the applied line with no request after the write.

**UNCLEAR, R3S-02/R3S-04 (post-install coverage).** The check is added: after `install_groups`, a per-token-row
cache must have `seq_pos_max + 1 >= n_tokens` for the sequence, or the install answers "miss" and the conversation
prefills. It is gated off recurrent models, whose `pos_max` is the resume point and not the tip. No test: no run on
this box produces a window with no rows for a full-attention model, so there is nothing to observe.

**UNCLEAR, R3S-10 second half (inline checkpoint bytes in production v9 records).** Answered from the headers,
read-only, in `/build/kvcache/darwin-cachetier-0.pre-geom` (293 records, 290 of them v9, 3 v4) and
`/data/kvcache/darwin-cachetier-0b.pre-geom` (100 v9): **no**. Every v9 record's CKPT section is 0 bytes. Of the
checkpoint entries in the headers, 705 are named in the store and 1390 are inline with `state_bytes == 0`, i.e.
metadata only, because production runs with `--cache-spill-ckpt-mib 0` and `l2_select_ckpt_state` then selects no
state at all. The whole-state slicing hazard therefore cannot arise from a v9 record as production configures it;
a deployment that sets the flag would carry the newest checkpoint inline, and the writer's temp+rename plus the
token hash in the name leave only a rewrite between index and read as a window. The three v4 records in that
directory are whole-state and do carry their checkpoints in the payload; they are read the same way they always
were.

**The production crash (not in the audit).** `unspill_into` marks the entry `loading` for as long as it holds a
reference across `poll_writes`, and `erase()` / the LRU pickers leave a loading entry in place. The ASan test
stages two records of one conversation still in the writer and a third request restoring the shorter one.
