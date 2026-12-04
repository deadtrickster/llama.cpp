# Why MTP draft acceptance collapses to 0 on some long conversations

Phase 1: the logs, offline. No server was started for this part; `darwin@0`/`darwin@1` were not touched.

Sources: `~/logs/darwin-0.log` (48 MB, 67 server runs) and `~/logs/darwin-1.log` (27 MB). Timestamps reset
per restart, so runs are numbered from each `open_packs`/`load_model` line, oldest first. Every per-task
line of the form `draft acceptance = A (x accepted / y generated)` was extracted (5,906 on card 0, 3,405
on card 1); a task is "collapsed" when it generated at least 50 draft tokens and accepted under 10% of
them, which separates the bug from the ordinary 2-draft-token request that accepts nothing.

## The rows

Collapsed clusters, by run and slot (`task id`, first timestamp, size, and whether the seat was restored
or reused):

| log | run | slot | tasks | draft tokens | first task | from | what admitted the first one |
|---|---|---|---|---|---|---|---|
| darwin-0 | 43 | 0 | 93 | 159,188 | 7272 | 141:27 | L2 restore **refused** (hash mismatch), prefill from scratch |
| darwin-0 | 43 | 1 | 2 | 11,348 | 1356 | 138:57 | fresh seat (`LRU`) then partial reuse (`f_keep` 0.128) |
| darwin-0 | 65 | 1 | 57 | 76,038 | **1487** | 5:55 | L2 restore: 1 checkpoint state + 114 target row groups + 114 draft row groups |
| darwin-0 | 65 | 2 | 20 | 17,638 | 35666 | 18:22 | seat, then reuse |
| darwin-0 | 65 | 3 | 19 | 14,056 | 32494 | 16:44 | seat, then reuse |
| darwin-0 | 65 | 0 | 1 | 1,702 | 31046 | 16:23 | L2 restore: 359 target row groups + draft; **recovers on the next task** |
| darwin-0 | 63 | 1 | 1 | 795 | **976** | 11:16 | short-prefix restore: 865 tokens, 3 row groups, draft included |
| darwin-0 | 35/41/49/55 | 3/3/2/3 | 1 each | 795 | 13, 43884, 13, 8 | - | same shape as 976 |
| darwin-0 | 43 | 2/3 | 1 each | 795 | 719, 139 | 77:57 / 34:14 | resident re-seat (`f_keep` 0.302) / short restore |
| darwin-1 | 86/88/90 | 1/3 | 2-3 each | 62-2,385 | 700, 1052, 4 | - | mixed |

Healthy controls at the same depth and in the same run: tasks 1381, 1401, 1438 on slot 2 of run 65
(70,912-71,168 tokens, acceptance 0.906 / 0.742 / 0.400) were admitted `on its seat` with
`f_keep = 1.000` and no restore at all. After the one-task collapse at 31046, tasks 32133, 32674, 33010
on that slot read 0.616 / 0.577 / 0.631 - also `on its seat`.

## What the two shapes have in common

1. **Every collapsed task's seat had been given a draft from somewhere other than this conversation's own
   prefill**: an L2 install (rows and/or a checkpoint state), a re-seat of a shorter resident prefix
   (`f_keep` 0.128-0.999), or a restore that failed and left the seat's previous draft in place.
2. **Nothing in the log points at the target.** No `inconsistent sequence positions`, no
   `failed to decode, ret = -1`, no `continuing without speculation` anywhere in either log (0 matches):
   the speculative batches are accepted by the allocator and rejected by *comparison*. The draft is at the
   right positions and proposes the wrong tokens.
3. **A seeded seat stays poisoned.** In run 65 slot 1, the 57 tasks after 1487 are all `on its seat`
   (`f_keep` 1.000) and all read 0.000: a seat hit never re-installs the draft, so nothing repairs it
   until the seat is reset. Run 43 slot 0 is the same for 93 tasks / 30 minutes.
4. **A one-task collapse recovers when the draft happens to be dropped.** 31046's own restore was
   complete; the next task was a plain seat hit that still read 0.002, and the task after that read 0.616
   - consistent with the draft having been emptied by a rollback in between.

## The code path

The fork's prompt cache installs a record in two ways:

- **whole state** (`server_prompt_cache::load`, the `else` branch): it already carries the rule from
  `c15f27e6c` - an entry that brings no draft state drops the seat's draft KV
  (`server-slot-sched.cpp:4742` of `3b6db2910`). That commit lives only on `glm-all`; it is **not** an
  ancestor of `3b6db2910` or `83e719b09`, but this hunk was ported into the cachetier line independently.
- **rows/groups** (`server_prompt_cache::install_groups`): the draft is touched only when the record
  carries draft material (`if (!state.draft_groups.empty() || !state.data.drft.empty() ||
  bytes_drft_tail > 0)`). Two cases leave the seat's draft KV in place:
  - the record carries **no** draft material (written while the draft had no state for that sequence,
    which is exactly what a previous rollback produces - a self-perpetuating shape);
  - the install **fails** and rolls back: `rollback()` clears the target only
    (`llama_memory_seq_rm(mem, ...)`), and the caller prefills the prompt in full while the draft still
    holds the conversation that had the seat before.

Both are the same defect `c15f27e6c` fixed for the whole-state path: "a load that brings no draft must
drop the stale one". The grouped path, which is the one the production tier actually uses
(`--cache-disk`, row groups, `L2_SPILL_VERSION_DRAFT`), never got it. Task 7272 in the log is the failed
install, with 93 collapsed tasks behind it.

## The fix (on `fix/mtp-draft-drop-stale`, off `3b6db2910`)

`tools/server/server-slot-sched.cpp`, `install_groups()`:

1. `rollback()` drops the draft's sequence as well as the target's, and says so (the seat is about to
   prefill this conversation again from nothing, so a draft left from the previous one can only mislead).
2. The `else` of the draft gate drops the seat's draft when the record carries no draft material, the
   same rule the whole-state path applies.

Dropping the draft costs a re-warm and nothing else: an empty draft sequence tracks the target again from
the next batch, which is what the speculative layer already does for a skipped media span.

**The test is not written yet, and this is the honest state of it.** The intended test
(`test_failed_restore_drops_the_seat_s_draft_kv`, `tools/server/tests/unit/test_cache_persist.py`) seats a
conversation with a draft, pushes its record to the disk tier behind five others, corrupts the store so the
next install fails, and asserts the seat's draft was dropped - it fails without the fix, the line is absent.
Two attempts to reach the path in this session did not: flipping bytes in the `*.pack` payloads does not
trigger the journal's group-hash check, so the load succeeded and the test's own precondition
(`"cannot restore" in the log`) failed. What it needs is the **journal** corrupted - the `*.pk` index
entries a group's hash is checked against, or the group deleted from a pack while the journal still names
it - which is the same state production reached on task 7272 ("group /0+256 does not hash to what the
journal says"). That, or the slot-file path, is the next step; until then the fix rests on the log
evidence and the code path above, not on a green test.

## Task 963, and the case d83fe0034 does NOT cover

**963** (darwin-0, run 63, slot 2) is a third shape: it took **no record at all**. When it started the
server logged `find_better: prompt cache: no entry taken for a 218355-token prompt: closest of 564 entries
has 198136 tokens, lcp 25510 (f_keep 0.129, f_sim 0.117) - below threshold`, so the whole 218k prompt was
prefilled - while the disk tier was over its limit and the store was being trimmed under it
(`trim_disk: disk limit reached (505.649 / 500.000 GiB)`, `erase`, `reclaim_pack: punched 2045.482 MiB of
checkpoint states no record names`). It then generated 19,569 tokens at 50.7-50.8 t/s - the collapsed rate
for the whole task - and the run ended before its acceptance line was written. A 218k prompt is the
largest conversation in either log, and its draft KV (about 5 GB at this model's ~24 KiB/token) is the one
most likely to have been evicted or spilled under that pressure: a draft whose cells went away has holes
that catch-up only appends to, which is a different defect from the two below.

**1487 and 976 install successfully** - no rollback, no `draft_rollback` warning - so `d83fe0034` does not
touch them. What the install actually did (1487):

```
5.30.72  unspill:   restored 1 checkpoint state with the entry (29202 tokens), the newest at 29075 tokens
5.30.72  unspill:   restored 29202 tokens (121.013 MiB) in 117 ms (1.08 GB/s)
5.31.09  install:   + the draft came back as 114 row groups (72.261 MiB), read from 2 devices
5.31.09  install:   restored 29202 tokens as 114 row groups (856.388 MiB of rows) plus 120.322 MiB of
                    non-row state, read from 2 devices in 361 ms
5.31.09  install:   +0.529 MiB of tail rows past the last whole window, carried by the record itself
5.55.28  print_timing: draft acceptance = 0.00000 (    0 accepted /   370 generated), mean len = 1.00
```

Two things stand out and neither is a failed install:

1. **The checkpoint state is at 29,075 while the entry, the rows and the target end at 29,202** - a 127-token
   disagreement between the whole-state blob and the row groups it is installed over. The draft's own
   non-row blob travels in the same record, so the draft's non-row state can be at the checkpoint's
   position while its rows are at the entry's.
2. **The record carries no speculative-layer state at all.** `common_speculative_get_state/set_state`
   exist and the *slot-file* path uses them (`server-context.cpp:5962`, and the checkpoint path at 7877:
   `common_speculative_set_state(spec, slot.seq_id, cur.data_spec)`), but `server_prompt_cache_state` has
   `groups`, `draft_groups`, `drft_tail` and the two blobs - no spec buffer. For MTP that state is
   `pending_h[seq_id]`, one hidden row, "the input to the first draft" (`speculative.cpp:2420`,
   `set_embd_state(..., pending_h[seq_id], 1, n_embd)`), and after an L2 restore it holds whatever ran on
   that seat before.

Either can explain a task at acceptance 0. What explains **57 tasks** on one seat is that a seat hit never
re-installs any of it: the poisoned state is carried forward, and the 57 later tasks on that seat were all
`on its seat` with `f_keep 1.000`.

## What was verified, and what was not

- A **restart-based reproduction of the 1487 shape was built and it passes on the unfixed build**:
  `test_record_with_draft_restored_by_a_new_process_still_speculates` seats a conversation with a draft in
  one process, restarts, lets a new process restore the record from the disk tier
  (`cache_n >= entry-1`), decodes, and asserts `draft_n_accepted > 0`. Both the fixed and the unfixed
  binary pass it. So a generic draft (`--spec-type draft-simple` on stories15M) restores correctly, and the
  harness's model cannot reach the MTP path at all - **the 1487 defect is MTP-specific or needs the
  checkpoint-plus-rows shape at this model's scale**, and this suite cannot see it.
- The journal-corruption test is not written: flipping `*.pack` payloads does not trip the journal's
  group-hash check (the load succeeds), so the failed-install path has to be reached by corrupting the
  **journal** entry a group is checked against, or by deleting a group the journal names.
- No MTP fix is proposed for 1487/976/963, because none of the three candidate mechanisms (checkpoint/rows
  position disagreement, the missing spec blob, a draft KV with holes after eviction) was reproduced here.
  The next step is a reproduction at MTP scale: the 180B model on card 1, one ~30k conversation, a restart
  between two processes so the record must come from the disk tier, `/metrics`
  `spec_decode_num_draft_tokens_total` / `spec_decode_num_accepted_tokens_total` sampled per step - and
  then the same with `--cache-ram 0` and with the checkpoint grid forced to land inside the record.

## What a GPU reproduction needs

Phase 2 tried three times on card 1 with the production build (`build-rel`, `3b6db2910`,
`SPEC_NMAX=2`) to make a seat come back from the L2 store, and none of them produced an install:

- **a second turn on the same conversation** stays `on its seat` (`f_keep 1.000`, `prompt_ms` 84-118 ms);
- **filling all four seats** leaves it `resident without a seat` and re-binds it `zero copy`;
- **a 131,072-cell pool against five 35k conversations** still re-seats the resident sequence zero copy.

The fork keeps a conversation resident in the pool as long as cells allow, so a *new process* is what
really forces the L2 path - which is why production collapses follow `unspill` lines from a restart or a
genuine offload. A reproduction therefore needs one of:

1. a record install that **fails** (corrupt a pack in the store while the server runs, then ask for the
   conversation: `group /0+256 does not hash to what the journal says`), or
2. a conversation that was `offload`ed by `pool_make_room` rather than re-seated, or
3. the slot-file path (`POST /slots/{id}?action=save` then restart with `--slot-save-path`), which the
   production unit uses at stop/start.

With any of those, the measurement is `/metrics` `spec_decode_num_draft_tokens_total` and
`spec_decode_num_accepted_tokens_total` sampled per step, which is the same pair the per-task
`draft acceptance` line reports at the end.
