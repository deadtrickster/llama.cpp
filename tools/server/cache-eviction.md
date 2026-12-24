# Prompt-cache eviction: granularity over eviction, deep-reuse aware

This documents the lab2x1 prompt-cache policy (`glm-all`). It replaces the
historical "LRU whole-entry spill" with a ladder that sheds *granularity* first,
distinguishes active from dead conversations, mirrors the RAM tier to disk for
crash survivability, and treats the disk tier as a long-lived store.

## Why

The RAM tier (`--cache-ram`) is a budget GLM is meant to *use*, not a ceiling it
should hover under. The historical failure modes were: the cache sat at its
limit and an OOM/SIGKILL threw away everything resident (there was effectively
no swap), and a hot-but-shallow conversation (fast tool calls) grew its
checkpoint sprawl until it starved everyone else. The fix is three levers:
fill RAM and use it, mirror it to disk so a crash is cheap, and shed
*checkpoints* — not conversations — under pressure. Swap absorbs OS-level
overflow so the kernel never has to kill GLM.

## The signal: `deep_reuse`

A checkpoint's reuse count is essentially 0 or 1 — append-only growth never
touches deep checkpoints, and a rollback lands on one checkpoint then diverges
so it is dead. A per-checkpoint counter is therefore noise. The right
granularity is one bit per conversation:

- `deep_reuse` flips true when a restore lands on a **non-tip** context
  checkpoint (the conversation actually revisited its own deep history).
- It is set on the slot during a checkpoint restore, travels with the
  `server_prompt`, and is persisted in the L2 spill header (v3; v2 files read
  as `false`).

A never-rolled-back conversation is append-only, so it is the one chosen first
when something has to go. Deep checkpoints are not what it gives up: they are the
states a restored conversation resumes at (see `docs/cache-tier-plan.md`).

## The ladder

Per entry, under RAM pressure, in increasing cost:

| rung | what is shed | restore cost |
|---|---|---|
| 0→1 | MTP draft state — **retired by default**: the entry spills instead (`--no-cache-tier-degrade-keep-draft` brings the rung back) | a seat restored without it drafts nothing until it prefills |
| exhausted | entry spilled (RAM released; the disk copy is already there or is written now) | a disk read |
| nothing resident | the checkpoint states its record carries | those states are read back out of the record |

The draft's rows are only ever written by decoding the tokens they stand for, so a
seat restored without them drafts from a hole below its own rows that nothing
fills again: acceptance stays near zero for the rest of the conversation
(measured on production: 0.000 for 533 consecutive windows after one such
restore, 18 of 23 collapses). The rung therefore does not cost a re-warm, it
costs the conversation's speculation, while what it frees is a few percent of the
entry. So the rung is retired by default: the entry is spilled instead, its record
carries the draft, and the restore brings it back. `--no-cache-tier-degrade-keep-draft`
(the flag is `--cache-tier-degrade-keep-draft`, default on) asks for the RAM back and
accepts that the entry it sheds cannot restore a seat that speculates.

The refusal is *not* the answer either: reprefilling 100-250k tokens at
production depth is 1-2.5 minutes of TTFT, which is what the tier exists to
avoid. A record that brings no draft is installed all the same (old records on
disk, a draft that did not fit) and the seat stops drafting for that sequence
until a prefill fills the draft again - the restore stands, one line says so, and
no proposal is made over the hole. See `load()` and `prompt_load()`.

A checkpoint is the only state an entry has below its tip. A spill file carries
those states, so the RAM copy of one of them is a second copy and giving it back
costs a re-read. A depth the record does not carry has no copy anywhere else, so
it is never given back: that would be a resume point lost, not a wait.

A snapshot's entry is an index of its file from the moment it exists - it is
born non-resident - and it keeps no checkpoint state at all: no rung above can
evict such an entry, so a tier of them counted copies nothing could free
(`server-slot-sched.cpp`, `shed_checkpoints`). Its resume points are the ones
its record carries, and a restore reads them back out of it. An entry that
adopts a snapshot at a release does the same.

The victim is the resident entry with the lowest `(deep_reuse, t_last_used,
degrade_level)` — never-rolled-back before rolled-back, older before newer, so
the busy conversation keeps its fidelity and the loss spreads within a class.
The checkpoint rung takes the least recently used entry on disk instead.

## Mirror: crash survivability without draining RAM

An entry has a `resident` bit (bulk buffers in RAM) *and* a spill file (bulk
buffers on disk); they are no longer mutually exclusive.

- `--cache-tier-spill-seconds` (default 60): every N seconds `mirror_resident()`
  writes each resident entry **through to disk while keeping it resident**. A
  power cut / SIGKILL then loses at most one interval of the RAM tier, but the
  RAM tier stays full — the mirror is a safety net, not an eviction.
- Eviction is the only thing that releases RAM: when the tier is full, the
  ladder sheds the draft state of the LRU entry, then that entry is *spilled*
  (its RAM copy dropped; the disk copy is already there or is written now).

So the RAM tier is fully occupied, the disk tier is a write-through mirror plus
the evicted overflow, and swap is the final OS backstop for anything beyond the
mirror's interval.

## Active vs dead

- `--cache-tier-active-seconds` (default 300): an entry hit within this window is
  *active*.
- This only orders eviction: under pressure the least-recently-used **inactive**
  resident entry is spilled first; active entries spill only when the pool still
  cannot fit. The mirror is unconditional — it does not care about activity.

## Disk tier

- `--cache-tier-reap-seconds` (default 172800 = 48h): a fully-spilled entry idle
  longer than this is reaped from disk regardless of the size budget — "keep as
  much as possible, at the cost of granularity". Mirrored entries (still in RAM)
  are never reaped by age.
- Size-based LRU trimming still applies once `--cache-tier-disk-mib` is exceeded, and
  also only touches fully-spilled entries.

## Compaction

A compaction is a prompt that is *not* a prefix-extension of any cached entry
(history replaced by a summary). On it, the surviving entries are the dead
pre-compaction snapshots: they are mirrored once (restorable) and then dropped
from the index, so one conversation stops holding every historical depth. This
is correct for the single-active-conversation shape the server is sized for; a
multi-conversation server would key entries by session and drop only the
compacted one's own history.

## Parameters

| flag | default | meaning |
|---|---|---|
| `--cache-tier-spill-seconds` | 60 | periodic write-through mirror of resident entries (0 = off) |
| `--cache-tier-active-seconds` | 300 | hit within N seconds = active, last to spill under pressure (0 = LRU decides) |
| `--cache-tier-reap-seconds` | 172800 | reap fully-spilled entries idle longer than N seconds (0 = size-only) |
