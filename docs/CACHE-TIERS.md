# The cache tiers, and what a write costs

The prompt cache is three tiers, and a conversation moves down them only when the tier above needs the
room. What wears an SSD out is not the size of the cache but how often a conversation is rewritten on the
way down, so every write is one of a small number of named triggers and every trigger has a flag.

Every flag of the tier is spelled `--cache-tier-*` (env `LLAMA_ARG_CACHE_TIER_*`), so upstream's own cache flags
(`--cache-ram`, `--cache-disk` for its disk prompt cache, `--cache-reuse`) keep their names. The tier's disk budget is
`--cache-tier-disk-mib`. The old spellings (`--cache-dir`, `--cache-disk N`, `LLAMA_ARG_CACHE_RAM_FIRST`, ...) are
refused at startup with the new name.

Read [CACHE-POOL.md](CACHE-POOL.md) for the on-disk layout (packs, journals, records, checkpoint states) and
[POOL-SCHEDULER.md](POOL-SCHEDULER.md) for how the pool hands cells out. This file is the policy: what is
tuned, what each knob costs, and the three configurations the flags can express.

## The path

```
VRAM (the KV pool)
  |  an eviction, an offload, a suspend: the sequence leaves its seat
  v
RAM (--cache-ram MiB of state buffers)
  |  the RAM tier is full, or the entry is older than --cache-tier-reap-seconds
  v
disk (--cache-tier-disk-mib MiB across --slot-save-path and --cache-pool)
```

- A tier whose size is 0 is not in the path: `--cache-ram 0` sends a VRAM eviction straight to the disk
  tier. The disk tier is made by its directory (`--slot-save-path`, `--cache-pool`), not by the budget:
  `--cache-tier-disk-mib 0` is no limit on it, and without a directory there is nowhere to write.
- Write-through is not a tier: it writes a conversation to disk while it is still resident. It is a
  separate, opt-in trigger with its own cadence, because it is the one that rewrites a conversation the
  disk tier already holds.
- A shutdown flushes every tier to disk (`spill_all()`), and an eviction writes the entry it evicts.

## RAM first (`--cache-tier-ram-first`)

The RAM tier is the home of a conversation and the disk is insurance against a sudden power loss: a graceful stop
already writes everything. With the flag:

- An entry stays resident after its record is written (a mirror), so a restore installs from RAM. The idle clock
  (`--cache-tier-idle-write-seconds`), which wrote an entry and let its RAM go, is replaced by the checkpointer.
- The checkpointer writes one conversation per pass, the one unsaved the longest, once it has been unsaved for its
  class interval: an idle sequence from its cells (it keeps them), a RAM entry from its buffers (it keeps them).
  Writes are paced to `--cache-tier-disk-mib-per-s` and one is in flight at a time. The server's quiet loop wakes for it.
- A seat leaving with a record of exactly its prompt on disk goes back into RAM beside that record: no write, and
  the next restore reads RAM.
- RAM eviction order: batch entries idle past `--cache-tier-batch-active-s` (oldest first), then running batch entries,
  then interactive entries that have a record (RAM let go, no write), then interactive entries without one. An
  entry without a record is written before its RAM goes, batch included: a dropped batch conversation is a
  re-prefill when its session comes back. `--cache-tier-batch-drop` drops batch instead.
- Batch is transient, so its checkpoint interval is longer (an hour). A shutdown writes it unless
  `--no-cache-tier-disk-batch-shutdown`.
- The budget follows the host. While `MemAvailable` is under `--cache-tier-ram-min-free-mib` for two checks in a row,
  the budget drops by a sixteenth of `--cache-ram` per second (not below a sixteenth), the tier evicts down to it in
  the order above, and the freed slabs go back to the host. With 2 GiB of room past the floor it grows back by
  the same step up to `--cache-ram`.
- The per-turn reply-end record is off, and the writer's backlog may hold at most 8 GiB past the budget.
- The class is the newest request's `X-Llama-Priority` (`batch` or `background`); anything else is interactive.

| flag | default |
|---|---|
| `--cache-tier-ram-first` | off |
| `--cache-tier-disk-interval-s N` | 600 (interactive; 0 = only eviction and shutdown) |
| `--cache-tier-disk-batch-interval-s N` | 3600 (0 = never) |
| `--cache-tier-batch-drop` | off (evicted batch is written) |
| `--cache-tier-disk-batch-shutdown` | on |
| `--cache-tier-ram-min-free-mib N` | 20480 (0 = fixed budget) |
| `--cache-tier-batch-active-s N` | 600 |
| `--cache-tier-disk-mib-per-s N` | 256 (0 = no cap) |
| `--cache-tier-disk-direct` | on |

Every record, the forwarded ones and the preamble list are written to `<name>.tmp`, `fdatasync`ed, renamed, and the
directory `fsync`ed, so after a power loss a name holds a whole record or does not exist. Records are written with
`O_DIRECT` in aligned blocks (the tail padded, then truncated to length), so the page cache never holds them; a
filesystem that refuses `O_DIRECT` gets a buffered write and `POSIX_FADV_DONTNEED` after the sync, and the log says
which. The pack journals of the grouped shape keep their own ordering and are not changed by this.

`[l2-wear]` and `/metrics` carry the figures: bytes by class (`cache_class_write_bytes_total{class}`), restores by
source (`cache_restores_total{source="ram"|"disk"}`), RAM entries and bytes resident (`cache_ram_entries`,
`cache_ram_bytes`), the budget now and configured (`cache_ram_budget_bytes{kind}`), entries written to be evicted
(`cache_ram_evicted_written_total`) and dropped unwritten (`cache_ram_dropped_total`), periodic writes, the
`periodic` trigger, and MiB per processed token.

## The knobs

| flag | unit | 0 means | default |
|---|---|---|---|
| `--cache-ram N` | MiB | the RAM tier is not in the path | 8192 |
| `--cache-tier-disk-mib N` | MiB | no limit (a directory is what makes the tier) | 0 (no limit) |
| `--cache-tier-wt-tokens N` | tokens | never write through | **0 (off)** |
| `--cache-tier-wt-delay N` | seconds | write as soon as the boundary is crossed | 0 |
| `--cache-tier-idle-write-seconds N` | seconds | no idle safety net | 60 |
| `--cache-tier-ckpt-tokens N` | tokens | 0 = only at eviction; -1 = every record | -1 |
| `--cache-tier-carry-ckpt-trail` | on/off | off = the newest state's bytes only | on |
| `--cache-tier-ckpt-trail-keep N` | states | a superseded record's states go punchable | 0 |
| `--cache-tier-ckpt-interval-names` | on/off | a closed `--cache-tier-ckpt-tokens` gate stops the naming too | off |
| `--cache-tier-record-at-tip` | on/off | the reply-end record stops at the last whole window | off |
| `--cache-tier-pin-preamble` | on/off | off = no checkpoint at the first user turn | on |
| `--cache-tier-chunk-tokens N` | tokens | 0 = never chunk; -1 = no threshold | -1 |
| `--cache-tier-group-tokens N` | tokens | whole-state snapshots instead of row groups | 256 |
| `--cache-tier-record-tokens N` | tokens | a record with every pass | 0 |
| `--cache-tier-disk-peer DIR` | - | - (repeatable; each one another replica's directory) | none |
| `--cache-tier-peer-refresh-ms N` | ms | list the peers once, at startup | 2000 |
| `--cache-tier-peer-index-mib N` | MiB | no cap on the views of the peers' records | 32 |

The two peer knobs are described in [CACHE-PEERS.md](../tools/server/CACHE-PEERS.md): a peer keeps writing while
this replica runs, so how often a miss re-lists it is what decides whether a failover restores or re-prefills.

Two of those carry a `-1` because "off" and "the behaviour this build already had" are different things:
`--cache-tier-chunk-tokens -1` chunks every prefill as it always has, and `0` turns chunking off, which is what
an operator means by zero. `--cache-tier-wt-tokens` keeps `-1` for its auto boundary, which is what configuration 1
below asks for.

**Write-through is off by default.** A conversation is written to the disk when it leaves its seat, not every
turn: phase 1 measured 83.9 % of the bytes write-through wrote as never read back. A deploy that wants the old
per-turn behaviour back starts the server with `--cache-tier-wt-tokens -1`.

### `--cache-tier-wt-tokens`: the write-through cadence

A prefill chunk is written through once `N` new tokens exist past the seat's last written point. `-1` prices
the boundary from the model's own sizes (row groups only); a large `N` writes rarely and loses more on a
crash. `0` turns it off on every path, including the snapshot each reply used to force at its end.

### `--cache-tier-wt-delay`: the debounce

A write-through record waits `N` seconds before its write starts. A newer record of the same conversation
replaces the waiting one and restarts the clock, so a conversation that turns faster than `N` writes nothing
while it keeps growing; an eviction or a shutdown writes at once down its own path.

What is held is a length and a deadline, not staged bytes: the state stays in the seat's KV, so the
write-through permit is untouched while a record waits.

Phase 1 measured a day of production: 83.9 % of record bytes were never read back, and the median life of
an unread record was 6.9 s (p90 37.8 s). A delay of 60 s would have skipped most of them, at the cost of a
crash window of the same length.

### `--cache-tier-chunk-tokens`: the shortest prompt worth chunking

Chunk pushes rows into the packs during prefill, before the record that names them. That is one write per
window either way, but a short conversation would otherwise fit in a single record, so below this size the
chunk is a second copy. `0` never chunks: rows reach the disk only with the record that names them.

### `--cache-tier-record-tokens`: how often a record is written at all

The rows a conversation adds are written once (the group list is the cursor); the state a span cannot carry
is rewritten by every record. This knob defers the record until the rows past the newest one reach `N`
tokens, so a growing conversation writes its non-row state a fraction as often.

### `--cache-tier-idle-write-seconds`: the safety net

A conversation that has no seat, nobody waiting for it, and no record of its whole length is written down once
it has been idle this long. An eviction writes a conversation that is pushed out; this covers the one that is
never pushed out and never comes back either, and it is what makes write-on-evict safe for a server whose
conversations simply stop arriving.

### `--cache-tier-ckpt-tokens`: how often a checkpoint state is written

A checkpoint is a whole state at one position, and on a hybrid model that state is 125 MiB whatever the
conversation's length. Every turn that grows the conversation makes a new one, so writing each costs the state
again. Measured with `--lv 4` on a growing conversation: **4 of 4 resumes came from the newest checkpoint**
(depth 0, 6-7 tokens under the tip); a deliberate fork that diverged below it resumed from depth 2. So a
continuing conversation reads only the newest, and the positions between are state nothing reads.

`-1` (default) writes one with every record, `0` only when the conversation is evicted, `N` at most every `N`
tokens past the deepest state the conversation already holds. A state the store already holds is named rather
than rewritten whatever this says, so an unchanged checkpoint never costs a byte.

### `--cache-tier-carry-ckpt-trail`: whose checkpoint states a record writes

Each replica keeps its own checkpoint store beside its spill files. A record writes the bytes of the states
this store does not hold and names the ones it does; with the trail off it wrote only the newest state's. A
conversation whose record came from a peer or from disk therefore arrived with states no local pack had, its
next record kept one of them, and the trail collapsed by one state per hop. A client that rewrites the tail of
its last turn then diverges below the only state left: on darwin-0 a shared prefix of 207,204 tokens against a
single checkpoint at 207,245 re-prefilled the whole 211k-token conversation.

With the trail on (default) a record carries every state under `--cache-tier-spill-checkpoint-mib` and the count
cap, newest first; the content-addressed store writes each one once, so the extra bytes are paid only for
positions this replica has not written before. `--no-cache-tier-carry-ckpt-trail` restores the bytes-per-record
rule, measured at 481 MiB for four states of a 200k-token conversation.

### `--cache-tier-ckpt-trail-keep`: what a record leaves behind when it is superseded

A checkpoint state is kept alive by the records that name it. A longer record of the same conversation supersedes
a shorter one, the states only the shorter one named lose their namer, the budget's next punch takes their bytes -
and the next record's trail reaches those same depths, so it writes them again. A 37-minute production window wrote
39,027 MiB of checkpoint states, and 148 of its 311 states were that re-write. With `N`, the successor takes the
superseded record's `N` deepest states with it and lets each one go the moment a record names that depth itself.
Measured on that shape at 12 and 16 turns: the 4 and 5 punches become none, the 36 and 46 states written become 34
and 43, and the depths named are unchanged - the same resume points for fewer bytes. What it costs is occupancy:
`N` states per live conversation, about 3.8 GiB at `N 3` across 20 conversations of a 500 GiB budget.

### `--cache-tier-ckpt-interval-names`: a closed gate still names what the store holds

`--cache-tier-ckpt-tokens N` asks for a new state only every `N` tokens, and a gate that closed returned no states at
all - which stopped the *naming* as well as the writing, so a record stopped holding the states it could have
named. Naming a state the store already holds copies nothing, so the interval was a coverage cliff that bought no
bytes back. With the flag a closed gate still names the states the record carries and writes no more than before:
over a conversation whose gate closed after its first state, 5 states named across 2 records became 21 across 18,
at the same bytes per state.

### `--cache-tier-ckpt-tier`: only the newest checkpoint state stays in the arena

A checkpoint state is a whole copy of the recurrent state (125 MiB on darwin), and a conversation holds up to
`--ctx-checkpoints` of them: measured on lu2 (2026-12-31, smaps of `llama-server`), the state arena was a 4,776 MiB
mlocked mapping with 3.0-3.2 GiB in use - 24 states over 6 conversations, 4 per conversation - and a 4.0 GiB peak.
Of those 24, only the newest of each conversation is what a continuing turn resumes from (see
`--cache-tier-ckpt-tokens`); the older ones are read only by a cut that lands below the tip.

With the flag (default on) the arena keeps the newest state of every live conversation and its pinned preamble rung,
and an older state goes to the checkpoint store the records already name their states in. Its arena slab is given
back the moment the store holds it (a state the store already has costs no write: the pass names it and releases the
slab at once). A cut below the newest reads the state it resumes from back into the arena for that restore; when the
arena has no room the cut falls to the next lower candidate, or to a full re-prefill, and counts a refusal - nothing
falls back to malloc. The arena is then sized by what it holds, about 6 x 125 MiB plus the read-backs in flight,
rather than by the 4,776 MiB cap. The measured-file's `arena_peak` is only reused by a run with the same policy.

A checkpoint state that is tiered is still a resume point: `get_reuse()` selects it, `empty()` is false for it, and
`load_tgt()` refuses it (an empty buffer answering true would skip tokens nobody computed). The draft's context state
and the speculative state are not tiered: only the target state goes to the store, so a restore from a tiered state
re-prefills the draft, as a restore from a record's checkpoint state already did.

`--no-cache-tier-ckpt-tier` is the old behaviour: every checkpoint state stays in the arena. Without a checkpoint
store (no disk tier) the flag is inert and the server says so at start.

The `[mem]` block reports the tier once a minute as `[ckpt-tier] on: R state(s) resident (X MiB), T in the store
(Y MiB) | N tiered (X MiB), F write failure(s), M read back (X MiB in Z ms, R MiB/s), U refused (no room), E
read-back failure(s)`.

### `--cache-tier-record-at-tip`: one record per reply, not two

The record a reply ends with stopped at the last whole window, and the release a second later - the same
conversation, now at its tip - wrote the state again: 125 MiB of `main` on the production model, with the first
file superseded on the way. With the flag the reply-end record reaches the tip and carries the rows past the last
window, so the release adopts that file and copies nothing. A boundary crossed mid-prefill keeps the window-aligned
shape: a tail written there would only be rewritten at the next boundary.

### `--cache-tier-pin-preamble`: a state at the end of the system/tools prefix

A client sends its system prompt and tool definitions again with every conversation - letibot's are about 25.5k
tokens - so the only prefix a compaction shares is that preamble. Production logged `full re-prefill: shared
prefix 25562..25632, cached ~250k, checkpoints from n=32768/98304 up`: no state sat at the end of it, so 25k
tokens were re-prefilled every time.

The first user turn's start is that boundary. It comes from the template's own render of that message, not from the
prompt's delimiters: those are only produced for a template that reaches the differential autoparser, and a
template a specialized handler owns (production's does) produces none - which is why both the preamble pin and the
turn-start mark were silent before. With this on (default) the prompt loop breaks there, takes a checkpoint and
pins it - the thinning and the count cap both leave a pinned depth alone - and because it is the deepest state the
conversation has, a record carries it as its deepest rung. A request that shares only the preamble then resumes at
it instead of prefilling from 0. `--no-cache-tier-pin-preamble` leaves placement to the grid and the min-step schedule.

A client that folds its history does not put the boundary at the preamble's end: letibot's fold moves the summary
*inside* the leading system message, and production's template renders the tools block and the client's system
content as one block (`<tools>..</tools>`, the reminder, then the client's text), so that block has no boundary
inside it and its end moves on every fold. What stays is the prefix the fold shares with what was cached - a depth
no message end marks. When a reuse is refused the server measures that prefix (`full re-prefill: shared prefix N`)
and takes and pins a state at N during the re-prefill, so the next fold resumes there. darwin-1 logged
`shared prefix 26038` against checkpoints at 29998 and above, and pinned only 54628, the moving end of the block:
the break landed on 26038 and the too-close rule accepted it, but the gate above that skips ordinary mid-prompt
checkpoints had no term for a boundary which is not a user start, so no state was taken and the next fold prefilled
those 26k again.

A pin is only half of it, because a pin lives on the prompt and a record carries none. The byte
budget a spill spends on checkpoint states (`--cache-tier-spill-checkpoint-mib`, 512 MiB against a
125.3 MiB state on the production model) goes to the states nearest the tip, so a rung 200k tokens
below it is the first thing it refuses: darwin-1's fold below a restored conversation found a
record carrying [223237, 223239, 225814, 227444] against a prompt sharing 25744, and prefilled
from 0 - 86 times over one lifetime on each replica. A pinned depth now reserves its place in that
budget before the band and the ladder run, and a state the store already holds is named for free,
so a conversation pays for the rung once and every later record carries it; what the reservation
costs comes off the states nearest the tip.

### `--cache-tier-record-shape`: the form of a snapshot

A conversation written when its turn ends, when it is evicted or when the server stops is written `grouped`
(default) - its rows into the packs, named by the record - or `whole`: one file holding the whole state, the
form the tier had before the flag. Grouped is what makes a restore read its rows in parallel across the disks
and what keeps a 200k-token conversation's record at 254 MiB of payload plus 5.86 GB of rows instead of one
6.2 GB read; whole carries no draft rows, so a seat restored from one drafts nothing until it warms again
(MTP acceptance 0.43 against 0.59 at 100k tokens, card 1). Both restore correctly, so one tier may hold both.

### `--cache-tier-write-at-reply-end`: the per-turn write

On (default) a conversation writes its snapshot as each reply ends, which is rel-24's behaviour brought to the
new shapes; `off` writes only when it leaves its seat, is evicted or stops, and is the setting that makes the
A/B's grouped columns (6 records for 350k tokens against 89) reproducible.

### `--cache-tier-wt-permit-mib`: what the writer may stage at once

Past this the chunk is skipped, never waited on, and the seat writes the record at its next edge instead. A
deep conversation stages gigabytes - 3.4 GiB at 100k tokens and 6.6 GiB at 200k on a 180B - so a permit under
that refuses the grouped record and the eviction writes a whole-state copy nothing reads: 19.4 GB found on
restart for 350k tokens at 1024 MiB against 9.9 GB at 8192. The default is 8192 MiB; `0` is RAM/128 clamped to
128..8192 MiB for a box that would rather follow its own size.

## The three configurations

Each is expressible with the knobs alone, and `tools/server/tests/unit/test_cache_tiers.py` drives a
synthetic agent session through all three and asserts which edges fire. All three write to the directory
the disk tier is made of, so each also takes `--slot-save-path D` (or a `--cache-pool` directory).

**1. The per-turn behaviour this build had before the knobs.** RAM tier on, write-through on, row groups on.

```
--cache-ram 8192 --cache-tier-disk-mib 512000 --cache-tier-wt-tokens -1 --cache-tier-group-tokens 256
```

Every turn writes: a chunk's rows during prefill, a record that rewrites the non-row state, and a new
checkpoint state when the grid moves. Measured (phase 1, CPU harness `tools/server/bench/wear_loop.py`,
10 turns of an agent conversation): 6.8 MiB, 0.7 MiB per turn, of which the non-row state is 4.4 MiB and
the checkpoint states 1.7 MiB; 26 records written, 16 never read.

**2. Disk touched only on a VRAM eviction (the default).**

```
--cache-ram 0 --cache-tier-disk-mib 512000 --cache-tier-wt-tokens 0
```

A conversation reaches the disk when it leaves its seat, and not before. Nothing is written while a
conversation is resident; what a crash loses is the conversations that were live. A conversation written this
way is restored by the next turn that asks for it, so being evicted normally costs no prefill.

**3. VRAM -> RAM -> disk.** The RAM tier absorbs an eviction and the disk tier is written only when the RAM
tier has to give one up.

```
--cache-ram 8192 --cache-tier-disk-mib 512000 --cache-tier-wt-tokens 0
```

With a RAM tier large enough to hold the working set this writes nothing at all, which is the point: the
idle safety net is then the only thing that puts a quiet conversation on the disk.

### Measured on the harness

`tools/server/bench/wear_loop.py` drives one synthetic agent session (10 turns of a growing conversation on a
CPU server) and reads the counters back. The same session, four configurations:

| run | written | by trigger | records |
|---|---|---|---|
| the defaults (RAM on, write-through off) | 0.0 MiB | - | 0 |
| config 1 (`--cache-tier-wt-tokens -1`) | 6.8 MiB | per_turn 5.1, evict 1.7 | 26, of which 16 never read |
| config 2 (`--cache-ram 0`) | 4.7 MiB | evict 4.7 | 9 |
| config 3 (`--cache-ram 8192`) | 0.0 MiB | - | 0 |

The dummy's conversation is a few hundred tokens, so every eviction rewrites it whole and config 2 saves only
about a third. What that ratio is on a real conversation comes from phase 1 instead: a write-through record was
92.8 % the non-row state whatever the length, a turn wrote 125-315 MiB, and 83.9 % of it was never read back.

## What the tier reports

`[l2-wear]` once a minute, and the same counters on `/metrics`:

- `cache_write_bytes_total{kind=...}`: header, main (the non-row state), draft, checkpoints, rows,
  draft_rows, chunk_rows, tail.
- `cache_write_trigger_bytes_total{trigger=...}`: per_turn, idle, evict, shutdown, mirror, chunk, ckpt_tier.
- `cache_records_total`, `cache_records_never_read_total`, `cache_records_never_read_bytes_total`: what
  was written and what no restore ever read.
- `cache_checkpoint_uses_total{depth=...}`: how deep below the newest checkpoint a restore resumed.

All of them are cumulative from process start, so a gap in the log loses nothing; a rate is the difference
between two scrapes.
