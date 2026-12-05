# The cache tiers, and what a write costs

The prompt cache is three tiers, and a conversation moves down them only when the tier above needs the
room. What wears an SSD out is not the size of the cache but how often a conversation is rewritten on the
way down, so every write is one of a small number of named triggers and every trigger has a flag.

Read [CACHE-POOL.md](CACHE-POOL.md) for the on-disk layout (packs, journals, records, checkpoint states) and
[POOL-SCHEDULER.md](POOL-SCHEDULER.md) for how the pool hands cells out. This file is the policy: what is
tuned, what each knob costs, and the three configurations the flags can express.

## The path

```
VRAM (the KV pool)
  |  an eviction, an offload, a suspend: the sequence leaves its seat
  v
RAM (--cache-ram MiB of state buffers)
  |  the RAM tier is full, or the entry is older than --cache-reap-seconds
  v
disk (--cache-disk MiB across --slot-save-path and --cache-pool)
```

- A tier whose size is 0 is not in the path: `--cache-ram 0` sends a VRAM eviction straight to the disk
  tier, and `--cache-disk 0` means no disk at all (the tier above keeps or drops the conversation).
- Write-through is not a tier: it writes a conversation to disk while it is still resident. It is a
  separate, opt-in trigger with its own cadence, because it is the one that rewrites a conversation the
  disk tier already holds.
- A shutdown flushes every tier to disk (`spill_all()`), and an eviction writes the entry it evicts.

## The knobs

| flag | unit | 0 means | default |
|---|---|---|---|
| `--cache-ram N` | MiB | the RAM tier is not in the path | 8192 |
| `--cache-disk N` | MiB | no disk tier | 0 (off) |
| `--cache-wt-tokens N` | tokens | never write through | -1 (priced from the model) |
| `--cache-wt-delay N` | seconds | write as soon as the boundary is crossed | 0 |
| `--cache-chunk-tokens N` | tokens | 0 = never chunk; -1 = no threshold | -1 |
| `--cache-group-tokens N` | tokens | whole-state snapshots instead of row groups | 256 |
| `--cache-record-tokens N` | tokens | a record with every pass | 0 |

Two of those carry a `-1` because "off" and "the behaviour this build already had" are different things:
`--cache-chunk-tokens -1` chunks every prefill as it always has, and `0` turns chunking off, which is what
an operator means by zero.

### `--cache-wt-tokens`: the write-through cadence

A prefill chunk is written through once `N` new tokens exist past the seat's last written point. `-1` prices
the boundary from the model's own sizes (row groups only); a large `N` writes rarely and loses more on a
crash.

### `--cache-wt-delay`: the debounce

A write-through record waits `N` seconds before its write starts. A newer record of the same conversation
replaces the waiting one and restarts the clock, so a conversation that turns faster than `N` writes nothing
while it keeps growing; an eviction or a shutdown writes at once down its own path.

What is held is a length and a deadline, not staged bytes: the state stays in the seat's KV, so the
write-through permit is untouched while a record waits.

Phase 1 measured a day of production: 83.9 % of record bytes were never read back, and the median life of
an unread record was 6.9 s (p90 37.8 s). A delay of 60 s would have skipped most of them, at the cost of a
crash window of the same length.

### `--cache-chunk-tokens`: the shortest prompt worth chunking

Chunk pushes rows into the packs during prefill, before the record that names them. That is one write per
window either way, but a short conversation would otherwise fit in a single record, so below this size the
chunk is a second copy. `0` never chunks: rows reach the disk only with the record that names them.

### `--cache-record-tokens`: how often a record is written at all

The rows a conversation adds are written once (the group list is the cursor); the state a span cannot carry
is rewritten by every record. This knob defers the record until the rows past the newest one reach `N`
tokens, so a growing conversation writes its non-row state a fraction as often.

## The three configurations

Each is expressible with the knobs alone, and `tools/server/tests/unit/test_cache_tiers.py` drives a
synthetic agent session through all three and asserts which edges fire and how many bytes reach the disk.

**1. Today's behaviour (the defaults).** RAM tier on, write-through every priced boundary, row groups on.

```
--cache-ram 8192 --cache-disk 512000 --cache-wt-tokens -1 --cache-group-tokens 256
```

Every turn writes: a chunk's rows during prefill, a record that rewrites the non-row state, and a new
checkpoint state when the grid moves. Measured (phase 1, CPU harness `tools/server/bench/wear_loop.py`,
10 turns of an agent conversation): 6.8 MiB, 0.7 MiB per turn, of which the non-row state is 4.4 MiB and
the checkpoint states 1.7 MiB; 26 records written, 16 never read.

**2. Disk touched only on a VRAM eviction.**

```
--cache-ram 0 --cache-disk 512000 --cache-wt-tokens 0
```

A conversation reaches the disk when it leaves its seat, and not before. Nothing is written while a
conversation is resident, so a crash loses the conversations that were live.

**3. VRAM -> RAM -> disk.** The RAM tier absorbs an eviction and the disk tier is written only when the RAM
tier has to give one up.

```
--cache-ram 8192 --cache-disk 512000 --cache-wt-tokens 0
```

## What the tier reports

`[l2-wear]` once a minute, and the same counters on `/metrics`:

- `cache_write_bytes_total{kind=...}`: header, main (the non-row state), draft, checkpoints, rows,
  draft_rows, chunk_rows, tail.
- `cache_write_trigger_bytes_total{trigger=...}`: per_turn, idle, evict, shutdown, mirror, chunk.
- `cache_records_total`, `cache_records_never_read_total`, `cache_records_never_read_bytes_total`: what
  was written and what no restore ever read.
- `cache_checkpoint_uses_total{depth=...}`: how deep below the newest checkpoint a restore resumed.

All of them are cumulative from process start, so a gap in the log loses nothing; a rate is the difference
between two scrapes.
