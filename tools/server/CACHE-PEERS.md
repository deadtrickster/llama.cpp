# Cache peers: a disk tier shared between replicas

Two replicas of the same model can read each other's disk cache. `--cache-tier-disk-peer DIR` (repeatable) names a
directory another replica writes; this replica reads it and never writes to it. Its own `--slot-save-path`
stays the only place it writes, punches, journals and evicts.

The reason is a failover: a conversation cached on one replica is otherwise a cold prefill on the other, and
at 140k tokens that is minutes.

A directory can also be served by `llama-cache-serve`, a process with no model loaded: it answers the same
routes on the same address while the model server restarts, and forwards the two write routes to it.
[CACHE-SERVE.md](CACHE-SERVE.md).

## What is read, and when

Each peer directory is **listed at startup**, and its records are indexed beside this replica's own: only the
header, so the token list is there for the prefix match and nothing else is read. `l2p-<model key>-<tokens>-<hash>.spill`
files of this model's key only; a record of another key is not read, indexed or removed.

A prefix-lookup miss - or a match that stops more than one window short of the request - lists the peers **again**,
and indexes the records whose names are not in the index yet. That is what a peer that keeps writing needs: a
replica that started at 14:47 was still restoring only the record its peer had written the day before, and
re-prefilled 130k tokens of a conversation the peer had written through six hours earlier. This happens before a
restore is priced, so the first request after a peer write is priced for what the peer actually holds.

The peers' read-only pack stores are brought up to date the same way: only the pack files that appeared and the
journal bytes appended since the last look, never a replay of every journal. A peer writes through every few
thousand tokens, so its packs change constantly and a full replay would stall the server thread on every refresh
(measured on a synthetic 352-pack store of 45k groups: 14.2 ms for the replay against 0.9 ms for the tail).

`--cache-tier-peer-refresh-ms N` bounds how often that happens (default 2000): a burst of misses must not stat every
peer file once per request. `0` lists the peers once, at startup, which is what this had before the flag.

A record that was indexed and then deleted by the peer stays in the index as a clean miss: its groups fail their
content hash and its file cannot be reopened, so the request prefills. A file a listing could not use - a record
still being written, a torn one - is left where it is and read again by a later listing.

What the index holds of a record on disk - a peer's or one this replica wrote - is a hash per block of tokens, the
record's length and the row groups it names - not its token list, which was 0.68 MiB for a 140k-token record and
which nothing of the cache tier budgeted (4,876 own records of a halo measured 491 MB). The prefix match runs on
those hashes, and a record the request covers whole matches exactly; the tokens are read back out of the record's
header when a view is picked for a restore, which is what makes the restore decision and the seat's own prompt.
`--cache-tier-peer-index-mib N` (default 32) caps the peers' views in bytes and `--cache-tier-own-index-mib N`
(default 64) the views of this replica's own records; each evicts its least recently used views past it. A peer's
view evicted is not indexed again until the peer rewrites the record, so the cap costs a listing and no repeated
header reads; an own view evicted takes its record with it, as the disk budget's eviction does.

The delta records a record header carries are indexed the same way: the index keeps their ids and what a lookup
compares, and their history windows stay in the header until an id is used (a restore or a delta lookup reads the
header back).

A hit is restored the way a local record is: the sections the record carries (the state a span cannot, the tail
rows, and the draft's own) are read from the peer's file, and the rows it names are fetched from the peer's `pkp-`
pack and its checkpoint states from its `pkc-` pack, both opened read-only over every peer directory at once. The
install is the same function the local path uses.

## How each hazard fails safe

**A peer punches or reaps a group mid-read.** Every group is read with its content hash checked against the id
the record names, and its length checked against the journal. A group that is gone, short, or hashes to
something else fails the read; the install then rolls the sequence back to empty and the request prefills. Bad
state is never installed, and the output is the output of a cold prefill.

**Records appear and vanish.** The listing and every open tolerate `ENOENT`: a record that died between the
listing and the header read is skipped, as is one whose packs are gone. A peer directory that is empty, absent,
or being written reads as "no entry here".

**A restored conversation now lives on our side.** A peer restore installs rows into the sequence but names
nothing: the seat's write cursor starts empty, so the next write-through re-extracts the windows into this
replica's own store. Our records therefore never name a group in a peer's pack, and our punches never reach
one.

**A different build or model.** A record's file name carries the model key, and only records with this
replica's key are opened. The pack journals are replayed with the same key check, so a group from another
model's pack is not even in the index. A key mismatch is a miss.

## What is not read

A peer's whole-state records (`< v5`) and the checkpoint states a peer carries inline are not restored from:
they are rare in a running replica's directory and reading them would mean copying a state the local store
would immediately rewrite. A peer's *metadata* is never trusted beyond these checks, and a peer's directory is
never modified, so a replica that is behind, ahead, or down is harmless to the others.
