# Cache peers: a disk tier shared between replicas

Two replicas of the same model can read each other's disk cache. `--cache-disk-peer DIR` (repeatable) names a
directory another replica writes; this replica reads it and never writes to it. Its own `--slot-save-path`
stays the only place it writes, punches, journals and evicts.

The reason is a failover: a conversation cached on one replica is otherwise a cold prefill on the other, and
at 140k tokens that is minutes.

## What is read, and when

A peer is consulted only on a **local miss**: after this replica's own entries have been searched and none is a
prefix of the request. Then, for each peer directory, in the order given:

1. list `l2p-<model key>-<tokens>-<hash>.spill`, newest token count first;
2. read a candidate's header with the same parser the local index uses, and keep it only if it is a grouped
   record (`>= v5`), names at least one row group, and its token list is a prefix of the request;
3. pick the longest such prefix.

A hit is restored the way a local record is: the sections the record carries (the state a span cannot, the
tail rows, and the draft's own) are read from the peer's file, and the rows it names are fetched from the
peer's `pkp-` pack and its checkpoint states from its `pkc-` pack, both opened read-only over the peer
directory. The install is the same function the local path uses.

Nothing is indexed ahead of time: a miss lists the directory and reads a few headers. A peer's records appear
and vanish while we run, and that is normal.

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
