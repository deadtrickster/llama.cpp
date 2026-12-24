# The cache pool: two NVMe devices, two replicas

One replica owns a cache directory on each of its devices (a subdirectory per replica on each), writes rows and
records to all of them, and reads a restore from all of them at once. It also reads the other replica's
subdirectories, read-only, so a failover is not a cold prefill. This note is the design; the commits that follow
add it one step at a time.

## Layout

    /build/kvcache/pool/darwin-0   <- replica 0 on nvme0n1
    /data/kvcache/pool/darwin-0    <- replica 0 on nvme2n1
    /build/kvcache/pool/darwin-1   <- replica 1 on nvme0n1
    /data/kvcache/pool/darwin-1    <- replica 1 on nvme2n1

`--cache-tier-disk-mib DIR` becomes repeatable: one entry per device. `--cache-tier-disk-peer DIR` names the other replica's
directories, also repeatable. A replica writes only its own; a peer's is opened read-only, as in CACHE-PEERS.md.
The LUKS root device is never a cache device.

## What goes where

Records (the small file that names a conversation's rows) are written to one device, round-robin: they are a few
hundred KiB and their cost is the fsync, not the bandwidth. Row groups and checkpoint states, which are the bulk,
are placed per *appended group* on the device with the least bytes in flight, so a pass writes to both devices at
once and neither queue starves.

A group's id is its content hash plus the window it covers; it says nothing about which device holds it. The
restore asks every device's pack store for the id in parallel and takes the one that answers. That keeps ids
portable between devices and between replicas, and it means a device that lost a group is a miss for that group
only.

Nothing is mirrored. Each group is stored once, on the device that took it, so the pool's capacity is the sum of
its devices and its bandwidth is the sum of theirs. A device that dies takes the conversations whose groups it
held: each of those is a miss and prefills, which is the same outcome as a conversation that was never cached, and
no other conversation is affected.

## Reading

A restore issues its groups to a reader pool with several requests in flight per device and installs them in
window order as they arrive. The install is still in order: the span serializer wants ascending positions, so
groups are buffered per position and installed when the next one is present. One device at 1.5 GB/s is today's
number; the pool is worth it only once the per-device queues are deeper than one request, which is why the reader
pool comes before any measurement claim.

Every group is verified as it lands: length against the journal, content hash against the id the record names. A
group that fails is a miss for the whole entry, as it is today, and the request prefills. A device that is gone,
full, or slower than the others does not hold a restore hostage: a request that does not arrive in time is a miss
like any other.

## Writing

Writes keep the one-writer-thread model per device: each device has its own queue and its own thread, and a pass
hands its groups to both. The permit is per replica, not per device, because what it bounds is RAM, and the bytes
are the same whoever writes them. A snapshot's record waits for the groups it names to land, as today: the
journal record is what makes a group real, and a record that names a group nobody wrote is a restore that fails.

## The budget and reclaim

`--cache-tier-disk-mib` remains a per-replica budget, summed over its own directories. Reclaim is punch-first and stays
that way: a device over its share gives its dead groups back before anything is evicted, and an eviction is
followed by a punch, as the eviction fix already does. A peer's directories are never punched, never indexed into
the refcounts, and never evicted from.

## What can go wrong, and how each fails safe

- **A device disappears mid-restore.** Its groups fail to read; the entry is a miss and the request prefills. The
  other device's groups are already read and are dropped with it.
- **A record names a group the wrong device answers for.** The hash check refuses it, as a damaged group is
  refused today.
- **One device is slower.** The restore waits for all of its groups or misses; there is no partial install.
- **A peer punches between the index and the read.** Same as a local punch: the read fails its hash or its length,
  the entry is a miss, the request prefills.
- **A replica is down.** Its directories are ordinary files on the other replica's devices: read-only, indexed on
  a miss, and stale records are still whole records.
