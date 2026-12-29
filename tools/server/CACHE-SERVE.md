# Serving the disk tier from a process that has no model: `llama-cache-serve`

Two darwin boxes read each other's disk tier over Thunderbolt (`--cache-tier-serve`,
`--cache-tier-peer-url`, [CACHE-PEERS.md](CACHE-PEERS.md)). The serve endpoint lived inside llama-server, so
the 60-100 s a box spends restarting was 60-100 s in which its peer could read nothing of it: a conversation
that moved there re-prefilled in full (53k tokens at 16:04).

`llama-cache-serve` is a second binary, no model loaded, that serves **the same directories, the same routes and
the same bytes** on the **same addresses**. llama-server goes on being the only writer of the directory. A peer
cannot tell which of the two answered, and while the model server is down the sidecar answers alone.

## What it serves

`/cache/v1/dirs`, `/list/N`, `/stat/N/name`, `/file/N/name?off=&len=`: the routes and the byte ranges the
in-process endpoint has, byte for byte (`test-cache-serve-uring` compares the two on every route). Nothing is opened for writing:

- **Only whole records.** A record is written to `<name>.tmp`, fsynced and renamed; a name the sidecar lists is
  one that ends as a record or a pack, and a `.tmp` of a record still being written matches nothing - not the
  listing, not the stat, not the file route.
- **Never a punched group.** A group the owner's disk budget punched is a hole, not the zero page: a range that
  crosses one is refused with `410` (SEEK_HOLE, one syscall) instead of being answered with zeros a reader would
  have to hash to find out about.
- **A record reaped mid-read is a miss.** Every response is tied to the inode it was opened on. The name stops
  naming it (reaped, superseded, replaced) and the body ends short there; a short body is a miss on the reader,
  never a range stitched out of two files. A range past the end of a file is `416`, as it always was.
- **`POST /cache/v1/flush` is forwarded too.** The body is a delta response id; the model server writes the state
  that carries it and answers `{"state", "n_tokens"}` once the record landed (`disk`), or `writing`, `busy`, `none`.
- **The two write routes are not this process's.** `POST /cache/v1/ingest` and `/cache/v1/release` are streamed to
  llama-server when `--forward` names it (a bounded 16 MiB queue between the two, so a forwarded record of any
  size costs the same). With no server behind it (a restart, or no `--forward`) they answer `503` and the
  directory is untouched.

## How it serves: one io_uring loop and a ledger thread

`llama-cache-serve` runs three threads: main (flags, signals), **data** and **ledger**. It does not use httplib's
thread pool (`--legacy` still does, and so does a kernel that refuses io_uring).

The data thread is one io_uring loop for every listener and every connection:

- **accept** is multishot per listener. Connections come from a slab of `--max-conns` (default 512), each with a fixed
  4 KiB request buffer, a 1 KiB response buffer and a path buffer. Past the bound a connection is answered `503`
  (`at its --max-conns connections`) and closed, and the log says so.
- **a request** is parsed in place: request line, `Content-Length`, `Connection`, `X-Cache-Z`, `Expect`. Keep-alive
  connections idle out after `--idle-ms` (5000), a send or a partial request that makes no progress for 30 s ends
  the connection. Both are linked timeouts on the operation.
- **a range** takes buffers from a pool of `--buffers` (32) x `--chunk-kib` (1024). A range holds one buffer, and a
  second one while nobody waits, so the next chunk is read while the last one is sent. Reads are `O_DIRECT` into
  buffers registered with the ring (aligned blocks around the range, the edges cut off on send); a filesystem that
  refuses `O_DIRECT` gets buffered reads and `POSIX_FADV_DONTNEED`, as before. A range that finds no free buffer
  waits in a FIFO, so later ranges never starve it.
- **between chunks** the name is checked against the inode the response opened and the next chunk against
  `SEEK_HOLE`: a reaped record or a punched group ends the body short, as it always did.
- **the pending wait** is a 20 ms timer on the connection, not a parked thread.
- **zstd frames** (`--zstd`, builds with zstd) are compressed on the data thread, one 1 MiB frame at a time, and sent
  as HTTP chunks.
- **the write routes** are proxied on the loop: connect, send the head and the body as it arrives, one pool buffer at
  a time, read the model server's answer and return it. No queue and no thread per forward.
- **a listing** is built from `getdents64` into a pool buffer, and goes out chunked when it does not fit one.

Everything above is allocated by `start()`. The data thread allocates nothing per request once warm
(`test-cache-serve-uring` counts it). Metadata calls (`open`, `stat`, `lseek(SEEK_HOLE)`, `getdents64`) are
synchronous on the loop: dentry-cache lookups, not data.

`/cache/v1/serve-stats` prints the loop's counters: connections, refusals, buffer waits, pending waits, forwards,
the ledger thread's snapshot generation.

The ledger thread is the seat of the segment ledger's Raft member (`fleet/designs/segment-ledger.md`). Today it is
a stub. The seam is in `cache-serve-ledger.h`: the data thread pushes a read pin open and close around every
range it serves (and every `410`) into a fixed SPSC ring, never blocking; the ledger thread publishes its snapshot
through a triple buffer the data thread reads without a lock.

## The record that is still being written

A box stopping writes the conversations still on its seats: a few seconds in which the records it is writing are
not on disk yet, and in which a peer that moved a conversation to it used to find nothing and re-prefill the whole
conversation (53k tokens).

A record is written to `<name>.tmp` - the header first, which names the record, its tokens and the row groups it
will name, then the row data - and renamed onto `<name>` once it is whole. The `.tmp` is therefore the record's
own metadata and its marker at once, and it is there for every write, not only a shutdown flush.

The serve reads that as the record being on its way:

- `/cache/v1/list` names a record whose `.tmp` is there and whose name is not yet, with a size of 0, so a peer
  indexes it and asks for it.
- `/cache/v1/stat` and `/cache/v1/file` **wait** for such a name, up to 10 s (`--pending-wait-ms`), and answer the
  record when the rename lands. Past that, or with no `.tmp`, a read is a miss as before.

A `.tmp` older than a minute stops being a promise: a writer killed mid-write leaves one behind, and a peer must
not be held for it on every listing.

## A write that was killed

The box that owns the directory salvages the `.tmp` at its next start (`index_disk`, once the file has not been
touched for 10 s - a live write updates its mtime in every block). The header names the row groups the record
meant to name and every group is content-hashed, so the salvage reads them back, keeps the longest prefix of
consecutive groups that verify, and writes that as a record of its own under the name the shortened token list
gives it (atomic rename), discarding the torn tail. A hybrid model has no state between checkpoints: its salvage is
cut back to the deepest checkpoint whose named state verified, and that state travels as the state the record ends
in, so a restore of the salvaged record resumes there and prefills only the rest. A group that fails its hash ends
the prefix - nothing unverified is ever named, and the sidecar does not serve a record the owner would refuse.

The sidecar itself never writes the directory, so on a peer's read it only stops naming the torn record (the
minute-old `.tmp` rule) and answers a miss; the salvage belongs to the box that owns the directory.

A peer that indexes such a record is handed the packs the record names: the peer refresh looks at the journals
once more after indexing, because the row groups and checkpoint states a flushing server writes come before the
record and were snapshotted before it landed.

## Flags

| flag | meaning |
|---|---|
| `--dir DIR` | one of the server's own cache directories, **in the server's order**: `d0` is the first, and a record's directory index is part of the name a peer indexes. Repeatable. |
| `--listen HOST:PORT` | the address to serve on. Repeatable. |
| `--key KEY` | serve only this model key's records and packs. Repeatable; absent, every tier name is served (the reader opens only the key it reads). |
| `--forward URL` | the llama-server that owns the store, e.g. `http://127.0.0.1:18098`. Its two write routes are proxied there. |
| `--zstd` | answer the compressed fetch (`--cache-tier-wire-zstd`). |
| `--pending-wait-ms N` | how long a read of a record the writer said it is writing waits for it, in ms (default 10000; 0 turns off both the wait and the listing of pending records). |
| `--max-conns N` | connections held at once (default 512); past it a connection is answered `503` and closed. |
| `--buffers N`, `--chunk-kib N` | the range buffer pool (default 32 x 1024 KiB): all the file data in flight. |
| `--idle-ms N` | a keep-alive connection with no request for this long is closed (default 5000). |
| `--no-direct` | buffered reads with `POSIX_FADV_DONTNEED` instead of `O_DIRECT`. |
| `--send-zc` | ranges go out with `SENDMSG_ZC`: a NIC with scatter-gather reads the pool buffer itself, and the buffer returns to the pool on the kernel's notification. Off by default (loopback copies anyway). |
| `--splice` | ranges move page cache -> pool pipe -> socket inside the kernel's io_uring workers (up to 16 of them): no copy in this process. Pages still in a socket buffer when they are dropped stay cached, so it leaves page cache behind. Off by default. |
| `--async-send` | range sends run in the kernel's io_uring workers (up to 16) instead of on the data thread; reads stay `O_DIRECT`. Off by default. |
| `--legacy` | the httplib thread pool instead of the io_uring loop. |

The directories must be listed the way the server pools them: `--slot-save-path` first, then each
`--cache-tier-dir` in order, deduplicated. On darwin that is one directory (`$DARWIN_CACHE_DIR`), so `d0` is it.

## Ports and the launcher

The sidecar takes the addresses llama-server had; llama-server keeps a listener on loopback for the writes.

- sidecar: `--listen 10.99.13.1:18099 --listen 10.99.12.1:18099` (lu1's values; the launcher's two `--cache-serve`
  addresses on the other box), `--forward http://127.0.0.1:18098`.
- llama-server: `--cache-serve 127.0.0.1:18098 --cache-serve-ingest --cache-serve-advertise http://10.99.13.1:18099`.

The loopback port is 18098 and not 18100: 18100 belongs to the `cache-relay-*` units on these boxes. The wait on a
pending record is on by default in llama-server's own `--cache-tier-serve` endpoint too, so a box that has not
deployed the sidecar yet is not worse off.

`--cache-peer-url`, `--cache-peer-alt` and the router's `[pool.shard.peer_urls]` are **unchanged**: they name
`10.99.x.y:18099`, which is now the sidecar. `--cache-serve-advertise` is what keeps `X-Cache-Owner-Now` naming
the address a peer reaches (`:18099`) and not the loopback listener it can no longer see.

In `darwin-fork-server`, the `DARWIN_SHARD` block: replace

```
--cache-serve 10.99.13.1:18099 --cache-serve 10.99.12.1:18099
```

with

```
--cache-serve 127.0.0.1:18098 --cache-serve-advertise http://10.99.13.1:18099
```

and leave `--cache-serve-ingest`, `--cache-peer-forward`, `--cache-peer-fallback`, `--cache-peer-url`,
`--cache-peer-alt` and `--cache-wire-zstd` exactly as they are. (The launcher spells the flags `--cache-*`; the
aliases in `common/arg.cpp` map them to `--cache-tier-*`.) The same two addresses go to the sidecar's `--listen`,
and `--zstd` matches `--cache-wire-zstd`.

## Running it

`tools/server/deploy/llama-cache-serve.service` is the user unit: `Restart=always`, `MemoryMax=1G`, an address
that is not up yet is logged and retried, and it is `WantedBy=default.target` beside `darwin-fork.service`. Copy
the binary beside `llama-server` in the deploy directory. Nothing in it needs the model, the GPU or the GTT
budget.

While the model server restarts, reads keep working; a forwarded record gets `503` from the sidecar and the peer's
`--cache-tier-peer-fallback` makes that box the writer for the conversation, which is what it does when a forward
fails for any other reason.

`llama-server` may still be given `--cache-serve` on loopback without a sidecar: the two are independent, and the
advertise flag defaults to the first `--cache-serve` address as before.
