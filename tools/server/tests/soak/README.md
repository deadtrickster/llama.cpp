# agent soak - the pre-deploy gate for the darwin fork

Production's 2026-12-10 bugs were system-level: a suspended generation lost at shutdown, a spill that
retried an already-covered conversation every pass, a sliced restore that lost its cells to another seat's
decode, a re-sent reply refused its own spelling at a turn marker. Each one passed the unit suites and the
restore-equivalence gate, because each one needs *the whole system under agent traffic* to show up: several
conversations, a pool at its wall, a cache tier with a budget, a restart, a client that cancels and re-sends.

This directory is that gate. It drives a candidate `llama-server` with production-shaped agent traffic for a
few minutes on one GPU and fails on nine named invariants read from the server's own log.

**[VALIDATION.md](VALIDATION.md) is the gate's own proof**: a two-arm run against the live build (85c0ad10e)
that failed on the four bugs above, with the server's lines. Read it before trusting a green run.

## Run it

```sh
/build/tmp/soak/run.sh /path/to/bin/llama-server
```

`run.sh` is a thin wrapper around this directory's `run.sh`; it takes the binary as its first argument and
anything else as `soak.py` options. It

- holds `/build/tmp/card2.lock` for the whole run (the soak is the only GPU work it does),
- runs on `nice -n 19 taskset -c 24-31`, ports 19100-19199, its own cache dirs under `/build/tmp/soak/run-<id>`,
- kills every server it started inside the flock and then checks that nothing of this run is left on card 2,
- exits **0 only when every invariant held and every mechanism was reached**, 1 on any violation, 2 on a bad
  invocation, 3 if the card lock could not be taken, 4 if a server of the run survived, 5 if the invariants'
  own self-test failed (a gate whose checks no longer fire is a vacuous green).

The verdict is printed and written to `run-<id>/gate.log` (the whole run's log) and `run-<id>/report.json`
(violations with their evidence, and the coverage counts).

Two arms run by default - `--restore-install-slice-ms 0` and `5` - because the sliced install is what
serialises a restore against another seat's decode, and the flag is off in some deployments. A full gate is
13-16 minutes on card 2 (measured: 13m09s for both arms at `--minutes 2.5`), ~0.5-2 MiB of log per arm at
`-lv 3`, and about 6 GB of anon RSS.

```sh
# a single arm, while iterating (the arm that carries the sliced-restore race)
/build/tmp/soak/run.sh ./build/bin/llama-server --arms 5 --minutes 2

# a CPU build: fewer sessions, a smaller pool, a shorter arm (the soak prints the shape it resolved)
/build/tmp/soak/run.sh ./build-cpu/bin/llama-server --profile cpu

# the quickest full-gate pass a fix needs: one arm, 90 s of growth, ~4 minutes
/build/tmp/soak/run.sh ./build/bin/llama-server --profile quick

# compare a candidate against the build it replaces: temp-0 replies must be identical (INV8)
/build/tmp/soak/run.sh ./build/bin/llama-server --baseline-binary /build/tmp/rel39/deploy/llama-server

# a fix's own knob, straight through to the server, and then what moved against the last run
/build/tmp/soak/run.sh /build/tmp/rerender/deploy/llama-server --server-flag=--cache-respell-control
python3 compare.py /build/tmp/soak/run-<before> /build/tmp/soak/run-<after>
```

`compare.py <before-run-dir> <after-run-dir>` prints, per arm and per invariant, the count before and after
and the verdict (`MOVED to green`, `moved`, `unchanged`, `WORSE`), plus the coverage counts. A fix that
clears its own invariant and drags another up with it is not a fix, and that has to be one command.

## What it drives (traffic.py, soak.py)

Six sessions on one **stable system+tools leading block** - production's own template,
`/build/models/POCKET-Darwin-180B/chat_template.lab2x1.jinja`, with three tool definitions, so the block is
~1.2k tokens and every conversation shares it. Sessions then:

1. **first contact** - a task, then a tool call in the qwen3-coder XML shape (`<function=read>`,
   `<parameter=path>`, multi-line `<parameter=new_string>`), under the template's tool grammar;
2. **growth** - each turn appends a 500-900 token tool result, so the conversations climb to the pool's limit;
3. **long prose replies**, which the client re-sends byte for byte on the next turn;
4. **compaction** - history replaced by a summary written *into the leading block, after the stable part*,
   the way letibot's folds do it;
5. **cancel and immediate re-send** of a long prefill;
6. **pool pressure** - every session asks at once, half of them for a 480-token generation;
7. **SIGTERM and restart** over the same cache dir, sessions continuing;
8. more turns, a second compaction, the identity probe, then a final window of pressure and **SIGTERM with
   generations in flight**.

Every request carries `cache_prompt: true`, `temperature: 0`, `seed: 42` and a `prompt_cache_key` of its own
(the router's field; this server ignores it, the harness keys its sessions by it).

The model is `Qwen3.5-4B-MTP-Q4_K_M` (a text model, so a reply can be re-sent; a hybrid, so its state is a
recurrent state of 25.1 MiB at 1k tokens - production's 125.3 MiB a state at 1/5 scale). Flags are
production-like: `--cache-hold-tip --cache-respell --pool-restore-evict --prefill-fair --prefill-priority
--cache-state-dtype bf16`, `--cache-wt-tokens 0 --cache-write-at-reply-end on --cache-group-tokens 64
--checkpoint-grid 4096 --ctx-checkpoints 4 --cache-ckpt-tokens 512 --cache-spill-checkpoint-mib 256`, and a
**static** pool (`-c 12288 --pool-static --kv-unified --parallel 6`) so the wall is real and repeatable.

## The invariants (invariants.py)

| # | assertion | the production bug it encodes |
|---|---|---|
| 1 | no `cannot restore` / `failed to restore` / `state_read_meta: failed to find` | a sliced restore whose cells another seat's decode took between slices |
| 2 | at flush, no `the cache refused it`, and offloaded sequences saved == offloaded | a suspended generation whose state the tier refused at shutdown: the client's conversation is gone |
| 3 | after the restart every continuing session reuses >= 90% of its previous length (and more than the preamble) | a record that was never written, so the session comes back at the shared preamble |
| 4 | a turn that adds only a tail (<= 64 tokens) may not re-prefill the reply it re-sent; any other turn that re-prefills more than its tail must resume within 4k below the divergence | the respell take refused at an end-of-turn control token: the reply is prefilled again every turn |
| 5 | a compacted conversation resumes at the rung it shares, never from 0 | a fold whose record carried no state at the preamble band, so the next fold re-prefilled 25k tokens |
| 6 | no log template above 5/s across 10 s (the server's per-pass heartbeat excluded), and no runaway log | the covered-entry spill retried every pass: 1.8M lines at ~22/s |
| 7 | anon RSS bounded: under a cap, and no monotonic growth past the growth cap | a tier that holds states nothing releases |
| 8 | temp-0 replies identical, on a restored seat vs a cold one, and vs `--baseline-binary` | a restore that puts the wrong state under a prefix, or a candidate that changes the model's output |
| 9 | no `GGML_ASSERT`/abort/CUDA error, `/health` 200 for the whole life of a server, a clean exit on SIGTERM, and no request that never came back | the crash classes, the shutdown hang, a stranded client |

Each violation prints the log lines that show it (the server's own words) plus the client-side numbers
(`prompt_n`, `cache_n`, the previous turn's length). Nothing is inferred from a stack trace.

**Coverage** is part of the verdict: a green run must have reached a suspension, an eviction, a disk restore,
a checkpoint restore, a suspended generation *at* flush, a slice-installed restore (in the 5 ms arm), a fold
that resumed at its rung, and an identity probe that came back from a record. If a mechanism was never hit,
the soak says so and fails: a pass that tested nothing is not a pass. `--allow-coverage-gaps` downgrades that
to a report.

`selftest.py` proves the checks themselves: a dozen synthetic runs, each the smallest log plus the
client-side numbers that should trip one invariant, plus the control that must stay green. It runs in a
second, needs no GPU, and is the first thing to run after touching `invariants.py`.

```sh
cd tools/server/tests/soak && python3 selftest.py     # SELFTEST PASSED
```

## Reading a verdict

```
GATE FAILED: 3 violation(s): INV2, INV6, INV9
```

`report.json` holds each violation as `{inv, title, detail, evidence[]}`; `gate.log` has the same text plus
the run's own notes (server startups, the identity probe's numbers, the flush line of each lifetime). The
server logs are kept: `run-<id>/slice0/l0.log` and `l1.log` (one per lifetime, `-lv 3`).

## Tuning and extending

- `--minutes` bounds the growth phase; the phases after it run regardless, so the whole shape is always hit.
- `--sessions`, `--ctx`, `--cache-ram`, `--cache-disk`, `--grid`, `--ctx-checkpoints` size the pressure. The
  default is about 2x oversubscribed at the wall (6 sessions of ~5k tokens in a 12288-cell pool), which is
  what makes suspends, evictions and restores routine instead of lucky.
- A new invariant is a function `(run) -> list[Violation]` in `invariants.py` appended to `ALL`; a new
  mechanism to require is a row in `COVERAGE`.
- The traffic model is `traffic.py`: `Session.messages()` is what gets sent, so a new client behaviour is a
  function in `soak.py` that appends to a session's history and calls `self.turn(...)`.
- `--log-level 5` adds the debug reasons (`[respell] no: ...`) at about 25 MB/min; the default 3 keeps the
  whole gate under ~5 MB of log per arm and still carries every line the invariants read.

## What it does not cover (yet)

- MTP speculation: the model has an MTP head but the soak runs without `--spec-type draft-mtp`, so the draft
  half of a state, acceptance and the draft-alignment bugs are outside it.
- Media: no images, so the media cache paths and `--cache-reap-near-superseded`'s media trap are not hit.
- Multi-replica: one server, no `--cache-disk-peer`, so the peer refresh and the cross-replica record flow are
  not hit.
- Real production weights and depth: the state arithmetic is production-shaped, the absolute sizes are 1/5.
