# Validation on 85c0ad10e (the live build, 2026-12-10)

The gate's proof is that it fails. This is the run behind the numbers.

```
/build/tmp/soak/run.sh /build/tmp/preamble-rung/build-rel-sliced/bin/llama-server
```

which is, by its defaults, `--arms 0,5 --minutes 2.5 --sessions 6 --ctx 16384 --cache-disk 4096
--ctx-checkpoints 2 --grid 2048`. Run dir `/build/tmp/soak/run-20261210-165723`.

`/build/tmp/preamble-rung/build-rel-sliced` is a CUDA Release build of exactly 85c0ad10e
(`common/build-info.cpp`: `LLAMA_COMMIT = "85c0ad10e"`), the fork's live commit. Card 2, production's own chat
template, `Qwen3.5-4B-MTP-Q4_K_M`, six agent sessions, both arms (`--restore-install-slice-ms 0` and `5`).

**Verdict: `GATE FAILED: 31 violation(s): COVERAGE, INV1, INV2, INV3, INV4, INV6, INV9`. 13m01s, 181 turns,
1.0 MiB of server log, card 2 back to 4 MiB used.**

| | slice0 (install one-shot) | slice5 (install in 5 ms slices) |
|---|---|---|
| INV1 no restore failed | ok | **FIRED** 8 |
| INV2 the flush saved every sequence | **FIRED** 2 | ok |
| INV3 a restarted session came back whole | ok | **FIRED** 4 |
| INV4 a re-sent reply paid only its tail | ok | **FIRED** 11 |
| INV5 a fold resumed at its rung | ok | ok |
| INV6 no log template spins | **FIRED** 2 | ok |
| INV7 host RSS stayed bounded | ok | ok |
| INV8 temp-0 replies are identical | ok | ok |
| INV9 no crash / health / clean stop / no stranded client | **FIRED** 1 | ok |
| coverage | missing: the identity probe came back from a record | missing: a suspended generation at flush |

Every arm's own coverage numbers (suspensions, evictions, disk restores, checkpoint restores, folds at their
rung, slice-installed restores, the identity probe) are in `gate.log`.

## The four bugs the gate was asked to catch

### 1. The flush lost a suspended generation (INV2, slice0)

Production's line, and the tier that refused the state, from the final SIGTERM:

```
[INV2] the flush lost a suspended generation
    lifetime 1: 2 offloaded sequence(s) held a client's generation at shutdown and 0 were saved
    | srv flush_prompt: flush: 4 sequence(s) with tokens, 4 saved, 0 already cached, 2 offloaded (0 saved), cache now 23 entries / 172.6 MiB
    | srv flush_prompt: flush: suspended task 1193 holds 3710 tokens but the cache refused it (state over the cache size limit?)
    | srv flush_prompt: flush: suspended task 1194 holds 3638 tokens but the cache refused it (state over the cache size limit?)
    | srv  seq_offload: offloaded sequence 1 mid-flight (task 1193, 3710 tokens in, 141.1 MiB target + 0.0 MiB draft state, 0 draft cells)
    | srv  seq_offload: offloaded sequence 0 mid-flight (task 1194, 3638 tokens in, 138.9 MiB target + 0.0 MiB draft state, 0 draft cells)
```

141.1 MiB of target state plus the entry's checkpoints is over the 192 MiB tier this lifetime runs, so
`alloc()` refuses it and the client's turn dies with the process. Two of the two suspended generations were
lost. The coverage row says the mechanism *was* reached (`1 a suspended generation saved at flush` in the
other arm), so the failure is not a shape the soak failed to produce.

### 2. The covered-entry spill retried every pass (INV6, slice0)

```
[INV6] a log template spins: srv spill: - L2: # tokens of this conversation are already on disk, not writing the state again
    lifetime 1 printed the same line 65 times in 9.9s (6.5/s); threshold 5.0/s over 10.0s
    | srv spill:  - L2: 2466 tokens of this conversation are already on disk, not writing the state again
```

In the earlier two-arm run (run-20261210-164300) the same line reached **207 lines in 9.6 s (21.6/s)**, with
406 in the densest 10 s window (40.6/s) - production's own rate for this line was ~22/s, 1.8M lines. The
second firing in this arm is a different template, `slot create_check: erasing old context checkpoint`
(50 lines in 9.1 s, 5.5/s = 1.26 GiB/s of 25.1 MiB states thrown away), which is the same "redo the same
work every pass" class over the checkpoint trail.

### 3. A sliced restore lost its cells to another seat's decode (INV1, slice5)

```
[INV1] a restore failed: cannot restore
    24 line(s) in lifetime 0 say a restore failed
    | srv operator():  - L2: cannot restore 2676 tokens from 41 row groups: a group of rows did not install - the prompt will be processed in full
[INV1] a restore failed: state_read_meta: failed to find
    | state_read_meta: failed to find 64 available cells in kv cache
[INV1] a restore failed: failed to restore kv
    | state_seq_set_data_span: error restoring span state: failed to restore kv span
```

and the install that was running when it happened, from the same lifetime:

```
srv  install_repo:  - L2:   + installed in 22 slices of the loop: 98 ms of install work inside 995 ms, the other seats decoding between them
```

24 refusals in lifetime 0 and 8 in lifetime 1 of the 5 ms arm, and **zero** in the one-shot arm: the grant a
sliced restore is priced at is accounting-only, the free cells it needs are read physically at each span, and
the other seats' decode takes them between spans. This is the production signature the fork already knows
(`/build/tmp/sil3/STATE.md`), reached here by agent traffic rather than by a fixture.

### 4. A re-sent reply paid again for what it had already sent (INV4, slice5)

Eleven turns in the 5 ms arm re-prefilled 4.1k-13.3k tokens the client had already sent on its previous turn:

```
[INV4] a turn paid again for tokens it had already sent (session 2, turn 6)
    the client's next turn re-prefilled 4896 token(s) that its previous turn had already sent ... the cache could put only 1230 of the 6126 tokens the seat held last turn under it
    | srv unspill_meta:  - L2: restored 3 checkpoint states with the entry (6126 tokens); record depths:[n=1231, 46076 B] [n=4248] [n=6055]
```

and in the earlier run, the purest form of it - a **full re-prefill of a conversation the cache held 9729
tokens of**:

```
[INV4] a re-sent reply re-prefilled from 0
    | slot operator(): id 6 | task 2714 | full re-prefill: shared prefix 1080, cached 9729, pos_min 9729,
      pos_next 1080, has_new 1, n_swa 0, 3 checkpoint(s): [n=1231 pos 1230..1230] [n=9065] [n=9577]
```

That is 85c0ad10e's own fix showing its blind spot: the pinned rung sits at 1231 (the old preamble's end) and
every state the record carries is above it, so a fold whose new summary makes the shared band *shorter*
(1080) finds nothing at or below the band and re-prefills the whole conversation.

The sharp form of it is the **raw-spelling leg**: a client that sends the model's own ids once with a
sampled split, then re-renders the same bytes as text - the fork's own respell test at soak scale. It ends
the prompt with the reply *and its end marker*, which is what a record holds, so the take stops there:

```
rawspell: split at 36 of 787, 750 cached tokens past it; the re-render paid 789 it already held

[INV4] a re-sent reply was prefilled again (session 0, turn 4)
    the prompt added 17 token(s) to the one before it and the server prefilled 789 of the tokens it
    already had: the bytes are the model's own reply, re-rendered, and the take was refused - the fork's
    respell exists to absorb exactly this
    | prompt_n 806, new tail 17, reused 0 of 787
```

A 17-token tail cost the client all 787 tokens of the prompt it had just sent. (Run
`/build/tmp/soak/run-20261210-171441`: the same three-minute arm, which fired INV2, INV4, INV6 and INV9 on
its own - the four known bugs minus the sliced race, which needs the 5 ms arm.)

## Also found, not on the list

- **The shutdown does not complete** (INV9): SIGTERM, the flush runs and writes ~2 GiB, then the process is
  still there 90 s later and is killed (`exit -9`). Seen in three separate runs, on lifetime 1 (the one with
  requests in flight), never on a quiet server.
- **A client got a 500** in an earlier run: `failed to resume the suspended generation: no room in the KV
  cache` - a suspended generation the pool could not seat, surfaced as a server error rather than a wait.
- **A record's rung selection drops the middle** and keeps a state at 3 tokens:
  `record depths:[n=3] [n=1018] [n=11218]`, `re-pinned the deepest restored state (n_tokens = 3)`. The
  shallowest rung the reservation can find can be degenerate.

## What did not fire, and why that is the answer

- **INV5** (a fold of a folded conversation resumes at its rung): green in both arms, across two folds and a
  restart - 85c0ad10e's fix holds under this traffic. The INV4 "from 0" case above is where it does not.
- **INV7** (host RSS): bound with the cap at 8192 MiB; the anon curve plateaus (5.5 GiB at 170 s, 4.9 GiB at
  198 s in an earlier run) instead of climbing.
- **INV8** (temp-0 identity): the probe's three turns came back token-identical from a restored seat and from
  a cold one.

## Cost of one gate run

13m01s for both arms on card 2 (6 sessions, 181 turns, ~500k prompt tokens, ~30k generated), 1.0 MiB of
server log at `-lv 3`, ~6 GB of anon RSS at the peak, 4 GiB of disk in the cache dirs. The card is free
afterwards (`card 2 memory before 4 MiB, after 4 MiB`).
