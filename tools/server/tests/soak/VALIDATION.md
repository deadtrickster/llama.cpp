# Validation on 85c0ad10e (the live build, 2026-12-10)

The gate's proof is that it fails. This is the run that produced the verdict below.

```
/build/tmp/soak/run.sh /build/tmp/preamble-rung/build-rel-sliced/bin/llama-server \
    --arms 0,5 --minutes 2.5 --sessions 6 --ctx 16384 --cache-disk 4096 --ctx-checkpoints 2 --grid 2048
```

`/build/tmp/preamble-rung/build-rel-sliced` is a CUDA Release build of exactly 85c0ad10e
(`common/build-info.cpp`: `LLAMA_COMMIT = "85c0ad10e"`), the fork's live commit. Card 2, production's own
chat template, the 4B MTP model, six agent sessions, two arms (`--restore-install-slice-ms 0` and `5`).

## Verdict

<!--RESULTS-->

## The four bugs the gate was asked to catch

<!--BUGS-->

## Costs of one gate run

<!--COSTS-->
