# Bringing a DGX Spark into the DeepSeek shard pool

Proposal. Nothing here is installed. lab2x1 steps change production and need the operator's window.

## What must match on every box

A record restores on another box only when the model key matches. Under `--cache-tier-model-key portable` the key is:
the model description, n_embd/n_layer/n_vocab/n_params, `-ctk`/`-ctv`, kv-unified, `--spec-draft-n-max`/`-n-min`,
`--spec-type`, the drafter's description, `--alias` (the name prefix), and the content of every GGUF: the split
shards, the `--ple`/`--shard` files and the `-md` drafter. `-c`, `--parallel`, `-ts`, `-ot`, `-ngl`, the GPU arch and
the CPU arch are not in it, and the state format does not depend on them.

Not in the key, and a mismatch fails the restore (the turn prefills, nothing is corrupted):
- `-fa` (V layout). Keep `-fa on` everywhere.
- the DSV4 state format version, i.e. the fork commit. Build every box from the same commit.

Same GGUF bytes means the same quant. A Spark that runs a smaller quant to fit 128 GB is another model and shares
nothing.

## Spark (aarch64, GB10 sm_121)

1. Source: `ik/ds-shard` (or whatever release branch carries it), same commit as lab2x1's binary.
2. Build:
   ```
   cmake -S . -B build-spark -DGGML_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real \
     -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
   cmake --build build-spark -j --target llama-server
   ```
3. Model: copy `/data/models/DeepSeek-V4.1-Flash-1214/UD-Q2_K_XL/*`, the Q4_K_XL `-00008-of-00009` shard used as
   `--ple`, `dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` and `mmproj-F16.gguf`. Check with `sha256sum` against
   lab2x1, or start both servers once and compare the `[shard] model content id:` log lines.
4. Launch (placement flags are the Spark's own; the key flags copy lab2x1's):
   ```
   llama-server -m .../DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf --alias deepseek-v4.1-flash \
     --ple .../DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00008-of-00009.gguf --mmproj .../mmproj-F16.gguf \
     -md .../dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 3 \
     -fa on --host 0.0.0.0 --port 8090 -c <fits> --parallel <fits> --jinja --metrics \
     --slot-save-path /data/kvcache/deepseek41 --cache-tier-model-key portable --cache-tier-peer-whole \
     --cache-tier-serve SPARK_LINK:18199 --cache-tier-serve-ingest \
     --cache-tier-peer-url http://192.168.1.79:18199 --cache-tier-peer-url http://OTHER_SPARK_LINK:18199 \
     --cache-tier-peer-forward --cache-tier-peer-fallback --cache-tier-peer-ckpt-lcp --cache-tier-wire-zstd
   ```
5. Check: the log has `model key deepseek_v4.1_flash-<hex> (portable)` with the same hex as lab2x1, and
   `peer http://192.168.1.79:18199 serves 1 directory`.

## lab2x1 (operator window)

1. Build `ik/ds-shard` for `89;120` at the Spark's commit; deploy beside deploy-13, keep deploy-13.
2. Add to the `:8090` launcher: `--cache-tier-model-key portable --cache-tier-peer-whole --cache-tier-serve 192.168.1.79:18199
   --cache-tier-serve-ingest --cache-tier-peer-url http://SPARK1_LINK:18199 [--cache-tier-peer-url http://SPARK2_LINK:18199]
   --cache-tier-peer-forward --cache-tier-peer-fallback --cache-tier-peer-ckpt-lcp --cache-tier-wire-zstd`.
3. After restart: the portable key is new, so the disk tier starts cold for the Sparks. lab2x1 still reads its own
   path-keyed records (the path key is read as an alias while `-c`/`--parallel`/the file stamps are unchanged).
   Count `failed to restore` vs restored as after every deploy.

## Router (lab2x1)

1. Append `router-deepseek.toml` with the real Spark addresses, listen port 8085.
2. Restart llama-router; `/router/status` shows the `deepseek` pool under `shard`.
3. Smoke: one conversation through :8085, a second turn with the owner stopped - it must restore off-owner
   (`route` `off-owner` in the request log, `restored ... from http://` on the box that served it).
4. Point clients at :8085 only after that; :8090 stays reachable directly.

## Smoke test across arches (Monday, before clients move)

Same request to lab2x1 and to a Spark with `temperature 0, n_probs 5`: write on one, restore on the other via
`X-Cache-Owner`, compare `cache_n` (must equal the record depth) and the first token's top-5. Text may diverge
after some tokens: sm_120 and sm_121 kernels round differently, as two loads of one build already do under
concurrency. A `state ... mismatch` line on the reader is a key or format bug - stop there.
