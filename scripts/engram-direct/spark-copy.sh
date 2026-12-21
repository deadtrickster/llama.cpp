#!/usr/bin/env bash
# Copies the engram shard to the Spark, reading O_DIRECT so production's page cache is not touched.
set -euo pipefail
src=/data/models/DeepSeek-V4.1-Flash-1214/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00008-of-00009.gguf
key=$HOME/.config/letibot/keys/spark1
date -Is
dd if="$src" iflag=direct bs=16M status=progress |
    ssh -c aes128-gcm@openssh.com -o IdentitiesOnly=yes -o UserKnownHostsFile="$HOME/.config/letibot/known_hosts" -i "$key" dead@192.168.1.168 \
        'nice -n 10 dd of=$HOME/engram/ds41-q4-00008.gguf bs=16M iflag=fullblock conv=fsync status=none'
date -Is
