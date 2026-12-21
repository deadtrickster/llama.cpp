#!/usr/bin/env bash
# From lab2x1: copy the ik/strix-hc-res gfx1151 build from lab1x3 and stage it, with strix-hc-res.sh, on a Strix box.
# No GPU use, no restarts. strix-hc-res-stage.sh [box] (default lubuntu2, where q8.kld is).
# Binaries land in ~/darwin-fork/strix-hc-res/bin with an MD5SUMS file.
set -euo pipefail

BOX=${1:-lubuntu2}
SRC_HOST=dead@192.168.1.163
SRC_KEY=$HOME/.config/letibot/keys/lab1x3
SRC=strix-ports/ik/strix-hc-res/build-hip/bin
WORK=${WORK:-/build/tmp/strix-hc-res-work}
HERE=$(cd "$(dirname "$0")" && pwd)
KEY=$HOME/.config/letibot/keys/$BOX
SSH=(ssh -i "$KEY" -o UserKnownHostsFile="$HOME/.config/letibot/known_hosts" -o BatchMode=yes)
DEST=darwin-fork/strix-hc-res

mkdir -p "$WORK/bin"
rsync -aW -e "ssh -i $SRC_KEY -o BatchMode=yes" \
    "$SRC_HOST:$SRC/llama-server" "$SRC_HOST:$SRC/llama-perplexity" "$SRC_HOST:$SRC/test-backend-ops" \
    "$SRC_HOST:$SRC/lib*.so*" "$WORK/bin/"
(cd "$WORK/bin" && md5sum llama-server llama-perplexity test-backend-ops lib*.so*) >"$WORK/bin/MD5SUMS"
"${SSH[@]}" "$BOX" "mkdir -p $DEST/bin"
rsync -aW -e "${SSH[*]}" "$WORK/bin/" "$BOX:$DEST/bin/"
rsync -aW -e "${SSH[*]}" "$HERE/strix-hc-res.sh" "$BOX:$DEST/"
"${SSH[@]}" "$BOX" "cd $DEST/bin && md5sum -c --quiet MD5SUMS && echo staged \$(md5sum llama-server | cut -c1-8)"
