#!/usr/bin/env bash
# [qsa-sel] Run on lab2x1: copy the ik/strix-qsa-sel gfx1151 build from lab1x3 and run.sh to a Strix box
# (default lubuntu1:~/darwin-fork/strix-qsa-sel). Copies files only: no GPU, no service.
set -euo pipefail

BUILD_HOST=${BUILD_HOST:-dead@192.168.1.163}
BUILD_DIR=${BUILD_DIR:-strix-ports/ik/strix-qsa-sel}
HOST=${HOST:-lubuntu1}
DST=darwin-fork/strix-qsa-sel
SRC=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

ssh_box() {
    ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile="$HOME/.config/letibot/known_hosts" \
        -i "$HOME/.config/letibot/keys/$HOST" "dead@$HOST" "$@"
}

srcs=("$BUILD_HOST:$BUILD_DIR/SOURCE_REV" "$BUILD_HOST:$BUILD_DIR/build-hip/bin/*.so*")
for b in llama-server llama-perplexity test-backend-ops; do
    srcs+=("$BUILD_HOST:$BUILD_DIR/build-hip/bin/$b")
done
rsync -aW -e "ssh -o BatchMode=yes -i $HOME/.config/letibot/keys/lab1x3" "${srcs[@]}" "$TMP/"
ssh_box "mkdir -p ~/$DST/bin ~/$DST/results"
rsync -aW -e "ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.config/letibot/known_hosts -i $HOME/.config/letibot/keys/$HOST" \
    "$TMP"/* "dead@$HOST:$DST/bin/"
rsync -aW -e "ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.config/letibot/known_hosts -i $HOME/.config/letibot/keys/$HOST" \
    "$SRC/scripts/strix-qsa-sel/run.sh" "dead@$HOST:$DST/"
ssh_box "cd ~/$DST && (cd bin && md5sum llama-server llama-perplexity test-backend-ops *.so* > MD5SUMS) && cat bin/SOURCE_REV && ldd bin/llama-server | grep -E 'ggml|llama'"
