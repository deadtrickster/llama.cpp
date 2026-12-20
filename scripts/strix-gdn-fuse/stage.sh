#!/usr/bin/env bash
# [gdn-inproj-conv] Run on lab2x1: copy the ik/strix-gdn-fuse gfx1151 build from lab1x3 and run.sh to
# <box>:~/darwin-fork/strix-gdn-fuse. Copies files only; no GPU, no service.
#   stage.sh [box] (default lubuntu3)
set -euo pipefail

HOST=${1:-lubuntu3}
SRC=${SRC:-/build/tmp/strix-gdn-fuse}
BUILD_HOST=${BUILD_HOST:-dead@192.168.1.163}
BUILD_DIR=${BUILD_DIR:-strix-ports/ik/strix-gdn-fuse/build-hip/bin}
STAGE=${STAGE:-/build/tmp/strix-gdn-fuse-stage}
DST=darwin-fork/strix-gdn-fuse
KEYS=$HOME/.config/letibot/keys
SSH_OPTS="-o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.config/letibot/known_hosts"

mkdir -p "$STAGE"
# shellcheck disable=SC2086 # SSH_OPTS is a word list on purpose
rsync -W -a -e "ssh $SSH_OPTS -i $KEYS/lab1x3" \
    "$BUILD_HOST:$BUILD_DIR/"{llama-server,llama-perplexity,test-backend-ops,'*.so*'} "$STAGE/"
git -C "$SRC" rev-parse --short HEAD >"$STAGE/COMMIT"
(cd "$STAGE" && md5sum llama-server llama-perplexity test-backend-ops ./*.so* >MD5SUMS)

# shellcheck disable=SC2086
ssh $SSH_OPTS -i "$KEYS/$HOST" "dead@$HOST" "mkdir -p ~/$DST/bin ~/$DST/results"
# shellcheck disable=SC2086
rsync -W -a -e "ssh $SSH_OPTS -i $KEYS/$HOST" "$STAGE/" "dead@$HOST:$DST/bin/"
# shellcheck disable=SC2086
rsync -W -a -e "ssh $SSH_OPTS -i $KEYS/$HOST" "$SRC/scripts/strix-gdn-fuse/run.sh" "dead@$HOST:$DST/"
# shellcheck disable=SC2086
ssh $SSH_OPTS -i "$KEYS/$HOST" "dead@$HOST" \
    "cd ~/$DST/bin && md5sum -c --quiet MD5SUMS && echo staged \$(cat COMMIT) \$(md5sum llama-server | cut -c1-8)"
