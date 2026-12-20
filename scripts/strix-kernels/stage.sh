#!/usr/bin/env bash
# [skinny] Run on lab2x1: copy the ik/strix-kernels HIP build (build-hip, gfx1151;gfx1201) and the morning script to
# lubuntu1:~/darwin-fork/strix-kernels. Copies files only; no GPU, no service.
set -euo pipefail

SRC=${SRC:-/build/tmp/strix-kernels}
HOST=${HOST:-lubuntu1}
DST=darwin-fork/strix-kernels

s() {
    ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile="$HOME/.config/letibot/known_hosts" \
        -i "$HOME/.config/letibot/keys/$HOST" "dead@$HOST" "$@"
}

s "mkdir -p ~/$DST/bin ~/$DST/results"
rsync -W -a -e "ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.config/letibot/known_hosts -i $HOME/.config/letibot/keys/$HOST" \
    "$SRC"/build-hip/bin/{llama-server,llama-perplexity,test-backend-ops,test-skinny-bits} "$SRC"/build-hip/bin/*.so* \
    "dead@$HOST:$DST/bin/"
rsync -W -a -e "ssh -o BatchMode=yes -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.config/letibot/known_hosts -i $HOME/.config/letibot/keys/$HOST" \
    "$SRC/scripts/strix-kernels/morning.sh" "dead@$HOST:$DST/"
s "cd ~/$DST && md5sum bin/* > bin/MD5SUMS && git_head=$(git -C "$SRC" rev-parse --short HEAD) && echo \"\$git_head\" > bin/COMMIT && ldd bin/llama-server | grep -E 'ggml|llama' "
