#!/usr/bin/env bash
# lu3-run-f.sh: the large-cache arm F against A, interleaved, in pp and decode mode; same rules as lu3-run.sh.
set -uo pipefail
W=$HOME/darwin-fork/engram-direct
reps=${ED_REPS:-2}
idle=$(curl -s -m 5 localhost:18091/metrics | awk '/^llamacpp:requests_processing/{print $2}')
if [[ $(systemctl --user is-active darwin-fork) == active && ${idle:-1} != 0 ]]; then
    echo "production busy (requests_processing=${idle:-?}), not stopping it" >&2
    exit 3
fi
systemctl --user stop darwin-fork
trap 'systemctl --user reset-failed darwin-fork; systemctl --user start darwin-fork' EXIT
for r in $(seq 1 "$reps"); do
    order="F A"
    ((r % 2 == 0)) && order="A F"
    for m in pp decode; do
        for a in $order; do
            "$W/lu3-arm.sh" "$a" "f$r" "$m"
        done
    done
done
