#!/usr/bin/env bash
# Show what each studied upstream changed since the commit pinned in docs/learned-from.tsv.
# Mirrors live under $LEARNED_FROM_DIR so the fork tree stays clean.
set -euo pipefail

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
table="$root/docs/learned-from.tsv"
mirrors=${LEARNED_FROM_DIR:-/build/tmp/upstreams}
patch=0
if [[ ${1:-} == -p ]]; then
    patch=1
    shift
fi
only=${1:-}

mkdir -p "$mirrors"
tail -n +2 "$table" | while IFS=$'\t' read -r name url pinned _ license _; do
    [[ -n $only && $name != "$only" ]] && continue
    dir="$mirrors/$name"
    if [[ -d $dir/.git ]]; then
        git -C "$dir" fetch --quiet origin
    else
        git clone --quiet "$url" "$dir"
    fi
    head=$(git -C "$dir" rev-parse origin/HEAD)
    n=$(git -C "$dir" rev-list --count "$pinned..$head")
    printf '== %s (%s) pinned %s, upstream %s, %s new commit(s)\n' "$name" "$license" "${pinned:0:12}" "${head:0:12}" "$n"
    [[ $n -eq 0 ]] && continue
    git -C "$dir" log --oneline --no-decorate "$pinned..$head"
    git -C "$dir" diff --stat "$pinned" "$head" | tail -n 1
    if [[ $patch -eq 1 ]]; then
        git -C "$dir" diff "$pinned" "$head"
    fi
done
