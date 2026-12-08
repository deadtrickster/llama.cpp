# Learned from

Engines we read and port ideas from. `learned-from.tsv` pins each one at the
commit we studied; when an upstream moves, review only the diff since the pin,
port what helps, then bump the pin.

    scripts/learned-from-diff.sh            # every upstream: new commits since the pin
    scripts/learned-from-diff.sh strata     # one upstream
    scripts/learned-from-diff.sh -p strata  # with the patch

Ported code keeps the upstream licence notice in the file it lands in:
MIT (sushi, strata, talus) needs the copyright line; Apache-2.0 (radiance)
needs the notice and a statement of changes.
