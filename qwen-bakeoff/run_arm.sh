#!/usr/bin/env bash
# run_arm.sh TAG BASE_URL [EFFORT] [--no-agent] [--no-throughput]
#
# Runs the arm end to end: 20 graded prompts -> grade, 12 agent tasks -> grade, 4 throughput shapes.
# Writes results/<TAG>/ in the directory this script lives beside.
set -euo pipefail
cd "$(dirname "$0")"
TAG=$1
BASE=$2
EFFORT=${3:-}
shift 3 2>/dev/null || shift $#
DO_AGENT=1
DO_TH=1
for a in "$@"; do
	case $a in
	--no-agent) DO_AGENT=0 ;;
	--no-throughput) DO_TH=0 ;;
	esac
done
OUT=results/$TAG
mkdir -p "$OUT"
EFF=( )
[ -n "$EFFORT" ] && EFF=(--effort "$EFFORT")

echo "== $TAG quality (effort ${EFFORT:-template-default}) $(date +%H:%M:%S)"
python3 quality.py --base "$BASE" --out "$OUT/quality-$TAG.json" --tag "$TAG" "${EFF[@]}"
python3 grade_quality.py --results "$OUT/quality-$TAG.json" --out "$OUT/quality-$TAG.graded.json"

if [ "$DO_AGENT" = 1 ]; then
	echo "== $TAG agent $(date +%H:%M:%S)"
	python3 agent_run.py --base "$BASE" --out "$OUT/agent-$TAG.json" --tag "$TAG" "${EFF[@]}"
fi

if [ "$DO_TH" = 1 ]; then
	echo "== $TAG throughput $(date +%H:%M:%S)"
	python3 throughput.py --base "$BASE" --out "$OUT/throughput-$TAG.json" --reps "${REPS:-2}"
fi

echo "== $TAG summary $(date +%H:%M:%S)"
python3 summarize.py --dir "$OUT" --tag "$TAG" --json "$OUT/summary-$TAG.json" >&2
echo "ARM_DONE $TAG $(date +%H:%M:%S)"
