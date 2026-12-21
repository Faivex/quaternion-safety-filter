#!/usr/bin/env bash
# Run a single scenario/config/seed combination.
# Usage: ./run_one.sh <scenario> <config> <seed>
#   e.g. ./run_one.sh 2 blend 0
set -euo pipefail

SCENARIO=${1:-2}
CONFIG=${2:-blend}
SEED=${3:-0}
T_END=${4:-10.0}

RESULTS_DIR="$(cd "$(dirname "$0")" && pwd)/results"
mkdir -p "$RESULTS_DIR"

echo "=== scenario=${SCENARIO} config=${CONFIG} seed=${SEED} t_end=${T_END} ==="
docker run --rm \
    -v "$RESULTS_DIR":/ws/results \
    -e CF_SCENARIO="$SCENARIO" \
    -e CF_CONFIG="$CONFIG" \
    -e CF_SEED="$SEED" \
    -e CF_T_END="$T_END" \
    -e CF_RESULTS_DIR=/ws/results \
    cf_qsf:latest \
    gz sim -s -r --headless-rendering --seed "$SEED" /ws/worlds/cf_world.sdf
echo "Done. Output: $RESULTS_DIR/run_${SCENARIO}_${CONFIG}_${SEED}.json"
