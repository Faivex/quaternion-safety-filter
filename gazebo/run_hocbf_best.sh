#!/usr/bin/env bash
# Run HOCBF with best sweep gains (k0=10, k1=1) over both scenarios x 5 seeds.
set -euo pipefail
cd "$(dirname "$0")"

BEST_DIR="$(pwd)/results_hocbf_best"
mkdir -p "$BEST_DIR"

SCENARIOS=(2 3)
SEEDS=(0 1 2 3 4)

pids=()

for SCN in "${SCENARIOS[@]}"; do
    local_T_END=20.0
    [ "$SCN" = "3" ] && local_T_END=15.0
    for SEED in "${SEEDS[@]}"; do
        echo "START hocbf_best scn=${SCN} seed=${SEED} t_end=${local_T_END}"
        docker run --rm \
            -v "$BEST_DIR":/ws/results \
            -e CF_SCENARIO="${SCN}" -e CF_CONFIG=hocbf -e CF_SEED="${SEED}" \
            -e CF_T_END="${local_T_END}" -e CF_RESULTS_DIR=/ws/results \
            -e CF_K0=10 -e CF_K1=1 -e CF_KW=5 -e CF_P=1e4 \
            cf_qsf:latest \
            gz sim -s -r --headless-rendering --seed "${SEED}" /ws/worlds/cf_world.sdf \
            && echo "DONE scn=${SCN} seed=${SEED}" \
            || echo "FAIL scn=${SCN} seed=${SEED}" &
        pids+=($!)
    done
done

for pid in "${pids[@]}"; do wait "$pid"; done
echo "Best-gains run complete."
