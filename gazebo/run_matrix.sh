#!/usr/bin/env bash
# Run the full 2×4×5 matrix plus one wind gust case.
# Jobs are parallelised PARALLEL_JOBS at a time (default 4).
set -euo pipefail
cd "$(dirname "$0")"

CONFIGS=(nominal blend qp hocbf)
SCENARIOS=(2 3)
SEEDS=(0 1 2 3 4)
PARALLEL_JOBS=${PARALLEL_JOBS:-4}

RESULTS_DIR="$(pwd)/results"
mkdir -p "$RESULTS_DIR"

pids=()
running=0

wait_one() {
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
    running=$(( running - 1 ))
}

run_job() {
    local SCN=$1 CFG=$2 SEED=$3
    local T_END=20.0
    [ "$SCN" = "3" ] && T_END=15.0
    echo "START scenario=${SCN} config=${CFG} seed=${SEED} t_end=${T_END}"
    docker run --rm \
        -v "$RESULTS_DIR":/ws/results \
        -e CF_SCENARIO="$SCN" \
        -e CF_CONFIG="$CFG" \
        -e CF_SEED="$SEED" \
        -e CF_T_END="$T_END" \
        -e CF_RESULTS_DIR=/ws/results \
        cf_qsf:latest \
        gz sim -s -r --headless-rendering --seed "$SEED" /ws/worlds/cf_world.sdf \
        && echo "DONE scenario=${SCN} config=${CFG} seed=${SEED}" \
        || echo "FAIL scenario=${SCN} config=${CFG} seed=${SEED}"
}

for SCN in "${SCENARIOS[@]}"; do
    for CFG in "${CONFIGS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            if (( running >= PARALLEL_JOBS )); then
                wait_one
            fi
            run_job "$SCN" "$CFG" "$SEED" &
            pids+=($!)
            running=$(( running + 1 ))
        done
    done
done

# wind gust run: scenario 3, blend, seed 0 with WIND_GUST=1
if (( running >= PARALLEL_JOBS )); then wait_one; fi
echo "START scenario=3 config=blend seed=0 WIND"
docker run --rm \
    -v "$RESULTS_DIR":/ws/results \
    -e CF_SCENARIO=3 -e CF_CONFIG=blend -e CF_SEED=0 \
    -e CF_T_END=15.0 -e CF_RESULTS_DIR=/ws/results \
    -e CF_WIND_GUST=1 \
    cf_qsf:latest \
    gz sim -s -r --headless-rendering --seed 0 /ws/worlds/cf_world.sdf \
    && echo "DONE scenario=3 config=blend seed=0 WIND" \
    || echo "FAIL scenario=3 config=blend seed=0 WIND" &
pids+=($!)
running=$(( running + 1 ))

# wait for all remaining jobs
for pid in "${pids[@]}"; do
    wait "$pid"
done

echo "Full matrix complete."
