#!/usr/bin/env bash
# HOCBF gain sweep: k0 in {1,2,5,10,20} x k1 in {1,5}, Scenario II seed 0 only.
# Each job writes to its own subdir to avoid filename collisions.
set -euo pipefail
cd "$(dirname "$0")"

SWEEP_ROOT="$(pwd)/results_sweep"
mkdir -p "$SWEEP_ROOT"

K0_LIST=(1 2 5 10 20)
K1_LIST=(1 5)

pids=()

for K0 in "${K0_LIST[@]}"; do
    for K1 in "${K1_LIST[@]}"; do
        TAG="k0${K0}_k1${K1}"
        OUTDIR="${SWEEP_ROOT}/${TAG}"
        mkdir -p "$OUTDIR"
        echo "START hocbf sweep k0=${K0} k1=${K1}"
        docker run --rm \
            -v "$OUTDIR":/ws/results \
            -e CF_SCENARIO=2 -e CF_CONFIG=hocbf -e CF_SEED=0 \
            -e CF_T_END=20.0 -e CF_RESULTS_DIR=/ws/results \
            -e CF_K0="${K0}" -e CF_K1="${K1}" -e CF_KW=5 -e CF_P=1e4 \
            cf_qsf:latest \
            gz sim -s -r --headless-rendering --seed 0 /ws/worlds/cf_world.sdf \
            && echo "DONE k0=${K0} k1=${K1}" \
            || echo "FAIL k0=${K0} k1=${K1}" &
        pids+=($!)
    done
done

for pid in "${pids[@]}"; do wait "$pid"; done
echo "Sweep complete."
