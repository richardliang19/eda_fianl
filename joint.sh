#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export FPOPT_ABC="$PWD/third_party/cada0005/SA/engine/abc/abc"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
rel="$PWD/release/release"
out=$(mktemp -d "$PWD/runs/joint-XXXXXX")
echo "$out"
exec taskset -c "$cpu" python3 team/run.py -netlist "$rel/netlists/design2.v" -library "$rel/lib/lib1.json" -cost_function "$rel/cost_estimators/cost_estimator_4" -output "$out/best.v" -trace "$out/trace.json" -seed 0 -submit -time "${1:-180}"
