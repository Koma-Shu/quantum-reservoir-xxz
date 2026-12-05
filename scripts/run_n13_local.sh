#!/usr/bin/env bash
# N = 13 runs of the exact reset-channel reservoir, meant for a local multi-core machine.
# Resumable: finished jobs are stored in results/n13/*_raw.jsonl and skipped on restart,
# so the script can simply be started again after an interruption.
#
#   bash scripts/run_n13_local.sh            # all stages
#   bash scripts/run_n13_local.sh main       # one stage (main | far)
set -euo pipefail
cd "$(dirname "$0")/.."

# one BLAS thread per worker; workers = performance cores (Apple silicon) or all cores
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$(uname)" == "Darwin" ]]; then
  WORKERS=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
else
  WORKERS=$(nproc)
fi
WORKERS=${QRC_WORKERS:-$WORKERS}
mkdir -p results/n13
R="python scripts/run_phase_a_full.py --n-sites 13 --exact --taus 1 --T 2000 --workers $WORKERS"
STAGE=${1:-all}
echo "workers=$WORKERS stage=$STAGE start=$(date)"

if [[ $STAGE == all || $STAGE == main ]]; then
  # inputs on the odd sites: the centre defect (site 6) sits between two input sites (5, 7),
  # as in the N = 11 main configuration; ~1 h per job on one core
  $R --seeds 5 --lams 0,0.3,1,2,10 --encoded-sites 1,3,5,7,9,11 --out results/n13/adjacent
fi
if [[ $STAGE == all || $STAGE == far ]]; then
  # inputs on the even sites except the centre: no input next to the defect; ~1 h per job
  $R --seeds 3 --lams 0,0.3,1,2,10 --encoded-sites 0,2,4,8,10,12 --out results/n13/far
fi
echo "finished $(date)"
