#!/bin/bash
# E35 -- 500-step comparison from the reset checkpoint: tracked subspace against Gaussian
# directions at the realised probe count, with a backpropagation reference.
# Restart-safe: every run resumes from its own state and finished runs are skipped, so after
# a reboot run this script again.      bash src/e35_longrun.sh
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}
OUT=experiments/e35
STEPS=500
COMMON="--heldout ${PB_CTX_DIR:-assets}/bundle/eval_h125.json --reset --epochs 18 --budget-tokens $((STEPS * 32768)) --eval-every 25 --resume --resume-every 5"
export TORCHINDUCTOR_CACHE_DIR=/dev/shm/inductor
run() {  # name seed args...
  local name=$1 seed=$2; shift 2
  local d=$OUT/${name}_s$seed
  [ -f "$d/heldout.json" ] && { echo "done: $d"; return; }
  mkdir -p "$d"
  echo "$(date '+%F %T') start/resume $d"
  $PY src/e19_budget_train.py --out "$d" --seed "$seed" $COMMON "$@" >> "$d/run.log" 2>&1
  local rc=$?; echo "$(date '+%F %T') exit $rc $d"
}
# Configuration from the gate (experiments/e35/pool_test_*): the pooled refit at probe step 0.01
# reached 0.1702 held-out after 29 steps (full cycle 0.1697, Gaussian 0.1762 at the same step,
# 0.1747 at step 0.1).  The tracked arm runs at its best step and the Gaussian arm at its best
# step; a Gaussian arm at 0.01 (seed 0) checks the step dependence over the long run.
for seed in 0 1 2; do
  run backprop "$seed" --backprop
  run tracked  "$seed" --vscale --pool-refresh --sigma 0.01 --compile
  run gaussian "$seed" --gaussian 169 --sigma 0.1 --compile
done
run gaussian_s0.01 0 --gaussian 169 --sigma 0.01 --compile
echo "E35 ALL DONE"
