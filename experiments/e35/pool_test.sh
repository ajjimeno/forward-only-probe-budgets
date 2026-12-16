#!/bin/bash
# E35 gate: does fitting the tracked subspace to ALL sequences of a refresh step (pooled Gram)
# beat the last-sequence refit used so far?  29-step runs on the reset checkpoint, directly
# comparable to the E29/E33 rows for the same seed.  Seed 0 at both probe steps decided the
# configuration (pooled wins at 0.01, ties at 0.1); seeds 1 and 2 at 0.01 give the spread.
# Restart-safe: a run with heldout.json is skipped.     bash experiments/e35/pool_test.sh
cd "$(dirname "$0")/../.." || exit 1
PY=${PYTHON:-python}
run() {  # sigma seed
  local d=experiments/e35/pool_test_sigma$1
  [ "$2" != 0 ] && d=${d}_s$2
  [ -f $d/heldout.json ] && { echo "done: $d"; return; }
  mkdir -p $d
  echo "$(date '+%F %T') start $d"
  $PY src/e19_budget_train.py --out $d --heldout assets/bundle/eval_h125.json --reset --seed $2 \
      --vscale --pool-refresh --sigma $1 --budget-tokens 1000000 >> $d/run.log 2>&1
  echo "$(date '+%F %T') exit $? $d"
}
run 0.1 0; run 0.01 0; run 0.01 1; run 0.01 2
echo "POOL TEST DONE"
