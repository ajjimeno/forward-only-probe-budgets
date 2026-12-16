#!/bin/bash
# E33 overnight: training runs of 29 steps on the reset checkpoint (top two down_proj) with a
# per-token metric as the loss, against the cross-entropy surrogate, for each estimator.
# Sequential: one GPU job at a time (the machine reboots under CPU+GPU load). Resumable: an
# arm whose heldout.json exists is skipped.
cd "$(dirname "$0")/../.." || exit 1
PY=${PYTHON:-python}
HO=assets/bundle/eval_h125.json
OUT=experiments/e33
COMMON="--reset --heldout $HO --budget-tokens 1000000"
run() {  # name seed args...
  local name=$1 seed=$2; shift 2
  local d=$OUT/${name}_s${seed}
  if [ -f $d/heldout.json ]; then echo "skip $d"; return; fi
  echo "=== $(date '+%F %T') start $d"
  $PY src/e19_budget_train.py $COMMON --seed $seed --out $d "$@" > $d.log 2>&1
  echo "=== $(date '+%F %T') end   $d  rc=$?"
}
echo "=== $(date '+%F %T') E33b response sweep"
[ -f $OUT/e33b_response.jsonl ] || $PY src/e33b_zero_one_response.py --out $OUT/e33b_response.jsonl > $OUT/e33b.log 2>&1
for s in 0 1 2; do run backprop_ce        $s --backprop --loss ce;    done
for s in 0 1 2; do run backprop_hinge     $s --backprop --loss hinge; done
for s in 0 1 2; do run budgeted_ce_s0.01  $s --loss ce --sigma 0.01;  done
for s in 0 1 2; do run budgeted_hinge_s0.01 $s --loss hinge --sigma 0.01; done
for s in 0 1 2; do run budgeted_zero_one_s0.3 $s --loss zero_one --sigma 0.3; done
for s in 0 1 2; do run gaussian169_hinge_s0.01 $s --gaussian 169 --loss hinge --sigma 0.01; done
for s in 0 1 2; do run gaussian169_zero_one_s0.3 $s --gaussian 169 --loss zero_one --sigma 0.3; done
for s in 0 1 2; do run gaussian169_ce_s0.01 $s --gaussian 169 --loss ce --sigma 0.01; done
for s in 0 1 2; do run budgeted_zero_one_s1.0 $s --loss zero_one --sigma 1.0; done
run fullcycle_hinge_s0.01    0 --r 1024 --loss hinge --sigma 0.01
run fullcycle_zero_one_s0.3  0 --r 1024 --loss zero_one --sigma 0.3
echo "=== $(date '+%F %T') all arms done"
$PY src/e33_summary.py $OUT > $OUT/summary.txt
cat $OUT/summary.txt
