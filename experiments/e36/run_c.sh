#!/bin/bash
# E36c -- 29-step comparison from the reset construction on the SQL fine-tune (SmolLM2-1.7B):
# top two down_proj zeroed, then backprop / tracked r=32 / Gaussian at matched count / full cycle.
# Steps are 8192 tokens (about 110 SQL records, ~3,000 credited positions, like an ARC step).
# Restart-safe: an arm with heldout.json is skipped; interrupted arms resume.
#     nohup bash experiments/e36/run_c.sh > experiments/e36/run_c.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=${PYTHON:-python}
CK=data/ckpt/e36_smollm2_sql/merged
OUT=experiments/e36/c
STEP=8192; BUDGET=$((30 * STEP))   # 29 completed steps, as in E35: the loop stops at the first record past the budget, so the 30th never closes
# E35 gate (2026-11-27): tracked arm uses the pooled refit at probe step 0.01 (experiments/e35/README.md);
# Gaussian stays at step 0.1, its better step in E33 (and 0.01 is checked by the E35 extra arm).
K=284                     # (D + 7 r) / 8 at D = 2048, r = 32, refresh 8: the tracked decoder's amortised count
COMMON="--ckpt $CK --records-jsonl ${PB_DATA_DIR:-data}/data/e36_train.jsonl --heldout-jsonl ${PB_DATA_DIR:-data}/data/e36_heldout.jsonl \
  --reset --blocks 2 --max-length 320 --step-tokens $STEP --budget-tokens $BUDGET --resume --resume-every 5 --chunk 64 --chunk-pos 2048"
# --chunk 64: the SQL sequences are ~74 tokens, so 64 probe directions fit in one pass (16 is tuned for 1,000-token ARC sequences);
# --chunk-pos 2048 caps chunk x credited positions, since a 64-probe chunk on a long SQL answer ran out of GPU memory (gaussian_s0, 2026-11-28)
if pgrep -f "e35_longrun|e36a_sql|e36b_sql" > /dev/null; then echo "another GPU job is running; refusing"; exit 2; fi
mkdir -p $OUT
run() {  # name seed args...
  local name=$1 seed=$2; shift 2
  local d=$OUT/${name}_s$seed
  [ -f $d/heldout.json ] && { echo "done: $d"; return; }
  mkdir -p $d
  echo "$(date '+%F %T') start/resume $d"
  $PY src/e19_budget_train.py --out $d --seed $seed $COMMON "$@" >> $d/run.log 2>&1
  local rc=$?; echo "$(date '+%F %T') exit $rc $d"
}
for seed in 0 1 2; do
  run backprop $seed --backprop
  run tracked  $seed --vscale --pool-refresh --pool-eigh-once --sigma 0.01 --compile
  run gaussian $seed --gaussian $K --sigma 0.1 --compile
done
run fullcycle 0 --r 2048 --sigma 0.1 --compile
echo "E36c ALL DONE"
