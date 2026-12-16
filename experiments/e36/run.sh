#!/bin/bash
# E36 driver: second favourable regime (SmolLM2-1.7B on text-to-SQL). Restart-safe: a stage
# whose output exists is skipped; the fine-tune resumes from its saved state.
#     nohup bash experiments/e36/run.sh > experiments/e36/run.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=${PYTHON:-python}
CK=data/ckpt/e36_smollm2_sql
OUT=experiments/e36
mkdir -p $OUT
if pgrep -f "e19_budget_train|e35_longrun" > /dev/null; then
  echo "another GPU job is running (E35); refusing to start"; exit 2
fi
echo "=== $(date '+%F %T') stage 1: fine-tune"
if [ -f $OUT/finetune_eval.json ]; then echo "done"; else
  $PY src/e36a_sql_finetune.py --ckpt $CK --out $OUT >> $OUT/finetune.log 2>&1
  echo "=== $(date '+%F %T') fine-tune exit $?"
fi
echo "=== $(date '+%F %T') stage 2: budget"
if [ -f $OUT/e36b_budget.jsonl ] && [ "$(wc -l < $OUT/e36b_budget.jsonl)" -ge 12 ]; then echo "done"; else
  rm -f $OUT/e36b_budget.jsonl
  $PY src/e36b_sql_budget.py --finetuned $CK/merged --out $OUT/e36b_budget.jsonl >> $OUT/budget.log 2>&1
  echo "=== $(date '+%F %T') budget exit $?"
fi
echo "=== $(date '+%F %T') E36 stages 1-2 done; stage 3 (training comparison) is run separately"
