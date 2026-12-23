#!/usr/bin/env bash
# Rolling-origin evaluation and Seq2Seq test refit (FINDINGS.md 6.11).
# Each end year Y keeps only years <= Y: the forecast origin is Y-2, the test targets are
# Y-1 (t+1) and Y (t+2), and every model is refitted on all samples known at the origin.
# Usage: bash scripts/run_rolling_origin.sh [python]
set -u
PY=${1:-python}
OUT=outputs/rolling
mkdir -p "$OUT"

# Option 1: best Seq2Seq, test years 2022-2024, test model retrained on train + validation years
$PY src/model_pooled.py --pool crop_state --target delta --lr 0.001 --test-refit --workers 2 \
    --output-dir outputs/fix_pooled_crop_state_delta_lr0.001_testrefit > outputs/fix_pooled_crop_state_delta_lr0.001_testrefit.log 2>&1 &

# Option 2: rolling origin, origins 2015-2022
for Y in 2017 2018 2019 2020 2021 2022 2023 2024; do
  $PY src/model_pooled.py --pool crop_state --target delta --lr 0.001 --test-refit --test-years 2 \
      --end-year $Y --workers 2 --output-dir $OUT/seq2seq_pooled_crop_state_delta_lr0.001/end$Y \
      > $OUT/seq2seq_end$Y.log 2>&1 &
done
for Y in 2017 2018 2019 2020 2021 2022 2023 2024; do
  $PY src/model_tabular.py --pool crop_state --climate none --test-years 2 --end-year $Y --workers 2 \
      --models zero trend ridge rf gbm xgb cbr cbrw --output-dir $OUT/hist_only/end$Y > $OUT/hist_only_end$Y.log 2>&1
  $PY src/model_tabular.py --pool crop_state --climate seasonal --test-years 2 --end-year $Y --workers 2 \
      --models zero ridge rf gbm xgb cbr cbrw --output-dir $OUT/hist_clim/end$Y > $OUT/hist_clim_end$Y.log 2>&1
done
wait
$PY scripts/rolling_origin.py --rolling-dir $OUT --out results/corrected/rolling_origin
echo "ALL DONE"
