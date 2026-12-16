#!/bin/sh
# Reproduces every reported experiment. Requires data/healthcare_fraud_detection.csv.
PY=${PY:-python}
CSV=${CSV:-data/healthcare_fraud_detection.csv}
M="--models lr dt rf svm xgb --seed 42 --kind kaggle_synthetic --csv $CSV"
set -e
$PY -m claims_xai train $M --out runs/screening --stage screening --balance weighted
$PY -m claims_xai train $M --out runs/screening_smotenc --stage screening --balance smotenc
$PY -m claims_xai train $M --out runs/retrospective --stage retrospective --balance smotenc
$PY -m claims_xai train $M --out runs/provider_holdout --stage screening --split provider --balance weighted
$PY -m claims_xai train $M --out runs/temporal --stage screening --split temporal --balance weighted
$PY -m claims_xai explain --csv $CSV --run runs/screening --max-rows 200
echo ALL_DONE
