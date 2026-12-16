# Model card: claims fraud risk scorers (research use only)

- **Intended use:** research and teaching on explainable, leakage-aware claims risk scoring; ranking synthetic claims for hypothetical human review.
- **Out of scope:** real claims decisions, automatic denial, sanction or accusation, clinical use, any use on real PHI without privacy/legal/fairness review.
- **Models:** logistic regression, decision tree, random forest, RBF SVM, XGBoost; sklearn/xgboost versions in `requirements-lock.txt`. Hyperparameters: small explicit grids (`claims_xai/train.py: grids`), chosen by 5-fold training CV on average precision.
- **Data:** public Kaggle synthetic file (CC0), 10,000 claims, 8.29% fraud, SHA-256 in the manifest. Synthetic: relationships are those of the generator, not of real billing.
- **Features:** screening (claim-time) and retrospective (adds post-adjudication fields) sets, listed in `metrics.json`. Identifiers are never features.
- **Performance (screening, stratified holdout, 2,000 claims / 166 fraud):** XGBoost ROC-AUC 0.968, AP 0.778, precision 0.660, recall 0.645 at the training-selected cutoff. Full tables, intervals and other protocols: `reports/RESULTS.md`.
- **Calibration:** XGBoost and SVM near-calibrated (ECE about 0.01); LR and DT over-predict risk (ECE 0.12-0.14) under balanced class weights. Recalibrate on separate data before using probabilities.
- **Explanations:** RF TreeSHAP for the positive class, additivity verified. Not causal.
- **Known risks:** retrospective features leak the label in this file; state/age may proxy sensitive attributes (not audited); one holdout split, one seed; intervals do not capture split-to-split variance.
- **Artifacts:** fitted pipelines are local pickles (`runs/`, git-ignored); only load files you created.
