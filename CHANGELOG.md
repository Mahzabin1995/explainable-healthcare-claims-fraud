# Changelog

## 1.0.0 (unreleased)
Companion implementation of the 2026 AJTA article, built and verified against the public Kaggle file.

- Strict claim schema, exact-duplicate removal, invalid-value logging, source SHA-256 and run manifests.
- Stratified, provider-disjoint and temporal (strictly later) holdouts; forward-chaining CV for temporal runs.
- LR, DT, RF, SVM, XGBoost with fold-local imputation/scaling/encoding, class weights or SMOTENC.
- Selection on training out-of-fold AP; F1 cutoff from OOF scores; test rows never used for tuning.
- Claim-level and provider-cluster bootstrap intervals, paired bootstrap differences, exact McNemar with Holm adjustment.
- Calibration (reliability, ECE) and review-budget (top-k) metrics.
- RF TreeSHAP with probability-additivity check; Streamlit review dashboard.
- 33+ unit/integration tests; CI with coverage.
