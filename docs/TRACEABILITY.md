# Traceability: article claim -> implementation -> test -> verification state

Pages refer to the article PDF. "Verified" means checked by code in this repository against the public Kaggle file or the arithmetic of the published numbers.

| Article section / page | Method or claim | Implementation | Original vs here | Test | State |
|---|---|---|---|---|---|
| Dataset, pp. 65-66 | 10,000 synthetic claims, about 20 fields, about 8% fraud | `data.load_claims` | file has 10,000 x 20, 829 fraud (8.29%) | `test_core.DataTests` | Verified |
| Fig. 13 | mean claim amount $990.93 fraud vs $535.01 | `reports` / data audit | reproduced exactly from file | audit script output in docs/VERIFICATION.md | Verified |
| Fig. 14 | status counts 404/272/153 (sum 829) | data audit | reproduced exactly | same | Verified |
| Figs. 11-12 | insurance 804, specialty 799 | data audit | explained: 25 and 30 fraud claims have missing insurance / specialty | same | Verified |
| Methods A-D, pp. 61-62 | SMOTE then split | `models.build`, `train.run` | split first; weights or SMOTENC only inside training folds | `LeakageTests` | Changed (leakage fix) |
| Methods E-F, p. 63 | feature selection, 5 classifiers | `models.py` | optional train-fold RF selector; all five models matched on one split | `test_all_five_models...` | Implemented, thresholds not published |
| Fig. 6, p. 67 | RF confusion matrix [[1813,21],[61,105]] | `metrics.summarize` | arithmetic checked (acc 95.90, prec 83.33, rec 63.25) | `test_published_confusion_matrix_arithmetic` | Arithmetic verified; model result **not reproduced** |
| Figs. 7-8, pp. 68-69 | ROC-AUC 0.980, AP 0.812 | `metrics.py`, `train.py` | measured RF screening AUC 0.962, AP 0.675; retrospective 0.999 / 0.992 | integration tests | **Not reproduced**; features/split differ |
| Fig. 9, p. 70 | importance incl. Claim_ID, Provider_ID | `rf_importance.csv` | identifiers excluded; delay and amount dominate | - | Differs by design |
| Fig. 10, p. 70 | SHAP | `explain.py` | positive-class TreeSHAP, additivity error 4e-12 | `test_shap_additivity_recorded` | Verified |
| Methods H, Fig. 5, Figs. 11-14 | BI views | `bi_tables`, `dashboard.py` | counts, rates, denominators, min-size filter | `test_bi_denominators`, dashboard test | Implemented |
| Limitations, p. 73 | only RF evaluated | `train.py` | five models, paired tests | `test_mcnemar_and_holm` | Extended |
| Future work, p. 74 | provider-level and temporal evaluation | `data.split_indices` | provider and temporal splits | `LeakageTests` | Implemented |
