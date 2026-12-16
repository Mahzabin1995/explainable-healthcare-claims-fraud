# Explainable Healthcare Claims Fraud Analytics

A reproducible, leakage-aware research companion to *Explainable AI-Driven Business Intelligence for Detecting Fraud in Home Healthcare Claims* (2026). It brings together supervised risk scoring (LR, DT, RF, SVM, XGBoost), Random Forest TreeSHAP explanations and a local business-intelligence dashboard, and evaluates them on the public synthetic Kaggle claims file with explicit, auditable protocols.

> **Status.** This is a newly written companion implementation, **not the authors' original source code**. All results below are computed from the public Kaggle file by the scripts in this repository (`run_all.sh`, `scripts/make_report.py`). Published figures from the article are quoted as published and are **not** reproduced by this code. The data are synthetic: nothing here is evidence about real-world fraud, deployment performance or clinical safety.

## Research spotlight: Mahzabin Binte Rahman, Trine University

Mahzabin Binte Rahman is a coauthor of the published research integrating explainable artificial intelligence with business intelligence for healthcare insurance claims analysis. Her Trine University affiliation (Master of Science in Business Analytics, as stated in the article) and academic work place this project in the intersection of data-driven decision support, interpretable machine learning, and responsible healthcare analytics. This companion repository strengthens the study's practical reproducibility through transparent code, independently computed evidence, and documented evaluation protocols.

- [Google Scholar profile (supplied)](https://scholar.google.com/citations?user=2YdyhAoAAAAJ) · [GitHub](https://github.com/Mahzabin1995)
- The article establishes coauthorship, not individual task roles; see [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md). No contribution beyond coauthorship is claimed for any individual until it is confirmed by the authors.

## The study

Islam, N. M., Yasin, M., Rahman, R., & Rahman, M. B. (2026). Explainable AI-Driven Business Intelligence for Detecting Fraud in Home Healthcare Claims. *American Journal of Technology Advancement*, 3(7), 54-78.
DOI `10.31149/ajta.v3i7.4281` (printed on the [publisher page](https://semantjournals.org/index.php/AJTA/article/view/4281); at the time of checking, 16 Dec 2026, `doi.org` and Crossref returned 404 for it, so the link may not resolve yet). The article is CC BY 4.0; this repository's code licence is deliberately unassigned pending the owner's decision.

## Architecture

```mermaid
flowchart LR
  A[Kaggle claims CSV + SHA-256] --> B[Schema checks, dedup, audit]
  B --> C[Holdout: stratified / provider-disjoint / temporal]
  C --> D[Train only: fold-local impute, scale, encode, weights or SMOTENC]
  D --> E[LR, DT, RF, SVM, XGB: OOF AP selection and F1 cutoff]
  E --> F[Untouched natural-prevalence test set]
  F --> G[ROC, PR, calibration, review budget, CIs, paired tests]
  E --> H[RF TreeSHAP, additivity-checked]
  G --> I[BI tables and Streamlit dashboard]
  H --> I
  I --> J[Human review, never automatic denial]
```

## Dataset (verified 16 Dec 2026)

[Healthcare Fraud Detection Dataset](https://www.kaggle.com/datasets/nudratabbas/healthcare-fraud-detection-dataset) by Nudrat Abbas, licence **CC0: Public Domain**, one file `healthcare_fraud_detection.csv`, 10,000 rows x 20 columns, SHA-256 `5031a157327e6a64e3dbb5ebddc90f44d4e73fc529ceb2fa39bb65a05b593365`. 829 fraud rows (8.29%), no duplicate rows, unique `Claim_ID`, 300 providers, claim dates 2021-01-06 to 2025-01-26. 350 missing values each in `Insurance_Type`, `Provider_Specialty` and `Prior_Visits_12m`. Three columns (`Length_of_Stay`, `Visit_Type`, `Chronic_Condition_Flag`) are not used by the code. Full card: [docs/DATASET.md](docs/DATASET.md).

Counts in the article that I could check **do reproduce from this file**: fraud mean claim amount $990.93 vs $535.01 (Fig. 13); 829 fraud claims by status (Fig. 14: 404/272/153); and the odd subtotals of 804 (Fig. 11, insurance) and 799 (Fig. 12, specialty) are simply the fraud claims with a non-missing insurance type or specialty (829 - 25 and 829 - 30).

## Results: published vs newly measured

Published values are quoted from the article and **not reproduced**. Measured values are mine, from the runs listed, on one fixed 80:20 stratified split (seed 42, 2,000 test claims, 166 fraud). The article's exact split, features and hyperparameters are unavailable, and its Fig. 9 ranks identifiers (Claim_ID, Provider_ID) among top features, so the two columns are **not a like-for-like replication**.

| Quantity | Published (article, RF) | Measured, screening features, RF at 0.5 | Measured, retrospective features, RF at 0.5 |
|---|---|---|---|
| ROC-AUC | 0.980 | 0.962 (95% CI 0.952-0.971) | 0.999 (0.997-1.000) |
| Average precision | 0.812 | 0.675 (0.612-0.745) | 0.992 (0.982-0.998) |
| Accuracy | 95.90% (derived) | 93.45% | 99.30% |
| Precision | 83.33% (derived) | 59.7% | 96.3% |
| Recall | 63.25% (derived) | 65.1% | 95.2% |
| Specificity | 98.85% (derived) | 96.0% | 99.7% |
| Confusion matrix [[TN,FP],[FN,TP]] | [[1813,21],[61,105]] | [[1761,73],[58,108]] | [[1828,6],[8,158]] |

*Screening* uses only claim-time features (age, sex, diagnosis, procedure, claim amount, insurance, specialty, state, delay, prior visits, submission month/year). *Retrospective* adds post-adjudication fields (approved amount, claim status, provider monthly volume, claim/approved ratio) and is **not** a prospective screening setup; its near-perfect scores show how much those fields give away in this synthetic file (fraud rate is 2.2% when status is Approved vs about 23% otherwise).

### All five models, screening features (stratified, balanced class weights)

Selection by training out-of-fold average precision picked **XGBoost**. Held-out, with provider-cluster bootstrap 95% CI in brackets:

| Model | ROC-AUC | AP | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| LR | 0.957 [0.948, 0.966] | 0.677 | 0.561 | 0.669 | 0.610 | 0.101 |
| DT | 0.967 [0.959, 0.974] | 0.721 | 0.538 | 0.813 | 0.647 | 0.097 |
| RF | 0.962 [0.953, 0.969] | 0.675 | 0.524 | 0.801 | 0.633 | 0.046 |
| SVM | 0.949 [0.939, 0.957] | 0.594 | 0.471 | 0.819 | 0.598 | 0.049 |
| **XGB** | **0.968 [0.959, 0.975]** | **0.778** | 0.660 | 0.645 | 0.652 | 0.037 |

Precision/recall use the cutoff chosen on training out-of-fold F1, never the test set. Against XGBoost, paired exact McNemar (Holm-adjusted) gives p of 0.0026 (LR), 0.0012 (DT), 0.0001 (RF) and <0.0001 (SVM); the paired AP difference is positive with a provider-cluster interval excluding 0 for all four, while the AUC difference to DT is not distinguishable from 0. Review budget (XGB): reviewing the top 5% of claims (100) finds 84 frauds (precision 0.84, recall 0.51, lift 10x).

Other protocols (all in [reports/RESULTS.md](reports/RESULTS.md)): SMOTENC instead of weights, provider-disjoint holdout (no provider in both train and test, XGB AUC 0.966), and a strictly-later temporal holdout with forward-chaining CV (XGB AUC 0.969, AP 0.777). Conclusions did not change across them. Calibration varies a lot: XGB and SVM are well calibrated (ECE about 0.01), LR and DT are not (0.12-0.14).

### Explanations

`reports/figures/screening/` holds the RF impurity ranking and TreeSHAP bar, beeswarm and local waterfall (probability additivity error 4e-12). In this file the delay between service and claim dominates (mean 3.0 days for fraud vs 15.4 for legitimate claims), then claim amount (mean $991 vs $535). SHAP shows what the model uses, not causes, and a flag is not proof of fraud.

## Setup and reproduction

Python 3.11 or 3.12.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements-full.txt         # requirements-lock.txt has the exact versions used
python -m unittest discover -s tests -v

# real data (accept Kaggle's terms, then download healthcare_fraud_detection.csv into data/)
sh run_all.sh                                          # five experiments + SHAP, writes runs/
python scripts/make_report.py                          # writes reports/RESULTS.md from runs/
streamlit run dashboard.py --server.address 127.0.0.1
```

Smoke test without Kaggle data (artificial fixture, **never quote its scores**):

```bash
python -m claims_xai demo --out data/fixture.csv --rows 500
python -m claims_xai train --csv data/fixture.csv --kind generated_demo --out runs/fixture --quick --folds 3 --boot 20
```

CLI options: `--stage screening|retrospective`, `--split stratified|provider|temporal`, `--balance weighted|smotenc|none`, `--models lr dt rf svm xgb`, `--select`, `--seed`. A run directory is never overwritten.

## Method summary

Exact-duplicate removal; invalid values to missing and logged; identifiers never used as features. Holdout split first. Within training folds only: median/mode imputation, scaling, one-hot encoding, optional SMOTENC (resampling only inside training folds; held-out rows never resampled). Small explicit hyperparameter grids tuned by 5-fold CV (provider-grouped for the provider split, forward-chaining for the temporal split); model chosen by OOF average precision; F1 cutoff from OOF scores. Test metrics: ROC-AUC, AP, precision, recall, specificity, F1, balanced accuracy, Brier, ECE, confusion matrix, top-k review budget; claim-level and provider-cluster bootstrap intervals; paired bootstrap differences and exact McNemar with Holm correction. Details: [docs/MANUSCRIPT_MAP.md](docs/MANUSCRIPT_MAP.md), [docs/TRACEABILITY.md](docs/TRACEABILITY.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Verification status

See [docs/VERIFICATION.md](docs/VERIFICATION.md): 33 tests (0 failed, 0 skipped with full dependencies) and 94% line+branch coverage measured on Windows, Python 3.11.9; the five real-data experiments completed. CI results are recorded on the repository's Actions tab, not claimed here.

## Limitations

- Synthetic data; no external validity, deployment, cost-saving, regulatory or fairness claim is made. State and age are used as features and could proxy sensitive attributes; no subgroup audit was run.
- The article's results are not reproduced: original seed, split, hyperparameters and file hash are unavailable, and its feature list includes identifiers.
- Retrospective features are close to determining the label in this file; do not read that as prospective performance.
- Claim-level intervals assume independent claims (provider-cluster intervals are given beside them). Provider overlap between train and test is expected in the stratified split and is removed in the provider split.
- Paired p-values are not adjusted for having chosen the champion model on the same data family.
- Whether `Prior_Visits_12m` and provider volume are truly known at claim time is not documented by the dataset.

## Responsible use

Scores support prioritising human review. They must not trigger automatic claim denial, sanctions or accusations. Do not use real PHI with this code without privacy, legal and fairness review. See [SECURITY.md](SECURITY.md).

## Citation

Cite the original article (see [CITATION.cff](CITATION.cff)) and identify this repository separately as a later implementation.
