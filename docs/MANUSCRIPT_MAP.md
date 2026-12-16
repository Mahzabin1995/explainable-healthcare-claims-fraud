# Manuscript analysis and implementation mapping

**Citation:** Islam, N. M., Yasin, M., Rahman, R., & Rahman, M. B. (2026). Explainable AI-Driven Business Intelligence for Detecting Fraud in Home Healthcare Claims. *American Journal of Technology Advancement*, 3(7), 54–78. https://doi.org/10.31149/ajta.v3i7.4281. Article: https://semantjournals.org/index.php/AJTA/article/view/4281. The attached article is marked CC BY 4.0; this independent source-code package is not the publisher's original code.

## Research significance
Claim fraud triage must move beyond manual rules and opaque classifications. This work's useful synthesis is (i) structured financial/clinical/provider data, (ii) supervised risk estimation, (iii) feature-level transparency and (iv) operational business intelligence. A review team could use a score to prioritize limited audit capacity, inspect feature contributions, and compare rates across insurance and provider categories. Under the paper's synthetic scenario the reported discrimination motivates a more rigorous reproduction. Benefits are prospective, not measured healthcare cost savings or measured regulatory compliance. The paper proposes an integrated workflow, not a bespoke neural network; Random Forest is a tree ensemble.

## Published results (reference only)
| Published figure / metric | Value or interpretation |
|---|---|
| Fig. 6 confusion matrix, p. 67 | TN=1,813; FP=21; FN=61; TP=105; total 2,000 |
| Derived accuracy | 95.90% |
| Derived precision (positive class) | 83.33% |
| Derived recall/sensitivity | 63.25% |
| Derived specificity | 98.85% |
| Derived F1 | 71.92% |
| Fig. 7, ROC-AUC, p. 68 | 0.980 (author-reported, not independently reproduced) |
| Fig. 8, AP, p. 69 | 0.812 (author-reported; AP is not necessarily trapezoidal PR-AUC) |
| Fig. 9, impurity importance | delay .238; claim amount .176; approved amount .158; status .121; monthly provider volume .083; claim ID .061; submission date .049; age .043; provider ID .038; prior visits .033 |
| Fig. 10 SHAP, p. 70 | discussion emphasizes Claim_ID and Provider_ID; global/local analysis expanded in companion |
| Fig. 11 insurance counts | Medicare 205; Medicaid 202; Self-Pay 199; Private 198 (total 804) |
| Fig. 12 specialty counts | General Practice 182; Internal Medicine 175; Orthopedics 138; Neurology 106; Cardiology 100; Pulmonology 98 (sum 799) |
| Fig. 13 mean claim amounts | Fraudulent $990.93, legitimate $535.01; difference $455.92 |
| Fig. 14 claim status counts | Rejected 404, pending 272, approved 153 (total 829) |

Counts of 804, 799 and 829 differ across figures. **Resolved against the public file:** 829 is all fraud claims; 804 and 799 are the fraud claims with a non-missing `Insurance_Type` or `Provider_Specialty` (25 and 30 missing). All three sets of counts reproduce exactly. The PR discussion's precision near full recall also needs checking against the 8% prevalence; inspect original predictions for endpoints. The 61 false negatives mean 36.75% of the observed positives were not flagged at the paper's threshold. Report this alongside the strong discrimination metrics. The paper mentions five models, but its limitations on p. 73 indicate the study focused on RF; no comparable held-out metrics for all five are available. No statistical significance claims or paired model comparisons have been established.

## Conceptual architecture and corresponding code
```mermaid
flowchart TD
  A[Source CSV + provenance] --> B[Schema checks / duplicate control]
  B --> C[80:20 split OR disjoint provider holdout]
  C --> D[Training only: 5-fold CV]
  D --> E[Fold-local preprocessing / feature policy]
  E --> F[Weighted models or SMOTENC]
  F --> G[LR / DT / RF / SVM / XGB]
  G --> H[OOF AP selection + F1 cutoff]
  H --> I[Refit on training partition]
  C --> J[Untouched natural-prevalence test]
  I --> K[Held-out evaluation]
  J --> K
  K --> L[ROC / PR / confusion / bootstrap]
  I --> M[RF TreeSHAP: global and local]
  J --> M
  K --> N[BI segment counts / rates / review queue]
  M --> N
  N --> O[Human investigation / future validated feedback]
```
| Paper location | Companion evidence |
|---|---|
| Methods A–D, pp. 61–62, Figs. 3–4 | `data.py`, `models.py`; schema, dates, feature policies, imputation, scaling, encoding and class handling |
| Methods E–F, p. 63 | optional fold-local RF median importance selector; small explicit CV grid; benchmarks LR, DT, RF, SVM, optional XGBoost |
| Methods G, p. 63, Fig. 10 | `explain.py` positive-class TreeSHAP, beeswarm, bar, one waterfall, additivity verification |
| Methods H, pp. 63–65, Fig. 5 and Figs. 11–14 | `bi_tables` and `dashboard.py` segment counts, rates, claim amounts, time, provider, specialty, insurance and geography |
| Methods I, p. 64; Figs. 6–9 | `metrics.py` and `train.py`; held-out threshold and 0.5 metrics, plots, RF importance, intervals |
| Future Work p. 74 | provider-disjoint evaluation, stage-specific leakage controls, reproducibility, explicit risk notes |

## Why the implementation differs
1. **Leakage prevention.** The manuscript discusses SMOTE before splitting (pp. 61–62). Correct order: hold out raw claims first; repeat imputation/encoding and class balancing within each training fold. Default class weighting avoids fractional categories. Optional SMOTENC handles mixed inputs; this is deliberately not identical to unspecified original SMOTE.
2. **Timing.** Approved amount, status and provider volume may not be known when a new claim arrives. Default screening excludes them. Retrospective analysis includes them but must not be represented as prospective prediction. Exclude raw IDs in both tracks; report provider cross-over and use provider-disjoint sensitivity.
3. **Model selection.** Use training OOF average precision; maximize training OOF F1 for a cut-off. Five-fold CV, finite explicit hyperparameter grid, evaluation at both 0.5 and selected threshold. No model choice or cutoff optimized on holdout. Model-selection estimates may be optimistic, so independent held-out results matter.
4. **Feature selection.** Paper describes correlation filtering, RF/XGB importance and SHAP validation, but exact thresholds/feature list differ across sections. Companion uses optional train-fold RF median feature selector, not an invented original protocol; SHAP is interpretation after fitting. Add a separate train-only correlation sensitivity analysis if desired.
5. **Uncertainty.** Stratified claim bootstrap 95% percentile CI for AP/AUC. It assumes independent claims; use clustered-by-provider bootstrap for provider generalization before drawing inferential conclusions. For paired tests, compare identical held-out rows using pre-specified bootstrap differences and McNemar for paired binary errors, correcting multiplicity. Implemented here: provider-cluster bootstrap, paired bootstrap differences and exact McNemar with Holm adjustment.
6. **Operational interpretation.** Use denominators, not raw counts alone, and distinguish ground-truth synthetic labels from model flags. SHAP indicates model contribution, not causal proof. No automatic claim denial, regulatory certification, or production readiness.
7. **Future extension.** Pre-specified out-of-time evaluation with earlier train and later test, verified as-of features, fairness across sensitive subgroups, calibration using separate validation data, precision at review budget, external authorized data, data governance and security assessment.

## Implementation references
- imbalanced-learn: https://imbalanced-learn.org/stable/common_pitfalls.html (resampling and leakage)
- scikit-learn CV: https://scikit-learn.org/stable/modules/cross_validation.html
- AP definition: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
- SHAP TreeExplainer: https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
