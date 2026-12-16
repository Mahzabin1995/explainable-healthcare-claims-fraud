# Dataset card and acquisition

## Source and scope
- Healthcare Fraud Detection Dataset, Kaggle: https://www.kaggle.com/datasets/nudratabbas/healthcare-fraud-detection-dataset
- The paper links this dataset on p. 66 and reference 64. Verified on 16 Dec 2026: the Kaggle page lists licence **CC0: Public Domain** (author Nudrat Abbas) and one file, `healthcare_fraud_detection.csv` (1,205,552 bytes, SHA-256 `5031a157327e6a64e3dbb5ebddc90f44d4e73fc529ceb2fa39bb65a05b593365`, 10,000 data rows). The dataset is not redistributed here; download it yourself. No credentials are needed or distributed.
- Manuscript description: 10,000 **synthetic** claims, around 20 fields, approximate fraud rate 8%; target `Is_Fraud` (0 legitimate, 1 simulated fraud). Fig. 11 totals 804 fraud claims (8.04% if 10,000). This is not real patient data, not necessarily home-healthcare specific, and cannot establish external validity.
- Published split: 80% train, 20% test; 8,000/2,000 nominal rows. Exact train labels, seed, original file hash, CV structure and original split row IDs not published. Figure 6 indicates the test includes 1,834 negative and 166 positive examples (8.3% positive).
- Companion split: random stratified 80/20 after exact duplicate removal, or provider-disjoint five-fold holdout (~20%); train-only stratified 5-fold CV or provider-disjoint CV. Actual counts and prevalence are recorded every run. No test resampling. The generated demo CSV is a distinct artificial fixture; never use its results as evidence of paper replication.

## Acquisition
Use the Kaggle website to accept applicable access terms and download the CSV. Alternatively use the official Kaggle CLI you have installed and configured:

```bash
kaggle datasets download -d nudratabbas/healthcare-fraud-detection-dataset -p data --unzip
ls data
# set the actual recovered CSV filename, not an assumed one
CSV=data/healthcare_fraud_detection.csv
```

Check the dataset license and file contents before redistribution. Only point to the source; keep original data, generated datasets, model binaries and row-level predictions local. Record the download date, version, SHA-256, total rows, target proportions, missingness and duplicate counts in the experiment manifest. Validate any aliases using actual schema.

## Feature inventory (from paper text and p. 65 screenshot)
| Field | Type / meaning | Companion role |
|---|---|---|
| Claim_ID | Claim identifier | Unique integrity check, not predictor |
| Provider_ID | Provider identifier | Provider grouping and BI only |
| Patient_Age | Numeric age | Screening if legally and ethically appropriate |
| Patient_Gender | Category | Screening benchmark; assess subgroup disparities |
| Diagnosis_Code | ICD-10 code, categorical | Screening benchmark |
| Procedure_Code | CPT code, categorical even when numeric-looking | Screening benchmark |
| Claim_Amount | Submitted amount | Required, screening |
| Approved_Amount | Approved reimbursement | Retrospective only; post-adjudication concern |
| Insurance_Type | Plan category | Screening benchmark / BI |
| Claim_Submission_Date | Date submitted | Required; month/year derived; avoid raw string ID-like encoding |
| Days_Between_Service_and_Claim | Submission delay | Screening |
| Number_of_Claims_Per_Provider_Monthly | Provider volume, timing unspecified | Normalized to Provider_Monthly_Claim_Volume; retrospective only unless an as-of calculation is demonstrated |
| Provider_Specialty | Specialty category | Screening / BI |
| Patient_State | Region/category | Screening benchmark / BI, potential proxy for sensitive attributes |
| Prior_Visits_12m | Prior patient utilization | Screening, only if computed before prediction |
| Claim_Status | Processing status | Retrospective only; leakage concern |
| Is_Fraud | Simulated label | Target, never a predictor |
| Approval_Ratio | Engineered Claim_Amount / Approved_Amount | Retrospective only; division by zero safely treated as missing |
| Submission_Month, Submission_Year | Derived temporal features | Screening sensitivity; may learn synthetic time artifacts |

Exact full schema was not available. Unknown fields are not automatically used; the audit lists them. A missing required field or invalid target causes an explicit error. Optional missing features are absent from the feature list; missing values in present numeric fields are median-imputed, categorical values mode-imputed within each training fold. Repeated conflicting Claim_IDs fail until records are reconciled; exact duplicate rows are removed. Invalid negative values or implausible ages become missing and are logged. Claim dates must parse. Focus on verified source semantics, including whether precomputed prior visits and volume are truly historical. Do not claim all 20 fields were reproduced.

## Audit of the real file (16 Dec 2026)
- 10,000 rows x 20 columns; no duplicate rows; unique Claim_ID; 300 providers (max 52 claims each); claim dates 2021-01-06 to 2025-01-26.
- Columns: Provider_ID, Claim_ID, Patient_Age, Patient_Gender, Diagnosis_Code, Procedure_Code, Claim_Amount, Approved_Amount, Insurance_Type, Claim_Submission_Date, Days_Between_Service_and_Claim, Number_of_Claims_Per_Provider_Monthly, Provider_Specialty, Patient_State, Claim_Status, Is_Fraud, Length_of_Stay, Visit_Type, Chronic_Condition_Flag, Prior_Visits_12m. Length_of_Stay, Visit_Type and Chronic_Condition_Flag are not used by the code.
- Target: 829 fraud (8.29%). Missing: 350 each in Insurance_Type, Provider_Specialty, Prior_Visits_12m (1,011 rows have at least one; fraud rate 7.6% there vs 8.4% elsewhere). Approved_Amount is never above Claim_Amount and never zero. Days_Between_Service_and_Claim ranges 0-29.
- Fraud rate by claim status: Approved 2.2%, Pending 22.7%, Rejected 23.1%.
- Time/provider structure: claims from the same provider span the whole period, so the stratified split shares providers (and dates) between train and test; use the provider or temporal split for sensitivity.
