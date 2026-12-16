"""Strict claim schema and prediction-time policies. Never use raw identifiers as features."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

TARGET = "Is_Fraud"
ALIASES = {
    "State": "Patient_State",
    "Number_of_Claims_Per_Provider_Monthly": "Provider_Monthly_Claim_Volume",
    "Number_of_Claims_Per_Provider": "Provider_Monthly_Claim_Volume",
}
BASE_NUM = ["Patient_Age","Claim_Amount","Days_Between_Service_and_Claim","Prior_Visits_12m"]
BASE_CAT = ["Patient_Gender","Diagnosis_Code","Procedure_Code","Insurance_Type",
            "Provider_Specialty","Patient_State"]
AUDIT_NUM = ["Approved_Amount","Provider_Monthly_Claim_Volume"]
AUDIT_CAT = ["Claim_Status"]
REQUIRED = ["Claim_ID", "Provider_ID", "Claim_Amount", "Claim_Submission_Date", TARGET]

def load_claims(path: Path):
    df = pd.read_csv(path, dtype=str)
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names")
    df = df.rename(columns={k:v for k,v in ALIASES.items() if k in df and v not in df})
    missing = sorted(set(REQUIRED) - set(df))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    before = len(df)
    df = df.drop_duplicates().copy()
    for k in ("Claim_ID", "Provider_ID"):
        df[k] = df[k].str.strip()
        if df[k].isna().any() or df[k].eq("").any():
            raise ValueError(f"Missing {k}")
    if df.Claim_ID.duplicated().any():
        raise ValueError("Conflicting or repeated Claim_ID after exact deduplication")
    y = pd.to_numeric(df[TARGET], errors="coerce")
    if y.isna().any() or not y.isin([0,1]).all() or y.nunique()!=2:
        raise ValueError("Is_Fraud must contain both binary labels 0 and 1 without missing values")
    df[TARGET] = y.astype(int)
    df["Claim_Submission_Date"] = pd.to_datetime(df["Claim_Submission_Date"],errors="coerce",format="mixed")
    if df.Claim_Submission_Date.isna().any():
        raise ValueError("Invalid Claim_Submission_Date; standardize source dates first")
    invalid = {}
    for c in BASE_NUM+AUDIT_NUM:
        if c not in df: continue
        raw=df[c]
        x=pd.to_numeric(raw, errors="coerce").replace([np.inf,-np.inf],np.nan)
        x=x.mask(x<0)
        if c=="Patient_Age": x=x.mask(x>125)
        invalid[c]=int((raw.notna() & x.isna()).sum())
        df[c]=x
    if df.Claim_Amount.isna().all():
        raise ValueError("Claim_Amount has no valid values")
    for c in BASE_CAT+AUDIT_CAT:
        if c in df:
            df[c]=df[c].str.strip().replace("",np.nan).astype(object)
    known=set(REQUIRED+BASE_NUM+BASE_CAT+AUDIT_NUM+AUDIT_CAT+list(ALIASES))
    audit={"raw_rows":before,"clean_rows":len(df),"duplicates_removed":before-len(df),
           "fraud_rows":int(y.sum()),"fraud_rate":float(y.mean()),
           "missing_values":{k:int(v) for k,v in df.isna().sum().items()},
           "invalid_numeric_to_missing":invalid,"ignored_columns":sorted(set(df)-known)}
    return df.reset_index(drop=True), audit

def features(df, stage):
    if stage not in {"screening","retrospective"}: raise ValueError("Unknown stage")
    nums=[c for c in BASE_NUM if c in df]; cats=[c for c in BASE_CAT if c in df]
    if stage == "retrospective":
        nums += [c for c in AUDIT_NUM if c in df]
        cats += [c for c in AUDIT_CAT if c in df]
    x=df[nums+cats].copy()
    dates=pd.to_datetime(df.Claim_Submission_Date,errors="raise",format="mixed")
    x["Submission_Month"]=dates.dt.month.astype(str)
    x["Submission_Year"]=dates.dt.year.astype(str)
    cats+=["Submission_Month","Submission_Year"]
    if stage=="retrospective" and "Approved_Amount" in x:
        # Paper describes Claim Amount / Approved Amount, not the reverse.
        approved=pd.to_numeric(x.Approved_Amount,errors="coerce")
        x["Approval_Ratio"]=pd.to_numeric(x.Claim_Amount,errors="coerce")/approved.where(approved>0)
        nums+=["Approval_Ratio"]
    return x,nums,cats

def split_indices(df, mode, seed):
    idx=np.arange(len(df)); y=df[TARGET].to_numpy()
    if mode=="stratified":
        tr,te=train_test_split(idx,test_size=.2,stratify=y,random_state=seed)
    elif mode=="provider":
        cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
        tr,te=next(cv.split(idx,y,df.Provider_ID))
    elif mode=="temporal":
        # Strictly later claims form the test set; stable sort keeps ties deterministic.
        order=np.argsort(df.Claim_Submission_Date.to_numpy(),kind="stable")
        cut=int(round(len(order)*.8)); tr,te=np.sort(order[:cut]),np.sort(order[cut:])
    else: raise ValueError("Unknown split mode")
    if len(set(y[tr]))<2 or len(set(y[te]))<2:
        raise ValueError("Split lacks both target classes")
    return tr,te
