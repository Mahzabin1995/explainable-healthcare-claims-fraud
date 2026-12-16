"""Artificial smoke fixture; deliberately NOT the manuscript's Kaggle dataset."""
import numpy as np
import pandas as pd

def make_demo(n=500, seed=42):
    if n<100: raise ValueError("demo needs >=100 rows")
    rng=np.random.default_rng(seed)
    y=np.zeros(n,dtype=int); y[:max(10,round(n*.08))]=1; rng.shuffle(y)
    claim=np.round(rng.lognormal(6.1,.6,n)+y*250,2)
    return pd.DataFrame({
        "Claim_ID":[f"DEMO{i:06d}" for i in range(n)],
        "Provider_ID":[f"P{i:03d}" for i in rng.integers(0,30,n)],
        "Patient_Age":rng.integers(18,90,n),
        "Patient_Gender":rng.choice(["Female","Male"],n),
        "Diagnosis_Code":rng.choice(["I10","E11.9","J06.9"],n),
        "Procedure_Code":rng.choice(["99213","93000","97110"],n),
        "Claim_Amount":claim,
        "Approved_Amount":np.round(claim*rng.uniform(.7,.99,n)*(1-y*.15),2),
        "Insurance_Type":rng.choice(["Private","Medicare","Medicaid","Self-Pay"],n),
        "Claim_Submission_Date":pd.Timestamp("2022-01-01")+pd.to_timedelta(rng.integers(0,1000,n),unit="D"),
        "Days_Between_Service_and_Claim":rng.integers(1,31,n)+y*rng.integers(5,40,n),
        "Provider_Monthly_Claim_Volume":rng.integers(20,150,n),
        "Provider_Specialty":rng.choice(["General Practice","Cardiology","Neurology","Orthopedics"],n),
        "Patient_State":rng.choice(["NY","CA","TX","IL"],n),
        "Prior_Visits_12m":rng.integers(0,20,n),
        "Claim_Status":np.where(rng.random(n)<(.1+.5*y),"Rejected","Approved"),
        "Is_Fraud":y,
    })
