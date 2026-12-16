"""Run reproducible, leakage-aware benchmarking; tune only on training folds."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, TimeSeriesSplit, cross_val_predict
from sklearn.metrics import roc_curve, precision_recall_curve, ConfusionMatrixDisplay
from sklearn.base import clone
from .data import load_claims,features,split_indices,TARGET
from .models import build,transformed_and_names
from .metrics import (summarize,choose_threshold,bootstrap_ci,review_budget,calibration,
    cluster_bootstrap_ci,paired_bootstrap_diff,mcnemar_exact,holm_adjust)

def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def sha256(path):
    with open(path,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def grids(name,quick):
    if quick: return [{}]
    return {"lr":[{"model__C":.1},{"model__C":1},{"model__C":10}],
            "dt":[{"model__max_depth":4},{"model__max_depth":8},{"model__max_depth":None}],
            "rf":[{"model__max_depth":8},{"model__max_depth":None}],
            "svm":[{"model__C":.5},{"model__C":2}],
            "xgb":[{"model__max_depth":3},{"model__max_depth":5}]}[name]

def plot_results(out,y,probs,selected,threshold):
    for kind in ("roc","pr"):
        fig,ax=plt.subplots(figsize=(7,5))
        for name,p in probs.items():
            m=summarize(y,p,threshold if name==selected else .5)
            if kind=="roc":
                a,b,_=roc_curve(y,p); label=f"{name} (AUC {m['roc_auc']:.3f})"
            else:
                b,a,_=precision_recall_curve(y,p); label=f"{name} (AP {m['average_precision']:.3f})"
            ax.plot(a,b,label=label)
        if kind=="roc": ax.plot([0,1],[0,1],"--",color="gray"); ax.set(xlabel="False positive rate",ylabel="True positive rate")
        else: ax.axhline(np.mean(y),linestyle="--",color="gray"); ax.set(xlabel="Recall",ylabel="Precision")
        ax.set(xlim=(0,1),ylim=(0,1.03));ax.legend();fig.tight_layout();fig.savefig(out/f"{kind}.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay.from_predictions(y,(probs[selected]>=threshold).astype(int),
        labels=[0,1],display_labels=["Legitimate","Fraud"],ax=ax,cmap="Blues",colorbar=False)
    ax.set_title(f"{selected} | held-out cutoff {threshold:.3f}")
    fig.tight_layout();fig.savefig(out/"confusion.png",dpi=160);plt.close(fig)

def oof_scores(est,x,y,cvs):
    """Manual out-of-fold scores; rows never in a validation fold stay NaN (forward-chaining CV)."""
    oof=np.full(len(y),np.nan)
    for a,b in cvs:
        m=clone(est).fit(x.iloc[a],y[a]); oof[b]=m.predict_proba(x.iloc[b])[:,1]
    return oof

def plot_calibration(out,y,p,selected):
    cal=calibration(y,p); fig,ax=plt.subplots(figsize=(5.5,5))
    ax.plot([0,1],[0,1],"--",color="gray",label="perfect")
    ax.plot([b["mean_predicted"] for b in cal["bins"]],[b["observed_rate"] for b in cal["bins"]],"o-",label=f"{selected} (ECE {cal['ece']:.3f})")
    ax.set(xlabel="Mean predicted probability",ylabel="Observed fraud rate",title="Reliability (equal-count bins, held-out)")
    ax.legend();fig.tight_layout();fig.savefig(out/"calibration.png",dpi=160);plt.close(fig)

def bi_tables(df,p,threshold):
    raw=pd.DataFrame({"actual_fraud":df[TARGET].to_numpy(),"probability":p,
        "flagged":(p>=threshold).astype(int),"Claim_Amount":df.Claim_Amount.to_numpy()})
    for c in ["Insurance_Type","Provider_Specialty","Patient_State","Claim_Status","Provider_ID","Diagnosis_Code"]:
        if c in df: raw[c]=df[c].astype(object).fillna("Unknown").to_numpy()
    raw["Month"]=df.Claim_Submission_Date.dt.to_period("M").astype(str).to_numpy()
    summaries=[]
    for c in raw.columns:
        if c in ["actual_fraud","probability","flagged","Claim_Amount"]: continue
        t=raw.groupby(c,dropna=False).agg(claims=("actual_fraud","size"),actual_fraud=("actual_fraud","sum"),
           flagged=("flagged","sum"),mean_probability=("probability","mean"),mean_claim_amount=("Claim_Amount","mean")).reset_index()
        t["actual_rate"]=t.actual_fraud/t.claims; t["flagged_rate"]=t.flagged/t.claims
        t=t.rename(columns={c:"segment"});t.insert(0,"dimension",c);summaries.append(t)
    label=raw.groupby("actual_fraud").agg(claims=("actual_fraud","size"),
       actual_fraud=("actual_fraud","sum"),flagged=("flagged","sum"),
       mean_probability=("probability","mean"),mean_claim_amount=("Claim_Amount","mean")).reset_index(names="segment")
    label["actual_rate"]=label.actual_fraud/label.claims;label["flagged_rate"]=label.flagged/label.claims
    label["segment"]=label.segment.map({0:"Legitimate",1:"Fraud"})
    label.insert(0,"dimension","Synthetic_Label");summaries.append(label)
    return raw,pd.concat(summaries,ignore_index=True)

def plot_bi(out,bi):
    """Paper-inspired charts, computed from the independent holdout only."""
    for dim,filename in [("Insurance_Type","bi_insurance"),("Provider_Specialty","bi_specialty"),
                         ("Claim_Status","bi_status"),("Synthetic_Label","bi_claim_amount")]:
        t=bi[bi.dimension==dim]
        if t.empty: continue
        fig,ax=plt.subplots(figsize=(7,4.5))
        if dim=="Synthetic_Label":
            ax.bar(t.segment,t.mean_claim_amount,color="#3979a7")
            ax.set_ylabel("Mean submitted claim amount (source units)")
        else:
            t=t.sort_values("actual_fraud")
            x=np.arange(len(t)); ax.barh(x-.18,t.actual_fraud,height=.34,label="Known synthetic positives")
            ax.barh(x+.18,t.flagged,height=.34,label="Model flags")
            ax.set_yticks(x,t.segment);ax.set_xlabel("Held-out claims");ax.legend()
        ax.set_title(dim.replace("_"," ")+" | held-out synthetic data")
        fig.tight_layout();fig.savefig(out/f"{filename}.png",dpi=160);plt.close(fig)


def run(path,out,*,stage="screening",split="stratified",balance="weighted",
        models=("lr","dt","rf","svm"),folds=5,boot=500,seed=42,kind,
        quick=False,select=False):
    path=Path(path);out=Path(out)
    if out.exists(): raise FileExistsError(f"Choose a new run directory: {out}")
    if kind not in {"kaggle_synthetic","generated_demo"}: raise ValueError("Declare dataset provenance")
    if not models or len(set(models))!=len(models): raise ValueError("Unique model names required")
    if folds < 2: raise ValueError("At least two CV folds required")
    df,audit=load_claims(path)
    x,nums,cats=features(df,stage)
    tr,te=split_indices(df,split,seed)
    if split=="temporal":  # chronological order inside the training partition
        tr=tr[np.argsort(df.Claim_Submission_Date.to_numpy()[tr],kind="stable")]
    xtr=x.iloc[tr]; xte=x.iloc[te]; y=df[TARGET].to_numpy(); yt=y[tr]; ye=y[te]
    if split=="provider":
        cv=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed)
        cvs=list(cv.split(xtr,yt,df.iloc[tr].Provider_ID))
    elif split=="temporal":
        cvs=list(TimeSeriesSplit(n_splits=folds).split(xtr))
    else: cvs=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed).split(xtr,yt))
    for a,b in cvs:
        if len(set(yt[a]))<2 or len(set(yt[b]))<2:
            raise ValueError("CV fold lacks both classes; reduce fold count or obtain more data")
    scored=np.ones(len(yt),dtype=bool)
    if split=="temporal":
        scored=np.zeros(len(yt),dtype=bool)
        for _,b in cvs: scored[b]=True
    from sklearn.metrics import average_precision_score
    best={}
    # Models and operating thresholds are all determined before the test set is scored.
    for name in models:
        pipe=build(name,nums,cats,seed,balance,select,quick)
        candidates=[]
        for params in grids(name,quick):
            est=clone(pipe).set_params(**params)
            if split=="temporal": oof=oof_scores(est,xtr,yt,cvs)
            else: oof=cross_val_predict(est,xtr,yt,cv=cvs,method="predict_proba",n_jobs=1)[:,1]
            candidates.append((float(average_precision_score(yt[scored],oof[scored])), params, oof))
        ap,params,oof=max(candidates,key=lambda item:item[0])
        best[name]={"cv_ap":ap,"params":params,"threshold":choose_threshold(yt[scored],oof[scored]),
                    "candidates":[{"params":p,"cv_ap":s} for s,p,_ in candidates]}
    selected=max(best,key=lambda n:best[n]["cv_ap"])
    out.mkdir(parents=True,exist_ok=False)
    probs={}; result={}
    for name in models:
        est=build(name,nums,cats,seed,balance,select,quick).set_params(**best[name]["params"])
        est.fit(xtr,yt); p=est.predict_proba(xte)[:,1]; probs[name]=p
        result[name]={**best[name],"test_at_0_5":summarize(ye,p,.5),
                      "test_at_cv_threshold":summarize(ye,p,best[name]["threshold"]),
                      "test_ci":bootstrap_ci(ye,p,seed,boot),
                      "test_ci_provider_cluster":cluster_bootstrap_ci(ye,p,df.iloc[te].Provider_ID.to_numpy(),seed,boot),
                      "review_budget":review_budget(ye,p),"calibration":calibration(ye,p)}
        if name in {selected,"rf"}:
            joblib.dump({"pipeline":est,"numeric_features":nums,"categorical_features":cats,
                         "stage":stage,"model":name,"threshold":best[name]["threshold"]},out/f"{name}.joblib")
        if name=="rf":
            _,names=transformed_and_names(est,xte.iloc[:1])
            imp=est.named_steps["model"].feature_importances_
            ranking=pd.DataFrame({"transformed_feature":names,"importance":imp}).sort_values("importance",ascending=False)
            ranking.to_csv(out/"rf_importance.csv",index=False)
            top=ranking.head(15).sort_values("importance")
            fig,ax=plt.subplots(figsize=(8,6)); ax.barh(top.transformed_feature,top.importance)
            ax.set(xlabel="Mean decrease in impurity",title="Random Forest feature ranking")
            fig.tight_layout();fig.savefig(out/"rf_importance.png",dpi=160);plt.close(fig)
    threshold=best[selected]["threshold"]; p=probs[selected]
    groups_te=df.iloc[te].Provider_ID.to_numpy()
    paired={}
    for name in models:
        if name==selected: continue
        pa=(probs[selected]>=threshold).astype(int); pb=(probs[name]>=best[name]["threshold"]).astype(int)
        paired[name]={"vs":selected,"mcnemar_at_cv_thresholds":mcnemar_exact(ye,pa,pb),
            "paired_bootstrap_claim":paired_bootstrap_diff(ye,probs[selected],probs[name],seed,boot),
            "paired_bootstrap_provider_cluster":paired_bootstrap_diff(ye,probs[selected],probs[name],seed,boot,groups_te)}
    if paired:
        adj=holm_adjust([v["mcnemar_at_cv_thresholds"]["p_value"] for v in paired.values()])
        for v,a in zip(paired.values(),adj): v["mcnemar_at_cv_thresholds"]["p_holm"]=a
    plot_calibration(out,ye,p,selected)
    pred,bi=bi_tables(df.iloc[te],p,threshold)
    pred.insert(0,"row_index",te);pred.to_csv(out/"predictions.csv",index=False)
    bi.to_csv(out/"bi_summary.csv",index=False)
    plot_bi(out,bi)
    # Indices are zero-based after deduplication. Local artifact only, no raw claims exported.
    pd.DataFrame({"row_index":np.r_[tr,te],"split":["train"]*len(tr)+["test"]*len(te)}).to_csv(out/"split_indices.csv",index=False)
    plot_results(out,ye,probs,selected,threshold)
    metadata={"data_kind":kind,"source_sha256":sha256(path),"stage":stage,"balance":balance,
              "seed":seed,"cv_folds":folds,"quick":quick,"feature_selection":select,
              "numeric_features":nums,"categorical_features":cats,"data_audit":audit,
              "split":{"strategy":split,"train_rows":len(tr),"test_rows":len(te),
                 "train_fraud":int(yt.sum()),"test_fraud":int(ye.sum()),
                 "provider_overlap":int(len(set(df.iloc[tr].Provider_ID)&set(df.iloc[te].Provider_ID)))},
              "class_counts":{"train_before_balancing":{"0":int((yt==0).sum()),"1":int(yt.sum())},
                 "balancing_note":("SMOTENC oversamples the minority class inside each CV training fold and the final fit "
                    "(sampling_strategy='auto' => minority raised to majority count); held-out rows are never resampled." if balance=="smotenc"
                    else "No resampling; "+("balanced class weights" if balance=="weighted" else "no rebalancing")+" used.")},
              "paired_vs_selected":paired,
              "selected_model":selected,"selection_rule":"maximum training out-of-fold AP",
              "warnings":["Not a clinical or deployment validation; only synthetic claims.",
                "Claim-level intervals assume independent claims; provider clustering can narrow them spuriously.",
                "Model-selection CV scores are selection estimates, not independent performance estimates.",
                "Provider-cluster intervals are reported alongside claim-level intervals; paired p-values are unadjusted by selection of the champion.",
                "XGBoost is unweighted in weighted mode; SMOTENC or another explicit weighting strategy is a sensitivity analysis."],
              "models":result}
    write_json(out/"metrics.json",metadata)
    versions={}
    for package in ["numpy","pandas","scikit-learn","matplotlib","joblib","imbalanced-learn","xgboost","shap"]:
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]="not installed"
    write_json(out/"manifest.json",{"data_kind":kind,"dataset_sha256":metadata["source_sha256"],
        "created_utc":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),
        "dependencies":versions,"configuration":{k:metadata[k] for k in
            ["seed","stage","balance","cv_folds","quick","feature_selection","numeric_features","categorical_features","split"]},
        "models":list(models),"bootstrap_resamples":boot,
        "outputs":{a.name:sha256(a) for a in sorted(out.iterdir()) if a.is_file()}})
    return metadata
