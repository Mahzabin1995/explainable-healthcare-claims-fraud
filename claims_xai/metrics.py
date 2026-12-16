"""Evaluation on real (not oversampled) held-out rows."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss, precision_recall_curve, balanced_accuracy_score)

def summarize(y,p,threshold):
    y=np.asarray(y); p=np.asarray(p)
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"threshold":float(threshold),"accuracy":float(accuracy_score(y,pred)),
        "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "precision":float(precision_score(y,pred,zero_division=0)),
        "recall":float(recall_score(y,pred,zero_division=0)),
        "specificity":float(tn/(tn+fp)),"f1":float(f1_score(y,pred,zero_division=0)),
        "roc_auc":float(roc_auc_score(y,p)), "average_precision":float(average_precision_score(y,p)),
        "brier":float(brier_score_loss(y,p)),"confusion_matrix":[[int(tn),int(fp)],[int(fn),int(tp)]]}

def choose_threshold(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    score=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    # Higher threshold wins when F1 ties; no test labels used.
    return float(thresholds[np.flatnonzero(np.isclose(score,score.max()))[-1]])

def bootstrap_ci(y,p,seed,n=500):
    if n<1: raise ValueError("bootstrap count must be positive")
    y=np.asarray(y); p=np.asarray(p)
    rng=np.random.default_rng(seed)
    neg=np.flatnonzero(y==0); pos=np.flatnonzero(y==1)
    values={"roc_auc":[],"average_precision":[]}
    for _ in range(n):
        i=np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]
        values["roc_auc"].append(roc_auc_score(y[i],p[i]))
        values["average_precision"].append(average_precision_score(y[i],p[i]))
    return {k:{"low":float(np.quantile(v,.025)),"high":float(np.quantile(v,.975)),
               "resamples":n,"method":"stratified claim-level percentile bootstrap"}
            for k,v in values.items()}


def review_budget(y, p, fractions=(0.05, 0.10, 0.20)):
    """Precision/recall/lift if only the top-scored fraction of held-out claims is reviewed."""
    y = np.asarray(y); p = np.asarray(p)
    order = np.argsort(-p, kind="stable")
    n, total = len(y), int(y.sum())
    out = {}
    for f in fractions:
        k = max(1, int(round(n * f)))
        tp = int(y[order[:k]].sum())
        out[f"top_{int(round(f * 100))}pct"] = {
            "reviewed": k, "true_positives": tp, "precision": tp / k,
            "recall": tp / total if total else float("nan"),
            "lift": (tp / k) / (total / n) if total else float("nan")}
    return out


def calibration(y, p, bins=10):
    """Quantile-binned reliability table and expected calibration error (ECE)."""
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    rows, ece = [], 0.0
    for chunk in np.array_split(order, min(bins, len(y))):
        if len(chunk) == 0:
            continue
        mp, fr = float(p[chunk].mean()), float(y[chunk].mean())
        rows.append({"n": int(len(chunk)), "mean_predicted": mp, "observed_rate": fr})
        ece += len(chunk) / len(y) * abs(mp - fr)
    return {"ece": float(ece), "bins": rows, "binning": "equal-count quantile"}


def _ci(values, n):
    return {"low": float(np.quantile(values, .025)), "high": float(np.quantile(values, .975)),
            "resamples": int(n)}


def cluster_bootstrap_ci(y, p, groups, seed, n=500):
    """Percentile CI for AUC/AP resampling whole groups (e.g. providers).

    Draws that lack both classes are skipped and counted, not silently replaced.
    """
    if n < 1:
        raise ValueError("bootstrap count must be positive")
    y = np.asarray(y); p = np.asarray(p)
    codes, uniq = pd_factorize(groups)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    auc, ap, skipped = [], [], 0
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) < 2:
            skipped += 1
            continue
        auc.append(roc_auc_score(y[idx], p[idx])); ap.append(average_precision_score(y[idx], p[idx]))
    if not auc:
        raise ValueError("no valid cluster bootstrap draws")
    return {"roc_auc": {**_ci(auc, len(auc))}, "average_precision": {**_ci(ap, len(ap))},
            "skipped_draws": skipped, "clusters": len(members),
            "method": "percentile cluster bootstrap over groups"}


def pd_factorize(values):
    import pandas as pd
    codes, uniq = pd.factorize(pd.Series(np.asarray(values)).astype(str))
    return np.asarray(codes), uniq


def paired_bootstrap_diff(y, p_a, p_b, seed, n=500, groups=None):
    """Paired difference (a - b) in AUC and AP on identical rows; cluster-resamples if groups given."""
    y = np.asarray(y); p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    codes = pd_factorize(groups)[0] if groups is not None else np.arange(len(y))
    members = [np.flatnonzero(codes == i) for i in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    d_auc, d_ap = [], []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) < 2:
            continue
        d_auc.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
        d_ap.append(average_precision_score(y[idx], p_a[idx]) - average_precision_score(y[idx], p_b[idx]))
    if not d_auc:
        raise ValueError("no valid paired bootstrap draws")
    return {"roc_auc_diff": {"estimate": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), **_ci(d_auc, len(d_auc))},
            "ap_diff": {"estimate": float(average_precision_score(y, p_a) - average_precision_score(y, p_b)), **_ci(d_ap, len(d_ap))},
            "resampling_unit": "group" if groups is not None else "claim"}


def mcnemar_exact(y, pred_a, pred_b):
    """Exact two-sided McNemar test on paired classification errors."""
    from scipy.stats import binomtest
    y = np.asarray(y); a = np.asarray(pred_a) == y; b = np.asarray(pred_b) == y
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    disc = only_a + only_b
    p = 1.0 if disc == 0 else float(binomtest(only_a, disc, .5).pvalue)
    return {"a_correct_b_wrong": only_a, "a_wrong_b_correct": only_b, "p_value": p}


def holm_adjust(pvalues):
    """Holm-Bonferroni step-down adjusted p-values, returned in input order."""
    p = np.asarray(pvalues, dtype=float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]
