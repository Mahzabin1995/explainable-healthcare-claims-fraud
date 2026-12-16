"""Positive-class TreeSHAP for the RF benchmark; verify probability additivity."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from .data import load_claims,features
from .models import transformed_and_names
from .train import sha256,write_json

def explain(csv,run_dir,max_rows=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try: import shap
    except ImportError as e: raise RuntimeError("Install requirements-full.txt") from e
    root=Path(run_dir); manifest=json.loads((root/"manifest.json").read_text())
    if sha256(csv)!=manifest["dataset_sha256"]: raise ValueError("Dataset hash differs from training run")
    # Only load an artifact created locally by this program, never a third-party pickle.
    path=root/"rf.joblib"
    if sha256(path)!=manifest["outputs"]["rf.joblib"]: raise ValueError("RF artifact hash mismatch")
    bundle=joblib.load(path); pipe=bundle["pipeline"]
    df,_=load_claims(csv); x,_,_=features(df,bundle["stage"])
    indices=pd.read_csv(root/"split_indices.csv")
    test=indices.loc[indices.split=="test","row_index"].to_numpy()
    if max_rows<1: raise ValueError("max_rows must be positive")
    rng=np.random.default_rng(manifest["configuration"]["seed"])
    selected=rng.choice(test,min(max_rows,len(test)),replace=False)
    x=x.iloc[selected]
    values,names=transformed_and_names(pipe,x)
    forest=pipe.named_steps["model"]
    cls=int(np.flatnonzero(forest.classes_==1)[0])
    exp=shap.TreeExplainer(forest,feature_perturbation="tree_path_dependent")(values)
    positive=shap.Explanation(values=exp.values[:,:,cls],base_values=exp.base_values[:,cls],
                              data=values,feature_names=list(names))
    expected=pipe.predict_proba(x)[:,cls]
    error=np.max(np.abs(positive.values.sum(axis=1)+positive.base_values-expected))
    if error>1e-5: raise RuntimeError(f"SHAP probability additivity error {error:.6g}")
    for plot in ("bar","beeswarm"):
        getattr(shap.plots,plot)(positive,show=False,max_display=15)
        plt.tight_layout();plt.savefig(root/f"shap_{plot}.png",dpi=160,bbox_inches="tight");plt.close()
    i=int(np.argmax(expected));shap.plots.waterfall(positive[i],show=False,max_display=15)
    plt.savefig(root/"shap_local.png",dpi=160,bbox_inches="tight");plt.close()
    pd.DataFrame({"feature":names,"mean_abs_shap":np.abs(positive.values).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False).to_csv(root/"shap_importance.csv",index=False)
    write_json(root/"shap_manifest.json",{"dataset_sha256":manifest["dataset_sha256"],"model":"rf",
        "output":"positive-class probability","sample_rows":len(selected),"local_index":int(selected[i]),
        "max_additivity_error":float(error),"data_kind":manifest["data_kind"]})
