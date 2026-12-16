"""Local-only Streamlit review dashboard. No uploads, no automatic claim decisions."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Claims XAI Research Dashboard",layout="wide")
st.title("Explainable healthcare claims analytics")
st.caption("Synthetic research evidence only · Flagged claims require independent human review")
base=Path("runs").resolve()
base.mkdir(exist_ok=True)
choices=[p.name for p in sorted(base.iterdir()) if p.is_dir() and not p.is_symlink()
         and (p/"metrics.json").is_file() and (p/"bi_summary.csv").is_file()]
if not choices:
    st.info("Train a run into runs/ before starting the dashboard.")
    st.stop()
name=st.selectbox("Research run",choices)
root=base/name
r=json.loads((root/"metrics.json").read_text())
m=r["models"][r["selected_model"]]["test_at_cv_threshold"]
st.warning(f"Dataset provenance: {r['data_kind']} · {r['stage']} · {r['split']['strategy']}. "
           "Scores estimate risk in a synthetic experiment, not verified fraud.")
a,b,c,d=st.columns(4)
a.metric("Held-out claims",r["split"]["test_rows"])
b.metric("Average precision",f"{m['average_precision']:.3f}")
c.metric("ROC-AUC",f"{m['roc_auc']:.3f}")
d.metric("Recall",f"{m['recall']:.3f}")
st.write(f"Training-selected model: **{r['selected_model']}** | cutoff: {m['threshold']:.3f}")
table=pd.read_csv(root/"bi_summary.csv",dtype={"segment":str})
dimension=st.selectbox("Review dimension",sorted(table.dimension.unique()))
subset=table[table.dimension==dimension].copy()
minimum=st.slider("Minimum claims per segment",1,50,5)
subset=subset[subset.claims>=minimum].sort_values("flagged_rate",ascending=False)
st.bar_chart(subset.set_index("segment")[["actual_rate","flagged_rate"]])
st.dataframe(subset.drop(columns="dimension"),hide_index=True)
st.caption("Rates use segment-specific denominators. Small segments are filtered; rates are not proof of wrongdoing.")
st.subheader("Claim amount and fraud distributions")
for f in ("bi_claim_amount.png","bi_insurance.png","bi_specialty.png","bi_status.png"):
    if (root/f).is_file(): st.image(str(root/f),width=560)
st.subheader("Held-out evaluation")
st.image([str(root/"roc.png"),str(root/"pr.png")],width=340)
st.image(str(root/"confusion.png"),width=440)
if (root/"calibration.png").is_file(): st.image(str(root/"calibration.png"),width=440)
st.subheader("Explainability: Random Forest benchmark")
if (root/"rf_importance.png").is_file(): st.image(str(root/"rf_importance.png"),width=560)
for f in ("shap_bar.png","shap_beeswarm.png","shap_local.png"):
    if (root/f).is_file(): st.image(str(root/f))
if not (root/"shap_manifest.json").exists(): st.info("Run the explain command to generate SHAP artifacts.")
st.caption("SHAP describes model behavior, not causality or an adjudication.")
