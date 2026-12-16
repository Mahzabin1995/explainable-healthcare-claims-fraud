import importlib.util
import tempfile
import unittest
from pathlib import Path
from claims_xai.demo import make_demo
from claims_xai.train import run
from claims_xai.explain import explain

class ModelTests(unittest.TestCase):
    def test_group_and_selection_baselines(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); csv=root/"fixture.csv"
            make_demo(350,21).to_csv(csv,index=False)
            r=run(csv,root/"group",kind="generated_demo",stage="retrospective",split="provider",
                  balance="none",models=("dt","svm","rf"),folds=3,boot=5,seed=21,quick=True,select=True)
            self.assertEqual(r["split"]["provider_overlap"],0)
            self.assertEqual(set(r["models"]),{"dt","svm","rf"})
    @unittest.skipUnless(importlib.util.find_spec("imblearn") and importlib.util.find_spec("xgboost"),"optional packages not installed")
    def test_smotenc_xgb(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);csv=root/"fixture.csv"
            make_demo(400,27).to_csv(csv,index=False)
            r=run(csv,root/"run",kind="generated_demo",stage="screening",split="stratified",
                  balance="smotenc",models=("rf","xgb"),folds=3,boot=5,seed=27,quick=True)
            self.assertEqual(set(r["models"]),{"rf","xgb"})
    @unittest.skipUnless(importlib.util.find_spec("shap"),"SHAP not installed")
    def test_shap(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);csv=root/"fixture.csv"
            make_demo(300,7).to_csv(csv,index=False)
            run(csv,root/"run",kind="generated_demo",stage="screening",split="stratified",
                balance="weighted",models=("rf",),folds=3,boot=5,seed=7,quick=True)
            explain(csv,root/"run",max_rows=10)
            self.assertTrue((root/"run"/"shap_manifest.json").exists())
