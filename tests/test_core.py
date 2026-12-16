import tempfile
import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
from claims_xai.data import load_claims, features, split_indices
from claims_xai.metrics import summarize, choose_threshold, bootstrap_ci
from claims_xai.demo import make_demo
from claims_xai.train import run

class DataTests(unittest.TestCase):
    def setUp(self):
        self.df = make_demo(250, 17)
    def test_demo_is_reproducible(self):
        pd.testing.assert_frame_equal(self.df, make_demo(250, 17))
        self.assertEqual(len(self.df), 250)
        self.assertEqual(set(self.df.Is_Fraud), {0,1})
    def test_features_and_stage(self):
        x, nums, cats = features(self.df, "screening")
        for col in ["Claim_ID","Provider_ID","Is_Fraud","Approved_Amount","Claim_Status",
                    "Provider_Monthly_Claim_Volume","Approval_Ratio"]:
            self.assertNotIn(col, x)
        self.assertEqual(set(x), set(nums+cats))
        a, _, _ = features(self.df.assign(Approved_Amount=0), "retrospective")
        self.assertTrue(a.Approval_Ratio.isna().all())
        self.assertIn("Claim_Status", a)
        self.assertIn("Submission_Month", x)
    def test_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x.csv"
            pd.concat([self.df,self.df.iloc[:1]]).to_csv(p,index=False)
            data,audit=load_claims(p)
            self.assertEqual(len(data),250)
            self.assertEqual(audit["duplicates_removed"],1)
            self.df.assign(Is_Fraud=2).to_csv(p,index=False)
            with self.assertRaises(ValueError): load_claims(p)
            self.df.drop(columns="Claim_Amount").to_csv(p,index=False)
            with self.assertRaises(ValueError): load_claims(p)
            pd.concat([self.df,self.df.iloc[:1].assign(Is_Fraud=1-self.df.Is_Fraud.iloc[0])]).to_csv(p,index=False)
            with self.assertRaises(ValueError): load_claims(p)
    def test_splits(self):
        for mode in ("stratified","provider"):
            tr,te=split_indices(self.df,mode,42)
            self.assertFalse(set(tr)&set(te))
            self.assertEqual(len(tr)+len(te),len(self.df))
            self.assertEqual(set(self.df.iloc[te].Is_Fraud),{0,1})
            if mode=="provider":
                self.assertFalse(set(self.df.iloc[tr].Provider_ID)&set(self.df.iloc[te].Provider_ID))

class MetricsTests(unittest.TestCase):
    def test_published_confusion_matrix_arithmetic(self):
        y=np.array([0]*1834+[1]*166)
        p=np.array([0]*1813+[1]*21+[0]*61+[1]*105)
        m=summarize(y,p,0.5)
        self.assertEqual(m["confusion_matrix"],[[1813,21],[61,105]])
        self.assertAlmostEqual(m["accuracy"],.959)
        self.assertAlmostEqual(m["precision"],105/126)
        self.assertAlmostEqual(m["recall"],105/166)
    def test_threshold(self):
        y=np.array([0,0,1,1]); p=np.array([.1,.2,.3,.4])
        self.assertAlmostEqual(choose_threshold(y,p),.3)
        self.assertEqual(summarize(y,p,.3)["f1"],1.)
    def test_bootstrap(self):
        ci=bootstrap_ci(np.array([0,0,1,1]),np.array([.1,.2,.8,.9]),7,30)
        self.assertEqual(ci["average_precision"]["low"],1.)
        self.assertEqual(ci["roc_auc"]["high"],1.)

class IntegrationTests(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); path=root/"demo.csv"
            make_demo(300,7).to_csv(path,index=False)
            result=run(path,root/"run",stage="screening",split="stratified",
                       balance="weighted",models=("lr","rf"),folds=3,
                       boot=20,seed=7,kind="generated_demo",quick=True)
            self.assertEqual(result["data_kind"],"generated_demo")
            self.assertEqual(result["split"]["test_rows"],60)
            self.assertIn(result["selected_model"],["lr","rf"])
            for f in ["metrics.json","predictions.csv","roc.png","pr.png",
                      "confusion.png","bi_summary.csv","manifest.json","rf.joblib"]:
                self.assertTrue((root/"run"/f).is_file(),f)
            pred=pd.read_csv(root/"run"/"predictions.csv")
            self.assertEqual(len(pred),60)
            self.assertTrue(pred.probability.between(0,1).all())
            self.assertEqual(json.loads((root/"run"/"manifest.json").read_text())["data_kind"],"generated_demo")
            with self.assertRaises(FileExistsError):
                run(path, root/"run", stage="screening",split="stratified",
                    balance="weighted",models=("lr",),folds=3,boot=20,seed=7,kind="generated_demo",quick=True)

if __name__=="__main__": unittest.main()
