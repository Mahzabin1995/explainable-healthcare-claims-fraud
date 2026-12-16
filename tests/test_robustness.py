import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from claims_xai.__main__ import main
from claims_xai.data import load_claims, features, split_indices
from claims_xai.demo import make_demo
from claims_xai.metrics import (review_budget, calibration, cluster_bootstrap_ci,
    paired_bootstrap_diff, mcnemar_exact, holm_adjust, bootstrap_ci)
from claims_xai.models import build
from claims_xai.train import run, bi_tables

ROOT = Path(__file__).resolve().parents[1]
HAS = lambda *n: all(importlib.util.find_spec(x) for x in n)


def csv_with(df, d, name="x.csv"):
    p = Path(d) / name
    df.to_csv(p, index=False)
    return p


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.df = make_demo(200, 3)
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)

    def load(self, df):
        return load_claims(csv_with(df, self.tmp.name))

    def test_unknown_columns_reported_not_used(self):
        d, audit = self.load(self.df.assign(Secret_Note="x"))
        self.assertIn("Secret_Note", audit["ignored_columns"])
        x, nums, cats = features(d, "retrospective")
        self.assertNotIn("Secret_Note", x)

    def test_negative_and_implausible_values_become_missing(self):
        df = self.df.copy(); df.loc[0, "Claim_Amount"] = -5; df.loc[1, "Patient_Age"] = 400
        d, audit = self.load(df)
        self.assertTrue(np.isnan(d.Claim_Amount[0])); self.assertTrue(np.isnan(d.Patient_Age[1]))
        self.assertEqual(audit["invalid_numeric_to_missing"]["Claim_Amount"], 1)
        self.assertEqual(audit["invalid_numeric_to_missing"]["Patient_Age"], 1)

    def test_invalid_date_and_blank_ids_fail(self):
        with self.assertRaises(ValueError): self.load(self.df.assign(Claim_Submission_Date="not-a-date"))
        with self.assertRaises(ValueError): self.load(self.df.assign(Provider_ID=""))

    def test_single_class_target_fails(self):
        with self.assertRaises(ValueError): self.load(self.df.assign(Is_Fraud=0))

    def test_aliases_are_normalised(self):
        df = self.df.rename(columns={"Patient_State": "State", "Provider_Monthly_Claim_Volume": "Number_of_Claims_Per_Provider_Monthly"})
        d, _ = self.load(df)
        self.assertIn("Patient_State", d); self.assertIn("Provider_Monthly_Claim_Volume", d)

    def test_fully_missing_category_and_unseen_level(self):
        d, _ = self.load(self.df.assign(Patient_State=np.nan))
        x, nums, cats = features(d, "screening")
        tr, te = split_indices(d, "stratified", 1)
        for balance in ("weighted", "none"):
            pipe = build("lr", nums, cats, 1, balance).fit(x.iloc[tr], d.Is_Fraud.to_numpy()[tr])
            probe = x.iloc[te].copy(); probe["Insurance_Type"] = "BrandNewPlan"; probe["Patient_State"] = "ZZ"
            p = pipe.predict_proba(probe)[:, 1]
            self.assertEqual(len(p), len(te)); self.assertTrue(np.isfinite(p).all())


class LeakageTests(unittest.TestCase):
    def test_imputer_statistics_come_from_training_rows_only(self):
        df = make_demo(300, 9)
        df.loc[df.index[:5], "Claim_Amount"] = np.nan
        with tempfile.TemporaryDirectory() as t:
            d, _ = load_claims(csv_with(df, t))
        x, nums, cats = features(d, "screening")
        tr, te = split_indices(d, "stratified", 5)
        d2 = x.copy(); d2.loc[d2.index[te], "Claim_Amount"] = 1e9   # poison held-out rows
        pipe = build("lr", nums, cats, 5, "weighted").fit(d2.iloc[tr], d.Is_Fraud.to_numpy()[tr])
        imp = pipe.named_steps["pre"].named_transformers_["num"].named_steps["impute"]
        col = nums.index("Claim_Amount")
        self.assertAlmostEqual(imp.statistics_[col], float(np.nanmedian(d2.iloc[tr].Claim_Amount)))

    def test_split_manifest_matches_holdout_and_has_no_overlap(self):
        for split in ("stratified", "provider", "temporal"):
            with tempfile.TemporaryDirectory() as t:
                root = Path(t); csv = csv_with(make_demo(300, 11), t, "d.csv")
                r = run(csv, root / "r", kind="generated_demo", split=split, models=("lr",), folds=3, boot=5, seed=11, quick=True)
                idx = pd.read_csv(root / "r" / "split_indices.csv")
                a = set(idx[idx.split == "train"].row_index); b = set(idx[idx.split == "test"].row_index)
                self.assertFalse(a & b); self.assertEqual(len(a) + len(b), 300)
                self.assertEqual(len(b), r["split"]["test_rows"])
                if split == "provider": self.assertEqual(r["split"]["provider_overlap"], 0)

    def test_temporal_split_test_is_strictly_later(self):
        d = make_demo(300, 13)
        with tempfile.TemporaryDirectory() as t:
            d, _ = load_claims(csv_with(d, t))
        tr, te = split_indices(d, "temporal", 0)
        self.assertLessEqual(d.Claim_Submission_Date.iloc[tr].max(), d.Claim_Submission_Date.iloc[te].min())

    @unittest.skipUnless(HAS("imblearn", "xgboost"), "optional packages not installed")
    def test_all_five_models_and_smotenc_balance_counts(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); csv = csv_with(make_demo(400, 17), t, "d.csv")
            r = run(csv, root / "r", kind="generated_demo", balance="smotenc",
                    models=("lr", "dt", "rf", "svm", "xgb"), folds=3, boot=5, seed=17, quick=True)
            self.assertEqual(set(r["models"]), {"lr", "dt", "rf", "svm", "xgb"})
            self.assertIn("SMOTENC", r["class_counts"]["balancing_note"])
            self.assertEqual(len(r["paired_vs_selected"]), 4)
            m = json.loads((root / "r" / "metrics.json").read_text())
            for v in m["paired_vs_selected"].values():
                self.assertIn("p_holm", v["mcnemar_at_cv_thresholds"])
            self.assertTrue((root / "r" / "calibration.png").is_file())

    def test_temporal_run_selects_on_forward_chaining_cv(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); csv = csv_with(make_demo(400, 19), t, "d.csv")
            r = run(csv, root / "r", kind="generated_demo", split="temporal", models=("lr", "rf"), folds=3, boot=5, seed=19, quick=True)
            self.assertEqual(r["split"]["strategy"], "temporal")


class ArgumentTests(unittest.TestCase):
    def test_run_rejects_bad_arguments(self):
        with tempfile.TemporaryDirectory() as t:
            csv = csv_with(make_demo(200, 1), t, "d.csv")
            base = dict(kind="generated_demo", quick=True, boot=5, folds=3)
            with self.assertRaises(ValueError): run(csv, Path(t) / "a", **{**base, "kind": "mystery"})
            with self.assertRaises(ValueError): run(csv, Path(t) / "b", **{**base, "models": ("lr", "lr")})
            with self.assertRaises(ValueError): run(csv, Path(t) / "c", **{**base, "folds": 1})
            with self.assertRaises(ValueError): features(make_demo(120, 1), "nonsense")

    def test_demo_rejects_tiny_fixture(self):
        with self.assertRaises(ValueError): make_demo(10)


class MetricTests(unittest.TestCase):
    def test_review_budget(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]); p = np.linspace(1, 0, 10)
        r = review_budget(y, p, (0.2,))["top_20pct"]
        self.assertEqual((r["reviewed"], r["true_positives"], r["precision"], r["recall"]), (2, 2, 1.0, 1.0))
        self.assertAlmostEqual(r["lift"], 5.0)

    def test_calibration_perfect_and_bad(self):
        y = np.array([0] * 50 + [1] * 50); self.assertAlmostEqual(calibration(y, y.astype(float), 2)["ece"], 0.0)
        self.assertGreater(calibration(y, 1 - y.astype(float), 2)["ece"], .9)

    def test_cluster_bootstrap_and_paired(self):
        rng = np.random.default_rng(0); y = rng.integers(0, 2, 200); g = rng.integers(0, 20, 200)
        good = y + rng.normal(0, .3, 200); bad = rng.random(200)
        ci = cluster_bootstrap_ci(y, good, g, 1, 40)
        self.assertLess(ci["roc_auc"]["low"], ci["roc_auc"]["high"]); self.assertEqual(ci["clusters"], 20)
        d = paired_bootstrap_diff(y, good, bad, 1, 40, g)
        self.assertGreater(d["roc_auc_diff"]["estimate"], 0); self.assertEqual(d["resampling_unit"], "group")
        self.assertEqual(paired_bootstrap_diff(y, good, bad, 1, 10)["resampling_unit"], "claim")
        with self.assertRaises(ValueError): cluster_bootstrap_ci(y, good, g, 1, 0)
        with self.assertRaises(ValueError): bootstrap_ci(y, good, 1, 0)

    def test_mcnemar_and_holm(self):
        y = np.array([1] * 10 + [0] * 10)
        r = mcnemar_exact(y, y, 1 - y)
        self.assertEqual(r["a_wrong_b_correct"], 0); self.assertLess(r["p_value"], .01)
        self.assertEqual(mcnemar_exact(y, y, y)["p_value"], 1.0)
        self.assertEqual(holm_adjust([.01, .04, .03]), [.03, .06, .06])

    def test_bi_denominators(self):
        d = make_demo(200, 2); d["Claim_Submission_Date"] = pd.to_datetime(d.Claim_Submission_Date)
        raw, bi = bi_tables(d, np.linspace(0, 1, 200), .5)
        seg = bi[bi.dimension == "Insurance_Type"]
        self.assertEqual(int(seg.claims.sum()), 200)
        self.assertTrue(np.allclose(seg.flagged_rate, seg.flagged / seg.claims))


class CliAndDashboardTests(unittest.TestCase):
    def cli(self, *args):
        with mock.patch.object(sys, "argv", ["claims_xai", *args]), contextlib.redirect_stdout(io.StringIO()) as out:
            main()
        return out.getvalue()

    def test_cli_demo_train_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as t:
            csv, out = str(Path(t) / "f.csv"), str(Path(t) / "run")
            self.assertIn("artificial", self.cli("demo", "--out", csv, "--rows", "300"))
            with self.assertRaises(FileExistsError): self.cli("demo", "--out", csv)
            self.assertIn("trained", self.cli("train", "--csv", csv, "--kind", "generated_demo", "--out", out,
                                              "--models", "lr", "--quick", "--folds", "3", "--boot", "5"))
            with self.assertRaises(FileExistsError):
                self.cli("train", "--csv", csv, "--kind", "generated_demo", "--out", out, "--models", "lr", "--quick")

    @unittest.skipUnless(HAS("shap"), "SHAP not installed")
    def test_explain_refuses_changed_dataset(self):
        from claims_xai.explain import explain
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); csv = csv_with(make_demo(300, 23), t, "d.csv")
            run(csv, root / "r", kind="generated_demo", models=("rf",), folds=3, boot=5, seed=23, quick=True)
            csv2 = csv_with(make_demo(300, 24), t, "e.csv")
            with self.assertRaises(ValueError): explain(csv2, root / "r", 5)
            with self.assertRaises(ValueError): explain(csv, root / "r", 0)

    @unittest.skipUnless(HAS("shap"), "SHAP not installed")
    def test_shap_additivity_recorded(self):
        from claims_xai.explain import explain
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); csv = csv_with(make_demo(300, 29), t, "d.csv")
            run(csv, root / "r", kind="generated_demo", models=("rf",), folds=3, boot=5, seed=29, quick=True)
            explain(csv, root / "r", 15)
            m = json.loads((root / "r" / "shap_manifest.json").read_text())
            self.assertLess(m["max_additivity_error"], 1e-5); self.assertEqual(m["data_kind"], "generated_demo")
            for f in ("shap_bar.png", "shap_beeswarm.png", "shap_local.png", "shap_importance.csv"):
                self.assertTrue((root / "r" / f).is_file(), f)

    @unittest.skipUnless(HAS("streamlit"), "Streamlit not installed")
    def test_dashboard_renders_with_and_without_runs(self):
        from streamlit.testing.v1 import AppTest
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as t:
            try:
                os.chdir(t)
                at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
                self.assertFalse(at.exception); self.assertTrue(at.info)
                csv = csv_with(make_demo(300, 31), t, "d.csv")
                run(csv, Path(t) / "runs" / "demo", kind="generated_demo", models=("lr",), folds=3, boot=5, seed=31, quick=True)
                at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.metric), 4)
                self.assertTrue(any("generated_demo" in w.value for w in at.warning))
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
