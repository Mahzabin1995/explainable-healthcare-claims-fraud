# Verification record (16 Dec 2026)

Environment: Windows 11, Python 3.11.9, clean virtualenv; exact versions in `requirements-lock.txt` (numpy 2.4.6, pandas 2.3.3, scikit-learn 1.8.0, matplotlib 3.11.2, xgboost 3.2.0, shap 0.49.1, imbalanced-learn 0.14.2, streamlit 1.68.0). CPU only.

| Check | Result |
|---|---|
| `python -m unittest discover -s tests -v` | 33 tests, 33 passed, 0 failed, 0 skipped (all optional packages installed) |
| `coverage run --branch --source=claims_xai` | 94% total (statements 466, branches 166); lowest: models.py 91%, data.py 92%, metrics.py 91% |
| `python -m compileall -q claims_xai dashboard.py tests` | passed |
| Dashboard | Streamlit `AppTest` renders with no run (info message) and with a run (4 metrics, provenance warning); not checked in a real browser |
| Real-data experiments | five runs completed on the Kaggle file (`run_all.sh`): screening, screening+SMOTENC, retrospective, provider holdout, temporal; plus RF TreeSHAP (additivity error 4.1e-12) |
| First attempt | one run was interrupted by a full disk (OS error 28) and rerun from scratch; no partial output is reported |
| Secret scan | see the release notes of the commit; no token or key is stored in the working tree or git config |
| GitHub Actions | recorded on the Actions tab after the push; not asserted here |

Not verified: GPU/other OS/Python 3.12 locally (CI covers 3.12 on Linux), reproduction of the article's numbers, any real-world data.

Design notes: temporal CV required a manual forward-chaining loop because sklearn's `cross_val_predict` needs a partition; skipped optional-dependency tests so the core CI job stays green without SHAP/Streamlit.
