# Security and responsible use

- **No secrets in Git.** No tokens, Kaggle credentials or `.env` files belong in this repository. `.gitignore` excludes `.env*`, `*kaggle.json`, keys, CSV/parquet data, model binaries and `runs/`. Authenticate with `gh auth login` or a credential helper; never paste a token into a command, issue, log or chat. A token that has appeared in a chat transcript should be treated as exposed and revoked.
- **Model files.** `*.joblib` artifacts are pickles. Load only files you created locally; `explain` verifies the SHA-256 recorded in `manifest.json` before loading. Never load a model from an untrusted source.
- **Data.** The only dataset used is the synthetic Kaggle claims file (CC0). Do not point this code at real PHI/claims data without a privacy, legal and fairness review.
- **Decision use.** Scores and SHAP values support prioritising human review. They are not evidence of wrongdoing and must not trigger automatic denial, sanctions or accusations.
- **Reporting a vulnerability.** Open a private security advisory on the repository, or contact the maintainer listed on the GitHub profile.
