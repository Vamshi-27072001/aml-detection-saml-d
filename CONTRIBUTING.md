# Contributing

Thanks for considering a contribution. This project ships a single end-to-end
AML detection pipeline; the bar for changes is correctness and reproducibility.

## Ground rules

1. **Reproducibility first.** Any change to features, models, or thresholds must
   not silently move the headline metrics in [README.md](README.md). If a metric
   moves on purpose, update the README + [outputs/model_card.md](outputs/model_card.md)
   in the same PR.
2. **No dataset in commits.** `SAML-D.csv` (~1 GB) and the regenerable parquet
   caches under `outputs/` are gitignored. Do not add them.
3. **Python 3.11.** Many ML libraries lack 3.14 wheels at time of writing; the
   pinned environment is the supported one.
4. **One feature per PR.** Velocity, graph, and target-encoding changes have
   subtle interactions — keep PRs reviewable.

## Local setup

```bash
git clone https://github.com/Vamshi-27072001/aml-detection-saml-d.git
cd aml-detection-saml-d

# Download SAML-D.csv from Kaggle and place at repo root.
# https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml

uv venv --python 3.11 .venv          # or: python -m venv .venv
.venv\Scripts\activate               # Windows
# source .venv/bin/activate          # macOS / Linux
uv pip install -r requirements.txt   # or: pip install -r requirements.txt

python saml.py                       # full pipeline -> outputs/
streamlit run dashboard.py           # triage UI
```

A cold run takes ~25 minutes on a 16 GB Windows laptop; cache-warm runs are
~10 minutes.

## What good PRs look like

- **Feature additions** — add the feature in `step2_features`, register it in
  `FEATURE_COLS`, and add a plain-English mapping in `SHAP_EN` so the triage
  sheet stays readable.
- **Model changes** — keep the rank-averaged ensemble interface intact
  (`step3_model` returns `score_ens`); the dashboard and SHAP step depend on it.
- **Threshold / operating-point changes** — justify in the PR body with the
  alert-volume / recall trade-off, not just metric improvement.
- **Dashboard changes** — verify the dashboard loads against a freshly
  regenerated `outputs/scored_test.parquet`.

## What to include in your PR description

- The motivation in one sentence.
- The before/after numbers for **PR-AUC, recall at operating threshold, FPR,
  and alert-volume reduction vs the $5,000 baseline** if you touched
  modelling.
- A note on whether [outputs/model_card.md](outputs/model_card.md) needs to be
  re-generated.
- Confirmation that you ran `python saml.py` end-to-end without errors.

## Reporting bugs

Open an issue with:

- Python version + OS.
- The full command you ran.
- The traceback (full, not summarised).
- The SAML-D row count you sampled (`SAMPLE_N` value in `saml.py`).

## Code of conduct

By participating you agree to abide by the
[Code of Conduct](CODE_OF_CONDUCT.md).
