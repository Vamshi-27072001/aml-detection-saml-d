


<div align="center">

# AML Detection on SAML-D

**Production-style anti-money-laundering pipeline — 96% fewer alerts than the legacy `Amount > $5,000` rule, every flag SHAP-explainable to a regulator.**

[![License: MIT](https://img.shields.io/badge/License-MIT-FFB000.svg?style=flat-square)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-006400?style=flat-square)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3+-2E933C?style=flat-square)](https://lightgbm.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-explainable-C8102E?style=flat-square)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NetworkX](https://img.shields.io/badge/NetworkX-graph_features-0B1E3F?style=flat-square)](https://networkx.org/)
[![PR-AUC](https://img.shields.io/badge/PR--AUC-0.905-FFB000?style=flat-square)](outputs/metrics.csv)
[![Alert reduction](https://img.shields.io/badge/Alert%20volume%20vs%20%245K%20rule-%E2%88%9296.1%25-2E933C?style=flat-square)](outputs/metrics.csv)

</div>

![AML triage dashboard](docs/linkedin_dashboard.png)

A production-style **Anti-Money Laundering (AML)** detection pipeline on
the [SAML-D synthetic dataset](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml)
(9.5M transactions, 28 typologies). Goes from raw CSV to triaged alerts
with per-transaction SHAP explanations, plus a Streamlit triage
dashboard, in a single script.

> **What it shows:** how to cut alert fatigue from a naive "Amount >
> $5,000" rule by using gradient-boosted ensembles on velocity, graph and
> isolation-forest features — while keeping every flag explainable to a
> regulator.

## Headline results

| Metric | Value |
|---|---|
| XGBoost PR-AUC | **0.905** |
| Ensemble PR-AUC | 0.883 |
| Ensemble ROC-AUC | 0.984 |
| Precision @ top-1% of scored txns | **100%** |
| Top-100 alert hit rate | **100%** |
| Recall @ operating threshold | 85.0% |
| False positive rate @ operating threshold | 0.63% |
| Alert volume vs `Amount > $5,000` baseline | **96.1% reduction** (2,301 vs 59,091 on 100K holdout) |
| Estimated investigator hours saved | ~336 hrs/week (15 min/alert · 200→8 alerts/day · 7 days) |

(500K stratified sample of SAML-D, 80/20 holdout, Python 3.11.)

## Documentation

| Document | Audience | Format |
|---|---|---|
| **[Public technical report](docs/PUBLIC_REPORT.md)** ([PDF](docs/PUBLIC_REPORT.pdf)) | External — recruiters, reviewers, regulators | Formal, embedded charts, full citations |
| **[Deep dive](docs/DEEP_DIVE.md)** ([PDF](docs/DEEP_DIVE.pdf)) | Engineers / reviewers wanting full design rationale | Plain English: every feature, every KPI, every design choice explained |
| [Model card](outputs/model_card.md) | Compliance / Model risk management | 1-page governance summary |

Author: **Vamshi Yadav** · 2026-05-21

---

## Pipeline at a glance

```
SAML-D.csv  ─▶  500K stratified sample  ─▶  Step 1: EDA (8 charts)
                                          │
                                          ▼
                          Step 2: feature engineering
                          • velocity (rolling 1h / 24h)
                          • amount / round-number / sub-$10k
                          • geography & corridor flags
                          • currency mismatch
                          • NetworkX out/in degree + sampled betweenness
                          • IsolationForest anomaly score
                          • target encoding (Bayesian smoothed)
                                          │
                                          ▼
                          Step 3: models
                          • LogReg (baseline)
                          • XGBoost (primary)
                          • LightGBM (challenger)
                          • Rank-averaged ensemble
                                          │
                                          ▼
                          Step 4: SHAP explainability
                          • beeswarm, bar, dependence, waterfalls
                          • plain-English narrative per alert
                                          │
                                          ▼
                          Step 5: investigator triage sheet (top-100 CSV)
                                          │
                                          ▼
                          Step 6: Streamlit dashboard
                                          │
                                          ▼
                          Step 7: 1-page model card
```

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/Vamshi-27072001/aml-detection-saml-d.git
cd aml-detection-saml-d

# 2. Download the dataset (NOT in this repo — too large for GitHub)
#    Kaggle: kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml
#    Place SAML-D.csv at the repo root.

# 3. Create environment (requires Python 3.11 — many ML libs lack 3.14 wheels)
uv venv --python 3.11 .venv         # or: python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS/Linux
uv pip install -r requirements.txt  # or: pip install -r requirements.txt

# 4. Run the full pipeline (writes everything to ./outputs/)
python saml.py

# 5. Launch the triage dashboard
streamlit run dashboard.py
```

---

## Repository layout

```
.
├── saml.py             # End-to-end pipeline (steps 1-7)
├── dashboard.py        # Streamlit triage dashboard
├── requirements.txt
├── LICENSE             # MIT
├── CITATION.cff        # Cites SAML-D paper + this repo
├── .gitignore
├── docs/
│   ├── PUBLIC_REPORT.md / .pdf      # Formal technical report
│   ├── DEEP_DIVE.md    / .pdf       # Full design-rationale walkthrough
│   └── linkedin_dashboard.png       # Showcase image (README hero)
└── outputs/            # Generated on first run
    ├── eda_1_class_balance.png
    ├── eda_2_log_amount.png
    ├── eda_3_payment_type.png
    ├── eda_4_geography.png
    ├── eda_5_currency_mismatch.png
    ├── eda_6_round_number.png
    ├── eda_7_velocity.png
    ├── eda_8_top_accounts.png
    ├── shap_beeswarm.png
    ├── shap_bar.png
    ├── shap_dep_log_amount.png
    ├── shap_dep_txn_count_24h.png
    ├── shap_dep_sender_out_degree.png
    ├── shap_waterfall_1..5.png
    ├── confmat.png
    ├── metrics.csv               # all model PR-AUC / ROC-AUC / P@1%
    ├── typology_recall.csv       # recall per of the 17 typologies
    ├── triage_top100.csv         # ranked investigator queue
    ├── model_card.md             # 1-page model card
    ├── sample.parquet            # cached stratified sample
    ├── features.parquet          # cached engineered features
    └── scored_test.parquet       # holdout + model scores (dashboard input)
```

---

## Engineered features (25)

| Group | Features |
|---|---|
| Amount | `log_amount`, `amount_zscore_sender`, `amount_to_sender_mean_ratio`, `is_round_number`, `is_just_below_threshold` |
| Velocity | `txn_count_1h`, `txn_count_24h`, `txn_volume_24h`, `unique_receivers_24h` |
| Geography | `high_risk_sender`, `high_risk_receiver`, `high_risk_corridor`, `cross_border` |
| Currency | `currency_mismatch` |
| Graph | `sender_out_degree`, `receiver_in_degree`, `sender_betweenness_centrality`, `is_hub_sender`, `is_hub_receiver` |
| Anomaly | `isolation_forest_score` |
| Categorical (target-encoded) | `te_Payment_type`, `te_Payment_currency`, `te_Received_currency`, `te_Sender_bank_location`, `te_Receiver_bank_location` |

High-risk jurisdictions: **Mexico, Turkey, UAE, Morocco, Nigeria, Iran,
Myanmar**.

---

## Results

Metrics, charts and the full model card are produced on every run and
written to [`outputs/`](outputs/). See:

- **[`outputs/metrics.csv`](outputs/metrics.csv)** — PR-AUC, ROC-AUC and
  precision@top-1% for each of LogReg / XGBoost / LightGBM / Ensemble,
  plus the chosen operating threshold and alert-volume reduction vs the
  legacy "Amount > $5,000" rule.
- **[`outputs/typology_recall.csv`](outputs/typology_recall.csv)** —
  recall on each of the 17 suspicious typologies at the operating
  threshold.
- **[`outputs/triage_top100.csv`](outputs/triage_top100.csv)** — the 100
  highest-risk holdout transactions with top-3 SHAP drivers in plain
  English.
- **[`outputs/model_card.md`](outputs/model_card.md)** — 1-page
  governance summary.

---

## Architecture notes

- **Sampling.** The repo runs on a 500K stratified sample (all positives
  kept, negatives down-sampled). The `SAMPLE_N` constant at the top of
  `saml.py` is the single knob.
- **Velocity is vectorized.** `pandas.groupby(...).rolling("1h")`
  dispatches to a Cython implementation — iterating per-sender in pure
  Python is **much** slower and was an early bug.
- **Graph features.** `NetworkX.DiGraph` built once on unique
  sender→receiver edges; `betweenness_centrality` uses `k=2000` sampled
  pivots (the full computation is O(V·E) and intractable on 374K-node
  graphs).
- **Target encoding** is Bayesian-smoothed (`m=20`); for stricter CV
  you'd compute encoders per-fold. The current model card calls this
  out as a known limitation.
- **Explainability.** Every alert exports its top-3 SHAP drivers as
  plain English sentences so SAR narratives are traceable from feature
  contribution back to the underlying transaction.

---

## Hardware

Tested on a Windows 11 laptop, Python 3.11 (uv-managed), 16 GB RAM. End
to end (with cache warm) ~10 minutes; cold start (CSV read + features
+ models + SHAP) ~25 minutes.

---

## Data licensing & citation

This project does **not** redistribute SAML-D. Download it from Kaggle
under its original terms.

If you use this repo, please cite **both** the dataset paper and this
repository (see [`CITATION.cff`](CITATION.cff)):

> Oztas, B., Cetinkaya, D., Adedoyin, F., Budka, M., Dogan, H., & Aksu,
> G. (2023). *Enhancing Anti-Money Laundering: Development of a
> Synthetic Transaction Monitoring Dataset.* IEEE ICEBE.

---

## Limitations & honest caveats

- **Synthetic data.** Numbers below should be read as upper bounds; real
  bank data has drift, adversarial behaviour, and label noise that
  SAML-D does not simulate.
- **Geographic bias.** The hard-coded high-risk list encodes
  institutional risk ratings. Any alert that turns *primarily* on these
  features must be reviewed by a human before SAR filing.
- **No SAR-filing decisions.** The model produces a triage rank, not a
  filing decision. Every flagged transaction must be human-reviewed.

---

## Contributing

Issues and PRs are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the
local setup, the metrics bar any PR has to clear, and the
[Code of Conduct](CODE_OF_CONDUCT.md) we operate under.

---

## License

[MIT](LICENSE).

---

## Author

**Vamshi Yadav Golla** — ML / data engineer, focused on compliance,
risk, and explainable models for regulated industries.

[![GitHub](https://img.shields.io/badge/GitHub-Vamshi--27072001-181717?style=flat-square&logo=github)](https://github.com/Vamshi-27072001)
[![Email](https://img.shields.io/badge/Email-vamshiyadav2783%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:vamshiyadav2783@gmail.com)

If this project was useful, a ⭐ on the repo is appreciated and helps others
find it.
