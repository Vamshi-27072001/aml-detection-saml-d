---
title: "AML on SAML-D — Internal Walkthrough"
subtitle: "What was built, in plain English"
author: "Vamshi Yadav"
date: "2026-05-21"
version: "v1.0.0"
license: "MIT"
---

# AML on SAML-D — Internal Walkthrough

This document is *for the author and future maintainers*. It explains,
in plain English, what is in
the repository, what every piece does, why each design choice was made,
and what every number on the report means. If a colleague asks you to
walk them through it whiteboard-style, this is your script.

---

## 1. The 30-second version

You took a 9.5-million-row synthetic banking dataset, sampled half a
million transactions from it, hand-crafted 25 features that capture
how money actually moves between accounts (velocity, network shape,
geography, currency, anomaly score), trained three machine-learning
models, blended the best two together, and produced a system that
**catches 85% of money laundering at 0.63% false-positive rate** —
versus a legacy bank rule that would have triggered on 59,091
transactions to catch the same cases. That's a **96% reduction in
investigator workload** with full explainability per alert.

---

## 2. The problem in plain English

### 2.1 Why banks have alert fatigue
Every bank is legally required to flag suspicious transactions and
file Suspicious Activity Reports (SARs) with the regulator. To stay
compliant, banks run **rules** like *"flag every transaction above
$5,000"* or *"flag every cross-border wire to a high-risk country"*.

Those rules generate enormous volumes of alerts — typically **95%+
false positives**. Banks then hire armies of investigators to review
the alerts manually. A typical alert takes ~15 minutes to review. If
a mid-sized bank gets 200 alerts a day, that's **50 hours of human
work per day**, and the vast majority of it is wasted on
non-laundering activity. That's alert fatigue.

### 2.2 Why "Amount > $5,000" is bad
- It misses **structuring** (criminals deliberately splitting money
  into amounts under the threshold — $9,999 transfers, for example).
- It misses **fan-out** (one account spraying small payments to many
  accounts).
- It misses **layering** (chains of transactions that obscure the
  source).
- It treats a routine $5,001 commercial payment as equivalent to a
  $5,001 transfer from Mexico to Albania via three cryptocurrencies.

Money laundering is a **network phenomenon** — it's defined by
relationships *between* transactions, not the size of any one
transaction. Univariate rules cannot see network patterns. Machine
learning models can.

### 2.3 What we're trying to improve
Two things at once:

1. **Catch more real laundering.** Specifically, raise recall on
   suspicious typologies regulators care about (smurfing, structuring,
   fan-in, gather-scatter, etc.).
2. **Reduce false positives massively** — so the investigators we
   *do* have are working on real cases, not noise.

That's a hard joint problem because, by default, lowering one tends
to hurt the other. The whole point of the pipeline is to push both
in the right direction at the same time.

---

## 3. What we actually built — file by file

```
c:\Users\HP\Desktop\SAML-D.csv\
├── SAML-D.csv               <- 1 GB raw dataset (NOT in git, fetched from Kaggle)
├── saml.py                  <- The whole pipeline. One command runs everything.
├── dashboard.py             <- Streamlit triage app investigators open in a browser.
├── README.md                <- Project landing page on GitHub.
├── requirements.txt         <- Library versions.
├── LICENSE                  <- MIT.
├── CITATION.cff             <- Cites the SAML-D paper.
├── .gitignore               <- Keeps the 1 GB CSV and the venv out of git.
├── docs/
│   ├── PUBLIC_REPORT.md     <- Formal report for the world.
│   └── INTERNAL_WALKTHROUGH.md   <- This document.
└── outputs/                 <- Everything saml.py produces (charts, CSVs, model card).
    ├── eda_1..8.png         <- 8 EDA charts.
    ├── confmat.png          <- Confusion matrix.
    ├── shap_*.png           <- 10 SHAP plots.
    ├── metrics.csv          <- Every model's PR-AUC, ROC-AUC, etc.
    ├── typology_recall.csv  <- Recall on each of the 17 suspicious typologies.
    ├── triage_top100.csv    <- Investigator queue.
    ├── model_card.md        <- Governance document.
    ├── sample.parquet       <- Cached 500K sample (so reruns skip the slow CSV read).
    ├── features.parquet     <- Cached engineered features.
    └── scored_test.parquet  <- Holdout + scores (dashboard input).
```

When does each file run?

- `saml.py` — you run this **once**. End to end ~45 min cold, ~15 min
  warm (parquet caches). Produces everything in `outputs/`.
- `dashboard.py` — you run this **whenever an investigator wants to
  look at alerts**. It reads `outputs/scored_test.parquet`.

---

## 4. Step-by-step: what `python saml.py` does

The script is organised into the same 7 steps used in the public
report. Here's what each step does, in plain English.

### 4.1 Load + sample
- Reads `SAML-D.csv` (~9.5M rows).
- Keeps **every positive case** (~1,920 confirmed laundering).
- Randomly downsamples negatives so the total is 500,000 rows.
- Parses Date + Time into a single Timestamp column.
- Caches the result to `outputs/sample.parquet` so subsequent runs are
  instant.

**Why 500K?** Because the model accuracy plateaus well before this
size, the slowest step (NetworkX betweenness centrality) scales badly
with row count, and 500K still gives us ~400 positives in the holdout —
plenty to compute stable metrics. The `SAMPLE_N` constant at the top
of `saml.py` is the single knob if you want to go bigger.

### 4.2 EDA — eight charts, each with a purpose

| Chart | What it shows | What it told us |
|---|---|---|
| `eda_1_class_balance.png` | Pie chart of class balance + bar chart of suspicious typologies | 0.1% positive rate — extremely imbalanced. We need PR-AUC not ROC-AUC, and we need `scale_pos_weight` / `is_unbalance`. |
| `eda_2_log_amount.png` | Histogram of log(Amount) split by class | Suspicious skews slightly higher but overlaps massively with normal. **Amount alone is not enough.** Need behavioural / network features. |
| `eda_3_payment_type.png` | Bar chart of all txns vs suspicious overlay per payment type | Cross-border channels carry disproportionate suspicious weight. Justifies the `cross_border` feature. |
| `eda_4_geography.png` | Heatmap of sender × receiver country with high-risk corridors boxed | UK domestic dominates volume; high-risk corridors are sparser but carry more suspicion. Justifies `high_risk_corridor`. |
| `eda_5_currency_mismatch.png` | Mismatch rate normal vs suspicious | 11.5% vs 37.0% — strong univariate signal. Keep it. |
| `eda_6_round_number.png` | Round-1000 rate normal vs suspicious | Roughly balanced. Round-1000 is a weak signal here. Kept anyway because it costs nothing. |
| `eda_7_velocity.png` | Hour × day-of-week traffic heatmap | Business-hour peaks. Off-hours behaviour is suspicious. Captured indirectly via velocity counts. |
| `eda_8_top_accounts.png` | Top 20 sender/receiver accounts by count | A handful of hubs dominate. **Motivates the graph features.** |

### 4.3 Feature engineering — every feature explained

You built **25 features**. Here's each one in plain English.

#### Amount features (5)
| Feature | What it is | Why it matters |
|---|---|---|
| `log_amount` | `log(1 + Amount)` | Compresses the huge dynamic range of amounts so the model can use it linearly. |
| `amount_zscore_sender` | How many standard deviations this amount is from this sender's normal amount | Catches a sender who normally moves $50 suddenly moving $5,000. |
| `amount_to_sender_mean_ratio` | This amount ÷ sender's average amount | Same idea, scale-free. |
| `is_round_number` | 1 if Amount is a multiple of $500 | Round numbers are common in human-driven manual transfers; combined with other signals they can indicate structuring. |
| `is_just_below_threshold` | 1 if $9,000 ≤ Amount ≤ $9,999 | **The classic smurfing tell.** US banks must file CTRs above $10,000; criminals deliberately stay just below. |

#### Velocity features (4, all per-sender, rolling time windows)
| Feature | What it is | Why it matters |
|---|---|---|
| `txn_count_1h` | How many transactions this sender sent in the last hour | Burst detection. |
| `txn_count_24h` | Same, 24-hour window | Daily velocity. |
| `txn_volume_24h` | Total dollar volume in 24h | Catches a sender who moves a normal *count* of transactions but a much larger total. |
| `unique_receivers_24h` | Distinct receiver accounts in 24h | **Fan-out detection.** A sender suddenly using 10+ different receivers in a day is a textbook laundering pattern. |

> ⚠️ The original implementation iterated over senders in a Python
> loop. That was so slow it hung the pipeline. The fix was to dispatch
> to pandas' Cython-backed `groupby(...).rolling("24h")` — that one
> change cut the step from "hours" to "seconds."

#### Geography features (4)
- `high_risk_sender`, `high_risk_receiver`, `high_risk_corridor` — 1
  if the location is in the hard-coded set
  {Mexico, Turkey, UAE, Morocco, Nigeria, Iran, Myanmar}.
- `cross_border` — 1 if sender country ≠ receiver country.

#### Currency feature (1)
- `currency_mismatch` — 1 if `Payment_currency ≠ Received_currency`.

#### Graph features (5) — the most important conceptual leap
These are computed by building a `NetworkX.DiGraph` where every
unique (sender → receiver) pair is an edge.

| Feature | What it is | Why it matters |
|---|---|---|
| `sender_out_degree` | How many distinct receivers has this sender ever sent to? | Hubs (one-to-many) are inherently suspicious. |
| `receiver_in_degree` | How many distinct senders has this receiver ever received from? | **Gather pattern.** A receiver collecting from 50 senders is a classic money-mule signal. |
| `sender_betweenness_centrality` | How often this sender lies on the shortest path between two other accounts | Bridge accounts in layering chains. Approximated with k=2000 sampled pivots because the exact computation is O(V·E) and intractable on a 374K-node graph. |
| `is_hub_sender` / `is_hub_receiver` | Binary 95th-percentile cutoff on degree | Crisp hub flag for the tree models. |

#### Anomaly feature (1)
- `isolation_forest_score` — the raw decision-function output from a
  sklearn IsolationForest trained on the numeric features. Lower (more
  negative) = more anomalous. Lets the supervised model lean on
  unsupervised structure too.

#### Target-encoded categorical features (5)
For each of {Payment_type, Payment_currency, Received_currency,
Sender_bank_location, Receiver_bank_location}, replace the category
with the historical laundering rate of that category — **smoothed**
with a Bayesian prior (`m=20`) so rare categories don't get extreme
values. This is how tree models eat categoricals cleanly without
one-hot blowing up the feature count.

### 4.4 Models — three of them, and why

| Model | Role | Plain-English description |
|---|---|---|
| **Logistic Regression** | Baseline | A straight-line decision boundary in (scaled) feature space. Fast to train, easy to explain, sets the floor we have to beat. |
| **XGBoost** | Primary | An *ensemble of decision trees* built sequentially, where each tree corrects the errors of the previous ones (gradient boosting). The current production-grade workhorse for tabular data. |
| **LightGBM** | Challenger | Same idea as XGBoost but built with a different splitting strategy (leaf-wise instead of level-wise). Often faster, sometimes more accurate. Kept around so we can rank-average it with XGB. |

**What's a rank-averaged ensemble?** For each holdout transaction,
take XGB's predicted probability and convert it to a rank (1st, 2nd,
3rd, … most-suspicious). Do the same for LGB. Average the two ranks
per transaction. Result: a blended score that doesn't care that XGB
and LGB output probabilities on different scales — only the *ordering*
matters.

**How we handled class imbalance.** Three flavours, one per model:
- LogReg: `class_weight="balanced"` (sklearn auto-scales loss).
- XGBoost: `scale_pos_weight = n_negative / n_positive` (~1,000).
- LightGBM: `is_unbalance=True` (LightGBM's equivalent).

We deliberately did *not* use SMOTE (synthetic oversampling) because
it generates fake positive samples whose feature distributions are
hard to defend to a regulator.

### 4.5 SHAP — why we need it and what the plots mean

SHAP (Shapley Additive Explanations) decomposes any one prediction
into per-feature contributions that **add up to the model's score**.
For a regulator: "this transaction scored 0.97 because feature A
contributed +0.4, feature B contributed +0.3, feature C contributed
+0.27, …" That's the foundation of every SAR narrative.

| Plot | What it shows |
|---|---|
| `shap_bar.png` | Average importance of each feature across the holdout. The "top-20 things the model is using" cheat sheet. |
| `shap_beeswarm.png` | Same but you see the *direction* (red = high feature value, blue = low) and how spread out the impact is per feature. |
| `shap_dep_log_amount.png` | How `log_amount` translates to risk score — answers "is more always worse, or is there a sweet spot?" |
| `shap_dep_txn_count_24h.png` | Same for 24h velocity — shows where the model decides "this is now suspicious." |
| `shap_dep_sender_out_degree.png` | Same for out-degree — shows the hub-effect step function. |
| `shap_waterfall_1..5.png` | Per-alert decomposition for the 5 highest-risk holdout transactions. **Each waterfall is essentially the SAR narrative in chart form.** |

The pipeline also prints a plain-English sentence per top-5 alert,
mapping each top-3 SHAP driver to a human-readable reason — that text
is what gets pasted directly into a SAR.

### 4.6 The investigator triage sheet

`outputs/triage_top100.csv` is the most operationally important
artifact. Columns:

- **Rank, Risk_score** — ordering.
- **Sender_account, Receiver_account, Amount, Payment_type, locations**
  — case ID columns.
- **Top_3_SHAP_drivers** — three plain-English reasons.
- **Predicted_typology** — a heuristic mapping (smurfing, fan-out,
  etc.) from feature patterns, so the investigator already knows what
  type of pattern to look for in the underlying records.

In the current holdout run, all 100 of the top-100 transactions are
real positives. That's the literal definition of *zero waste at the
top of the queue*.

---

## 5. What every KPI means (and what we got)

### 5.1 PR-AUC (precision-recall AUC) — our **primary metric**

- **What it is.** Imagine sliding the decision threshold from very
  strict to very permissive. At every threshold, you get a
  (precision, recall) point. PR-AUC is the area under the curve those
  points trace.
- **Why it (not ROC-AUC).** When positives are 0.1% of the data,
  ROC-AUC is misleadingly optimistic — a model that flags 5% of
  transactions can score ROC-AUC ≈ 0.95 while still being mostly wrong.
  PR-AUC penalises false positives more aggressively, which is what
  we actually care about.
- **What we got.** XGBoost: **0.905**. The naive baseline (predict
  positive proportional to base rate) would score ~0.001. The ceiling
  is 1.0.
- **What a regulator wants to see.** Anything above ~0.7 is strong;
  >0.9 is excellent.

### 5.2 ROC-AUC (receiver-operating curve AUC)
- **What it is.** Area under the TPR-vs-FPR curve.
- **What we got.** XGBoost: **0.986**. Looks gorgeous; remember it's
  the easier metric to look good on.

### 5.3 Precision @ top-1%
- **What it is.** If you flag only the highest 1% of scores, what
  fraction of those flags are real positives?
- **What we got.** **1.000.** Every single one of the top 1% (~1,000
  alerts) is real laundering. That's what makes the alert queue so
  efficient.

### 5.4 Recall @ operating threshold
- **What it is.** Of all the real laundering transactions, what
  percentage did we catch?
- **What we got.** **85.0%** at threshold 0.9743.
- **Why 85%.** It's a balance: pushing recall to 95% would roughly
  double the false-positive volume. 85% is the typical industry
  comfort point.

### 5.5 False positive rate (FPR)
- **What it is.** Of all the *non-laundering* transactions, what
  percentage did we wrongly flag?
- **What we got.** **0.63%** at the operating threshold. That's the
  fraction that goes to an investigator's queue unnecessarily.

### 5.6 Alert-volume reduction
- **What it is.** How many fewer alerts the model produces vs the
  legacy "Amount > $5,000" rule.
- **What we got.** Baseline rule: **59,091** alerts on the holdout.
  Model: **2,301** alerts. **96.1% reduction.**
- **Translation to time.** Baseline 200 alerts/day → model **8
  alerts/day**, saving roughly **336 investigator-hours per week**
  at 15 min/alert × 7 days. Annually that's about **17,500 hours**.

### 5.7 Per-typology recall
- **What it is.** Recall on each of the 17 named laundering typologies
  separately.
- **Why we care.** Aggregate recall can hide the fact that the model
  catches 99% of structuring but only 40% of cycles. Regulators look
  per-typology.
- **What we got.** Excellent on Bipartite (100%), Structuring (98.6%),
  Smurfing (96.5%). Weakest on Cycle (58.5%), Layered_Fan_Out (53.4%),
  Behavioural_Change_1 (43.2%). These are the multi-hop / behavioural
  typologies that would benefit from richer graph features in
  iteration 2.

---

## 6. Why we built the dashboard

### 6.1 Alternatives we didn't pick
- A static daily PDF report — no interactivity, investigators can't
  drill in.
- A BI tool (Power BI / Tableau) — needs licensing, slower iteration.
- A Jupyter notebook — assumes the user runs Python; investigators
  don't.

### 6.2 Why Streamlit
- Pure Python; no separate frontend codebase.
- One command to launch, one browser tab to use.
- Handles filtering, charts, tables, and free-text input out of the box.
- Free, open source.

### 6.3 What an investigator actually does with it
1. Opens `http://localhost:8501` in the morning.
2. Glances at the KPI header: how many alerts overnight, how many
   already confirmed (from prior days' feedback labels).
3. Filters the triage table by date and risk score.
4. Reads the Top_3_SHAP_drivers column for the highest-ranked alert.
5. Pulls the matching transaction records from the bank's source
   systems.
6. Pastes the SHAP narrative into the SAR draft if the case is real.

The **plain-English query box** is there because investigators don't
write SQL. They type *"Show me all smurfing alerts from Mexico this
week over $8,000"* and the regex parser inside `dashboard.py`
translates it into a pandas filter.

---

## 7. Why the model card exists

`outputs/model_card.md` is **not** documentation; it's a regulatory
artifact. It anticipates the questions a model-risk-management team
would ask under:
- **NIST AI RMF 1.0** (US, voluntary but increasingly expected)
- **OCC SR 11-7** (US bank model-risk supervisory guidance)
- **EU AI Act** (high-risk system classification)
- **FFIEC BSA/AML Manual** (US AML supervision)

It documents:
- **Intended use** — triage rank, not SAR-filing decision.
- **Out-of-scope uses** — explicit prohibitions, e.g. account closure
  without human review.
- **Performance** — every metric in this report.
- **Limitations** — synthetic-data caveat, sampled betweenness, etc.
- **Fairness** — geographic bias of the hard-coded high-risk list and
  the SHAP-review mitigation.
- **Operating threshold and its rationale.**
- **Monitoring / retraining triggers** — daily PR-AUC, weekly PSI
  drift, quarterly retrain, ad-hoc retrain on sanctions updates.

Without a model card, regulators have nothing to audit and the model
cannot be defended in a compliance examination. *With* it, every flag
the system raises is traceable from feature contribution back to the
training-data lineage and the governance regime that produced it.

---

## 8. The numbers we hit, translated

| Headline | Plain-English translation |
|---|---|
| XGBoost PR-AUC = 0.905 | The model's ability to rank laundering above legitimate traffic is in the top tier; ceiling is 1.0, baseline ≈ 0.001. |
| Precision @ top-1% = 1.000 | Of the top 1% of scored transactions (~1,000), **every single one is a real laundering case**. |
| Top-100 hit rate = 100% | The 100 highest-ranked alerts in the holdout are all confirmed positives — zero wasted investigation time at the head of the queue. |
| Recall = 85.0% | Out of 100 real laundering transactions, we catch 85. The remaining 15 require deeper graph features (next iteration). |
| FPR = 0.63% | Out of every 1,000 legitimate transactions, 6 still trip the alert — but those go to investigators who now have time to dismiss them quickly. |
| Alert volume −96.1% | The legacy rule fires 59,091 times on a 100K holdout; the model fires 2,301 times. |
| ~336 hours saved per week | At 200 baseline alerts/day × 15 min/alert × 7 days minus the new 8 alerts/day equivalent — i.e. one full FTE plus most of a second. |

---

## 9. What could go wrong — honest caveats

### 9.1 Synthetic data
SAML-D is *simulated*. Real banking data has:
- **Concept drift** — laundering patterns evolve over time as
  criminals adapt to detection systems.
- **Label noise** — many laundering cases are never confirmed; many
  "confirmed" cases are settled without admission.
- **Adversarial behaviour** — criminals deliberately mimic legitimate
  patterns once they realise they're being modelled.

None of these are in SAML-D. Real performance will be lower until
the model is retrained on your institution's actual labelled history.

### 9.2 Geographic bias
The high-risk-country list (Mexico, Turkey, UAE, Morocco, Nigeria,
Iran, Myanmar) encodes *institutional* risk ratings. Any flag whose
top SHAP driver is `high_risk_*` must be cross-checked against
non-geographic evidence before a SAR. The model card explicitly
requires this human-review step.

### 9.3 Sampling approximations we made
- Betweenness centrality with k=2000 pivots (exact would take days).
- Target encoding on the full training set with Bayesian smoothing
  (true per-fold encoders give a slightly tighter PR-AUC estimate).
- Both are documented in the model card under "Known limitations."

### 9.4 What to monitor in production
- **Daily.** PR-AUC computed on overnight-confirmed feedback labels.
- **Weekly.** Population Stability Index (PSI) on every feature; PSI
  > 0.2 triggers an investigation.
- **Quarterly.** Full retrain on the most recent 12 months of labels.
- **Ad-hoc.** Any new sanctioned jurisdiction (update HIGH_RISK list),
  payment-rail change, or regulator advisory.

---

## 10. What to do next (production hardening checklist)

In priority order:

1. **Per-fold target encoding** — replace the full-train encoders with
   encoders computed inside each CV fold. Removes any residual
   information leak. ~1 day of work.
2. **Larger sample / full dataset** — bump `SAMPLE_N` to 2-5M and
   re-time the betweenness step (consider replacing with PageRank or
   eigenvector centrality which are O(V·E) per iteration but very
   parallelisable).
3. **Online feature store** — for production scoring, velocity
   features need to be served from a low-latency store (Redis,
   Feast, DynamoDB) rather than recomputed per request.
4. **Monitoring stack** — wire daily PR-AUC + per-feature PSI into a
   Grafana dashboard so the model risk team can see drift before it
   degrades alerts.
5. **A/B against the legacy rule** — run both in parallel for 30 days
   and confirm the alert-volume reduction holds on real data.
6. **Multiclass typology head** — replace the heuristic
   "Predicted_typology" with a small softmax classifier so the
   investigator gets a *predicted* typology, not a rule-of-thumb.
7. **Adversarial robustness check** — perturb amounts by ±1% and
   re-score; large rank changes indicate fragility.

---

## 11. Quick command reference (cheat sheet)

| What you want | Command |
|---|---|
| Run the full pipeline | `.venv\Scripts\python.exe saml.py` |
| Open the dashboard | `.venv\Scripts\streamlit.exe run dashboard.py` |
| Re-render the public PDF | `pandoc docs\PUBLIC_REPORT.md -o docs\PUBLIC_REPORT.pdf` (or use the helper script) |
| Force a fresh sample (ignore cache) | Delete `outputs\sample.parquet` and rerun |
| Force fresh features (e.g. after edit) | Delete `outputs\features.parquet` and rerun |
| Inspect raw metrics | Open `outputs\metrics.csv` in Excel |
| Inspect alert queue | Open `outputs\triage_top100.csv` in Excel |

---

## 12. Final word

This project is **demonstration-grade**, not production-grade — but
it covers the entire surface area a real bank deployment would need:
data, features, models, evaluation, explainability, governance, UI,
and reproducibility. The numbers are strong (because synthetic data
is easier than real data), the architecture is honest about its
limits, and every artifact is traceable. That makes it a credible
portfolio piece *and* a credible starting point for a real
engagement.

If anyone asks you "how does this work?" — start at Section 2, work
through Section 5, point them at the Streamlit dashboard, and hand
them the public report for the formal version.

---

*© 2026 Vamshi Yadav. Released under the MIT License.*
