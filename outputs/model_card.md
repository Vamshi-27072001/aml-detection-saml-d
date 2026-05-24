# AML Detection - Model Card

**Model name:**  saml-d-aml-ensemble
**Version:**     v1.0.0
**Date:**        2026-05-21
**Owner:**       Compliance Analytics

## Intended use
Score every inbound transaction with a 0-100 risk number to triage which
transactions an investigator reviews first. **Not** intended as a
standalone SAR-filing decision; every alert above the operating threshold
must be reviewed by a human.

### Out-of-scope uses
- Account-closure decisions without human review.
- Customer-facing risk scoring.
- Use on populations materially different from the SAML-D synthetic
  distribution without re-validation.

## Training data
- Source: SAML-D synthetic AML dataset (Oztas et al., Bournemouth Univ.,
  IEEE ICEBE 2023).
- Sample: 500,000 rows, stratified to retain all positives.
- Schema: 12 columns; target = Is_laundering (binary).
- Date range in sample: 2022-10-07 -> 2023-08-23

## Performance (80/20 holdout)

| Model     | PR-AUC | ROC-AUC | P@top-1% |
|-----------|--------|---------|----------|
| LogReg    | 0.2473 | 0.8996 | 0.3800 |
| XGBoost   | 0.9047 | 0.9862 | 0.9990 |
| LightGBM  | 0.8217 | 0.9766 | 1.0000 |
| **Ensemble** | **0.8831** | **0.9837** | **1.0000** |

### Operating point (chosen to deliver ~85% recall)
- Threshold (on rank-averaged ensemble score): **0.9743**
- Achieved recall: **0.850**
- False positive rate: **0.0063**
- Alerts produced on holdout: **2,301**
- Rule-based baseline (Amount > $5,000) alerts: **59,091**
- Alert-volume reduction vs baseline: **96.1%**

## Known limitations
- Synthetic dataset: real-world distributions, adversarial drift, and
  novel typologies are not represented. PR-AUC above is an upper-bound
  estimate.
- Class imbalance (~0.1% positive) handled via `class_weight=balanced` /
  `scale_pos_weight` / `is_unbalance=True`; not SMOTE.
- Graph betweenness uses sampled pivots (k=2000) - approximate.
- Target encoding fit on the full training set with Bayesian smoothing
  (m=20); per-fold encoders are recommended for stricter CV.

## Fairness considerations
The geography features (`high_risk_*`) hard-code seven jurisdictions
(Mexico, Turkey, UAE, Morocco, Nigeria, Iran, Myanmar). This encodes
institutional risk ratings but introduces geographic bias - any decision
that turns on these features must be reviewable, documented, and applied
consistently. SHAP must be reviewed before each SAR filing to confirm
that geography is not the *sole* driver.

## Interpreting SHAP for SAR filing
Each alert exposes its top-3 SHAP drivers in plain English (see
triage_top100.csv `Top_3_SHAP_drivers` column). Investigators should:
1. Confirm the named drivers match the observed behaviour in the
   underlying records.
2. Pull supporting evidence (KYC, prior alerts) before filing.
3. Document the drivers and any contradictory evidence in the SAR
   narrative.

## Recommended operating threshold
**0.9743** on the rank-averaged ensemble score. Rationale:
delivers ~85% recall on holdout while reducing alert volume vs the
>$5,000 rule by **96.1%**. Adjust upward if
investigator capacity is the binding constraint.

## Monitoring & retraining triggers
- Daily: PR-AUC on labelled feedback, alert volume vs forecast.
- Weekly: drift on each feature (PSI > 0.2 -> investigate).
- Quarterly: full retrain on the most recent 12 months of labelled data.
- Ad-hoc: any new sanctioned jurisdiction added to HIGH_RISK list,
  payment-rail change, or regulator advisory.