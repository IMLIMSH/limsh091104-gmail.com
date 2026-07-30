# Byte2Beat — Trust Gap: Measured vs. Self-Reported Risk Factors in Cardiovascular Disease

Hack4Health "Byte 2 Beat" hackathon submission.

## Research question

When predicting cardiovascular disease risk, how much does adding **self-reported
lifestyle behaviors** (smoking, alcohol use, physical activity) change who gets
reclassified into a different risk tier, compared to a model built only from
**measured** clinical/demographic factors?

- **Model A** — measured risk factors + demographic control: age, systolic/diastolic
  blood pressure, cholesterol, glucose, BMI, gender.
- **Model B** — Model A + self-reported lifestyle behaviors: smoking, alcohol use,
  physical activity.
- **Headline metric** — categorical (3-tier) Net Reclassification Improvement (NRI),
  with a 500-resample bootstrap 95% confidence interval. Continuous NRI is reported
  only as a sensitivity check (it's known to overstate reclassification — Cook 2012).

## Headline result

| Metric | Value |
|---|---|
| Model A AUC | 0.7901 |
| Model B AUC | 0.7919 (Δ +0.0018) |
| **Categorical NRI (headline)** | **+0.0034** |
| 95% bootstrap CI | **[-0.0033, +0.0101] — includes 0, not statistically significant** |
| Continuous NRI (sensitivity only) | +0.1301 |
| Reclassified | 851 / 17,129 test individuals (4.97%) |

**Conclusion**: self-reported lifestyle behaviors do not produce a statistically
significant improvement in cardiovascular risk-tier reclassification over measured
factors alone. This is also the lowest-ranked group of features in Model B's SHAP
feature importance (see `results/shap_lifestyle_contribution.png`).

A second, independently-run analysis on a different dataset (`heart_processed`, UCI
Heart Disease-style data, not included in this repo) found the same qualitative pattern
— its categorical NRI bootstrap CI also includes 0. That dataset uses a different
proxy for "self-reported" (chest pain type description, not lifestyle history), so it
supports generalization of the *reclassification framework*, not a second measurement
of the *lifestyle self-report* finding specifically — the two shouldn't be presented as
a direct replication.

## Data source

`data/raw/cardio_base.csv` was **provided by Hack4Health** as part of the
Byte 2 Beat competition resource drive — 70,000 patient records collected
at the moment of medical examination plus patient-reported lifestyle
fields. Its structure (columns, row count) matches the public Kaggle
**Cardiovascular Disease dataset** (sulianova):
<https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset>
— noted here for provenance, not as the team's original source.

## Repository structure

```
byte2beat/
├── data/
│   ├── raw/cardio_base.csv       # original dataset (70,000 rows; ; -separated)
│   └── processed/                # cleaned data + train/test split, written by the pipeline
├── models/                       # fitted models, scalers, predicted probabilities, risk tiers
├── results/                      # NRI summary, SHAP plots, reclassification breakdown
├── notebooks/
│   └── byte2beat_analysis.ipynb  # full reproducible pipeline: load -> clean -> Model A/B -> NRI -> SHAP
├── src/
│   ├── final_pipeline.py         # same pipeline as the notebook, as a script
│   └── shap_analysis.py          # SHAP analysis on the saved Model B, as a script
├── archive_day1_day2_scripts/    # earlier iterations, kept for audit history only
└── requirements.txt
```

## Reproducing the results

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/byte2beat_analysis.ipynb
```

The notebook is meant to be run top to bottom (Restart & Run All). It reads
`data/raw/cardio_base.csv`, regenerates everything in `data/processed/`, `models/`, and
`results/`, and reproduces the headline numbers above exactly (verified byte-for-byte on
risk-tier assignments, floating-point-identical on predicted probabilities).

Equivalently, from the command line:

```bash
python src/final_pipeline.py
python src/shap_analysis.py
```

## Method notes

- **Cleaning**: `ap_hi>0`, `ap_lo>0`, `ap_hi<=250`, `ap_lo<=200`, `ap_hi>ap_lo`,
  height in [140,210] cm, weight in [40,180] kg. Removes 2.12% of rows.
- **Split**: fixed 75/25 train/test, stratified on the target, `random_state=42`.
- **Risk tiers**: tertile cut points computed once from Model A's predicted
  probabilities on the test set, then applied to both models' probabilities.
- **SHAP**: `shap.LinearExplainer` on the fitted (not refit) Model B logistic
  regression, exact for linear models.

## AI use disclosure

*(Per Hack4Health's Generative AI Policy — team to confirm/edit before submission.)*
An AI coding assistant (Claude) was used to help write and organize the data pipeline,
plotting code, and notebook/repo structure. The research question, model specification,
and NRI methodology were defined by the team. The results interpretation in this README
and in the notebook's closing summary should be reviewed and finalized by the team
before submission.
