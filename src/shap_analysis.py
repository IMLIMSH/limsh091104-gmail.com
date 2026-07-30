"""
Byte2Beat - SHAP analysis on Model B (measured + lifestyle self-report)

Answers two questions:
1. What characterizes people whose risk tier changed between Model A and
   Model B (tier_a_final.npy != tier_b_final.npy)?
2. How much do the individual self-reported lifestyle variables
   (smoke, alco, active) contribute to Model B's predictions, relative to
   the measured/demographic features?

Reads the already-fitted model_b_final.pkl / scaler_b_final.pkl and the
train/test splits saved by final_pipeline.py — does not refit anything.
"""
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'models'
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'

RANDOM_STATE = 42
MODEL_A_FEATURES = ['age_years', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'bmi', 'gender']
SELF_REPORTED = ['smoke', 'alco', 'active']
MODEL_B_FEATURES = MODEL_A_FEATURES + SELF_REPORTED

model_b = joblib.load(MODELS / 'model_b_final.pkl')
scaler_b = joblib.load(MODELS / 'scaler_b_final.pkl')

X_train = pd.read_csv(PROCESSED / 'X_train_final.csv')
X_test = pd.read_csv(PROCESSED / 'X_test_final.csv')

Xb_train_scaled = scaler_b.transform(X_train[MODEL_B_FEATURES])
Xb_test_scaled = scaler_b.transform(X_test[MODEL_B_FEATURES])

tier_a = np.load(MODELS / 'tier_a_final.npy')
tier_b = np.load(MODELS / 'tier_b_final.npy')
reclassified = tier_a != tier_b
direction = np.where(tier_b > tier_a, 'up', np.where(tier_b < tier_a, 'down', 'none'))

print(f"Reclassified: {reclassified.sum()}/{len(reclassified)} ({reclassified.mean()*100:.2f}%)")
print(f"  up:   {(direction == 'up').sum()}")
print(f"  down: {(direction == 'down').sum()}")

# ---------------------------------------------------------
# 1. SHAP values for Model B (exact for linear models)
# ---------------------------------------------------------
background = shap.sample(Xb_train_scaled, 200, random_state=RANDOM_STATE)
explainer = shap.LinearExplainer(model_b, background)
shap_values = explainer(Xb_test_scaled)
shap_values.feature_names = MODEL_B_FEATURES

# ---------------------------------------------------------
# 2. Overall SHAP summary plot (all test individuals)
# ---------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values, Xb_test_scaled, feature_names=MODEL_B_FEATURES, show=False)
plt.title('Model B - SHAP summary (all test individuals)')
plt.tight_layout()
plt.savefig(RESULTS / 'shap_summary_overall.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 3. SHAP summary plot restricted to reclassified individuals
# ---------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values.values[reclassified], Xb_test_scaled[reclassified],
                   feature_names=MODEL_B_FEATURES, show=False)
plt.title(f'Model B - SHAP summary (reclassified only, n={reclassified.sum()})')
plt.tight_layout()
plt.savefig(RESULTS / 'shap_summary_reclassified.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 4. Mean |SHAP| bar chart, self-reported lifestyle vars highlighted
# ---------------------------------------------------------
mean_abs_shap = pd.Series(np.abs(shap_values.values).mean(axis=0), index=MODEL_B_FEATURES) \
    .sort_values(ascending=False)
mean_abs_shap.to_csv(RESULTS / 'shap_mean_abs_importance.csv', header=['mean_abs_shap'])

plt.figure(figsize=(6, 4))
colors = ['#d62728' if f in SELF_REPORTED else '#1f77b4' for f in mean_abs_shap.index]
mean_abs_shap.plot(kind='barh', color=colors)
plt.gca().invert_yaxis()
plt.xlabel('mean |SHAP value|')
plt.title('Model B feature importance\n(red = self-reported lifestyle)')
plt.tight_layout()
plt.savefig(RESULTS / 'shap_lifestyle_contribution.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 5. Characteristics of reclassified vs non-reclassified individuals
# ---------------------------------------------------------
X_test_desc = X_test.copy()
X_test_desc['direction'] = direction
summary_table = X_test_desc.groupby('direction')[MODEL_B_FEATURES].mean()
summary_table.to_csv(RESULTS / 'reclassified_characteristics.csv')

print("\nMean |SHAP value| by feature:")
print(mean_abs_shap)
print("\nMean feature values by reclassification direction:")
print(summary_table)
print("\nSaved SHAP plots and tables to", RESULTS)
