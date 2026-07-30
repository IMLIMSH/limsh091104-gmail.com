"""
Byte2Beat - FINAL unified pipeline (supersedes day1_model_a.py / day2_model_b_nri.py
on feature definitions — kept those two files for audit history only)

Trust Gap: Measured vs Self-Reported Risk Factors in Cardiovascular Disease

Agreed team spec (see chat log for full reconciliation with teammate B):
1. Cleaning: ap_hi>0, ap_lo>0, ap_hi<=250, ap_lo<=200, ap_hi>ap_lo,
   height in [140,210], weight in [40,180]
2. Model A = measured risk factors + gender (gender is a fixed demographic
   control present in BOTH models, so it can never itself drive reclassification)
3. Model B = Model A + self-reported LIFESTYLE behaviors only (smoke, alco, active)
4. NRI: categorical (3-tier, tertiles of Model A predicted probability) is the
   headline result; continuous NRI is reported only as a sensitivity check
   (known in the literature to overstate reclassification — Cook 2012)
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import joblib

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw' / 'cardio_base.csv'
PROCESSED = ROOT / 'data' / 'processed'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'

MODEL_A_FEATURES = ['age_years', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'bmi', 'gender']
SELF_REPORTED = ['smoke', 'alco', 'active']  # lifestyle self-report ONLY
MODEL_B_FEATURES = MODEL_A_FEATURES + SELF_REPORTED
TARGET = 'cardio'

# ---------------------------------------------------------
# 1. Load + clean
# ---------------------------------------------------------
df = pd.read_csv(RAW, sep=';')
n0 = len(df)

mask_valid = (
    (df['ap_hi'] > 0) & (df['ap_lo'] > 0) &
    (df['ap_hi'] <= 250) & (df['ap_lo'] <= 200) &
    (df['ap_hi'] > df['ap_lo']) &
    (df['height'].between(140, 210)) &
    (df['weight'].between(40, 180))
)
df = df[mask_valid].copy()
print(f"Cleaned: {n0} -> {len(df)} rows ({(n0-len(df))/n0*100:.2f}% removed)")

df['age_years'] = df['age'] / 365.25
df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)

# ---------------------------------------------------------
# 2. Split (fixed, reused by every downstream step / teammates)
# ---------------------------------------------------------
X = df[MODEL_B_FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

df.to_csv(PROCESSED / 'cardio_clean_final.csv', index=False)
X_train.to_csv(PROCESSED / 'X_train_final.csv', index=False)
X_test.to_csv(PROCESSED / 'X_test_final.csv', index=False)
y_train.to_csv(PROCESSED / 'y_train_final.csv', index=False)
y_test.to_csv(PROCESSED / 'y_test_final.csv', index=False)

# ---------------------------------------------------------
# 3. Model A (measured + demographic control)
# ---------------------------------------------------------
scaler_a = StandardScaler()
Xa_tr = scaler_a.fit_transform(X_train[MODEL_A_FEATURES])
Xa_te = scaler_a.transform(X_test[MODEL_A_FEATURES])
model_a = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000).fit(Xa_tr, y_train)
proba_a = model_a.predict_proba(Xa_te)[:, 1]

# ---------------------------------------------------------
# 4. Model B (Model A + lifestyle self-report)
# ---------------------------------------------------------
scaler_b = StandardScaler()
Xb_tr = scaler_b.fit_transform(X_train[MODEL_B_FEATURES])
Xb_te = scaler_b.transform(X_test[MODEL_B_FEATURES])
model_b = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000).fit(Xb_tr, y_train)
proba_b = model_b.predict_proba(Xb_te)[:, 1]

auc_a, auc_b = roc_auc_score(y_test, proba_a), roc_auc_score(y_test, proba_b)
print(f"\nModel A AUC: {auc_a:.4f}")
print(f"Model B AUC: {auc_b:.4f}  (delta {auc_b-auc_a:+.4f})")

print("\nModel B standardized coefficients:")
for feat, coef in zip(MODEL_B_FEATURES, model_b.coef_[0]):
    tag = " [lifestyle self-report]" if feat in SELF_REPORTED else ""
    print(f"  {feat:15s}: {coef:+.4f}{tag}")

# ---------------------------------------------------------
# 5. Risk tiers (Model A tertiles, applied to both) + Categorical NRI
# ---------------------------------------------------------
q1, q2 = np.quantile(proba_a, [1/3, 2/3])
tier = lambda p: np.where(p < q1, 0, np.where(p < q2, 1, 2))
tier_a, tier_b = tier(proba_a), tier(proba_b)

y_arr = y_test.values
event, nonevent = y_arr == 1, y_arr == 0
up, down = tier_b > tier_a, tier_b < tier_a
nri_cat = (up[event].mean() - down[event].mean()) + (down[nonevent].mean() - up[nonevent].mean())
n_reclass = (tier_a != tier_b).sum()

print(f"\n=== HEADLINE RESULT: Categorical NRI = {nri_cat:+.4f} ===")
print(f"Reclassified: {n_reclass}/{len(tier_a)} ({n_reclass/len(tier_a)*100:.2f}%)")

rng = np.random.default_rng(RANDOM_STATE)
n = len(y_arr)
boots = []
for _ in range(500):
    idx = rng.integers(0, n, n)
    e, nv = y_arr[idx] == 1, y_arr[idx] == 0
    u, d = tier_b[idx] > tier_a[idx], tier_b[idx] < tier_a[idx]
    boots.append((u[e].mean() - d[e].mean()) + (d[nv].mean() - u[nv].mean()))
ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
print(f"95% bootstrap CI: [{ci_low:+.4f}, {ci_high:+.4f}]  {'(includes 0 — NOT significant)' if ci_low<0<ci_high else '(excludes 0 — significant)'}")

# ---------------------------------------------------------
# 6. Continuous NRI (sensitivity analysis only — see docstring)
# ---------------------------------------------------------
delta = proba_b - proba_a
cnri = (delta[event] > 0).mean() - (delta[event] < 0).mean() + \
       (delta[nonevent] < 0).mean() - (delta[nonevent] > 0).mean()
print(f"\n[Sensitivity] Continuous NRI = {cnri:+.4f} (reported for transparency, not the headline metric)")

# ---------------------------------------------------------
# 7. Save everything for Day 3 (SHAP) / handoff
# ---------------------------------------------------------
joblib.dump(model_a, MODELS / 'model_a_final.pkl')
joblib.dump(model_b, MODELS / 'model_b_final.pkl')
joblib.dump(scaler_a, MODELS / 'scaler_a_final.pkl')
joblib.dump(scaler_b, MODELS / 'scaler_b_final.pkl')
np.save(MODELS / 'proba_a_final.npy', proba_a)
np.save(MODELS / 'proba_b_final.npy', proba_b)
np.save(MODELS / 'tier_a_final.npy', tier_a)
np.save(MODELS / 'tier_b_final.npy', tier_b)

pd.Series({
    'auc_a': auc_a, 'auc_b': auc_b, 'delta_auc': auc_b - auc_a,
    'nri_categorical': nri_cat, 'nri_ci_low': ci_low, 'nri_ci_high': ci_high,
    'nri_continuous_sensitivity': cnri,
    'n_reclassified': int(n_reclass), 'n_total': int(len(tier_a)),
    'pct_reclassified': n_reclass / len(tier_a) * 100
}).to_csv(RESULTS / 'final_results_summary.csv')

print("\nSaved final artifacts to", MODELS, "and", RESULTS)
