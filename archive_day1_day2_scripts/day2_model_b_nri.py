"""
Byte2Beat - Day 2
Model B (measured + self-reported) + NRI vs Model A
Uses the exact same train/test split saved in Day 1 for a fair comparison.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import joblib

RANDOM_STATE = 42

MEASURED = ['age_years', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'bmi']
SELF_REPORTED = ['smoke', 'alco', 'active', 'gender']

# ---------------------------------------------------------
# 1. Load the SAME split Day 1 produced
# ---------------------------------------------------------
X_train = pd.read_csv('/home/claude/byte2beat/X_train.csv')
X_test = pd.read_csv('/home/claude/byte2beat/X_test.csv')
y_train = pd.read_csv('/home/claude/byte2beat/y_train.csv').iloc[:, 0]
y_test = pd.read_csv('/home/claude/byte2beat/y_test.csv').iloc[:, 0]

model_a = joblib.load('/home/claude/byte2beat/model_a.pkl')
scaler_a = joblib.load('/home/claude/byte2beat/scaler_a.pkl')
proba_a = np.load('/home/claude/byte2beat/model_a_proba.npy')

print(f"Loaded Day 1 split: train={X_train.shape}, test={X_test.shape}")

# ---------------------------------------------------------
# 2. Model B — measured + self-reported
# ---------------------------------------------------------
FEATURES_B = MEASURED + SELF_REPORTED
scaler_b = StandardScaler()
X_train_b = scaler_b.fit_transform(X_train[FEATURES_B])
X_test_b = scaler_b.transform(X_test[FEATURES_B])

model_b = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
model_b.fit(X_train_b, y_train)

proba_b = model_b.predict_proba(X_test_b)[:, 1]
auc_b = roc_auc_score(y_test, proba_b)
auc_a = roc_auc_score(y_test, proba_a)

print("\n" + "=" * 55)
print("MODEL A vs MODEL B — AUC COMPARISON")
print("=" * 55)
print(f"Model A (measured only)          AUC: {auc_a:.4f}")
print(f"Model B (measured + self-report) AUC: {auc_b:.4f}")
print(f"Delta AUC: {auc_b - auc_a:+.4f}")

print("\nModel B coefficients (standardized):")
for feat, coef in zip(FEATURES_B, model_b.coef_[0]):
    tag = " [self-reported]" if feat in SELF_REPORTED else ""
    print(f"  {feat:15s}: {coef:+.4f}{tag}")

# ---------------------------------------------------------
# 3. Risk tiers — SAME cutoffs (from Model A, tertiles) applied
#    consistently to BOTH models so we're comparing apples to apples
# ---------------------------------------------------------
q1, q2 = np.quantile(proba_a, [1/3, 2/3])
print(f"\nUsing Model A's tertile cutoffs for both: low<{q1:.3f}<=mid<{q2:.3f}<=high")

def tier_idx(p, q1, q2):
    # 0=low, 1=mid, 2=high  (ordinal, needed for NRI direction)
    return np.where(p < q1, 0, np.where(p < q2, 1, 2))

tier_a = tier_idx(proba_a, q1, q2)
tier_b = tier_idx(proba_b, q1, q2)

# ---------------------------------------------------------
# 4. NRI (categorical, 3-tier) — Pencina et al. 2008/2011
#    NRI = P(up|event) - P(down|event) + P(down|nonevent) - P(up|nonevent)
# ---------------------------------------------------------
y_test_arr = y_test.values
events = y_test_arr == 1
nonevents = y_test_arr == 0

moved_up = tier_b > tier_a
moved_down = tier_b < tier_a

nri_events = moved_up[events].mean() - moved_down[events].mean()
nri_nonevents = moved_down[nonevents].mean() - moved_up[nonevents].mean()
nri = nri_events + nri_nonevents

print("\n" + "=" * 55)
print("NET RECLASSIFICATION IMPROVEMENT (NRI)")
print("=" * 55)
print(f"Among events (cardio=1):    P(up)-P(down)    = {nri_events:+.4f}")
print(f"Among non-events (cardio=0): P(down)-P(up)    = {nri_nonevents:+.4f}")
print(f"NRI (total)                                   = {nri:+.4f}")

n_reclassified = (tier_a != tier_b).sum()
print(f"\nTotal patients reclassified (either direction): {n_reclassified} / {len(tier_a)} ({n_reclassified/len(tier_a)*100:.1f}%)")

# Reclassification table
recl_table = pd.crosstab(
    pd.Series(tier_a, name='Model A tier').map({0: 'low', 1: 'mid', 2: 'high'}),
    pd.Series(tier_b, name='Model B tier').map({0: 'low', 1: 'mid', 2: 'high'})
)
print("\nReclassification table (rows=Model A, cols=Model B):")
print(recl_table)

# ---------------------------------------------------------
# 5. Simple bootstrap CI for NRI (quick, 500 resamples — flagged
#    as a lightweight check, not a full formal CI, in the report)
# ---------------------------------------------------------
rng = np.random.default_rng(RANDOM_STATE)
n = len(y_test_arr)
boot_nris = []
for _ in range(500):
    idx = rng.integers(0, n, n)
    ev = y_test_arr[idx] == 1
    nv = y_test_arr[idx] == 0
    up = (tier_b[idx] > tier_a[idx])
    down = (tier_b[idx] < tier_a[idx])
    b_nri = (up[ev].mean() - down[ev].mean()) + (down[nv].mean() - up[nv].mean())
    boot_nris.append(b_nri)
ci_low, ci_high = np.percentile(boot_nris, [2.5, 97.5])
print(f"\nBootstrap 95% CI for NRI (500 resamples): [{ci_low:+.4f}, {ci_high:+.4f}]")

# ---------------------------------------------------------
# 6. Save for Day 3 (SHAP)
# ---------------------------------------------------------
joblib.dump(model_b, '/home/claude/byte2beat/model_b.pkl')
joblib.dump(scaler_b, '/home/claude/byte2beat/scaler_b.pkl')
np.save('/home/claude/byte2beat/model_b_proba.npy', proba_b)
np.save('/home/claude/byte2beat/tier_a.npy', tier_a)
np.save('/home/claude/byte2beat/tier_b.npy', tier_b)

results = {
    'auc_a': auc_a, 'auc_b': auc_b, 'delta_auc': auc_b - auc_a,
    'nri': nri, 'nri_events': nri_events, 'nri_nonevents': nri_nonevents,
    'nri_ci_low': ci_low, 'nri_ci_high': ci_high,
    'n_reclassified': int(n_reclassified), 'n_total': int(len(tier_a)),
    'pct_reclassified': n_reclassified/len(tier_a)*100
}
pd.Series(results).to_csv('/home/claude/byte2beat/day2_results.csv')
print("\nSaved: model_b.pkl, scaler_b.pkl, model_b_proba.npy, tier_a.npy, tier_b.npy, day2_results.csv")
print("\nDay 2 complete.")
