"""
Byte2Beat - Day 1
Trust Gap: Measured vs Self-Reported Risk Factors in Cardiovascular Disease
Model A (baseline): measured/objective variables only
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report

RANDOM_STATE = 42

# ---------------------------------------------------------
# 1. Load
# ---------------------------------------------------------
df = pd.read_csv('/mnt/user-data/uploads/cardio_base.csv', sep=';')
print(f"Raw shape: {df.shape}")

# ---------------------------------------------------------
# 2. Clean — remove physiologically implausible rows
#    (data entry errors: negative/blank BP, extreme height/weight)
# ---------------------------------------------------------
mask_valid = (
    (df['ap_hi'] > 0) & (df['ap_lo'] > 0) &
    (df['ap_hi'] <= 250) & (df['ap_lo'] <= 200) &
    (df['ap_hi'] > df['ap_lo']) &
    (df['height'].between(140, 210)) &
    (df['weight'].between(40, 180))
)
n_removed = (~mask_valid).sum()
df = df[mask_valid].copy()
print(f"Removed {n_removed} implausible rows ({n_removed/len(mask_valid)*100:.2f}%). Clean shape: {df.shape}")

# ---------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------
df['age_years'] = df['age'] / 365.25
df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)

# ---------------------------------------------------------
# 4. Variable groups
#    MEASURED  = obtained via physical exam / blood test
#    SELF_REP  = obtained by asking the patient
# ---------------------------------------------------------
MEASURED = ['age_years', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'bmi']
SELF_REPORTED = ['smoke', 'alco', 'active', 'gender']
TARGET = 'cardio'

print(f"\nMeasured features: {MEASURED}")
print(f"Self-reported features: {SELF_REPORTED}")
print(f"Target balance: {df[TARGET].value_counts(normalize=True).to_dict()}")

# ---------------------------------------------------------
# 5. Train/test split (shared across Model A and Model B — day 2)
# ---------------------------------------------------------
X = df[MEASURED + SELF_REPORTED]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

# save the split + cleaned data so Day 2 uses the exact same rows
df.to_csv('/home/claude/byte2beat/cardio_clean.csv', index=False)
X_train.to_csv('/home/claude/byte2beat/X_train.csv', index=False)
X_test.to_csv('/home/claude/byte2beat/X_test.csv', index=False)
y_train.to_csv('/home/claude/byte2beat/y_train.csv', index=False)
y_test.to_csv('/home/claude/byte2beat/y_test.csv', index=False)

# ---------------------------------------------------------
# 6. Model A — measured variables only
# ---------------------------------------------------------
scaler_a = StandardScaler()
X_train_a = scaler_a.fit_transform(X_train[MEASURED])
X_test_a = scaler_a.transform(X_test[MEASURED])

model_a = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
model_a.fit(X_train_a, y_train)

pred_proba_a = model_a.predict_proba(X_test_a)[:, 1]
auc_a = roc_auc_score(y_test, pred_proba_a)

print("\n" + "=" * 50)
print("MODEL A (measured variables only) — RESULTS")
print("=" * 50)
print(f"AUC: {auc_a:.4f}")
print("\nCoefficients (standardized):")
for feat, coef in zip(MEASURED, model_a.coef_[0]):
    print(f"  {feat:15s}: {coef:+.4f}")

# ---------------------------------------------------------
# 7. Risk tiering — 3-tier classification from predicted probability
#    (data-driven tertile cutoffs since this is not a validated
#    clinical equation like the AHA Pooled Cohort Equations —
#    documented as a limitation in the report)
# ---------------------------------------------------------
q1, q2 = np.quantile(pred_proba_a, [1/3, 2/3])
print(f"\nRisk tier cutoffs (tertiles of predicted probability): low < {q1:.3f} <= mid < {q2:.3f} <= high")

def tier(p, q1, q2):
    return np.where(p < q1, 'low', np.where(p < q2, 'mid', 'high'))

risk_tier_a = tier(pred_proba_a, q1, q2)
tier_counts = pd.Series(risk_tier_a).value_counts()
print(f"\nModel A risk tier distribution:\n{tier_counts}")

# Save everything Day 2 needs
np.save('/home/claude/byte2beat/model_a_proba.npy', pred_proba_a)
np.save('/home/claude/byte2beat/model_a_tiers.npy', risk_tier_a)
import joblib
joblib.dump(model_a, '/home/claude/byte2beat/model_a.pkl')
joblib.dump(scaler_a, '/home/claude/byte2beat/scaler_a.pkl')

print("\nSaved: cardio_clean.csv, train/test splits, model_a.pkl, scaler_a.pkl, model_a_proba.npy, model_a_tiers.npy")
print("\nDay 1 complete.")
