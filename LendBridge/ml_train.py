"""
LendBridge ML Training Pipeline
================================
Trains 3 models on synthetic data:
  1. RandomForestClassifier  → Default prediction (repaid vs defaulted)
  2. LinearRegression        → Optimal interest rate recommendation  
  3. IsolationForest         → Fraud / anomaly detection on KYC events

Run once to generate models/, then app.py loads them at startup.

Usage:
    python3 ml_train.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error
import joblib, os, json, random

random.seed(42)
np.random.seed(42)

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Synthetic Training Data (500 borrowers)
# ══════════════════════════════════════════════════════════════════════════════
# Features are grounded in real Indian lending patterns:
#   credit_score       300–900   (CIBIL range)
#   monthly_income     10,000–2,00,000 INR
#   loan_amount        10,000–10,00,000 INR
#   tenure_months      6–60
#   dti_ratio          5–70 %
#   employment_type    0=self-employed, 1=salaried, 2=government
#   is_kyc_verified    0/1
#   is_video_kyc       0/1
#   bank_stmt_months   1–6 (how many months of statement provided)
#   num_prev_loans     0–5
#   num_late_payments  0–10
#   loan_to_income     loan_amount / (monthly_income * 12)

N = 800

def generate_data(n):
    records = []
    for _ in range(n):
        cs       = int(np.clip(np.random.normal(680, 80), 300, 900))
        income   = int(np.random.choice([
            np.random.uniform(10000, 30000),   # low income
            np.random.uniform(30000, 80000),   # middle
            np.random.uniform(80000, 200000),  # high
        ], p=[0.3, 0.5, 0.2]))
        amount   = int(np.random.uniform(0.5, 18) * income)
        amount   = int(np.clip(amount, 10000, 1000000))
        tenure   = int(np.random.choice([6,12,18,24,36,48,60]))
        emp_type = int(np.random.choice([0, 1, 2], p=[0.25, 0.60, 0.15]))
        kyc      = 1 if cs > 500 else int(np.random.choice([0,1], p=[0.3, 0.7]))
        vkyc     = 1 if (kyc and cs > 550) else int(np.random.choice([0,1], p=[0.4, 0.6]))
        stmt_mo  = int(np.random.choice([1,2,3,4,5,6], p=[0.05,0.1,0.2,0.3,0.25,0.1]))
        prev_loans = int(np.random.choice([0,1,2,3,4,5], p=[0.3,0.25,0.2,0.15,0.07,0.03]))
        late_pmts  = int(np.clip(np.random.poisson(0.5 if cs > 700 else 1.5), 0, 10))

        # Derived
        r        = 12 / 100 / 12
        emi      = amount * r * (1+r)**tenure / ((1+r)**tenure - 1)
        dti      = min((emi / income) * 100, 100)
        lti      = amount / (income * 12)

        # ── Default probability — realistic rule-based ground truth ──────────
        # High score, low DTI, salaried, no late payments → very likely to repay
        p_default = 0.05  # base 5%

        # Credit score effect
        if cs < 550:   p_default += 0.30
        elif cs < 650: p_default += 0.15
        elif cs < 700: p_default += 0.05
        else:          p_default -= 0.02

        # DTI effect
        if dti > 60:   p_default += 0.25
        elif dti > 45: p_default += 0.12
        elif dti > 30: p_default += 0.05

        # Employment
        if emp_type == 2: p_default -= 0.05   # government → stable
        elif emp_type == 0: p_default += 0.08  # self-employed → risky

        # Late payment history
        p_default += late_pmts * 0.04

        # Loan size relative to income
        if lti > 2:    p_default += 0.15
        elif lti > 1:  p_default += 0.07

        # KYC completeness
        if not kyc:    p_default += 0.10
        if not vkyc:   p_default += 0.05

        p_default = float(np.clip(p_default, 0.01, 0.97))
        defaulted = 1 if random.random() < p_default else 0

        # ── Optimal interest rate (what a smart lender would charge) ──────────
        # Base 10% + risk premium
        base_rate   = 10.0
        risk_premium = (p_default * 15)  # up to 15% risk premium
        # Market adjustment: shorter tenure = higher rate
        tenure_adj  = max(0, (12 - tenure) * 0.1)
        opt_rate    = round(np.clip(base_rate + risk_premium + tenure_adj, 8.0, 28.0), 1)

        records.append({
            'credit_score':      cs,
            'monthly_income':    income,
            'loan_amount':       amount,
            'tenure_months':     tenure,
            'dti_ratio':         round(dti, 1),
            'employment_type':   emp_type,
            'is_kyc_verified':   kyc,
            'is_video_kyc':      vkyc,
            'bank_stmt_months':  stmt_mo,
            'num_prev_loans':    prev_loans,
            'num_late_payments': late_pmts,
            'loan_to_income':    round(lti, 3),
            'defaulted':         defaulted,
            'optimal_rate':      opt_rate,
        })
    return pd.DataFrame(records)

print('Generating synthetic training data...')
df = generate_data(N)
print(f'  {N} records | Default rate: {df["defaulted"].mean():.1%}')
print(df[['credit_score','dti_ratio','employment_type','defaulted','optimal_rate']].describe().round(1))

# Feature columns used by all models
FEATURES = [
    'credit_score', 'monthly_income', 'loan_amount', 'tenure_months',
    'dti_ratio', 'employment_type', 'is_kyc_verified', 'is_video_kyc',
    'bank_stmt_months', 'num_prev_loans', 'num_late_payments', 'loan_to_income'
]

X = df[FEATURES].values
y_default = df['defaulted'].values
y_rate    = df['optimal_rate'].values

X_train, X_test, yd_train, yd_test, yr_train, yr_test = train_test_split(
    X, y_default, y_rate, test_size=0.2, random_state=42, stratify=y_default
)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — Random Forest Default Classifier
# ══════════════════════════════════════════════════════════════════════════════
print('\n── Training Model 1: Random Forest (Default Prediction) ──')
rf = RandomForestClassifier(
    n_estimators   = 200,
    max_depth       = 8,
    min_samples_leaf= 5,
    class_weight    = 'balanced',  # handle class imbalance
    random_state    = 42,
    n_jobs          = -1,
)
rf.fit(X_train, yd_train)

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
auc    = roc_auc_score(yd_test, y_prob)
print(classification_report(yd_test, y_pred, target_names=['Repaid', 'Defaulted']))
print(f'  ROC-AUC: {auc:.3f}')

# Feature importance
importances = sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1])
print('  Top features:')
for feat, imp in importances[:5]:
    print(f'    {feat:25s}  {imp:.3f}')

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — Linear Regression for Interest Rate
# ══════════════════════════════════════════════════════════════════════════════
print('\n── Training Model 2: Linear Regression (Rate Recommendation) ──')
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_s, yr_train)
yr_pred = lr.predict(X_test_s)
mae = mean_absolute_error(yr_test, yr_pred)
print(f'  Mean Absolute Error: {mae:.2f}%')
print(f'  R² Score: {lr.score(X_test_s, yr_test):.3f}')

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — Isolation Forest (Fraud/Anomaly Detection)
# ══════════════════════════════════════════════════════════════════════════════
print('\n── Training Model 3: Isolation Forest (Fraud Detection) ──')
# Fraud features: behavioural patterns during KYC/registration
# Use only legitimate users (not defaulted) for training the normal pattern
normal_mask = y_default == 0
X_normal    = X_train[yd_train == 0]

iso = IsolationForest(
    n_estimators    = 100,
    contamination   = 0.05,   # expect ~5% anomalies
    random_state    = 42,
    n_jobs          = -1,
)
iso.fit(X_normal)

# Score on test: -1 = anomaly, 1 = normal
iso_preds = iso.predict(X_test)
n_anomalies = (iso_preds == -1).sum()
print(f'  Anomalies detected in test set: {n_anomalies}/{len(X_test)} ({n_anomalies/len(X_test):.1%})')

# ══════════════════════════════════════════════════════════════════════════════
# SAVE MODELS
# ══════════════════════════════════════════════════════════════════════════════
print('\n── Saving models ──')
joblib.dump(rf,     os.path.join(MODELS_DIR, 'default_model.pkl'))
joblib.dump(lr,     os.path.join(MODELS_DIR, 'rate_model.pkl'))
joblib.dump(scaler, os.path.join(MODELS_DIR, 'rate_scaler.pkl'))
joblib.dump(iso,    os.path.join(MODELS_DIR, 'fraud_model.pkl'))

# Save metadata for the dashboard
meta = {
    'features':        FEATURES,
    'n_training':      len(X_train),
    'n_test':          len(X_test),
    'default_rate':    float(df['defaulted'].mean()),
    'rf_auc':          round(auc, 3),
    'rate_mae':        round(mae, 2),
    'anomaly_rate':    round(n_anomalies / len(X_test), 3),
    'feature_importance': {f: round(float(i), 4) for f, i in importances},
    'rf_params':       rf.get_params(),
}
with open(os.path.join(MODELS_DIR, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print(f'  Saved to {MODELS_DIR}/')
for fn in os.listdir(MODELS_DIR):
    sz = os.path.getsize(os.path.join(MODELS_DIR, fn))
    print(f'    {fn:30s}  {sz/1024:.1f} KB')

print('\n✅ Training complete. Run app.py to use the models.')
