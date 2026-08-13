"""
Generate a synthetic credit card transaction dataset that mimics the
structure of the well-known Kaggle "Credit Card Fraud Detection" dataset:
Time, Amount, anonymized PCA-style features (V1-V14), and a binary Class
label with a realistic, heavy class imbalance (~0.3% fraud).
"""
import os
import numpy as np
import pandas as pd

np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

N_TOTAL = 50000
FRAUD_RATIO = 0.0035          # ~0.35% fraud, close to the real-world Kaggle ratio
N_FRAUD = int(N_TOTAL * FRAUD_RATIO)
N_LEGIT = N_TOTAL - N_FRAUD
N_FEATURES = 14                # V1..V14, anonymized/PCA-style features

# --- Legitimate transactions -------------------------------------------------
legit_time = np.sort(np.random.uniform(0, 172800, N_LEGIT))          # 2-day window, seconds
legit_amount = np.round(np.random.exponential(scale=60, size=N_LEGIT) + 1, 2)
legit_amount = np.clip(legit_amount, 1, 5000)
legit_features = np.random.normal(loc=0.0, scale=1.0, size=(N_LEGIT, N_FEATURES))

legit_df = pd.DataFrame(legit_features, columns=[f"V{i}" for i in range(1, N_FEATURES + 1)])
legit_df.insert(0, "Time", legit_time)
legit_df["Amount"] = legit_amount
legit_df["Class"] = 0

# --- Fraudulent transactions --------------------------------------------------
# Fraud tends to cluster at unusual times, has different amount patterns,
# and shows a shifted signature on several of the anonymized features —
# this is what gives the models real signal to learn from.
fraud_time = np.sort(np.random.uniform(0, 172800, N_FRAUD))
fraud_amount = np.round(np.random.exponential(scale=180, size=N_FRAUD) + 1, 2)
fraud_amount = np.clip(fraud_amount, 1, 5000)

fraud_features = np.random.normal(loc=0.0, scale=1.0, size=(N_FRAUD, N_FEATURES))
# Shift a handful of features to create a learnable fraud "signature"
shifted_cols = [0, 2, 4, 7, 10]   # V1, V3, V5, V8, V11
for col in shifted_cols:
    shift = np.random.choice([-1, 1]) * np.random.uniform(2.0, 3.5)
    fraud_features[:, col] += shift
    fraud_features[:, col] += np.random.normal(0, 0.8, N_FRAUD)  # extra noise so it's not trivial

fraud_df = pd.DataFrame(fraud_features, columns=[f"V{i}" for i in range(1, N_FEATURES + 1)])
fraud_df.insert(0, "Time", fraud_time)
fraud_df["Amount"] = fraud_amount
fraud_df["Class"] = 1

# --- Combine, shuffle, save ---------------------------------------------------
df = pd.concat([legit_df, fraud_df], ignore_index=True)
df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
df["Time"] = df["Time"].round(2)

print(f"Total transactions: {len(df):,}")
print(f"Fraudulent: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
print(f"Legitimate: {(df['Class']==0).sum():,}")
print(df.head())

out_path = os.path.join(DATA_DIR, "creditcard_transactions.csv")
df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
