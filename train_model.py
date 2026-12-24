import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# Optional imports: XGBoost and LightGBM
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


# Paths
DATA_PATH = os.path.join("data", "sample_transactions.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")

NUMERIC_FEATURES = [
    "Amount",
    "Hour",
    "AccountAgeDays",
    "DistanceFromHomeKm",
    "PrevTransactions24h",
]
CATEGORICAL_FEATURES = [
    "TransactionType",
    "DeviceType",
    "MerchantCategory",
]
TARGET = "IsFraud"


def generate_synthetic_dataset(path: str, n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """Create a realistic, clearly labeled synthetic financial transaction dataset."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(random_state)

    transaction_types = ["Online", "POS", "ATM", "Wire Transfer", "UPI"]
    device_types = ["Mobile", "Desktop", "Card Terminal", "ATM Machine"]
    merchant_categories = ["Grocery", "Electronics", "Travel", "Dining", "Crypto/Gaming", "Utilities"]

    amount = np.round(rng.lognormal(mean=4.2, sigma=1.1, size=n_samples), 2)
    amount = np.clip(amount, 5.0, 25000.0)
    hour = rng.integers(0, 24, size=n_samples)
    account_age = rng.integers(1, 2000, size=n_samples)
    distance_km = np.round(np.clip(rng.exponential(scale=18.0, size=n_samples), 0.1, 1500.0), 2)
    prev_tx_24h = rng.poisson(lam=2.2, size=n_samples)

    tx_type = rng.choice(transaction_types, size=n_samples, p=[0.35, 0.25, 0.10, 0.10, 0.20])
    device_type = rng.choice(device_types, size=n_samples, p=[0.45, 0.25, 0.20, 0.10])
    merchant_cat = rng.choice(merchant_categories, size=n_samples, p=[0.25, 0.18, 0.15, 0.20, 0.10, 0.12])

    # Fraud probability driven by realistic risk patterns
    risk_score = (
        -4.2
        + 0.00045 * amount
        + 0.012 * distance_km
        + 0.35 * (prev_tx_24h >= 5).astype(float)
        + 1.15 * ((hour >= 0) & (hour <= 4)).astype(float)
        + 0.90 * (account_age < 60).astype(float)
        + 0.85 * (tx_type == "Wire Transfer").astype(float)
        + 0.75 * (merchant_cat == "Crypto/Gaming").astype(float)
        + rng.normal(0, 0.55, size=n_samples)
    )
    fraud_prob = 1 / (1 + np.exp(-risk_score))
    is_fraud = (rng.uniform(0, 1, size=n_samples) < fraud_prob).astype(int)

    df = pd.DataFrame({
        "Amount": amount,
        "Hour": hour,
        "AccountAgeDays": account_age,
        "DistanceFromHomeKm": distance_km,
        "PrevTransactions24h": prev_tx_24h,
        "TransactionType": tx_type,
        "DeviceType": device_type,
        "MerchantCategory": merchant_cat,
        "IsFraud": is_fraud,
    })

    df.to_csv(path, index=False)
    print(f"[INFO] Generated synthetic dataset at {path} with {len(df)} rows.")
    return df


def load_and_inspect_data(path: str) -> pd.DataFrame:
    """Load dataset, check missing values and duplicates, and clean if needed."""
    if not os.path.exists(path):
        df = generate_synthetic_dataset(path)
    else:
        df = pd.read_csv(path)
        print(f"[INFO] Loaded dataset from {path} with shape {df.shape}")

    print("\n--- Data Inspection ---")
    print("Missing values:\n", df.isnull().sum())
    dup_count = df.duplicated().sum()
    print(f"Duplicate rows found: {dup_count}")

    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Duplicates removed. New shape: {df.shape}")

    # Fill any accidental missing values safely
    for col in NUMERIC_FEATURES:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    total = len(df)
    fraud_count = int(df[TARGET].sum())
    legit_count = total - fraud_count
    print(f"Total Transactions: {total}")
    print(f"Legitimate: {legit_count} | Fraudulent: {fraud_count} ({(fraud_count / total) * 100:.2f}%)")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline to avoid data leakage (fit only on train set)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Calculate real classification metrics on the test set."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": cm.tolist(),
    }
    return metrics


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_and_inspect_data(DATA_PATH)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    # Stratified split preserves fraud ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / max(pos_count, 1), 2)

    # Candidate models with class imbalance handling
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    }

    if HAS_XGB:
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    else:
        print("[WARN] XGBoost not installed. Skipping XGBoost.")

    if HAS_LGBM:
        candidates["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
    else:
        print("[WARN] LightGBM not installed. Skipping LightGBM.")

    print("\n--- Training & Evaluation ---")
    results = []
    trained_pipelines = {}

    for name, clf in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(name, pipeline, X_test, y_test)
        results.append(metrics)
        trained_pipelines[name] = pipeline
        print(
            f"{name:15s} | Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
        )

    # Select best model based on F1-score (balances precision and recall for imbalanced fraud)
    best_result = max(results, key=lambda x: x["f1_score"])
    best_model_name = best_result["model_name"]
    best_pipeline = trained_pipelines[best_model_name]

    joblib.dump(best_pipeline, MODEL_PATH)

    summary = {
        "best_model": best_model_name,
        "dataset_path": DATA_PATH,
        "is_synthetic": True,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "missing_values_total": int(df.isnull().sum().sum()),
        "models": results,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[SUCCESS] Best model selected: {best_model_name} (F1-score: {best_result['f1_score']:.4f})")
    print(f"[SUCCESS] Model saved to: {MODEL_PATH}")
    print(f"[SUCCESS] Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()