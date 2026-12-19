"""
train.py  -  one script: clean the raw data, train the models and create everything the app needs.

Run from your project root (the folder that contains app.py):

    python train.py

What it does
1. Loads the raw data/creditcard.csv, removes exact duplicate rows and saves
   data/creditcard_cleaned.csv (falls back to the cleaned file if the raw one is missing).
2. Splits it 60 / 20 / 20 into train / validation / test (stratified, so every
   split has the same fraud rate). The test set is never used for training or
   for choosing the threshold.
3. Trains four models: Logistic Regression, Random Forest, Gradient Boosting and XGBoost.
4. Picks each model's decision threshold on the VALIDATION set (best F1).
5. Reports every model once on the untouched TEST set.
6. Saves:
     models/fraud_model.pkl   the model the app uses (Random Forest or XGBoost, whichever has the
                              higher validation PR-AUC)
     models/threshold.pkl     its threshold
     models/metrics.json      comparison table + split sizes (used by the app)
     models/reference.json    small summary of the data (lets the app run without the big CSV)
     data/test_set.csv        held-out rows (used for demo samples and reports)
   Existing model files are copied to *.bak first.
"""

import json
import os
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import best_f1_threshold, make_reference

try:
    from xgboost import XGBClassifier
except ImportError:  # xgboost is optional
    XGBClassifier = None

RAW_PATH = "data/creditcard.csv"
DATA_PATH = "data/creditcard_cleaned.csv"
MODEL_PATH = "models/fraud_model.pkl"
THRESHOLD_PATH = "models/threshold.pkl"
METRICS_PATH = "models/metrics.json"
REFERENCE_PATH = "models/reference.json"
TEST_PATH = "data/test_set.csv"
SEED = 42


def evaluate(y_true, y_prob, threshold):
    pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    if os.path.exists(RAW_PATH):
        df = pd.read_csv(RAW_PATH)
        print(f"Loaded {RAW_PATH}: {df.shape[0]:,} rows, {df.shape[1]} columns")
        print(f"Missing values: {int(df.isnull().sum().sum())}")
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Rows: {before:,} (removed {before - len(df):,} duplicates)")
        df.to_csv(DATA_PATH, index=False)
        print(f"Saved {DATA_PATH}")
    elif os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Raw file not found, using {DATA_PATH}: {before:,} rows")
    else:
        raise SystemExit(f"Could not find {RAW_PATH} or {DATA_PATH}. Run this script from your project root.")

    fraud_rate = df["Class"].mean() * 100
    print(f"Fraud rate in this file: {fraud_rate:.3f}%")
    if fraud_rate > 5:
        print(
            "\nWARNING: this file has a high fraud rate. The original Kaggle data is about 0.17% fraud.\n"
            "If you already balanced or resampled this CSV, your test results will look better than\n"
            "they really are. Prefer training on the original, un-resampled data.\n"
        )

    X = df.drop(columns="Class")
    y = df["Class"]

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED
    )
    print(f"Train {len(X_train):,} | Validation {len(X_val):,} | Test {len(X_test):,}")

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=300,
            class_weight="balanced",
            random_state=SEED,
        ),
    }

    if XGBClassifier is not None:
        imbalance = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=imbalance,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=SEED,
        )
    else:
        print("xgboost is not installed, so it is skipped. Install it with: pip install xgboost")

    report = {}
    trained = {}
    for name, estimator in models.items():
        start = time.time()
        print(f"\nTraining {name} ...")
        estimator.fit(X_train, y_train)
        val_prob = estimator.predict_proba(X_val)[:, 1]
        threshold = best_f1_threshold(y_val, val_prob)
        test_prob = estimator.predict_proba(X_test)[:, 1]
        report[name] = evaluate(y_test, test_prob, threshold)
        report[name]["val_pr_auc"] = float(average_precision_score(y_val, val_prob))
        trained[name] = (estimator, threshold)
        r = report[name]
        print(
            f"  threshold {r['threshold']:.3f} | PR-AUC {r['pr_auc']:.3f} | "
            f"precision {r['precision']:.3f} | recall {r['recall']:.3f} | "
            f"F1 {r['f1']:.3f}  ({time.time() - start:.0f}s)"
        )

    for path in (MODEL_PATH, THRESHOLD_PATH):
        if os.path.exists(path) and not os.path.exists(path + ".bak"):
            shutil.copy(path, path + ".bak")
            print(f"Backed up {path} -> {path}.bak")

    # The app explains predictions with SHAP tree explainers, so only these two models can be deployed.
    deployable = [name for name in ("Random Forest", "XGBoost") if name in trained]
    chosen = max(deployable, key=lambda name: report[name]["val_pr_auc"])
    print(
        f"\nModel used by the app: {chosen} "
        "(highest validation PR-AUC among the SHAP-compatible tree models)"
    )
    chosen_model, chosen_threshold = trained[chosen]
    joblib.dump(chosen_model, MODEL_PATH)
    joblib.dump(float(chosen_threshold), THRESHOLD_PATH)

    test_out = X_test.copy()
    test_out["Class"] = y_test.values
    test_out.to_csv(TEST_PATH, index=False)

    summary = {
        "chosen_model": chosen,
        "split": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
            "fraud_rate_pct": round(float(fraud_rate), 4),
            "test_frauds": int(y_test.sum()),
            "duplicates_removed": int(before - len(df)),
        },
        "models": report,
    }
    with open(METRICS_PATH, "w") as handle:
        json.dump(summary, handle, indent=2)
    with open(REFERENCE_PATH, "w") as handle:
        json.dump(make_reference(df), handle)

    print(f"\nSaved {MODEL_PATH}, {THRESHOLD_PATH}, {METRICS_PATH}, {REFERENCE_PATH} and {TEST_PATH}")
    print("Done. Start the app with: streamlit run app.py")


if __name__ == "__main__":
    main()