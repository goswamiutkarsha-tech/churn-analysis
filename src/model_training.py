"""Leakage safe training and model comparison."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from config import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, MODEL_DIR, MODEL_PATH, NUMERIC_COLUMNS, TARGET

def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric, NUMERIC_COLUMNS), ("categorical", categorical, CATEGORICAL_COLUMNS)])

def train_models(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42, save_path: Path | None = MODEL_PATH):
    if TARGET not in data or data[TARGET].nunique() != 2:
        raise ValueError("Training data must include a binary Churn column with Yes and No values.")
    missing = [c for c in FEATURE_COLUMNS if c not in data]
    if missing:
        raise ValueError("Missing model features: " + ", ".join(missing))
    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn labels must be Yes or No.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1200, class_weight="balanced", C=0.7, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=220, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=random_state),
    }
    results, fitted = {}, {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        probability = pipe.predict_proba(X_test)[:, 1]
        pred = (probability >= 0.5).astype(int)
        auc = float(roc_auc_score(y_test, probability))
        metrics = {"Accuracy": float(accuracy_score(y_test, pred)), "Precision": float(precision_score(y_test, pred, zero_division=0)),
                   "Recall": float(recall_score(y_test, pred, zero_division=0)), "F1-score": float(f1_score(y_test, pred, zero_division=0)), "ROC-AUC": auc,
                   "confusion_matrix": confusion_matrix(y_test, pred).tolist(), "classification_report": classification_report(y_test, pred, target_names=["Retained", "Churned"], output_dict=True, zero_division=0)}
        fpr, tpr, thresholds = roc_curve(y_test, probability)
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist()}
        results[name] = metrics
        fitted[name] = pipe
    # Recall matters for retention outreach; use a balanced recall/ROC-AUC selection score.
    selected = max(results, key=lambda name: 0.55 * results[name]["Recall"] + 0.45 * results[name]["ROC-AUC"])
    model = fitted[selected]
    payload = {"model": model, "selected_model": selected, "metrics": results, "feature_columns": FEATURE_COLUMNS, "positive_class": "Yes", "test_size": test_size, "random_state": random_state}
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, save_path)
    return payload

def load_model(path: Path = MODEL_PATH):
    path = Path(path)
    return joblib.load(path) if path.exists() else None
