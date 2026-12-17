"""Dataset loading, schema mapping, and validation for IBM Telco Churn."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from config import FEATURE_COLUMNS, ID_COLUMN, NUMERIC_COLUMNS, TARGET

ALIASES = {
    "customerid": ID_COLUMN, "customer_id": ID_COLUMN, "id": ID_COLUMN,
    "seniorcitizen": "SeniorCitizen", "senior_citizen": "SeniorCitizen",
    "monthlycharges": "MonthlyCharges", "monthly_charges": "MonthlyCharges",
    "totalcharges": "TotalCharges", "total_charges": "TotalCharges",
    "internetservice": "InternetService", "internet_service": "InternetService",
    "phoneservice": "PhoneService", "phone_service": "PhoneService",
    "multiplelines": "MultipleLines", "multiple_lines": "MultipleLines",
    "onlinesecurity": "OnlineSecurity", "online_security": "OnlineSecurity",
    "onlinebackup": "OnlineBackup", "online_backup": "OnlineBackup",
    "deviceprotection": "DeviceProtection", "device_protection": "DeviceProtection",
    "techsupport": "TechSupport", "tech_support": "TechSupport",
    "streamingtv": "StreamingTV", "streaming_tv": "StreamingTV",
    "streamingmovies": "StreamingMovies", "streaming_movies": "StreamingMovies",
    "paperlessbilling": "PaperlessBilling", "paperless_billing": "PaperlessBilling",
    "paymentmethod": "PaymentMethod", "payment_method": "PaymentMethod",
}

def _key(name: object) -> str:
    return re.sub(r"[^a-z0-9_]", "", str(name).strip().lower().replace(" ", "_"))

def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    rename = {}
    for col in out.columns:
        key = _key(col)
        known = {c.lower(): c for c in (*FEATURE_COLUMNS, TARGET, ID_COLUMN)}
        rename[col] = known.get(key, ALIASES.get(key, str(col).strip()))
    return out.rename(columns=rename)

def validate_dataset(frame: pd.DataFrame, require_target: bool = True) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Normalize and validate data; return (frame, errors, warnings)."""
    data = normalize_columns(frame)
    errors: list[str] = []
    warnings: list[str] = []
    required = list(FEATURE_COLUMNS) + ([TARGET] if require_target else [])
    missing = [col for col in required if col not in data.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
    if errors:
        return data, errors, warnings
    if data.empty:
        errors.append("The uploaded CSV has no customer rows.")
        return data, errors, warnings
    if ID_COLUMN in data and data[ID_COLUMN].duplicated().any():
        n = int(data[ID_COLUMN].duplicated().sum())
        warnings.append(f"Found {n} duplicate customer ID rows; retained the first occurrence.")
        data = data.drop_duplicates(ID_COLUMN, keep="first").copy()
    elif data.duplicated().any():
        warnings.append(f"Found {int(data.duplicated().sum())} identical rows; retained the first occurrence.")
        data = data.drop_duplicates().copy()
    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col].replace(r"^\s*$", pd.NA, regex=True), errors="coerce")
    if data["TotalCharges"].isna().any():
        warnings.append("Blank or invalid TotalCharges values were converted to missing and will be imputed during modeling.")
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].astype("string").str.strip().replace({"": pd.NA})
    if require_target:
        data[TARGET] = data[TARGET].astype("string").str.strip()
        bad = sorted(set(data[TARGET].dropna().unique()) - {"Yes", "No"})
        if bad:
            errors.append("Churn must contain only Yes and No; found: " + ", ".join(bad[:8]))
        if data[TARGET].isna().any():
            errors.append("Churn contains missing values.")
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        if col in data and (data[col].dropna() < 0).any():
            warnings.append(f"{col} contains negative values; verify the source data.")
    return data, errors, warnings

def load_csv(path_or_buffer) -> tuple[pd.DataFrame, list[str], list[str]]:
    try:
        raw = pd.read_csv(path_or_buffer)
    except Exception as exc:
        return pd.DataFrame(), [f"Could not read CSV: {exc}"], []
    return validate_dataset(raw)

def find_local_dataset(paths: Iterable[Path] | None = None) -> Path | None:
    candidates = list(paths) if paths is not None else [Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv"), Path("data/telco_churn.csv"), Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")]
    return next((p for p in candidates if p.exists() and p.is_file()), None)
