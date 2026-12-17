"""Shared configuration for the churn intelligence platform."""
from pathlib import Path

APP_TITLE = "Customer Churn Prediction & Retention Intelligence Platform"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

TARGET = "Churn"
ID_COLUMN = "customerID"
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
CATEGORICAL_COLUMNS = [c for c in FEATURE_COLUMNS if c not in NUMERIC_COLUMNS]
RISK_LOW_MAX = 0.30
RISK_MEDIUM_MAX = 0.60

PALETTE = {"Low Risk": "#1F9D78", "Medium Risk": "#E9A23B", "High Risk": "#D95D62", "No": "#1F9D78", "Yes": "#D95D62"}
