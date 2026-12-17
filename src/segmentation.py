"""Probability based risk segmentation."""
import pandas as pd
from config import RISK_LOW_MAX, RISK_MEDIUM_MAX

def assign_risk(probabilities, low_max: float = RISK_LOW_MAX, medium_max: float = RISK_MEDIUM_MAX):
    if not 0 <= low_max < medium_max <= 1:
        raise ValueError("Risk thresholds must satisfy 0 <= low_max < medium_max <= 1")
    return pd.Series(probabilities).map(lambda p: "Low Risk" if p < low_max else ("Medium Risk" if p < medium_max else "High Risk")).to_numpy()

def risk_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if "Risk" not in frame:
        return pd.DataFrame()
    rows = []
    for risk in ("Low Risk", "Medium Risk", "High Risk"):
        group = frame[frame.Risk == risk]
        rows.append({"Risk segment": risk, "Customers": len(group), "Share": len(group) / max(len(frame), 1), "Monthly revenue": group["MonthlyCharges"].sum() if "MonthlyCharges" in group else 0})
    return pd.DataFrame(rows)
