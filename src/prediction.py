"""Inference helpers shared by the UI and tests."""
import pandas as pd
import numpy as np
from src.segmentation import assign_risk

def predict_customers(model, customers: pd.DataFrame, low_max=0.30, medium_max=0.60) -> pd.DataFrame:
    frame = customers.copy()
    probabilities = np.asarray(model.predict_proba(frame))[:, 1]
    frame["Churn probability"] = probabilities
    frame["Risk"] = assign_risk(probabilities, low_max, medium_max)
    frame["Predicted churn"] = np.where(probabilities >= 0.5, "Yes", "No")
    return frame
