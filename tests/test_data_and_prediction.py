"""Small synthetic fixtures exercise contracts only; the app never uses these as customer data."""
import pandas as pd
import unittest

from config import FEATURE_COLUMNS
from src.data_loader import validate_dataset
from src.prediction import predict_customers
from src.segmentation import assign_risk

def sample_frame():
    rows = []
    for i in range(12):
        row = {c: (i % 2 if c == "SeniorCitizen" else (i + 1) * 4 if c == "tenure" else (35.0 + i) if c == "MonthlyCharges" else (120.0 + i * 5) if c == "TotalCharges" else "Yes") for c in FEATURE_COLUMNS}
        row.update({"gender": "Female" if i % 2 else "Male", "InternetService": "DSL", "MultipleLines": "No", "Contract": "Month-to-month", "PaymentMethod": "Electronic check"})
        row["Churn"] = "Yes" if i % 3 == 0 else "No"
        row["customerID"] = f"test-{i}"
        rows.append(row)
    return pd.DataFrame(rows)

class ChurnTests(unittest.TestCase):
  def test_total_charges_and_duplicate_ids_are_handled(self):
    data = sample_frame()
    data["TotalCharges"] = data["TotalCharges"].astype("object")
    data.loc[0, "TotalCharges"] = " "
    data.loc[1, "customerID"] = data.loc[0, "customerID"]
    validated, errors, warnings = validate_dataset(data)
    self.assertFalse(errors)
    self.assertEqual(len(validated), len(data) - 1)
    self.assertTrue(pd.isna(validated["TotalCharges"].iloc[0]))
    self.assertTrue(any("duplicate" in warning for warning in warnings))

  def test_missing_required_column_is_reported(self):
    data = sample_frame().drop(columns=["Contract"])
    _, errors, _ = validate_dataset(data)
    self.assertTrue(any("Contract" in error for error in errors))

  def test_risk_thresholds_and_validation(self):
    self.assertEqual(list(assign_risk([0.1, 0.3, 0.6])), ["Low Risk", "Medium Risk", "High Risk"])
    with self.assertRaises(ValueError):
        assign_risk([0.4], 0.7, 0.6)

  def test_prediction_uses_probability_and_risk(self):
    class FakeModel:
        def predict_proba(self, X):
            return [[0.8, 0.2] for _ in range(len(X))]
    result = predict_customers(FakeModel(), pd.DataFrame([{c: 0 for c in FEATURE_COLUMNS}]))
    self.assertEqual(result.loc[0, "Churn probability"], 0.2)
    self.assertEqual(result.loc[0, "Risk"], "Low Risk")
    self.assertEqual(result.loc[0, "Predicted churn"], "No")

  def test_training_returns_comparable_models(self):
    from src.model_training import train_models
    result = train_models(sample_frame(), save_path=None)
    self.assertIn(result["selected_model"], result["metrics"])
    for scores in result["metrics"].values():
        self.assertTrue(0 <= scores["ROC-AUC"] <= 1)

if __name__ == "__main__":
    unittest.main()
