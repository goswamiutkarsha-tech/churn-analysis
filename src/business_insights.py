"""Observed churn patterns and practical retention actions."""
import pandas as pd

def churn_rate(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    if by not in frame or "Churn" not in frame:
        return pd.DataFrame()
    return (frame.groupby(by, dropna=False)["Churn"].apply(lambda s: (s == "Yes").mean()).rename("Churn rate").reset_index().sort_values("Churn rate", ascending=False))

def observations(frame: pd.DataFrame) -> list[str]:
    notes = []
    if frame.empty or "Churn" not in frame:
        return ["Upload a valid Telco churn dataset to generate observations."]
    overall = (frame.Churn == "Yes").mean()
    notes.append(f"Observed churn is {overall:.1%} across {len(frame):,} customers.")
    for col, label in [("Contract", "contract"), ("PaymentMethod", "payment method"), ("InternetService", "internet service")]:
        rates = churn_rate(frame, col)
        if len(rates) >= 2:
            top = rates.iloc[0]
            notes.append(f"{top[col]} has the highest observed churn among {label} groups ({top['Churn rate']:.1%}).")
    if "tenure" in frame:
        bins = pd.cut(frame.tenure, [0, 6, 12, 24, 48, 72], include_lowest=True)
        by_tenure = frame.assign(_tenure_bin=bins).groupby("_tenure_bin", observed=True).Churn.apply(lambda s: (s == "Yes").mean())
        if not by_tenure.empty:
            notes.append(f"Customers in the {by_tenure.idxmax()} tenure band show the highest observed churn ({by_tenure.max():.1%}).")
    return notes

def retention_actions(frame: pd.DataFrame) -> list[tuple[str, str]]:
    actions = []
    if "Contract" in frame and "Churn" in frame:
        rates = churn_rate(frame, "Contract")
        if not rates.empty:
            group = rates.iloc[0]
            actions.append((f"Review {group['Contract']} customers", "Test an appropriately priced longer-term plan or a contract transition offer; measure incremental retention against a control group."))
    if "tenure" in frame:
        actions.append(("Strengthen early-tenure onboarding", "Contact new customers before the first renewal point, resolve setup issues, and track activation and support outcomes."))
    if "MonthlyCharges" in frame:
        actions.append(("Review high-charge accounts", "Offer a service and bill review to customers with high charges; validate value perception before offering discounts."))
    if not actions:
        actions.append(("Improve retention measurement", "Use the uploaded customer patterns to design a measurable, controlled retention test."))
    return actions
