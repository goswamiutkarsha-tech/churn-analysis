from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import APP_TITLE, FEATURE_COLUMNS, ID_COLUMN, MODEL_PATH, NUMERIC_COLUMNS, RISK_LOW_MAX, RISK_MEDIUM_MAX
from src.business_insights import churn_rate, observations, retention_actions
from src.data_loader import find_local_dataset, load_csv
from src.model_training import load_model, train_models
from src.prediction import predict_customers
from src.segmentation import risk_summary
from src.visualizations import LAYOUT, bar_churn, churn_donut, confusion_figure, histogram, roc_figure

st.set_page_config(page_title="Churn Intelligence", page_icon="◉", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#F5F7FB;color:#192338;}
[data-testid="stSidebar"] {background:#111B2E;color:#F4F7FC;}
[data-testid="stSidebar"] * {color:#F4F7FC;}
.hero {padding:1.1rem 0 .4rem 0;}
.eyebrow {text-transform:uppercase;letter-spacing:.14em;color:#6B7C93;font-size:.72rem;font-weight:700;}
.hero h1 {font-family:Manrope,sans-serif;font-size:2.05rem;line-height:1.18;color:#17243A;margin:.32rem 0;}
.hero p {color:#66748A;margin-top:.2rem;}
.metric-card {background:white;border:1px solid #E5EAF2;border-radius:14px;padding:1rem 1.1rem;box-shadow:0 4px 16px rgba(27,45,75,.04);min-height:102px;}
.metric-label {font-size:.76rem;color:#718096;font-weight:600;}
.metric-value {font-family:Manrope,sans-serif;font-size:1.65rem;font-weight:800;color:#192943;padding-top:.25rem;}
.metric-note {font-size:.72rem;color:#8A96A8;margin-top:.05rem;}
.section-title {font-family:Manrope,sans-serif;color:#1B2940;font-size:1.15rem;font-weight:700;margin:.7rem 0;}
div[data-testid="stDataFrame"] {border:1px solid #E5EAF2;border-radius:12px;overflow:hidden;}
div.stButton > button {border-radius:9px;font-weight:600;}
</style>
""", unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def header(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">Retention intelligence / {title}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def money(value):
    return f"${value:,.0f}"

def load_data():
    uploaded = st.session_state.get("uploaded_data")
    if uploaded is not None:
        return uploaded
    local = find_local_dataset()
    if local:
        data, errors, warnings = load_csv(local)
        if errors:
            st.sidebar.error("Local dataset issue: " + "; ".join(errors))
        else:
            for warning in warnings:
                st.sidebar.warning(warning)
            return data
    return None

def active_filters(data):
    filtered = data.copy()
    with st.sidebar.expander("Global filters", expanded=False):
        for col, label in [("gender", "Gender"), ("Contract", "Contract"), ("PaymentMethod", "Payment method"), ("InternetService", "Internet service"), ("OnlineSecurity", "Online security"), ("TechSupport", "Tech support"), ("StreamingTV", "Streaming TV"), ("Churn", "Actual churn")]:
            if col not in filtered:
                continue
            choices = sorted(filtered[col].dropna().unique().tolist())
            selected = st.multiselect(label, choices, default=choices, key=f"filter_{col}")
            filtered = filtered[filtered[col].isin(selected)]
        if "tenure" in filtered:
            lo = int(filtered.tenure.min()) if filtered.tenure.notna().any() else 0
            hi = int(filtered.tenure.max()) if filtered.tenure.notna().any() else 72
            if hi > lo:
                tenure_range = st.slider("Tenure (months)", lo, hi, (lo, hi), key="global_tenure")
                filtered = filtered[filtered.tenure.between(*tenure_range)]
    return filtered

def risk_data(data, low_max=RISK_LOW_MAX, medium_max=RISK_MEDIUM_MAX):
    pack = st.session_state.get("model_pack")
    if not pack:
        return None
    pred = predict_customers(pack["model"], data[FEATURE_COLUMNS], low_max, medium_max)
    if ID_COLUMN in data:
        pred.insert(0, ID_COLUMN, data[ID_COLUMN].to_numpy())
    return pred

st.sidebar.markdown("### CHURN INTELLIGENCE")
st.sidebar.caption("Customer retention workspace")
page = st.sidebar.radio("Workspace", ["01 · Overview", "02 · Customer Explorer", "03 · Churn Analysis", "04 · Model Evaluation", "05 · Prediction Studio", "06 · Business Insights"], label_visibility="collapsed")
st.sidebar.divider()
uploader = st.sidebar.file_uploader("Load customer CSV", type=["csv"], help="Upload the IBM Telco Customer Churn CSV.")
if uploader is not None:
    data, errors, warnings = load_csv(io.BytesIO(uploader.getvalue()))
    if errors:
        st.session_state.pop("uploaded_data", None)
        for error in errors:
            st.sidebar.error(error)
    else:
        st.session_state.uploaded_data = data
        for warning in warnings:
            st.sidebar.warning(warning)
        st.sidebar.success(f"Loaded {len(data):,} customers")

with st.sidebar.expander("Risk thresholds", expanded=False):
    low_threshold = st.slider("Low risk ceiling", 0.0, 0.95, float(RISK_LOW_MAX), 0.05)
    medium_threshold = st.slider("Medium risk ceiling", min_value=min(1.0, low_threshold + 0.05), max_value=1.0,
                                 value=max(float(RISK_MEDIUM_MAX), min(1.0, low_threshold + 0.05)), step=0.05)

model_pack = st.session_state.get("model_pack")
if model_pack is None:
    model_pack = load_model()
    if model_pack:
        st.session_state.model_pack = model_pack
data = load_data()
if data is None:
    header("Customer Churn Prediction & Retention Intelligence Platform", "Understand churn patterns, estimate customer risk, and focus retention action where it can matter.")
    st.info("Upload a valid IBM Telco Customer Churn CSV to begin. No sample or synthetic customer records are created.")
    st.markdown("### Getting the dataset\nDownload the `WA_Fn-UseC_-Telco-Customer-Churn.csv` file from the [IBM Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), then upload it in the sidebar. You may also place it in `data/` under that filename.")
    st.markdown("### Expected data\nThe standard 21-column IBM Telco schema is supported, including `customerID`, `Churn`, and the customer, service, tenure, and billing fields. `TotalCharges` is parsed as numeric; blank values are imputed inside the training pipeline.")
    st.stop()

filtered = active_filters(data)
if filtered.empty:
    st.warning("No customers match the current filters. Adjust the filters in the sidebar.")
    st.stop()
model_pack = st.session_state.get("model_pack")
predictions = risk_data(filtered, low_threshold, medium_threshold) if model_pack else None

if page.startswith("01"):
    header("Overview", "A live view of your customer base and retention health.")
    total = len(filtered); churned = int((filtered.Churn == "Yes").sum()); active = total - churned
    cols = st.columns(6)
    vals = [("Total customers", f"{total:,}", "In current filter"), ("Churned", f"{churned:,}", "Historical churn"), ("Active", f"{active:,}", "Currently retained"), ("Churn rate", f"{churned/max(total,1):.1%}", "Historical rate"), ("Avg. monthly charges", money(filtered.MonthlyCharges.mean()), "Per customer"), ("Total revenue", money(filtered.TotalCharges.sum()), "Cumulative customer charges")]
    for c, (label, value, note) in zip(cols, vals):
        with c: metric(label, value, note)
    st.write("")
    left, right = st.columns([1, 1.4])
    with left: st.plotly_chart(churn_donut(filtered), use_container_width=True)
    with right:
        by_contract = filtered.groupby("Contract", dropna=False).agg(Customers=("Churn", "size"), MonthlyRevenue=("MonthlyCharges", "sum")).reset_index()
        fig = px.bar(by_contract, x="Contract", y="MonthlyRevenue", color="Contract", text="Customers", title="Monthly revenue by contract", color_discrete_sequence=["#4966D8", "#1F9D78", "#E9A23B"])
        fig.update_layout(**LAYOUT, showlegend=False, yaxis_title="Monthly charges ($)")
        st.plotly_chart(fig, use_container_width=True)
    a, b = st.columns(2)
    with a: st.plotly_chart(histogram(filtered, "tenure", "Customer tenure (months)"), use_container_width=True)
    with b: st.plotly_chart(histogram(filtered, "MonthlyCharges", "Monthly charges distribution"), use_container_width=True)
    if predictions is not None:
        st.markdown('<div class="section-title">Predicted customer risk</div>', unsafe_allow_html=True)
        summary = risk_summary(predictions)
        cols = st.columns(3)
        for c, row in zip(cols, summary.to_dict("records")):
            with c: metric(row["Risk segment"], f"{row['Customers']:,}", f"{row['Share']:.1%} of customers · {money(row['Monthly revenue'])} monthly revenue")

elif page.startswith("02"):
    header("Customer Explorer", "Find a customer and inspect their profile, services, billing, and model risk.")
    q = st.text_input("Search by customer ID", placeholder="e.g. 7590-VHVEG")
    view = filtered.copy()
    if q and ID_COLUMN in view:
        view = view[view[ID_COLUMN].astype(str).str.contains(q, case=False, na=False)]
    if predictions is not None and len(view):
        view = view.merge(predictions[[ID_COLUMN, "Churn probability", "Risk", "Predicted churn"]], on=ID_COLUMN, how="left")
    st.caption(f"Showing {len(view):,} of {len(filtered):,} customers")
    st.dataframe(view, use_container_width=True, hide_index=True, height=500)
    st.download_button("Download filtered customer data", view.to_csv(index=False).encode("utf-8"), "filtered_customers.csv", "text/csv")
    if q and len(view) == 1:
        row = view.iloc[0]
        st.markdown("### Customer profile")
        cols = st.columns(4)
        for c, key in zip(cols, ["gender", "tenure", "Contract", "MonthlyCharges"]):
            with c: metric(key, money(row[key]) if key == "MonthlyCharges" else str(row[key]))

elif page.startswith("03"):
    header("Churn Analysis", "Explore observed churn differences across customer and service groups.")
    cols = st.columns(2)
    for col, c in zip(["Contract", "PaymentMethod", "InternetService", "gender"], cols * 2):
        with c: st.plotly_chart(bar_churn(filtered, col), use_container_width=True)
    l, r = st.columns(2)
    with l: st.plotly_chart(histogram(filtered, "tenure", "Tenure distribution by actual churn"), use_container_width=True)
    with r: st.plotly_chart(histogram(filtered, "MonthlyCharges", "Monthly charges by actual churn"), use_container_width=True)
    st.markdown("### Demographic patterns")
    demographic_cols = st.columns(3)
    for col, c in zip(["SeniorCitizen", "Partner", "Dependents"], demographic_cols):
        with c: st.plotly_chart(bar_churn(filtered, col), use_container_width=True)
    numeric = filtered[[c for c in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"] if c in filtered]].corr()
    fig = px.imshow(numeric, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Numeric feature correlation")
    fig.update_layout(**LAYOUT)
    st.plotly_chart(fig, use_container_width=True)
    service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling", "Partner", "Dependents"]
    rates = []
    for col in service_cols:
        for value, group in filtered.groupby(col, dropna=False):
            rates.append({"Attribute": col, "Value": str(value), "Customers": len(group), "Churn rate": (group.Churn == "Yes").mean()})
    if rates:
        fig = px.bar(pd.DataFrame(rates), x="Churn rate", y="Attribute", color="Value", orientation="h", barmode="group", title="Observed churn by subscribed services", color_discrete_sequence=["#4966D8", "#1F9D78", "#E9A23B", "#7B61A8"])
        fig.update_layout(**LAYOUT, xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Data observations")
    for note in observations(filtered): st.markdown(f"- {note}")

elif page.startswith("04"):
    header("Model Evaluation", "Compare classifiers on a stratified holdout and inspect churn detection trade-offs.")
    if st.button("Train / refresh models", type="primary"):
        with st.spinner("Training Logistic Regression, Decision Tree, and Random Forest…"):
            try:
                pack = train_models(data)
                st.session_state.model_pack = pack
                st.success(f"Saved the selected model: {pack['selected_model']}")
            except Exception as exc:
                st.error(f"Model training failed: {exc}")
    pack = st.session_state.get("model_pack")
    if not pack:
        st.info("No trained model is available yet. Train from the full loaded dataset to enable evaluation and customer predictions.")
    else:
        st.success(f"Selected model: **{pack['selected_model']}**. Selection score balances holdout recall (55%) and ROC-AUC (45%) to support churn detection.")
        metrics_df = pd.DataFrame({name: {k: v for k,v in scores.items() if k in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]} for name, scores in pack["metrics"].items()}).T.reset_index(names="Model")
        st.dataframe(metrics_df.style.format({k:"{:.3f}" for k in ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]}), use_container_width=True, hide_index=True)
        st.plotly_chart(roc_figure(pack["metrics"]), use_container_width=True)
        cols = st.columns(3)
        for col, (name, scores) in zip(cols, pack["metrics"].items()):
            with col: st.plotly_chart(confusion_figure(scores["confusion_matrix"], name), use_container_width=True)
        fitted = pack["model"]
        try:
            names = fitted.named_steps["preprocess"].get_feature_names_out()
            importance = fitted.named_steps["model"].coef_[0] if hasattr(fitted.named_steps["model"], "coef_") else fitted.named_steps["model"].feature_importances_
            feature_df = pd.DataFrame({"Feature": names, "Importance": importance}).assign(Absolute=lambda d: d.Importance.abs()).nlargest(18, "Absolute").sort_values("Importance")
            fig = px.bar(feature_df, x="Importance", y="Feature", orientation="h", title="Largest model contributions", color="Importance", color_continuous_scale="RdBu")
            fig.update_layout(**LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Coefficients show direction for logistic regression. Tree importance scores show relative split contribution, not causal effects.")
        except Exception as exc:
            st.caption(f"Feature contribution chart unavailable for this estimator: {exc}")
        st.caption(f"Pipeline artifact: {MODEL_PATH}")

elif page.startswith("05"):
    header("Prediction Studio", "Score an individual customer with the fitted training pipeline.")
    if not model_pack:
        st.warning("Train a model on the Model Evaluation page to enable predictions.")
    else:
        defaults = data.iloc[0]
        with st.form("prediction_form"):
            st.markdown("#### Customer profile")
            col1, col2, col3 = st.columns(3)
            values = {}
            options = {"gender":["Female","Male"], "Partner":["Yes","No"], "Dependents":["Yes","No"], "PhoneService":["Yes","No"], "MultipleLines":["No phone service","No","Yes"], "InternetService":["DSL","Fiber optic","No"], "OnlineSecurity":["No","Yes","No internet service"], "OnlineBackup":["No","Yes","No internet service"], "DeviceProtection":["No","Yes","No internet service"], "TechSupport":["No","Yes","No internet service"], "StreamingTV":["No","Yes","No internet service"], "StreamingMovies":["No","Yes","No internet service"], "Contract":["Month-to-month","One year","Two year"], "PaperlessBilling":["Yes","No"], "PaymentMethod":["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]}
            with col1:
                for field in ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines"]:
                    if field in NUMERIC_COLUMNS:
                        values[field] = st.number_input(field, min_value=0, max_value=120 if field == "tenure" else 1, value=int(defaults[field]) if pd.notna(defaults[field]) else 0)
                    else:
                        opts = options[field]; default = str(defaults[field]) if str(defaults[field]) in opts else opts[0]
                        values[field] = st.selectbox(field, opts, index=opts.index(default))
            with col2:
                for field in ["InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
                    opts = options[field]; default = str(defaults[field]) if str(defaults[field]) in opts else opts[0]
                    values[field] = st.selectbox(field, opts, index=opts.index(default))
            with col3:
                for field in ["Contract", "PaperlessBilling", "PaymentMethod"]:
                    opts = options[field]; default = str(defaults[field]) if str(defaults[field]) in opts else opts[0]
                    values[field] = st.selectbox(field, opts, index=opts.index(default))
                values["MonthlyCharges"] = st.number_input("MonthlyCharges ($)", min_value=0.0, value=float(defaults.MonthlyCharges))
                values["TotalCharges"] = st.number_input("TotalCharges ($)", min_value=0.0, value=float(defaults.TotalCharges) if pd.notna(defaults.TotalCharges) else 0.0)
            submitted = st.form_submit_button("Calculate churn risk", type="primary")
        if submitted:
            try:
                row = pd.DataFrame([{c: values[c] for c in FEATURE_COLUMNS}])
                result = predict_customers(model_pack["model"], row, low_threshold, medium_threshold).iloc[0]
                probability = result["Churn probability"]
                st.markdown("### Risk assessment")
                cols = st.columns(3)
                with cols[0]: metric("Churn probability", f"{probability:.1%}", "Estimated model probability")
                with cols[1]: metric("Risk segment", result["Risk"], f"Configured thresholds: {low_threshold:.0%} / {medium_threshold:.0%}")
                with cols[2]: metric("Prediction", result["Predicted churn"], "At a 50% classification threshold")
                st.progress(float(probability), text=f"Estimated churn risk: {probability:.1%}")
                st.info("Suggested action: review the customer's service experience and offer a relevant support or contract option. Treat this score as a prioritization signal, not a guaranteed outcome.")
                output = row.copy(); output["Churn probability"] = probability; output["Risk"] = result["Risk"]; output["Predicted churn"] = result["Predicted churn"]
                st.download_button("Download prediction", output.to_csv(index=False).encode(), "customer_churn_prediction.csv", "text/csv")
            except Exception as exc:
                st.error(f"Could not score this customer: {exc}")

elif page.startswith("06"):
    header("Business Insights", "Connect observed customer patterns to practical, testable retention opportunities.")
    for note in observations(filtered): st.markdown(f"- {note}")
    st.markdown("### Suggested retention actions")
    for title, detail in retention_actions(filtered):
        with st.container(border=True):
            st.markdown(f"**{title}**  \n{detail}")
    st.markdown("### Risk segments")
    if predictions is None:
        st.info("Train a model to segment customers by estimated churn probability.")
    else:
        summary = risk_summary(predictions)
        st.dataframe(summary.style.format({"Share":"{:.1%}", "Monthly revenue":"${:,.0f}"}), use_container_width=True, hide_index=True)
        high = predictions[predictions.Risk == "High Risk"].copy()
        st.markdown(f"**High risk:** {len(high):,} customers; associated monthly charges {money(high.MonthlyCharges.sum())}.")
        st.caption("Risk segments are model estimates. Observed patterns above describe this dataset; suggested interventions are hypotheses that should be evaluated through controlled trials.")
        st.download_button("Export high-risk customers", high.to_csv(index=False).encode(), "high_risk_customers.csv", "text/csv")

st.sidebar.divider()
st.sidebar.caption("IBM Telco schema · Customer data remains in this session")
