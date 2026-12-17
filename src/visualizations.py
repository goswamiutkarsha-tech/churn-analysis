"""Consistent Plotly visualizations."""
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

COLORS = ["#4966D8", "#1F9D78", "#E9A23B", "#D95D62", "#7B61A8", "#5B9BD5"]
LAYOUT = dict(template="plotly_white", margin=dict(l=18, r=18, t=48, b=18), font=dict(family="Inter, Arial", color="#243044"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")

def churn_donut(data):
    counts = data.Churn.value_counts().rename_axis("Status").reset_index(name="Customers")
    fig = px.pie(counts, names="Status", values="Customers", hole=.68, color="Status", color_discrete_map={"Yes":"#D95D62", "No":"#1F9D78"})
    fig.update_traces(textinfo="percent", textfont_size=13)
    fig.update_layout(**LAYOUT, title="Customer retention", legend_title_text="")
    return fig

def bar_churn(data, column, title=None):
    grouped = data.groupby([column, "Churn"], dropna=False).size().reset_index(name="Customers")
    grouped["Churn rate"] = grouped["Customers"] / grouped.groupby(column)["Customers"].transform("sum")
    fig = px.bar(grouped, x=column, y="Churn rate", color="Churn", barmode="group", color_discrete_map={"No":"#1F9D78", "Yes":"#D95D62"}, title=title or f"Churn rate by {column}")
    fig.update_layout(**LAYOUT, yaxis_tickformat=".0%", legend_title_text="Churn")
    return fig

def histogram(data, column, title=None):
    fig = px.histogram(data, x=column, color="Churn" if "Churn" in data else None, barmode="overlay", opacity=.78, color_discrete_map={"No":"#1F9D78", "Yes":"#D95D62"}, title=title or f"{column} distribution")
    fig.update_layout(**LAYOUT)
    return fig

def confusion_figure(matrix, title):
    fig = px.imshow(matrix, text_auto=True, x=["Predicted retained", "Predicted churn"], y=["Actual retained", "Actual churn"], color_continuous_scale="Blues", title=title, aspect="auto")
    fig.update_layout(**LAYOUT)
    return fig

def roc_figure(metrics):
    fig = go.Figure()
    for name, metric in metrics.items():
        curve = metric["roc_curve"]
        fig.add_trace(go.Scatter(x=curve["fpr"], y=curve["tpr"], mode="lines", name=f"{name} (AUC {metric['ROC-AUC']:.2f})"))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(dash="dash", color="#9AA3B2"), name="Chance"))
    fig.update_layout(**LAYOUT, title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
    return fig
