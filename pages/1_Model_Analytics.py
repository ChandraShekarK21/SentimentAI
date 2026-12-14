from src.ui import apply_styles, show_footer
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Model Analytics",
    page_icon="📊",
    layout="wide"
)

apply_styles()

ROOT = Path(__file__).resolve().parent.parent

st.title("📊 Model Analytics")
st.caption("Evaluate and compare trained ML models")

st.divider()

# Load saved model metrics
metrics_path = ROOT / "models" / "model_metrics.csv"

if not metrics_path.exists():
    st.error("Model metrics file not found.")
    st.stop()

df = pd.read_csv(metrics_path)

# Normalize column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

required = [
    "model", "accuracy", "precision_macro",
    "recall_macro", "f1_macro"
]

if not set(required).issubset(df.columns):
    st.error("Unexpected metrics file format.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

# Find best model
best = df.loc[df["f1_macro"].idxmax()]

# Summary metrics
col1, col2, col3 = st.columns(3)

col1.metric(
    "Best Accuracy",
    f"{df['accuracy'].max():.2%}"
)

col2.metric(
    "Best Macro F1-score",
    f"{best['f1_macro']:.2%}"
)

col3.metric(
    "Trained Models",
    len(df)
)

st.success(f"Best Model: {best['model']}")

st.divider()

# Model comparison chart
st.subheader("Model Performance Comparison")

fig = px.bar(
    df,
    x="model",
    y=[
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ],
    barmode="group",
    title="Comparison of Machine Learning Models"
)

fig.update_layout(
    xaxis_title="Machine Learning Model",
    yaxis_title="Score",
    yaxis_range=[0, 1],
    height=450,
    legend_title="Evaluation Metrics"
)

st.plotly_chart(fig, use_container_width=True)

# Detailed performance table
st.subheader("Detailed Performance Metrics")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)

# Individual metric comparison
st.subheader("Compare Individual Metrics")

metric = st.selectbox(
    "Select evaluation metric",
    [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]
)

fig2 = px.bar(
    df,
    x="model",
    y=metric,
    color="model",
    text_auto=".3f"
)

fig2.update_layout(
    showlegend=False,
    yaxis_range=[0, 1],
    height=400
)

st.plotly_chart(fig2, use_container_width=True)

# Download report
st.download_button(
    label="📥 Download Model Performance Report",
    data=df.to_csv(index=False),
    file_name="model_performance.csv",
    mime="text/csv"
)

st.divider()

with st.expander("Understand Evaluation Metrics"):

    st.markdown("""
    **Accuracy:** Percentage of correct predictions.

    **Macro Precision:** Average precision across all
    emotion classes.

    **Macro Recall:** Average recall across all
    emotion classes.

    **Macro F1-score:** Average of the individual
    F1-scores across all emotion classes.
    """)


show_footer()