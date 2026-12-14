
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.ui import apply_styles, show_footer

from src.sentiment import SentimentAnalyzer

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

apply_styles()

@st.cache_resource
def load_analyzer():
    return SentimentAnalyzer()


analyzer = load_analyzer()

st.title("💬 Sentiment Analysis")

st.caption(
    "Understand the overall sentiment behind text using VADER."
)

st.divider()

text = st.text_area(
    "Enter your text",
    placeholder="I absolutely love this product!",
    height=180
)

if st.button(
    "Analyze Sentiment",
    type="primary",
    use_container_width=True
):

    try:

        result = analyzer.analyze(text)

        st.session_state["sentiment_result"] = result

    except ValueError as e:

        st.session_state.pop("sentiment_result", None)

        st.warning(str(e))


if "sentiment_result" in st.session_state:

    result = st.session_state["sentiment_result"]

    sentiment = result["sentiment"]

    emojis = {
        "Positive": "😊",
        "Negative": "😞",
        "Neutral": "😐"
    }

    st.divider()
    st.header("Analysis Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Detected Sentiment",
        f"{emojis[sentiment]} {sentiment}"
    )

    col2.metric(
        "Compound Score",
        f"{result['compound']:.4f}"
    )

    # Sentiment gauge
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=result["compound"],
            title={"text": "Overall Sentiment"},
            gauge={
                "axis": {"range": [-1, 1]},
                "bar": {"color": "#6366f1"},
                "steps": [
                    {
                        "range": [-1, -0.05],
                        "color": "#ef4444"
                    },
                    {
                        "range": [-0.05, 0.05],
                        "color": "#9ca3af"
                    },
                    {
                        "range": [0.05, 1],
                        "color": "#22c55e"
                    }
                ]
            }
        )
    )

    fig.update_layout(height=350)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Sentiment distribution
    df = pd.DataFrame({
        "Sentiment": [
            "Positive",
            "Negative",
            "Neutral"
        ],
        "Score": [
            result["positive"],
            result["negative"],
            result["neutral"]
        ]
    })

    fig2 = px.pie(
        df,
        names="Sentiment",
        values="Score",
        hole=0.45,
        color="Sentiment",
        color_discrete_map={
            "Positive": "#22c55e",
            "Negative": "#ef4444",
            "Neutral": "#9ca3af"
        },
        title="Sentiment Distribution"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "VADER scores are sentiment proportions, "
        "not trained-model confidence probabilities."
    )

    if st.button("Clear Results"):

        del st.session_state["sentiment_result"]

        st.rerun()

st.divider()

show_footer()
