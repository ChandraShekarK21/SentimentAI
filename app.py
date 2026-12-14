
import streamlit as st
import pandas as pd
import plotly.express as px

from src.ui import apply_styles, show_footer
from src.prediction import SentimentPredictor
from src.config import ENABLE_HISTORY

if ENABLE_HISTORY:
    from src.database import save_prediction


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SentimentAI",
    page_icon="🧠",
    layout="wide"
)

apply_styles()

# ==========================================
# LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_predictor():
    return SentimentPredictor()


predictor = load_predictor()

# ==========================================
# EMOTION EMOJIS AND COLORS
# ==========================================

emojis = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨",
    "love": "❤️",
    "surprise": "😲"
}

colors = {
    "joy": "#22c55e",
    "sadness": "#3b82f6",
    "anger": "#ef4444",
    "fear": "#f59e0b",
    "love": "#ec4899",
    "surprise": "#8b5cf6"
}

# ==========================================
# SESSION STATE
# ==========================================

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 SentimentAI")
    st.caption("AI-powered Emotion Detection")

    if ENABLE_HISTORY:
        st.caption("🟢 Local Mode")
    else:
        st.caption("🌐 Public Mode")

    st.divider()

    st.header("⚙️ Configuration")

    model_names = list(predictor.models.keys())

    model_name = st.selectbox(
        "Select ML Model",
        model_names,
        index=model_names.index(
            predictor.default_model
        )
    )

    st.divider()

    st.subheader("Technologies")

    st.markdown("""
    - Python
    - Natural Language Processing
    - Scikit-learn
    - Streamlit
    - Plotly
    - SQLite
    """)

# ==========================================
# MAIN HEADING
# ==========================================

st.markdown("""
<h1 style="
    font-size: 42px;
    color: #A5B4FC;
    font-weight: 800;
">
    SentimentAI
</h1>

<h3>Understand the emotions behind words.</h3>

<p style="color: #94A3B8;">
    Intelligent text analysis powered by
    Natural Language Processing and Machine Learning.
</p>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

col1.metric("Machine Learning Models", 3)
col2.metric("Emotion Classes", 6)
col3.metric("Sentiment Classes", 3)

st.divider()

# ==========================================
# QUICK TEST EXAMPLES
# ==========================================

examples = {
    "Joy": "I am extremely happy about my achievement!",
    "Sadness": "I feel lonely and disappointed today.",
    "Anger": "I am furious about this situation.",
    "Fear": "I am scared about what might happen.",
    "Love": "I love spending time with my family.",
    "Surprise": "I cannot believe this unexpected news!"
}

if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""

st.caption("Quick test examples")

cols = st.columns(6)

for col, (emotion, sentence) in zip(cols, examples.items()):

    if col.button(
        f"{emojis[emotion.lower()]} {emotion}",
        key=f"example_{emotion}"
    ):
        st.session_state["input_text"] = sentence
        st.session_state["prediction_result"] = None

# ==========================================
# TEXT INPUT
# ==========================================

text = st.text_area(
    "Enter your text",
    placeholder="Enter a sentence to analyze...",
    height=180,
    key="input_text"
)

st.caption(f"Characters: {len(text)}")

# ==========================================
# HISTORY PREFERENCE
# ==========================================

save_to_history = False

if ENABLE_HISTORY:

    save_to_history = st.checkbox(
        "Save prediction to history",
        value=False,
        help="Store this text and prediction in the local SQLite database."
    )

else:

    st.caption(
        "🔒 Prediction history is disabled in public mode."
    )

# ==========================================
# ANALYZE BUTTON
# ==========================================

if st.button(
    "🔍 Analyze Emotion",
    type="primary",
    use_container_width=True
):

    st.session_state["prediction_result"] = None

    try:

        with st.spinner("Analyzing your text..."):

            result = predictor.predict(
                text, model_name
            )

        # Store result in session state
        st.session_state["prediction_result"] = result

        # Save only when local history is enabled
        if ENABLE_HISTORY and save_to_history:

            try:

                save_prediction(result)

                st.success(
                    "Prediction saved to history successfully!"
                )

            except Exception:

                st.warning(
                    "Prediction successful, but saving failed."
                )

    except ValueError as e:

        st.warning(str(e))

# ==========================================
# DISPLAY PREDICTION RESULTS
# ==========================================

if st.session_state["prediction_result"] is not None:

    result = st.session_state["prediction_result"]

    emotion = result["emotion"]
    confidence = result["confidence"]

    st.divider()

    st.header("📊 Analysis Results")

    st.caption(f"Model used: {result['model']}")

    if text != result["text"] or model_name != result["model"]:
        st.info(
            "The input or model has changed. "
            "Click Analyze Emotion to generate updated results."
        )

    # Result metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Detected Emotion",
        f"{emojis.get(emotion, '')} {emotion.title()}"
    )

    col2.metric(
        "Model Confidence",
        f"{confidence:.2f}%"
    )

    col3.metric(
        "Words Analyzed",
        len(result["cleaned_text"].split())
    )

    # Confidence progress bar
    st.write("Prediction Confidence")

    st.progress(
        max(0.0, min(confidence / 100, 1.0))
    )

    st.caption(
        "Confidence represents the model's estimated "
        "probability, not guaranteed correctness."
    )

    # Confidence interpretation
    if confidence >= 80:

        st.success("High confidence prediction")

    elif confidence >= 50:

        st.info("Moderate confidence prediction")

    else:

        st.warning(
            "Low confidence prediction. "
            "The model is uncertain about the emotion."
        )

    # ======================================
    # PROBABILITY DATAFRAME
    # ======================================

    df = pd.DataFrame({
        "Emotion": list(
            result["probabilities"].keys()
        ),
        "Probability": list(
            result["probabilities"].values()
        )
    })

    df = df.sort_values(
        "Probability",
        ascending=True
    )

    # ======================================
    # INTERACTIVE PROBABILITY CHART
    # ======================================

    fig = px.bar(
        df,
        x="Probability",
        y="Emotion",
        orientation="h",
        color="Emotion",
        color_discrete_map=colors,
        text_auto=".2f",
        title="Emotion Probability Distribution"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_range=[0, 100],
        xaxis_title="Probability (%)",
        yaxis_title="Emotion",
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ======================================
    # DETAILED PROBABILITIES
    # ======================================

    with st.expander("📋 View Detailed Probabilities"):

        probability_df = df.sort_values(
            "Probability",
            ascending=False
        ).copy()

        probability_df["Probability"] = (
            probability_df["Probability"].round(2)
        )

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )

    # ======================================
    # PREPROCESSING DETAILS
    # ======================================

    with st.expander("🔧 View NLP Preprocessing"):

        st.write("Original Text")
        st.code(result["text"], language="text")

        st.write("Preprocessed Text")
        st.code(result["cleaned_text"], language="text")

        st.write("Model Used")
        st.info(result["model"])

    # ======================================
    # CLEAR RESULTS
    # ======================================

    if st.button("🗑️ Clear Results"):

        st.session_state["prediction_result"] = None

        st.rerun()

# ==========================================
# FOOTER
# ==========================================

show_footer()
