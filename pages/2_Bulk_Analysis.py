import streamlit as st
import pandas as pd
import plotly.express as px
from src.ui import apply_styles, show_footer

from src.prediction import SentimentPredictor

st.set_page_config(
    page_title="Bulk Analysis",
    page_icon="📂",
    layout="wide"
)

apply_styles()

@st.cache_resource
def load_predictor():
    return SentimentPredictor()

predictor = load_predictor()

st.title("📂 Bulk Text Analysis")

st.caption(
    "Analyze multiple texts simultaneously using NLP."
)

st.divider()

# Model selection
model_names = list(predictor.models.keys())

model_name = st.selectbox(
    "Select Machine Learning Model",
    model_names,
    index=model_names.index(
        predictor.default_model
    )
)

# Sample CSV
sample = pd.DataFrame({
    "text": [
        "I am very happy today",
        "I feel lonely and sad",
        "I am angry about this",
        "I love my family",
        "I am scared of the result",
        "This is an unexpected surprise"
    ]
})

st.download_button(
    "📥 Download Sample CSV",
    data=sample.to_csv(index=False),
    file_name="sample.csv",
    mime="text/csv"
)

# File upload
uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

    if df.empty:
        st.warning("The CSV file is empty.")
        st.stop()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.write(f"Total Records: {len(df)}")

    text_column = st.selectbox(
        "Select the column containing text",
        df.columns
    )

    if st.button(
        "🔍 Analyze All Records",
        type="primary",
        use_container_width=True
    ):

        results = []

        progress = st.progress(0)

        status = st.empty()

        for i, text in enumerate(df[text_column]):

            try:

                if pd.isna(text):
                    raise ValueError("Missing text")

                result = predictor.predict(
                    str(text),
                    model_name
                )

                results.append({
                    "predicted_emotion": result["emotion"],
                    "confidence": result["confidence"],
                    "cleaned_text": result["cleaned_text"],
                    "status": "Success"
                })

            except ValueError as e:

                results.append({
                    "predicted_emotion": None,
                    "confidence": None,
                    "cleaned_text": "",
                    "status": str(e)
                })

            progress.progress(
                (i + 1) / len(df)
            )

            status.text(
                f"Analyzing {i + 1}/{len(df)} records"
            )

        result_df = pd.concat(
            [
                df.reset_index(drop=True),
                pd.DataFrame(results)
            ],
            axis=1
        )

        st.session_state["bulk_results"] = result_df
        st.session_state["bulk_model"] = model_name

        status.success("Analysis completed!")

# Display saved results
if "bulk_results" in st.session_state:

    result_df = st.session_state["bulk_results"]

    successful = result_df[
        result_df["status"] == "Success"
    ]

    st.divider()

    st.header("📊 Analysis Results")

    st.caption(
        f"Model: {st.session_state['bulk_model']}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        len(result_df)
    )

    col2.metric(
        "Successfully Analyzed",
        len(successful)
    )

    col3.metric(
        "Failed Records",
        len(result_df) - len(successful)
    )

    if not successful.empty:

        emotion_counts = (
            successful["predicted_emotion"]
            .value_counts()
            .reset_index()
        )

        emotion_counts.columns = [
            "Emotion", "Count"
        ]

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                emotion_counts,
                names="Emotion",
                values="Count",
                hole=0.4,
                title="Emotion Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.bar(
                emotion_counts,
                x="Emotion",
                y="Count",
                color="Emotion",
                title="Emotion Frequency"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Detailed Results")

    st.dataframe(
        result_df,
        use_container_width=True
    )

    st.download_button(
        "📥 Download Analysis Results",
        data=result_df.to_csv(index=False),
        file_name="sentiment_results.csv",
        mime="text/csv",
        use_container_width=True
    )

    if st.button("Clear Results"):
        del st.session_state["bulk_results"]
        del st.session_state["bulk_model"]
        st.rerun()

st.divider()

show_footer()