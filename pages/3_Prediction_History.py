
import streamlit as st
import pandas as pd
import plotly.express as px

from src.ui import apply_styles, show_footer
from src.config import ENABLE_HISTORY

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Prediction History",
    page_icon="🕒",
    layout="wide"
)

apply_styles()

st.title("🕒 Prediction History")

# ==========================================
# PUBLIC MODE SECURITY CHECK
# ==========================================

if not ENABLE_HISTORY:

    st.info(
        "🔒 Prediction history is disabled in the "
        "public version to protect user privacy."
    )

    st.markdown("""
    ### Why is history disabled?

    - Prevents users from accessing other users' predictions.
    - Prevents unauthorized deletion of saved records.
    - Avoids storing user-submitted text in a shared database.

    Prediction history is available when running
    SentimentAI in local mode.
    """)

    show_footer()

    st.stop()

# Import database only after security check
from src.database import get_history, clear_history

# ==========================================
# PAGE INTRODUCTION
# ==========================================

st.caption(
    "Explore and manage previous emotion predictions."
)

st.caption("🟢 Local Mode — SQLite History Enabled")

st.divider()

# ==========================================
# RETRIEVE DATABASE RECORDS
# ==========================================

records = get_history()

if not records:

    st.info("No predictions saved yet.")

    show_footer()

    st.stop()

df = pd.DataFrame(records)

# ==========================================
# SUMMARY METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Predictions",
    len(df)
)

col2.metric(
    "Average Confidence",
    f"{df['confidence'].mean():.2f}%"
)

col3.metric(
    "Most Frequent Emotion",
    df["emotion"].mode()[0].title()
)

st.divider()

# ==========================================
# FILTERS
# ==========================================

st.subheader("Filter Predictions")

col1, col2 = st.columns(2)

with col1:

    emotion = st.selectbox(
        "Filter by Emotion",
        ["All"] + sorted(df["emotion"].unique())
    )

with col2:

    model = st.selectbox(
        "Filter by Model",
        ["All"] + sorted(df["model"].unique())
    )

filtered = df.copy()

if emotion != "All":

    filtered = filtered[
        filtered["emotion"] == emotion
    ]

if model != "All":

    filtered = filtered[
        filtered["model"] == model
    ]

# ==========================================
# TEXT SEARCH
# ==========================================

search = st.text_input("Search previous text")

if search:

    filtered = filtered[
        filtered["text"].str.contains(
            search,
            case=False,
            regex=False,
            na=False
        )
    ]

st.caption(
    f"Showing {len(filtered)} of {len(df)} predictions"
)

# ==========================================
# EMOTION DISTRIBUTION
# ==========================================

st.subheader("Emotion Distribution")

if not filtered.empty:

    counts = (
        filtered["emotion"]
        .value_counts()
        .reset_index()
    )

    counts.columns = ["Emotion", "Count"]

    colors = {
        "joy": "#22c55e",
        "sadness": "#3b82f6",
        "anger": "#ef4444",
        "fear": "#f59e0b",
        "love": "#ec4899",
        "surprise": "#8b5cf6"
    }

    fig = px.bar(
        counts,
        x="Emotion",
        y="Count",
        color="Emotion",
        color_discrete_map=colors,
        text_auto=True
    )

    fig.update_layout(
        showlegend=False,
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:

    st.info("No matching predictions.")

# ==========================================
# HISTORY TABLE
# ==========================================

st.subheader("Prediction Records")

st.dataframe(
    filtered,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# EXPORT HISTORY
# ==========================================

st.download_button(
    "📥 Download History",
    data=filtered.to_csv(index=False),
    file_name="prediction_history.csv",
    mime="text/csv",
    disabled=filtered.empty
)

st.divider()

# ==========================================
# DELETE HISTORY
# ==========================================

with st.expander("Manage History"):

    st.warning(
        "This action permanently deletes all saved "
        "predictions, including records outside "
        "the current filters."
    )

    confirm = st.checkbox(
        "I understand that all saved history will be deleted."
    )

    if st.button(
        "🗑️ Clear All History",
        disabled=not confirm
    ):

        if ENABLE_HISTORY:

            clear_history()

            st.rerun()

# ==========================================
# FOOTER
# ==========================================

show_footer()
