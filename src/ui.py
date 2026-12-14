import streamlit as st


def apply_styles():

    st.markdown("""
    <style>

    /* Main content */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 14px;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 45px;
    }

    /* Text area */
    .stTextArea textarea {
        border-radius: 12px;
        font-size: 16px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        border-right: 1px solid #334155;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        border-radius: 12px;
    }

    /* Download buttons */
    .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
    }

    </style>
    """, unsafe_allow_html=True)


def show_footer():

    st.divider()

    st.caption(
        "SentimentAI • Natural Language Processing "
        "• Machine Learning • Streamlit"
    )