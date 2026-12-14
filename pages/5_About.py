
import streamlit as st

from src.ui import apply_styles, show_footer

st.set_page_config(
    page_title="About SentimentAI",
    page_icon="ℹ️",
    layout="wide"
)

apply_styles()

# ==========================================
# PROJECT INTRODUCTION
# ==========================================

st.title("ℹ️ About SentimentAI")

st.subheader(
    "Understanding human emotions through Artificial Intelligence"
)

st.write("""
SentimentAI is an intelligent text analysis application
that uses Natural Language Processing and Machine Learning
to identify emotions and analyze sentiments from textual data.

The application combines trained machine learning models
with rule-based sentiment analysis to provide interactive
and meaningful insights.
""")

st.divider()

# ==========================================
# PROJECT OVERVIEW
# ==========================================

col1, col2, col3, col4 = st.columns(4)

col1.metric("ML Models", 3)
col2.metric("Emotion Classes", 6)
col3.metric("Sentiment Classes", 3)
col4.metric("Analysis Modules", 5)

st.divider()

# ==========================================
# KEY FEATURES
# ==========================================

st.header("🚀 Key Features")

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    ### 🧠 Emotion Detection
    Detect six different emotions using trained
    machine learning models.

    ### 📊 Model Analytics
    Compare models using accuracy, precision,
    recall and F1-score.

    ### 📂 Bulk Analysis
    Upload CSV files and analyze multiple
    text samples automatically.
    """)

with col2:

    st.markdown("""
    ### 🕒 Prediction History
    Save and retrieve previous predictions
    using SQLite.

    ### 💬 Sentiment Analysis
    Classify text into positive, negative
    and neutral sentiments using VADER.

    ### 📈 Interactive Visualizations
    Explore prediction scores and model
    performance through interactive charts.
    """)

st.divider()

# ==========================================
# MACHINE LEARNING MODELS
# ==========================================

st.header("🤖 Machine Learning Models")

st.markdown("""
| Model | Feature Extraction |
|---|---|
| Logistic Regression | TF-IDF |
| Multinomial Naive Bayes | Bag of Words |
| Multinomial Naive Bayes | TF-IDF |
""")

st.info("""
Logistic Regression with TF-IDF is the default
emotion classification model, selected based
on its evaluation performance.
""")

st.divider()

# ==========================================
# SUPPORTED EMOTIONS
# ==========================================

st.header("🎭 Supported Emotions")

emotions = [
    ("😊", "Joy"),
    ("😢", "Sadness"),
    ("😡", "Anger"),
    ("😨", "Fear"),
    ("❤️", "Love"),
    ("😲", "Surprise")
]

cols = st.columns(6)

for col, (emoji, emotion) in zip(cols, emotions):

    col.metric(emotion, emoji)

st.divider()

# ==========================================
# SYSTEM ARCHITECTURE
# ==========================================

st.header("🏗️ System Architecture")

st.graphviz_chart("""
digraph {

    rankdir=TB

    node [
        shape=box,
        style="rounded,filled",
        fillcolor="#1E293B",
        color="#6366F1",
        fontcolor="white",
        fontname="Arial"
    ]

    edge [color="#94A3B8"]

    graph [bgcolor="transparent"]

    Input [label="User Input / CSV File"]

    UI [label="Streamlit Interface"]

    Preprocess [label="NLP Preprocessing"]

    Vectorize [label="TF-IDF / Bag of Words"]

    ML [label="Trained ML Models"]

    VADER [label="VADER Sentiment Analyzer"]

    Emotion [label="Emotion Prediction"]

    Sentiment [label="Sentiment Prediction"]

    Dashboard [label="Results and Visualizations"]

    DB [label="SQLite History"]

    Input -> UI

    UI -> Preprocess
    UI -> VADER

    Preprocess -> Vectorize
    Vectorize -> ML
    ML -> Emotion

    VADER -> Sentiment

    Emotion -> Dashboard
    Sentiment -> Dashboard

    Emotion -> DB [label="Optional save", fontcolor="white"]
}
""")

st.divider()

# ==========================================
# TECHNOLOGY STACK
# ==========================================

st.header("🛠️ Technology Stack")

st.markdown("""
| Component | Technology |
|---|---|
| Programming Language | Python |
| Natural Language Processing | NLTK |
| Machine Learning | Scikit-learn |
| Data Manipulation | Pandas, NumPy |
| Feature Extraction | TF-IDF, Bag of Words |
| Sentiment Analysis | VADER |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Database | SQLite |
| Model Serialization | Joblib |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git and GitHub |
""")

st.divider()

# ==========================================
# APPLICATIONS
# ==========================================

st.header("🌍 Potential Applications")

st.markdown("""
- Customer feedback analysis
- Product review classification
- Social media sentiment monitoring
- Customer support analytics
- Survey response analysis
- Market research
- Emotion-aware conversational systems
""")

st.divider()

# ==========================================
# LIMITATIONS
# ==========================================

st.header("⚠️ Current Limitations")

st.markdown("""
- Primarily designed for English text.
- May struggle with sarcasm and irony.
- Emotion predictions are limited to six classes.
- Predictions depend on training data quality.
- VADER uses predefined lexical rules.
- Model confidence does not guarantee correctness.
- Prediction history is stored locally in SQLite.
- Shared deployments require user-specific history isolation.
""")

st.divider()

# ==========================================
# FUTURE ENHANCEMENTS
# ==========================================

st.header("🔮 Future Enhancements")

st.markdown("""
- Deep learning-based emotion classification
- Transformer models such as BERT and RoBERTa
- Multilingual sentiment analysis
- Real-time social media analytics
- REST API integration
- User authentication
- Cloud database integration
- Explainable AI for model predictions
""")

st.divider()

# ==========================================
# DEVELOPER INFORMATION
# ==========================================

st.header("👨‍💻 Developer")

st.markdown("""
### Chandra Shekar Katarap

**B.Tech — Information Technology**

Chaitanya Bharathi Institute of Technology (CBIT)

Interests: Artificial Intelligence, Machine Learning,
Generative AI and Software Engineering.
""")

show_footer()
