# 🧠 SentimentAI — Intelligent Emotion & Sentiment Analysis

An end-to-end Natural Language Processing and Machine Learning application that identifies emotions and analyzes sentiment from textual data through an interactive web interface.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![NLP](https://img.shields.io/badge/NLP-NLTK-green)
![Tests](https://img.shields.io/badge/Tests-29%20Passed-brightgreen)

## 📌 Project Overview

SentimentAI transforms unstructured textual data into meaningful emotional and sentiment insights using Natural Language Processing, traditional Machine Learning algorithms, and lexicon-based sentiment analysis.

The application provides multiple trained ML models, interactive probability visualizations, bulk text analysis, model performance comparisons, and local prediction history management.

## ✨ Key Features

- **Emotion Detection:** Classifies text into six emotion categories.
- **Sentiment Analysis:** Identifies positive, negative, and neutral sentiment using VADER.
- **Multiple ML Models:** Supports three trained machine learning pipelines.
- **Confidence Analysis:** Displays predicted probabilities and confidence indicators.
- **Interactive Visualizations:** Provides dynamic charts using Plotly.
- **Bulk CSV Analysis:** Processes multiple text records and exports predictions.
- **Model Analytics:** Compares model performance using evaluation metrics.
- **Prediction History:** Stores and manages predictions using SQLite in local mode.
- **Privacy-Aware Deployment:** Disables shared prediction history in public mode.
- **Automated Testing:** Includes 29 automated tests covering core backend functionality.

## 🎭 Supported Emotion Classes

| Emotion | Description |
|---|---|
| 😊 Joy | Happiness and excitement |
| 😢 Sadness | Disappointment and sorrow |
| 😡 Anger | Frustration and irritation |
| 😨 Fear | Anxiety and worry |
| ❤️ Love | Affection and attachment |
| 😲 Surprise | Unexpected reactions |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Input] --> B[Streamlit Interface]
    B --> C[Emotion Detection]
    B --> D[Sentiment Analysis]
    C --> E[NLP Preprocessing]
    E --> F[Feature Vectorization]
    F --> G[Trained ML Models]
    G --> H[Emotion and Probabilities]
    D --> I[VADER Analyzer]
    I --> J[Sentiment and Polarity Scores]
    H --> K[Interactive Dashboard]
    J --> K
    H --> L{Local History Enabled?}
    L -->|Yes and user opts in| M[SQLite Database]
    L -->|No| N[No Database Storage]
```

## ⚙️ NLP and Machine Learning Pipeline

```text
Raw Text
   ↓
Text Cleaning
   ↓
Lowercase Conversion
   ↓
Punctuation and Number Removal
   ↓
Stopword Removal
   ↓
Feature Vectorization
   ↓
Machine Learning Model
   ↓
Emotion Prediction
   ↓
Probability Visualization
```

## 🤖 Machine Learning Models

The project implements and compares three machine learning pipelines.

| Model | Feature Extraction |
|---|---|
| Logistic Regression | TF-IDF |
| Multinomial Naive Bayes | Bag of Words |
| Multinomial Naive Bayes | TF-IDF |

Logistic Regression with TF-IDF is used as the default prediction model.

### Model Evaluation

The models are evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score

The Model Analytics dashboard provides detailed performance comparisons and interactive visualizations.

Evaluation artifacts are available in `models/model_metrics.csv` and `models/analytics.json`.

## 📊 Application Modules

### 1. Emotion Detection

Predicts the emotion expressed in a given text and displays:

- Detected emotion
- Model confidence
- Emotion probability distribution
- NLP preprocessing details
- Confidence interpretation

### 2. Model Analytics

Provides model performance metrics, comparative charts, and evaluation insights.

### 3. Bulk CSV Analysis

Allows users to upload CSV files, select a text column, analyze multiple records, and download the generated predictions.

### 4. Prediction History

Provides SQLite-based prediction storage, filtering, searching, visualization, CSV export, and history management in local mode.

### 5. Sentiment Analysis

Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) to calculate:

- Positive score
- Negative score
- Neutral score
- Compound polarity score

Unlike emotion classification, VADER uses a lexicon and rule-based approach.

### 6. About

Provides information about the project, system architecture, technologies, limitations, and future enhancements.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Natural Language Processing | NLTK |
| Machine Learning | Scikit-learn |
| Feature Extraction | Bag of Words, TF-IDF |
| Data Processing | NumPy, Pandas |
| Visualization | Plotly, Matplotlib, Seaborn |
| Web Framework | Streamlit |
| Database | SQLite |
| Model Serialization | Joblib |
| Testing | Pytest |
| Development | VS Code, Jupyter Notebook |

## 📂 Project Structure

```text
SentimentAI/
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── sentiment_bundle.joblib
│   ├── model_metrics.csv
│   └── analytics.json
│
├── pages/
│   ├── 1_Model_Analytics.py
│   ├── 2_Bulk_Analysis.py
│   ├── 3_Prediction_History.py
│   ├── 4_Sentiment_Analysis.py
│   └── 5_About.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── prediction.py
│   ├── sentiment.py
│   ├── database.py
│   └── ui.py
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   ├── test_sentiment.py
│   └── test_database.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ChandraShekarK21/SentimentAI.git
cd SentimentAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Download the VADER lexicon

```bash
python -m nltk.downloader vader_lexicon
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 🔒 Application Modes

SentimentAI supports two application modes.

| Feature | Local Mode | Public Mode |
|---|---|---|
| Emotion Detection | Enabled | Enabled |
| Sentiment Analysis | Enabled | Enabled |
| Model Analytics | Enabled | Enabled |
| Bulk CSV Analysis | Enabled | Enabled |
| Prediction History | Enabled | Disabled |
| SQLite Prediction Storage | Enabled | Disabled |

### Enable Local Mode

Windows PowerShell:

```powershell
$env:SENTIMENTAI_MODE="local"
python -m streamlit run app.py
```

Linux/macOS:

```bash
SENTIMENTAI_MODE=local python -m streamlit run app.py
```

Public mode is enabled by default to prevent users from accessing shared prediction history.

Local mode is intended for trusted, single-user environments.

## 🧪 Automated Testing

The project includes automated tests using Pytest.

| Test Module | Tests Passed |
|---|---:|
| NLP Preprocessing | 6 |
| Prediction Engine | 10 |
| VADER Sentiment Analysis | 8 |
| SQLite Database | 5 |
| **Total** | **29** |

Run the test suite:

```bash
python -m pytest tests/ -v
```

Latest recorded backend validation:

```text
29 passed in 1.88s
```

The local Python environment also passed dependency consistency checks.

## 🌐 Live Demo

Streamlit Community Cloud deployment is planned.

The live application URL will be added after successful deployment.

## ⚠️ Limitations

- The emotion classifier is limited to six predefined categories.
- Predictions depend on the quality and diversity of the training dataset.
- Traditional ML models may struggle with sarcasm and contextual ambiguity.
- The system is primarily designed for English text.
- Model confidence does not guarantee prediction correctness.
- Unrecognized vocabulary may prevent meaningful emotion classification.
- VADER may struggle with complex or context-dependent expressions.

## 🔮 Future Enhancements

- Transformer-based emotion classification using BERT or RoBERTa.
- Contextual word embeddings.
- Multilingual emotion and sentiment analysis.
- REST API integration using FastAPI.
- User authentication and isolated prediction history.
- Docker-based deployment.
- CI/CD integration using GitHub Actions.
- Model monitoring and explainable AI.

## 👨‍💻 Developer

**Chandra Shekar Katarap**

B.Tech — Information Technology

Chaitanya Bharathi Institute of Technology (CBIT), Hyderabad

## ⭐ Acknowledgements

Built using open-source technologies including Python, Scikit-learn, NLTK, Streamlit, Pandas, NumPy, and Plotly.

---

**SentimentAI — Understand the emotions behind words.**