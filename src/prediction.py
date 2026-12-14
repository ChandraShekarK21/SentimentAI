from pathlib import Path
import joblib
from src.preprocessing import preprocess

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "sentiment_bundle.joblib"


class SentimentPredictor:

    def __init__(self):
        self.bundle = joblib.load(MODEL_PATH)

        self.models = self.bundle["models"]
        self.stop_words = self.bundle["stop_words"]
        self.default_model = self.bundle["default_model"]

    def predict(self, text, model_name=None):

        if not text.strip():
            raise ValueError("Please enter some text.")

        if model_name is None:
            model_name = self.default_model

        # Select model and vectorizer
        entry = self.models[model_name]

        model = entry["model"]
        vectorizer = entry["vectorizer"]

        # Preprocessing
        cleaned_text = preprocess(text, self.stop_words)

        if not cleaned_text:
            raise ValueError("No usable words after preprocessing.")

        # Feature extraction
        features = vectorizer.transform([cleaned_text])

        if features.nnz == 0:
            raise ValueError("No recognized words in model vocabulary.")

        # Prediction
        emotion = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        distribution = {
            str(label): float(prob * 100)
            for label, prob in zip(
                model.classes_, probabilities
            )
        }

        return {
            "text": text,
            "cleaned_text": cleaned_text,
            "emotion": str(emotion),
            "confidence": distribution[str(emotion)],
            "probabilities": distribution,
            "model": model_name
        }