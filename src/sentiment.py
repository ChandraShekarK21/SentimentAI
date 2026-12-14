
import nltk

from nltk.sentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:

    def __init__(self):

        try:
            self.analyzer = SentimentIntensityAnalyzer()

        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            self.analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text):

        if not text.strip():
            raise ValueError("Please enter some text.")

        scores = self.analyzer.polarity_scores(text)

        compound = scores["compound"]

        if compound >= 0.05:
            sentiment = "Positive"

        elif compound <= -0.05:
            sentiment = "Negative"

        else:
            sentiment = "Neutral"

        return {
            "sentiment": sentiment,
            "compound": compound,
            "positive": scores["pos"] * 100,
            "negative": scores["neg"] * 100,
            "neutral": scores["neu"] * 100
        }
