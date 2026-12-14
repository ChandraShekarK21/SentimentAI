
import pytest

from src.sentiment import SentimentAnalyzer


@pytest.fixture(scope="module")
def analyzer():
    return SentimentAnalyzer()


def test_positive_sentiment(analyzer):
    result = analyzer.analyze("I absolutely love this!")

    assert result["sentiment"] == "Positive"


def test_negative_sentiment(analyzer):
    result = analyzer.analyze("I hate this terrible experience.")

    assert result["sentiment"] == "Negative"


def test_neutral_sentiment(analyzer):
    result = analyzer.analyze("The book is on the table.")

    assert result["sentiment"] == "Neutral"


def test_compound_range(analyzer):
    result = analyzer.analyze("Today is a wonderful day.")

    assert -1 <= result["compound"] <= 1


def test_score_sum(analyzer):
    result = analyzer.analyze("I love this product.")

    total = (
        result["positive"]
        + result["negative"]
        + result["neutral"]
    )

    assert total == pytest.approx(100, abs=0.2)


def test_negation(analyzer):
    result = analyzer.analyze("This is not good.")

    assert result["sentiment"] == "Negative"


def test_empty_input(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze("")


def test_whitespace_input(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze("   ")
