
import pytest

from src.prediction import SentimentPredictor


@pytest.fixture(scope="module")
def predictor():
    return SentimentPredictor()


def test_model_loading(predictor):
    assert len(predictor.models) == 3


def test_default_model(predictor):
    assert predictor.default_model in predictor.models


def test_valid_prediction(predictor):
    result = predictor.predict("I am extremely happy today!")

    emotions = [
        "joy", "sadness", "anger",
        "fear", "love", "surprise"
    ]

    assert result["emotion"] in emotions


def test_confidence_range(predictor):
    result = predictor.predict("I am very happy!")

    assert 0 <= result["confidence"] <= 100


def test_probability_sum(predictor):
    result = predictor.predict("I love my family")

    total = sum(result["probabilities"].values())

    assert total == pytest.approx(100)


def test_probability_classes(predictor):
    result = predictor.predict("I am happy")

    assert len(result["probabilities"]) == 6


def test_empty_input(predictor):
    with pytest.raises(ValueError):
        predictor.predict("")


def test_whitespace_input(predictor):
    with pytest.raises(ValueError):
        predictor.predict("   ")


def test_unknown_words(predictor):
    with pytest.raises(ValueError):
        predictor.predict("xyzabc qwertyzz")


def test_all_models(predictor):

    for model_name in predictor.models:

        result = predictor.predict(
            "I am extremely happy today!",
            model_name
        )

        assert result["model"] == model_name
        assert 0 <= result["confidence"] <= 100
