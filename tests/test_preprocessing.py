
from src.preprocessing import preprocess

stop_words = {"i", "am", "the", "is", "a", "and"}


def test_lowercase():
    result = preprocess("HAPPY", stop_words)
    assert result == result.lower()


def test_punctuation_removal():
    result = preprocess("Happy!!!", stop_words)
    assert "!" not in result


def test_number_removal():
    result = preprocess("Happy 123", stop_words)
    assert not any(char.isdigit() for char in result)


def test_stopword_removal():
    result = preprocess("I am happy", stop_words)
    assert "i" not in result.split()
    assert "am" not in result.split()


def test_empty_text():
    assert preprocess("", stop_words) == ""


def test_whitespace():
    assert preprocess("   ", stop_words) == ""
