
import pytest

from src import database


@pytest.fixture
def test_db(tmp_path, monkeypatch):

    db_path = tmp_path / "test_sentiment.db"

    monkeypatch.setattr(database, "DB_PATH", db_path)

    database.init_db()

    return db_path


@pytest.fixture
def sample_prediction():

    return {
        "text": "I am happy",
        "cleaned_text": "happy",
        "emotion": "joy",
        "confidence": 85.0,
        "model": "Logistic Regression + TF-IDF"
    }


def test_database_creation(test_db):
    assert test_db.exists()


def test_empty_history(test_db):
    assert len(database.get_history()) == 0


def test_save_prediction(test_db, sample_prediction):

    database.save_prediction(sample_prediction)

    history = database.get_history()

    assert len(history) == 1
    assert history[0]["emotion"] == "joy"
    assert history[0]["confidence"] == 85.0


def test_multiple_predictions(test_db, sample_prediction):

    database.save_prediction(sample_prediction)
    database.save_prediction(sample_prediction)

    assert len(database.get_history()) == 2


def test_clear_history(test_db, sample_prediction):

    database.save_prediction(sample_prediction)

    database.clear_history()

    assert len(database.get_history()) == 0
