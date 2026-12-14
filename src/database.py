import sqlite3
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "data" / "sentiment.db"

DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():

    with closing(get_connection()) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                cleaned_text TEXT,
                emotion TEXT NOT NULL,
                confidence REAL,
                model TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()


def save_prediction(result):

    with closing(get_connection()) as conn:

        conn.execute("""
            INSERT INTO predictions
            (text, cleaned_text, emotion, confidence, model)
            VALUES (?, ?, ?, ?, ?)
        """, (
            result["text"],
            result["cleaned_text"],
            result["emotion"],
            result["confidence"],
            result["model"]
        ))

        conn.commit()


def get_history():

    with closing(get_connection()) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT * FROM predictions
            ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def clear_history():

    with closing(get_connection()) as conn:

        conn.execute("DELETE FROM predictions")

        conn.commit()


init_db()