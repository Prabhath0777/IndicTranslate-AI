
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "translation_history.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS translations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                source_language TEXT NOT NULL,
                target_language TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_translation(source, translated, source_lang, target_lang):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO translations (
                source_text, translated_text,
                source_language, target_language
            )
            VALUES (?, ?, ?, ?)
        """, (source, translated, source_lang, target_lang))


def get_total_translations():
    with get_connection() as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM translations"
        ).fetchone()[0]


def get_today_translations():
    with get_connection() as connection:
        return connection.execute("""
            SELECT COUNT(*) FROM translations
            WHERE DATE(created_at, 'localtime') =
                  DATE('now', 'localtime')
        """).fetchone()[0]


def get_translation_history():
    with get_connection() as connection:
        return connection.execute("""
            SELECT id, source_text, translated_text,
                   source_language, target_language, created_at
            FROM translations
            ORDER BY id DESC
        """).fetchall()
