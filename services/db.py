import os
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "plag_checker.db")


def get_connection() -> sqlite3.Connection:
    path = os.path.abspath(DB_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_db_initialized() -> None:
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                content TEXT NOT NULL,
                source TEXT,
                created_at TEXT
            );
            """
        )
        # Seed a few example docs (idempotent)
        seed_texts = [
            ("Sample Article A", "Machine learning enables computers to learn from data without explicit programming.", "seed"),
            ("Sample Article B", "Natural language processing helps computers understand human language and text.", "seed"),
        ]
        for title, content, source in seed_texts:
            insert_document_if_not_exists(title, content, source)
        conn.commit()
    finally:
        conn.close()


def insert_document_if_not_exists(title: str, content: str, source: str = "user") -> None:
    conn = get_connection()
    try:
        # Avoid duplicates by exact content match
        existing = conn.execute("SELECT id FROM documents WHERE content = ?", (content,)).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO documents (title, content, source, created_at) VALUES (?, ?, ?, ?)",
                (title, content, source, datetime.utcnow().isoformat()),
            )
            conn.commit()
    finally:
        conn.close()


def fetch_all_documents(limit: int = 100) -> List[Dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT id, title, content, source, created_at FROM documents ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()



