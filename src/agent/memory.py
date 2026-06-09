from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path

from src.common.config import load_config


class ConversationMemory:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        cfg = load_config(config_path)
        self.max_recent_turns = int(cfg["memory"]["max_recent_turns"])
        db_path = Path(cfg["memory"]["sqlite_path"])
        if not db_path.is_absolute():
            db_path = cfg.root_dir / db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    intent TEXT,
                    product_name TEXT
                )
                """
            )

    def get_or_create_session(self, session_id: str | None) -> str:
        return session_id or f"kf_session_{uuid.uuid4().hex[:16]}"

    def recent_turns(self, session_id: str) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT question, answer, intent, product_name FROM turns
                WHERE session_id=?
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, self.max_recent_turns),
            ).fetchall()
        rows.reverse()
        return [
            {
                "question": r[0],
                "answer": r[1],
                "intent": r[2] or "",
                "product_name": r[3] or "",
            }
            for r in rows
        ]

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        intent: str,
        product_name: str | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO turns(session_id, ts, question, answer, intent, product_name) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, int(time.time()), question, answer, intent, product_name or ""),
            )
