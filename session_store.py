"""Conversation history in SQLite, shared by all server workers.

Every operation opens its own connection, so nothing is shared between threads or
processes. WAL lets readers work while one writer commits; a second writer waits
(``timeout``) instead of failing. The file must be on a local disk: WAL does not
work on network file systems.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import List, NamedTuple

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    mode       TEXT NOT NULL,
    user       TEXT NOT NULL,
    bot        TEXT NOT NULL,
    importance REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns (session_id, mode, id);
"""


class StoredTurn(NamedTuple):
    user: str
    bot: str
    importance: float


class SessionStore:
    def __init__(self, path, max_turns: int = 100, ttl_days: float = 30, timeout: float = 15):
        self.path, self.max_turns, self.timeout = str(path), max_turns, timeout
        if self.path == ":memory:":
            raise ValueError("SessionStore needs a file: every connection to :memory: is a new database")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db(ttl_days)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=self.timeout, isolation_level=None)
        try:
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self):
        """One transaction; takes the write lock first so that it cannot deadlock."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def _init_db(self, ttl_days: float) -> None:
        deadline = time.monotonic() + self.timeout
        while True:                      # workers start together; switching to WAL may be refused
            try:
                with self._connect() as conn:
                    conn.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        with self._write() as conn:
            for statement in _SCHEMA.split(";"):
                conn.execute(statement)
            conn.execute("DELETE FROM turns WHERE session_id IN (SELECT session_id FROM turns "
                         "GROUP BY session_id HAVING MAX(created_at) < ?)",
                         (time.time() - ttl_days * 86400,))

    def add(self, session_id: str, mode: str, user: str, bot: str, importance: float) -> None:
        with self._write() as conn:
            conn.execute("INSERT INTO turns (session_id, mode, user, bot, importance, created_at) "
                         "VALUES (?, ?, ?, ?, ?, ?)",
                         (session_id, mode, user, bot, importance, time.time()))
            conn.execute("DELETE FROM turns WHERE session_id = ? AND mode = ? AND id NOT IN "
                         "(SELECT id FROM turns WHERE session_id = ? AND mode = ? "
                         "ORDER BY id DESC LIMIT ?)",
                         (session_id, mode, session_id, mode, self.max_turns))

    def turns(self, session_id: str, mode: str) -> List[StoredTurn]:
        """Oldest first. Modes are kept apart: they store different text (raw / English)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT user, bot, importance FROM turns "
                                "WHERE session_id = ? AND mode = ? ORDER BY id",
                                (session_id, mode)).fetchall()
        return [StoredTurn(*r) for r in rows]

    def delete(self, session_id: str) -> None:
        with self._write() as conn:
            conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
