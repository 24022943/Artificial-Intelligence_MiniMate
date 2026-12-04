"""SQLite persistence for MINIMATE study sessions and command history."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sqlite3
import json
from functools import wraps
from time import perf_counter


def persistence_timed(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        before = self.persistence_ms
        started = perf_counter()
        try:
            return method(self, *args, **kwargs)
        finally:
            self.persistence_ms = before+(perf_counter()-started)*1000
    return wrapped


from .reminder_storage import ReminderStorage
from .session_storage import SessionStorage


class SQLiteStore(ReminderStorage,SessionStorage):
    """Small local database; uses only Python's built-in sqlite3 module."""

    def __init__(self, database_path: str | Path = ":memory:") -> None:
        self.persistence_ms = 0.0
        self.database_path = str(database_path)
        self.connection = sqlite3.connect(str(database_path))
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA busy_timeout=5000")
        try:self._create_schema()
        except Exception:
            self.connection.close()
            raise

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS technical_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_text TEXT NOT NULL, response_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                state TEXT NOT NULL,
                duration_minutes INTEGER,
                started_at TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                intent TEXT NOT NULL,
                confidence REAL NOT NULL,
                action TEXT NOT NULL,
                response_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                reminder_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'scheduled',
                created_at TEXT NOT NULL
            );
            """
        )
        # Additive migration preserves historical rows and existing business data.
        from .telemetry import FIELDS, METRICS
        columns = {row['name'] for row in self.connection.execute('PRAGMA table_info(technical_logs)')}
        for name in FIELDS:
            if name not in columns:
                kind = 'REAL' if name in METRICS or name in ('confidence','playback_ms','recording_ms') else 'TEXT'
                self.connection.execute(f'ALTER TABLE technical_logs ADD COLUMN {name} {kind}')
        self.connection.execute('CREATE UNIQUE INDEX IF NOT EXISTS technical_request_id ON technical_logs(request_id) WHERE request_id IS NOT NULL')
        self.connection.commit()
        self.migrate_reminders()
        self.migrate_sessions()

    @persistence_timed
    def load_session(self) -> dict[str, object] | None:
        row = self.connection.execute("SELECT * FROM sessions WHERE id = 1").fetchone()
        return dict(row) if row else None

    @persistence_timed
    def save_session(self,state,duration_minutes,started_at,updated_at,remaining_seconds=None,resumed_at=None,session_id=None,expected_version=None):
        return self.write_session(state,duration_minutes,started_at,updated_at,remaining_seconds,resumed_at,session_id,expected_version)

    @persistence_timed
    def log_command(
        self,
        text: str,
        intent: str,
        confidence: float,
        action: str,
        response_text: str,
        created_at: datetime,
    ) -> None:
        self.connection.execute(
            """INSERT INTO commands (text, intent, confidence, action, response_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (text, intent, confidence, action, response_text, created_at.isoformat()),
        )
        self.connection.commit()

    def command_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM commands").fetchone()[0])

    @persistence_timed
    def upcoming_reminders(self,*args,**kwargs):
        return super().upcoming_reminders(*args,**kwargs)

    @persistence_timed
    def latest_response(self) -> str | None:
        """Load the latest response so repeat_response also works after a restart."""
        row = self.connection.execute(
            "SELECT response_text FROM commands WHERE action != 'repeat_response' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return str(row["response_text"]) if row else None

    def close(self) -> None:
        self.connection.close()

    @persistence_timed
    def find_reminders(self,*args,**kwargs):
        return super().find_reminders(*args,**kwargs)

    @persistence_timed
    def delete_reminder(self,*args,**kwargs):
        return super().delete_reminder(*args,**kwargs)

    def log_technical(self, text, response, now):
        with self.connection:
            self.connection.execute('INSERT INTO technical_logs(input_text,response_json,created_at) VALUES (?,?,?)', (text, json.dumps(response, ensure_ascii=False), now.isoformat()))

    def save_telemetry(self, record):
        from .telemetry import FIELDS
        names = (*FIELDS, 'response_json')
        with self.connection:
            self.connection.execute(
                'INSERT INTO technical_logs ('+','.join(names)+') VALUES ('+','.join('?' for _ in names)+')',
                [record.get(name) for name in names])

    def telemetry_records(self):
        """Legacy rows lack end-to-end timings; preserve them but exclude reports."""
        from .telemetry import FIELDS
        names = (*FIELDS, 'response_json')
        return [{name: row[name] for name in names} for row in self.connection.execute(
            'SELECT * FROM technical_logs WHERE request_id IS NOT NULL ORDER BY id')]
