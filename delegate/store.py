import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

GoalStatus = Literal["running", "completed", "failed"]


@dataclass
class GoalRecord:
    thread_id: str
    name: str
    iteration: int
    next_wake_at: datetime
    status: GoalStatus = "running"


class SqliteGoalStore:
    """Persists goal iteration progress and next_wake_at timestamps in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS goal_runs (
                    thread_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    iteration INTEGER NOT NULL,
                    next_wake_at TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )

    def get(self, thread_id: str) -> GoalRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT thread_id, name, iteration, next_wake_at, status FROM goal_runs WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        return GoalRecord(
            thread_id=row["thread_id"],
            name=row["name"],
            iteration=row["iteration"],
            next_wake_at=datetime.fromisoformat(row["next_wake_at"]).astimezone(UTC),
            status=row["status"],
        )

    def get_or_create(
        self,
        thread_id: str,
        name: str,
        now: datetime,
    ) -> GoalRecord:
        existing = self.get(thread_id)
        if existing is not None:
            return existing
        record = GoalRecord(
            thread_id=thread_id,
            name=name,
            iteration=0,
            next_wake_at=now.astimezone(UTC),
            status="running",
        )
        self.save(record)
        return record

    def save(self, record: GoalRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO goal_runs (thread_id, name, iteration, next_wake_at, status)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    name = excluded.name,
                    iteration = excluded.iteration,
                    next_wake_at = excluded.next_wake_at,
                    status = excluded.status
                """,
                (
                    record.thread_id,
                    record.name,
                    record.iteration,
                    record.next_wake_at.astimezone(UTC).isoformat(),
                    record.status,
                ),
            )
