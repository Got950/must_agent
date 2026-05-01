"""SQLite-backed audit log. Every agent action gets a row.

The audit log is the source of truth for "what did the system do, when, and why".
We keep it intentionally simple: one table, append-only, queryable by session/agent.
"""
from __future__ import annotations

import sqlite3
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "audit.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT    NOT NULL,
    timestamp       TEXT    NOT NULL,
    agent           TEXT    NOT NULL,
    action          TEXT    NOT NULL,
    input_summary   TEXT,
    output_summary  TEXT,
    priority_score  INTEGER,
    critique_score  REAL,
    latency_ms      INTEGER,
    was_rewritten   INTEGER NOT NULL DEFAULT 0,
    success         INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_audit_session ON audit(session_id);
CREATE INDEX IF NOT EXISTS idx_audit_agent ON audit(agent);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit(timestamp);
"""


@dataclass
class AuditEntry:
    session_id: str
    agent: str
    action: str
    input_summary: str = ""
    output_summary: str = ""
    priority_score: int | None = None
    critique_score: float | None = None
    latency_ms: int | None = None
    was_rewritten: bool = False
    success: bool = True
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AuditLog:
    """Append-only audit trail. One process, one DB file."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def log(
        self,
        *,
        session_id: str,
        agent: str,
        action: str,
        input_summary: str = "",
        output_summary: str = "",
        priority_score: int | None = None,
        critique_score: float | None = None,
        latency_ms: int | None = None,
        was_rewritten: bool = False,
        success: bool = True,
    ) -> int:
        entry = AuditEntry(
            session_id=session_id,
            agent=agent,
            action=action,
            input_summary=_truncate(input_summary, 600),
            output_summary=_truncate(output_summary, 600),
            priority_score=priority_score,
            critique_score=critique_score,
            latency_ms=latency_ms,
            was_rewritten=was_rewritten,
            success=success,
        )
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO audit
                    (session_id, timestamp, agent, action, input_summary,
                     output_summary, priority_score, critique_score, latency_ms,
                     was_rewritten, success)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.session_id,
                    entry.timestamp,
                    entry.agent,
                    entry.action,
                    entry.input_summary,
                    entry.output_summary,
                    entry.priority_score,
                    entry.critique_score,
                    entry.latency_ms,
                    int(entry.was_rewritten),
                    int(entry.success),
                ),
            )
            return int(cur.lastrowid or 0)

    def query(
        self,
        *,
        session_id: str | None = None,
        agent: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if agent:
            clauses.append("agent = ?")
            params.append(agent)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM audit {where} ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM audit").fetchone()["c"]
            by_agent = {
                row["agent"]: row["c"]
                for row in conn.execute(
                    "SELECT agent, COUNT(*) AS c FROM audit GROUP BY agent"
                )
            }
            avg_latency = conn.execute(
                "SELECT AVG(latency_ms) AS v FROM audit WHERE latency_ms IS NOT NULL"
            ).fetchone()["v"]
            avg_score = conn.execute(
                "SELECT AVG(priority_score) AS v FROM audit WHERE priority_score IS NOT NULL"
            ).fetchone()["v"]
            avg_critique = conn.execute(
                "SELECT AVG(critique_score) AS v FROM audit WHERE critique_score IS NOT NULL"
            ).fetchone()["v"]
            rewrites = conn.execute(
                "SELECT COUNT(*) AS c FROM audit WHERE was_rewritten = 1"
            ).fetchone()["c"]
        return {
            "total": int(total or 0),
            "by_agent": by_agent,
            "avg_latency_ms": float(avg_latency) if avg_latency is not None else 0.0,
            "avg_priority_score": float(avg_score) if avg_score is not None else 0.0,
            "avg_critique_score": float(avg_critique) if avg_critique is not None else 0.0,
            "rewrites": int(rewrites or 0),
        }


def _truncate(text: str, n: int) -> str:
    if not text:
        return ""
    text = text.replace("\x00", "")
    return text if len(text) <= n else text[: n - 1] + "…"
