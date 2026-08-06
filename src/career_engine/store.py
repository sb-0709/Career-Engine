"""Persisted LLM output.

Every generation costs quota and a few seconds, so a draft you have already
paid for is kept and shown again rather than silently regenerated on each page
load. Regenerating is an explicit act.

Stored alongside the text: the verification result at the time it was written,
so a warning about an unsupported claim survives a restart rather than being
recomputed against a resume that may since have changed.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from pydantic import BaseModel, Field

KINDS = ("tailor", "cover", "recruiter", "referral")

SCHEMA = """
CREATE TABLE IF NOT EXISTS generations (
    job_id      TEXT NOT NULL,
    kind        TEXT NOT NULL,
    subject     TEXT NOT NULL DEFAULT '',
    body        TEXT NOT NULL DEFAULT '',
    payload     TEXT NOT NULL DEFAULT '{}',
    flagged     INTEGER NOT NULL DEFAULT 0,
    model       TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    PRIMARY KEY (job_id, kind)
);
"""


class Generation(BaseModel):
    job_id: str
    kind: str
    subject: str = ""
    body: str = ""
    # The structured form, for `tailor`, whose output is a document rather than
    # a message and has to be re-rendered rather than re-read.
    payload: dict = Field(default_factory=dict)
    flagged: bool = False
    model: str = ""
    created_at: datetime = Field(default_factory=datetime.utcnow)


def save(conn: sqlite3.Connection, generation: Generation) -> None:
    conn.execute(
        """INSERT INTO generations
           (job_id, kind, subject, body, payload, flagged, model, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(job_id, kind) DO UPDATE SET
             subject = excluded.subject, body = excluded.body,
             payload = excluded.payload, flagged = excluded.flagged,
             model = excluded.model, created_at = excluded.created_at""",
        (
            generation.job_id,
            generation.kind,
            generation.subject,
            generation.body,
            json.dumps(generation.payload),
            int(generation.flagged),
            generation.model,
            generation.created_at.isoformat(timespec="seconds"),
        ),
    )
    conn.commit()


def _row(row: sqlite3.Row) -> Generation:
    return Generation(
        job_id=row["job_id"],
        kind=row["kind"],
        subject=row["subject"],
        body=row["body"],
        payload=json.loads(row["payload"] or "{}"),
        flagged=bool(row["flagged"]),
        model=row["model"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def get(conn: sqlite3.Connection, job_id: str, kind: str) -> Generation | None:
    row = conn.execute(
        "SELECT * FROM generations WHERE job_id = ? AND kind = ?", (job_id, kind)
    ).fetchone()
    return _row(row) if row else None


def for_job(conn: sqlite3.Connection, job_id: str) -> dict[str, Generation]:
    rows = conn.execute("SELECT * FROM generations WHERE job_id = ?", (job_id,)).fetchall()
    return {row["kind"]: _row(row) for row in rows}


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    """How many jobs have each kind of draft, for the list view's badges."""
    rows = conn.execute("SELECT kind, COUNT(*) AS n FROM generations GROUP BY kind").fetchall()
    return {row["kind"]: row["n"] for row in rows}


def jobs_with_drafts(conn: sqlite3.Connection) -> set[str]:
    return {
        row["job_id"] for row in conn.execute("SELECT DISTINCT job_id FROM generations").fetchall()
    }
