"""Application tracking: the state a job acquires once you act on it.

The engine's own tables are disposable - `rm career.db && ce ingest` rebuilds
them in minutes. This one is not. It holds the only information no board can
give back: that you applied, when, with which resume, who replied. So it is
never written by ingestion, only by you, and the sync is careful to preserve
it whenever the two sides disagree.
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime

from pydantic import BaseModel, Field

# The pipeline stages an application moves through. Ordered, because a later
# stage must never be overwritten by an earlier one during a sync.
STATUSES: tuple[str, ...] = (
    "",
    "skipped",
    "to apply",
    "applied",
    "referral requested",
    "recruiter contacted",
    "screen",
    "interview",
    "offer",
    "rejected",
)
STATUS_RANK: dict[str, int] = {status: i for i, status in enumerate(STATUSES)}

SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    job_id       TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    status       TEXT NOT NULL DEFAULT '',
    resume_used  TEXT NOT NULL DEFAULT '',
    applied_on   TEXT,
    deadline     TEXT,
    follow_up_on TEXT,
    contact      TEXT NOT NULL DEFAULT '',
    notes        TEXT NOT NULL DEFAULT '',
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_apps_status ON applications(status);
"""


class Application(BaseModel):
    """What you have done about one posting."""

    job_id: str
    status: str = ""
    resume_used: str = ""
    applied_on: date | None = None
    deadline: date | None = None
    follow_up_on: date | None = None
    contact: str = ""
    notes: str = ""

    @property
    def touched(self) -> bool:
        """True once there is anything worth preserving."""
        return bool(
            self.status
            or self.resume_used
            or self.applied_on
            or self.deadline
            or self.follow_up_on
            or self.contact
            or self.notes
        )


def _as_date(value: str) -> date | None:
    try:
        return date.fromisoformat((value or "").strip()[:10])
    except ValueError:
        return None


def load(conn: sqlite3.Connection) -> dict[str, Application]:
    rows = conn.execute("SELECT * FROM applications").fetchall()
    return {
        row["job_id"]: Application(
            job_id=row["job_id"],
            status=row["status"],
            resume_used=row["resume_used"],
            applied_on=_as_date(row["applied_on"] or ""),
            deadline=_as_date(row["deadline"] or ""),
            follow_up_on=_as_date(row["follow_up_on"] or ""),
            contact=row["contact"],
            notes=row["notes"],
        )
        for row in rows
    }


def save(conn: sqlite3.Connection, app: Application) -> None:
    conn.execute(
        """INSERT INTO applications (job_id, status, resume_used, applied_on, deadline,
                                     follow_up_on, contact, notes, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(job_id) DO UPDATE SET
             status=excluded.status, resume_used=excluded.resume_used,
             applied_on=excluded.applied_on, deadline=excluded.deadline,
             follow_up_on=excluded.follow_up_on, contact=excluded.contact,
             notes=excluded.notes, updated_at=excluded.updated_at""",
        (
            app.job_id,
            app.status,
            app.resume_used,
            app.applied_on.isoformat() if app.applied_on else None,
            app.deadline.isoformat() if app.deadline else None,
            app.follow_up_on.isoformat() if app.follow_up_on else None,
            app.contact,
            app.notes,
            datetime.utcnow().isoformat(timespec="seconds"),
        ),
    )


class Merge(BaseModel):
    """The outcome of reconciling one sheet row with one stored application."""

    result: Application
    changed: bool = False
    conflicts: list[str] = Field(default_factory=list)


def merge(stored: Application | None, edited: Application) -> Merge:
    """Reconcile what the sheet says with what the database already knew.

    The sheet is authoritative, with one exception: a status may not move
    *backwards*. Sheets is edited on a phone, and an accidental drag of the
    status column would otherwise erase the fact that you got an interview.
    A backwards move is reported rather than applied, so nothing is lost
    silently and you can correct it deliberately.
    """
    if stored is None:
        return Merge(result=edited, changed=edited.touched)
    result = edited.model_copy()
    conflicts: list[str] = []
    old, new = STATUS_RANK.get(stored.status, 0), STATUS_RANK.get(edited.status, 0)
    if new < old and stored.status:
        conflicts.append(f"status {stored.status!r} -> {edited.status!r} ignored (moves backwards)")
        result.status = stored.status
    # Never let a blank cell erase a recorded fact; clearing is rare and
    # mistyping is not.
    for field in ("resume_used", "contact", "notes"):
        if not getattr(result, field):
            setattr(result, field, getattr(stored, field))
    for field in ("applied_on", "deadline", "follow_up_on"):
        if getattr(result, field) is None:
            setattr(result, field, getattr(stored, field))
    return Merge(
        result=result,
        changed=result.model_dump() != stored.model_dump(),
        conflicts=conflicts,
    )
