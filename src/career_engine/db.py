"""SQLite persistence.

The database is the source of truth; the Google Sheet is a rendered view that
can be regenerated from it at any time. Keeping history here is what makes
later questions answerable - "what was my callback rate in March", "which
resume variant actually gets responses".
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from . import store, tracker
from .models import Eligibility, JobPosting, Region, Source, Track, Verdict
from .scoring import Score

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    company         TEXT NOT NULL,
    title           TEXT NOT NULL,
    location        TEXT,
    description     TEXT,
    apply_url       TEXT NOT NULL UNIQUE,
    source          TEXT NOT NULL,
    source_job_id   TEXT,
    posted_at       TEXT,
    department      TEXT,
    fuzzy_key       TEXT,
    first_seen      TEXT NOT NULL,
    last_seen       TEXT NOT NULL,
    -- Set once the real description has been fetched for a posting that
    -- arrived without one, so enrichment never repeats a request.
    enriched_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_fuzzy ON jobs(fuzzy_key);
CREATE INDEX IF NOT EXISTS idx_jobs_company ON jobs(company);

CREATE TABLE IF NOT EXISTS eligibility (
    job_id      TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    verdict     TEXT NOT NULL,
    reasons     TEXT NOT NULL,
    evidence    TEXT NOT NULL,
    tracks      TEXT NOT NULL,
    region      TEXT NOT NULL DEFAULT 'other',
    evaluated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_elig_verdict ON eligibility(verdict);

CREATE TABLE IF NOT EXISTS scores (
    job_id      TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    total       INTEGER NOT NULL,
    variant     TEXT NOT NULL,
    coverage    REAL NOT NULL,
    signal      INTEGER NOT NULL DEFAULT 0,
    matched     TEXT NOT NULL,
    missing     TEXT NOT NULL,
    missing_preferred TEXT NOT NULL,
    components  TEXT NOT NULL,
    scored_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scores_total ON scores(total DESC);

CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    fetched     INTEGER DEFAULT 0,
    new_jobs    INTEGER DEFAULT 0,
    eligible    INTEGER DEFAULT 0,
    failures    TEXT
);
"""


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Columns added after the first release. `CREATE TABLE IF NOT EXISTS` cannot add
# them to a database that already exists, and rebuilding it would lose the
# application history, so they are applied one by one.
MIGRATIONS = (
    ("jobs", "enriched_at", "TEXT"),
    ("scores", "signal", "INTEGER NOT NULL DEFAULT 0"),
    ("jobs", "pruned", "INTEGER NOT NULL DEFAULT 0"),
)


def init(path: Path) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        # Application state lives alongside, but is owned by tracker.py: it is
        # the one table ingestion must never write to.
        conn.executescript(tracker.SCHEMA)
        # Generated drafts: paid for with API quota, so they outlive a re-ingest.
        conn.executescript(store.SCHEMA)
        for table, column, spec in MIGRATIONS:
            existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {spec}")


# Aggregator sources whose "description" is synthesised from structured fields.
LIST_SOURCES = {"github_list", "speedyapply"}


def _only_closed(conn: sqlite3.Connection, job_id: str) -> bool:
    row = conn.execute("SELECT reasons FROM eligibility WHERE job_id = ?", (job_id,)).fetchone()
    return bool(row) and json.loads(row["reasons"]) == ["closed"]


def upsert_jobs(conn: sqlite3.Connection, postings: Iterable[JobPosting]) -> tuple[int, int]:
    """Insert new postings, refresh `last_seen` for ones already known.

    Returns (seen, newly_inserted). Dedup happens on the canonical URL primary
    key first, then on the fuzzy company+title+location key so the same role
    listed on two boards collapses to one row.
    """
    now = datetime.utcnow().isoformat(timespec="seconds")
    seen = new = 0
    known_fuzzy = {
        row["fuzzy_key"]: row["job_id"]
        for row in conn.execute("SELECT job_id, fuzzy_key FROM jobs")
    }
    for posting in postings:
        seen += 1
        existing = conn.execute(
            "SELECT job_id, description, pruned, enriched_at FROM jobs WHERE job_id = ?",
            (posting.job_id,),
        ).fetchone()
        if existing:
            conn.execute("UPDATE jobs SET last_seen = ? WHERE job_id = ?", (now, posting.job_id))
            pruned = existing["pruned"]
            if pruned and posting.description and _only_closed(conn, posting.job_id):
                # Rejected only because it had left its board, and now it is
                # back. Its text was pruned while it was gone, so restore it
                # and let the gate judge it again rather than keep it closed.
                conn.execute(
                    "UPDATE jobs SET description = ?, pruned = 0 WHERE job_id = ?",
                    (posting.description, posting.job_id),
                )
                continue
            # A row whose description was pruned keeps it pruned - otherwise
            # every ingest would undo the pruning for the thousands of rejected
            # roles that are still open. `ce prune --reset` clears the flag,
            # and then this restores the text on the next ingest.
            if posting.description and not existing["description"] and not pruned:
                conn.execute(
                    "UPDATE jobs SET description = ? WHERE job_id = ?",
                    (posting.description, posting.job_id),
                )
            elif (
                posting.source.value in LIST_SOURCES
                and existing["enriched_at"]
                and posting.description
                and existing["description"]
                and not pruned
                and posting.description not in existing["description"]
            ):
                # Enrichment replaces a list row's text with the real ad, and
                # the list's own structured facts ("not eligible for visa
                # sponsorship", "Requires a PhD") went with it. Re-attach them.
                conn.execute(
                    "UPDATE jobs SET description = ? WHERE job_id = ?",
                    (f"{existing['description']}\n\n{posting.description}", posting.job_id),
                )
            continue
        twin = known_fuzzy.get(posting.fuzzy_key)
        if twin:
            conn.execute("UPDATE jobs SET last_seen = ? WHERE job_id = ?", (now, twin))
            continue
        conn.execute(
            """INSERT INTO jobs (job_id, company, title, location, description, apply_url,
                                 source, source_job_id, posted_at, department, fuzzy_key,
                                 first_seen, last_seen)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                posting.job_id,
                posting.company,
                posting.title,
                posting.location,
                posting.description,
                posting.apply_url,
                posting.source.value,
                posting.source_job_id,
                posting.posted_at.isoformat() if posting.posted_at else None,
                posting.department,
                posting.fuzzy_key,
                now,
                now,
            ),
        )
        known_fuzzy[posting.fuzzy_key] = posting.job_id
        new += 1
    return seen, new


def save_eligibility(conn: sqlite3.Connection, job_id: str, result: Eligibility) -> None:
    conn.execute(
        """INSERT INTO eligibility
               (job_id, verdict, reasons, evidence, tracks, region, evaluated_at)
           VALUES (?,?,?,?,?,?,?)
           ON CONFLICT(job_id) DO UPDATE SET
             verdict=excluded.verdict, reasons=excluded.reasons,
             evidence=excluded.evidence, tracks=excluded.tracks,
             region=excluded.region, evaluated_at=excluded.evaluated_at""",
        (
            job_id,
            result.verdict.value,
            json.dumps([r.value for r in result.reasons]),
            json.dumps(result.evidence),
            json.dumps([t.value for t in result.tracks]),
            result.region.value,
            datetime.utcnow().isoformat(timespec="seconds"),
        ),
    )


def save_score(conn: sqlite3.Connection, result: Score) -> None:
    conn.execute(
        """INSERT INTO scores (job_id, total, variant, coverage, signal, matched, missing,
                               missing_preferred, components, scored_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(job_id) DO UPDATE SET
             total=excluded.total, variant=excluded.variant, coverage=excluded.coverage,
             signal=excluded.signal, matched=excluded.matched, missing=excluded.missing,
             missing_preferred=excluded.missing_preferred,
             components=excluded.components, scored_at=excluded.scored_at""",
        (
            result.job_id,
            result.total,
            result.variant,
            result.coverage,
            result.signal,
            json.dumps(result.matched),
            json.dumps(result.missing),
            json.dumps(result.missing_preferred),
            json.dumps(result.components),
            datetime.utcnow().isoformat(timespec="seconds"),
        ),
    )


def row_to_score(row: sqlite3.Row) -> Score:
    return Score(
        job_id=row["job_id"],
        total=row["total"],
        variant=row["variant"],
        coverage=row["coverage"],
        signal=row["signal"],
        matched=json.loads(row["matched"]),
        missing=json.loads(row["missing"]),
        missing_preferred=json.loads(row["missing_preferred"]),
        components=json.loads(row["components"]),
    )


def all_scores(conn: sqlite3.Connection) -> list[Score]:
    return [row_to_score(row) for row in conn.execute("SELECT * FROM scores")]


def row_to_posting(row: sqlite3.Row) -> JobPosting:
    return JobPosting(
        company=row["company"],
        title=row["title"],
        location=row["location"] or "",
        description=row["description"] or "",
        apply_url=row["apply_url"],
        source=Source(row["source"]),
        source_job_id=row["source_job_id"] or "",
        posted_at=date.fromisoformat(row["posted_at"]) if row["posted_at"] else None,
        department=row["department"] or "",
    )


def eligible_jobs(
    conn: sqlite3.Connection, track: Track | None = None, order: str = "score"
) -> list[sqlite3.Row]:
    """Eligible postings, best first.

    Default ordering is by fit score, because a list of 1,600 roles ordered by
    date is barely more useful than no list. `order="region"` keeps the older
    behaviour - US first, then by sponsorship friction, newest first - which is
    what you want before anything has been scored.
    """
    sql = """SELECT j.*, e.tracks, e.region,
                    s.total, s.variant, s.coverage, s.signal, s.missing
             FROM jobs j
             JOIN eligibility e ON e.job_id = j.job_id
             LEFT JOIN scores s ON s.job_id = j.job_id
             WHERE e.verdict = ?"""
    rows = conn.execute(sql, (Verdict.ELIGIBLE.value,)).fetchall()
    if track is not None:
        rows = [r for r in rows if track.value in json.loads(r["tracks"])]
    # Two stable passes: newest first, then the requested primary ordering.
    rows.sort(key=lambda r: (r["posted_at"] or "", r["first_seen"]), reverse=True)
    if order == "score":
        rows.sort(key=lambda r: -(r["total"] or 0))
    else:
        rows.sort(key=lambda r: Region(r["region"]).rank)
    return rows
