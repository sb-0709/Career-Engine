"""Google Sheets sync.

The sheet is a *view* of the database plus a small number of columns you own.
Everything to the left of the divider is regenerated on every sync and any edit
there will be overwritten; everything from `status` rightwards is yours and is
read back into the database before anything is written.

The row-building and row-parsing halves are deliberately pure functions over
lists of strings, so the whole reconciliation can be tested without a network
or a credential - which is the part that would otherwise only ever be exercised
against your live sheet.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from . import db, tracker
from .config import Settings
from .models import Eligibility, JobPosting, Region, Source, Track, Verdict
from .scoring import Score, aggregate_gaps
from .tracker import Application

# Columns the engine owns. Rewritten wholesale on every sync.
GENERATED = [
    "job id",
    "score",
    "company",
    "title",
    "location",
    "region",
    "tracks",
    "posted",
    "use resume",
    "coverage",
    "missing required",
    "add to resume",
    "apply",
]
# Columns you own. Read first, never overwritten with anything but themselves.
EDITABLE = [
    "status",
    "resume used",
    "applied on",
    "deadline",
    "follow up",
    "contact",
    "notes",
]
HEADER = GENERATED + EDITABLE

JOBS_TAB = "Jobs"
GAPS_TAB = "Gaps"


def _iso(value: date | None) -> str:
    return value.isoformat() if value else ""


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _parse_percent(value: str) -> float:
    text = value.strip().rstrip("%")
    if not text:
        return 0.0
    try:
        return float(text) / 100 if float(text) > 1 else float(text)
    except ValueError:
        return 0.0


def _parse_region(value: str) -> Region:
    try:
        return Region(value.strip())
    except Exception:
        return Region.OTHER


def _parse_tracks(value: str) -> list[Track]:
    tracks: list[Track] = []
    for part in _split_csv(value):
        try:
            tracks.append(Track(part))
        except Exception:
            continue
    return tracks


def _sheet_upsert_job(conn: sqlite3.Connection, posting: JobPosting) -> None:
    existing = conn.execute(
        "SELECT description, enriched_at, pruned FROM jobs WHERE job_id = ?",
        (posting.job_id,),
    ).fetchone()
    now = datetime.utcnow().isoformat(timespec="seconds")
    conn.execute(
        """INSERT INTO jobs (
               job_id, company, title, location, description, apply_url, source,
               source_job_id, posted_at, department, fuzzy_key, first_seen, last_seen
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(job_id) DO UPDATE SET
             company=excluded.company,
             title=excluded.title,
             location=excluded.location,
             description=CASE
               WHEN jobs.description IS NOT NULL AND jobs.description != '' THEN jobs.description
               ELSE excluded.description
             END,
             apply_url=excluded.apply_url,
             source=excluded.source,
             source_job_id=excluded.source_job_id,
             posted_at=excluded.posted_at,
             department=excluded.department,
             fuzzy_key=excluded.fuzzy_key
       """,
        (
            posting.job_id,
            posting.company,
            posting.title,
            posting.location,
            existing["description"] if existing else posting.description,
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


def _sheet_row(values: list[list[str]], header: dict[str, int], row_index: int, name: str) -> str:
    position = header[name]
    row = values[row_index]
    return row[position].strip() if position < len(row) else ""


def _sheet_header(values: list[list[str]]) -> dict[str, int] | None:
    if not values:
        return None
    header = [cell.strip().lower() for cell in values[0]]
    try:
        return {name: header.index(name) for name in ["job id", *HEADER]}
    except ValueError:
        return None


def job_rows(
    conn: sqlite3.Connection,
    settings: Settings,
    apps: dict[str, Application],
    limit: int = 300,
) -> list[list[str]]:
    """The generated half of every row, best-scoring first.

    `limit` of 0 or less publishes every eligible role, which is the right
    setting if the sheet is your system of record rather than a shortlist -
    Sheets copes with a few thousand rows comfortably. Anything you have
    already touched is kept regardless of where it now ranks: losing an
    applied-to row would lose the application.
    """
    known = set(settings.profile.known_skills)
    rows: list[list[str]] = []
    for i, row in enumerate(db.eligible_jobs(conn)):
        job_id = row["job_id"]
        if limit > 0 and i >= limit and job_id not in apps:
            continue
        missing = json.loads(row["missing"] or "[]")
        reword = [s for s in missing if s in known]
        genuine = [s for s in missing if s not in known]
        coverage = row["coverage"]
        rows.append(
            [
                job_id,
                str(row["total"] or ""),
                row["company"],
                row["title"],
                row["location"] or "",
                Region(row["region"]).value,
                ", ".join(json.loads(row["tracks"])),
                row["posted_at"] or "",
                row["variant"] or "",
                f"{round(coverage * 100)}%" if coverage is not None else "",
                ", ".join(genuine),
                ", ".join(reword),
                row["apply_url"],
            ]
        )
    return rows


def parse_edits(values: list[list[str]]) -> dict[str, Application]:
    """Read the columns you own back out of a sheet, keyed by job id.

    Tolerant by design: the header is located by name rather than position, so
    inserting a column or reordering them in the sheet does not corrupt the
    read. A row whose job id is unrecognised is skipped rather than guessed at.
    """
    if not values:
        return {}
    header = [cell.strip().lower() for cell in values[0]]
    try:
        index = {name: header.index(name) for name in ["job id", *EDITABLE]}
    except ValueError:
        return {}

    def cell(row: list[str], name: str) -> str:
        position = index[name]
        return row[position].strip() if position < len(row) else ""

    edits: dict[str, Application] = {}
    for row in values[1:]:
        job_id = cell(row, "job id")
        if not job_id:
            continue
        edits[job_id] = Application(
            job_id=job_id,
            status=cell(row, "status").lower(),
            resume_used=cell(row, "resume used"),
            applied_on=tracker._as_date(cell(row, "applied on")),
            deadline=tracker._as_date(cell(row, "deadline")),
            follow_up_on=tracker._as_date(cell(row, "follow up")),
            contact=cell(row, "contact"),
            notes=cell(row, "notes"),
        )
    return edits


def editable_cells(app: Application | None) -> list[str]:
    if app is None:
        return [""] * len(EDITABLE)
    return [
        app.status,
        app.resume_used,
        _iso(app.applied_on),
        _iso(app.deadline),
        _iso(app.follow_up_on),
        app.contact,
        app.notes,
    ]


def gap_rows(conn: sqlite3.Connection, settings: Settings, limit: int = 30) -> list[list[str]]:
    known = set(settings.profile.known_skills)
    header = [["skill", "family", "roles blocked", "fix"]]
    return header + [
        [skill, family, str(count), "add to resume" if declared else "learn / skip"]
        for skill, count, family, declared in aggregate_gaps(
            db.all_scores(conn), limit=limit, known=known
        )
    ]


class SyncReport(BaseModel):
    pulled: int = 0  # rows whose edits changed the database
    pushed: int = 0  # rows written back to the sheet
    # Eligible roles the limit kept off the sheet. Reported rather than left to
    # be noticed as a row count that looks oddly short.
    withheld: int = 0
    conflicts: list[str] = Field(default_factory=list)


class Worksheet(Protocol):
    """The slice of gspread's worksheet API this module uses."""

    def get_all_values(self) -> list[list[str]]: ...
    def clear(self) -> None: ...
    def update(self, values: list[list[Any]], range_name: str) -> Any: ...
    def freeze(self, rows: int = 0, cols: int = 0) -> Any: ...
    def resize(self, rows: int | None = None, cols: int | None = None) -> Any: ...
    @property
    def row_count(self) -> int: ...


def reconcile(
    conn: sqlite3.Connection,
    settings: Settings,
    existing: list[list[str]],
    limit: int = 300,
) -> tuple[list[list[str]], SyncReport]:
    """Pull the sheet's edits into the database, then build the sheet afresh.

    Pull first, always. Building the new grid from a database that has not yet
    seen your latest edits is exactly how a tracker loses an application.
    """
    report = SyncReport()
    stored = tracker.load(conn)
    for job_id, edited in parse_edits(existing).items():
        outcome = tracker.merge(stored.get(job_id), edited)
        report.conflicts.extend(f"{job_id}: {c}" for c in outcome.conflicts)
        if outcome.changed:
            tracker.save(conn, outcome.result)
            report.pulled += 1
        stored[job_id] = outcome.result

    grid = [HEADER]
    for generated in job_rows(conn, settings, stored, limit=limit):
        grid.append(generated + editable_cells(stored.get(generated[0])))
    report.pushed = len(grid) - 1
    report.withheld = max(0, len(db.eligible_jobs(conn)) - report.pushed)
    return grid, report


def open_sheet(settings: Settings) -> Any:
    """Authorise with the service-account key and open the spreadsheet."""
    import gspread  # imported lazily: every other command runs without it

    sheets = settings.sheets
    if not sheets.credentials or not sheets.spreadsheet:
        raise RuntimeError(
            "Google Sheets is not configured - set sheets.credentials (path to the "
            "service-account JSON) and sheets.spreadsheet (the sheet's URL or key) "
            "in config.yaml."
        )
    path = Path(sheets.credentials).expanduser()
    if not path.exists():
        from_env = bool(os.environ.get("CE_SHEETS_CREDENTIALS"))
        source = "CE_SHEETS_CREDENTIALS" if from_env else "config.yaml"
        raise RuntimeError(
            f"service-account key not found at {path} (path came from {source})"
            " - on a GitHub runner this means the GOOGLE_SERVICE_ACCOUNT secret is missing"
        )
    client = gspread.service_account(filename=str(path))
    key = sheets.spreadsheet
    return client.open_by_url(key) if key.startswith("http") else client.open_by_key(key)


def _tab(book: Any, title: str, rows: int, cols: int) -> Worksheet:
    try:
        return book.worksheet(title)
    except Exception:
        return book.add_worksheet(title=title, rows=max(rows, 100), cols=max(cols, 26))


def _write(sheet: Worksheet, grid: list[list[str]]) -> None:
    # A sheet is created with 1,000 rows and writing past that is rejected
    # outright, so publishing the full list has to grow the grid first. Only
    # ever grown: shrinking would delete rows below the fold.
    needed = len(grid) + 50
    if getattr(sheet, "row_count", 0) < needed:
        sheet.resize(rows=needed)
    sheet.clear()
    sheet.update(grid, "A1")
    sheet.freeze(rows=1)


def sync(settings: Settings, limit: int = 300) -> SyncReport:
    """Two-way sync: your edits down, the ranked list up."""
    book = open_sheet(settings)
    jobs = _tab(book, JOBS_TAB, (limit if limit > 0 else 2000) + 10, len(HEADER))
    with db.connect(settings.db_path) as conn:
        grid, report = reconcile(conn, settings, jobs.get_all_values(), limit=limit)
        _write(jobs, grid)
        _write(_tab(book, GAPS_TAB, 40, 4), gap_rows(conn, settings))
    return report


def pull(settings: Settings) -> SyncReport:
    """Pull the sheet into the local database without writing anything back."""
    book = open_sheet(settings)
    jobs = _tab(book, JOBS_TAB, 10, len(HEADER))
    values = jobs.get_all_values()
    header = _sheet_header(values)
    report = SyncReport()
    if not header:
        return report

    with db.connect(settings.db_path) as conn:
        stored = tracker.load(conn)
        for index, _row in enumerate(values[1:], start=1):
            job_id = _sheet_row(values, header, index, "job id")
            apply_url = _sheet_row(values, header, index, "apply")
            company = _sheet_row(values, header, index, "company")
            title = _sheet_row(values, header, index, "title")
            if not job_id or not apply_url or not company or not title:
                continue

            posted = _sheet_row(values, header, index, "posted")
            try:
                source = Source(
                    conn.execute(
                        "SELECT source FROM jobs WHERE job_id = ?", (job_id,)
                    ).fetchone()["source"]
                )
            except Exception:
                source = Source.CAREERS_PAGE

            posting = JobPosting(
                company=company,
                title=title,
                location=_sheet_row(values, header, index, "location"),
                description="",
                apply_url=apply_url,
                source=source,
                posted_at=date.fromisoformat(posted) if posted else None,
            )
            if posting.job_id != job_id:
                continue

            # A row this database has already judged keeps its own verdict:
            # the sheet is a view of an earlier gate, and copying "eligible"
            # back from it would undo every rejection made since - a closed
            # role or an internship would be republished on the next sync.
            judged = conn.execute(
                "SELECT 1 FROM eligibility WHERE job_id = ?", (job_id,)
            ).fetchone()
            _sheet_upsert_job(conn, posting)

            if not judged:
                score_text = _sheet_row(values, header, index, "score")
                missing_required = _split_csv(
                    _sheet_row(values, header, index, "missing required")
                )
                add_to_resume = _split_csv(_sheet_row(values, header, index, "add to resume"))
                db.save_eligibility(
                    conn,
                    job_id,
                    Eligibility(
                        verdict=Verdict.ELIGIBLE,
                        tracks=_parse_tracks(_sheet_row(values, header, index, "tracks")),
                        region=_parse_region(_sheet_row(values, header, index, "region")),
                    ),
                )
                db.save_score(
                    conn,
                    Score(
                        job_id=job_id,
                        total=int(float(score_text)) if score_text else 0,
                        variant=_sheet_row(values, header, index, "use resume"),
                        coverage=_parse_percent(_sheet_row(values, header, index, "coverage")),
                        signal=len(missing_required) + len(add_to_resume),
                        matched=[],
                        missing=missing_required,
                        missing_preferred=add_to_resume,
                        components={},
                    ),
                )

            edited = Application(
                job_id=job_id,
                status=_sheet_row(values, header, index, "status").lower(),
                resume_used=_sheet_row(values, header, index, "resume used"),
                applied_on=tracker._as_date(_sheet_row(values, header, index, "applied on")),
                deadline=tracker._as_date(_sheet_row(values, header, index, "deadline")),
                follow_up_on=tracker._as_date(_sheet_row(values, header, index, "follow up")),
                contact=_sheet_row(values, header, index, "contact"),
                notes=_sheet_row(values, header, index, "notes"),
            )
            outcome = tracker.merge(stored.get(job_id), edited)
            if outcome.changed:
                tracker.save(conn, outcome.result)
                report.pulled += 1
            stored[job_id] = outcome.result

    return report


def due_follow_ups(conn: sqlite3.Connection, today: date | None = None) -> list[Application]:
    """Applications whose follow-up date has arrived."""
    when = today or datetime.utcnow().date()
    return [
        app
        for app in tracker.load(conn).values()
        if app.follow_up_on and app.follow_up_on <= when and app.status not in ("rejected", "offer")
    ]
