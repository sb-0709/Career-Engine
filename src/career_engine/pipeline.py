"""Ingest orchestration: fetch every board, dedup, gate, persist."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from . import db
from .config import Settings
from .filters import evaluate
from .models import JobPosting, Region, Track
from .resume import Resume, load_resumes
from .scoring import score as score_posting
from .sources import ADAPTERS
from .sources.base import gather_targets


@dataclass
class RunReport:
    fetched: int = 0
    new_jobs: int = 0
    eligible: int = 0
    rejected: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    failures: list[tuple[str, str]] = field(default_factory=list)
    scored: int = 0


# A posting is closed once it has been missing from a board that *was* fetched
# for this long. Measured against the board's own latest sighting rather than
# the clock, so a board that is down for a week closes nothing.
CLOSED_AFTER_DAYS = 2
# ...unless nothing has confirmed it at all for this long - a board that has
# 404'd for weeks, or one removed from companies.yaml, cannot vouch for anything.
UNCONFIRMED_AFTER_DAYS = 14


def _board_key(source: str, company: str) -> str:
    # Aggregator lists cover thousands of employers in one fetch, so the whole
    # list is the unit that succeeds or fails, not the employer.
    return source if source in db.LIST_SOURCES else f"{source}|{company}"


def _closed_evidence(conn) -> dict[str, str]:
    """job_id -> why it is considered closed, for every posting that is."""
    board_latest: dict[str, str] = {}
    for row in conn.execute(
        "SELECT source, company, MAX(last_seen) AS latest FROM jobs GROUP BY source, company"
    ):
        key = _board_key(row["source"], row["company"])
        board_latest[key] = max(board_latest.get(key, ""), row["latest"])
    if not board_latest:
        return {}
    newest = datetime.fromisoformat(max(board_latest.values()))

    closed: dict[str, str] = {}
    for row in conn.execute("SELECT job_id, source, company, last_seen FROM jobs"):
        seen = datetime.fromisoformat(row["last_seen"])
        board = datetime.fromisoformat(board_latest[_board_key(row["source"], row["company"])])
        if board - seen > timedelta(days=CLOSED_AFTER_DAYS):
            closed[row["job_id"]] = (
                f"last listed {seen:%Y-%m-%d}; its board was still read on {board:%Y-%m-%d}"
            )
        elif newest - seen > timedelta(days=UNCONFIRMED_AFTER_DAYS):
            closed[row["job_id"]] = (
                f"last listed {seen:%Y-%m-%d}; its board has not been readable since"
            )
    return closed


def _evaluate_all(
    conn,
    settings: Settings,
    resumes: dict[str, Resume],
    priority: dict[str, int],
    report: RunReport,
) -> None:
    """Gate and score every stored posting.

    Everything is re-evaluated, not just the new rows: the rules and the resume
    change far more often than the postings do, and a full pass over a few
    thousand rows is milliseconds.
    """
    closed = _closed_evidence(conn)
    for row in conn.execute("SELECT * FROM jobs"):
        if row["pruned"]:
            # Its description was discarded to reclaim space, so re-gating it
            # would judge an empty page and quietly promote it to eligible.
            # The stored verdict stands.
            report.rejected += 1
            continue
        posting = db.row_to_posting(row)
        result = evaluate(
            posting,
            settings.profile,
            first_seen=date.fromisoformat(row["first_seen"][:10]),
            closed=closed.get(row["job_id"], ""),
        )
        db.save_eligibility(conn, row["job_id"], result)
        if not result.eligible:
            # A posting that has become ineligible must not keep a stale score.
            conn.execute("DELETE FROM scores WHERE job_id = ?", (row["job_id"],))
            report.rejected += 1
            for reason in result.reasons:
                report.reasons[reason.value] = report.reasons.get(reason.value, 0) + 1
            continue
        report.eligible += 1
        # Only eligible roles are worth scoring; rejected ones are kept for the
        # audit trail, not for ranking.
        if resumes:
            db.save_score(
                conn,
                score_posting(
                    posting,
                    job_id=row["job_id"],
                    region=result.region,
                    tracks=result.tracks,
                    resumes=resumes,
                    profile=settings.profile,
                    priority=priority.get(posting.company, 2),
                ),
            )
            report.scored += 1


def reevaluate(settings: Settings) -> RunReport:
    """Re-gate and re-score everything already stored, fetching nothing.

    Needed after enrichment: a description that was empty when first gated can
    turn out to refuse sponsorship or demand eight years, and the verdict has to
    be allowed to change.
    """
    db.init(settings.db_path)
    report = RunReport()
    priority = {target.name: target.priority for target in settings.companies}
    resumes = load_resumes(settings.profile.resumes)
    with db.connect(settings.db_path) as conn:
        _evaluate_all(conn, settings, resumes, priority, report)
    return report


async def fetch_all(settings: Settings) -> tuple[list[JobPosting], list[tuple[str, str]]]:
    postings, failures = await gather_targets(ADAPTERS, settings.companies)
    return postings, [(t.name, err) for t, err in failures]


def ingest(settings: Settings) -> RunReport:
    """One full pass: fetch, store, evaluate. Safe to run repeatedly."""
    db.init(settings.db_path)
    postings, failures = asyncio.run(fetch_all(settings))
    report = RunReport(fetched=len(postings), failures=failures)

    # Company priority feeds the score, so index it once by name.
    priority = {target.name: target.priority for target in settings.companies}
    resumes = load_resumes(settings.profile.resumes)

    with db.connect(settings.db_path) as conn:
        started = datetime.utcnow().isoformat(timespec="seconds")
        cur = conn.execute(
            "INSERT INTO runs (started_at, failures) VALUES (?,?)",
            (started, json.dumps(failures)),
        )
        run_id = cur.lastrowid

        _, new = db.upsert_jobs(conn, postings)
        report.new_jobs = new
        _evaluate_all(conn, settings, resumes, priority, report)

        conn.execute(
            """UPDATE runs SET finished_at=?, fetched=?, new_jobs=?, eligible=?
               WHERE run_id=?""",
            (
                datetime.utcnow().isoformat(timespec="seconds"),
                report.fetched,
                report.new_jobs,
                report.eligible,
                run_id,
            ),
        )
    return report


def rescore(settings: Settings) -> tuple[int, dict[str, Resume]]:
    """Re-score every eligible posting without refetching anything.

    Editing the resume is the common case - add a project, and hundreds of
    scores should move. Making that a separate command keeps the feedback loop
    at a second rather than the several minutes a full ingest takes.
    """
    db.init(settings.db_path)
    resumes = load_resumes(settings.profile.resumes)
    if not resumes:
        return 0, {}
    priority = {target.name: target.priority for target in settings.companies}
    count = 0
    with db.connect(settings.db_path) as conn:
        rows = conn.execute(
            """SELECT j.*, e.region, e.tracks FROM jobs j
               JOIN eligibility e ON e.job_id = j.job_id
               WHERE e.verdict = 'eligible'"""
        ).fetchall()
        for row in rows:
            posting = db.row_to_posting(row)
            db.save_score(
                conn,
                score_posting(
                    posting,
                    job_id=row["job_id"],
                    region=Region(row["region"]),
                    tracks=[Track(t) for t in json.loads(row["tracks"])],
                    resumes=resumes,
                    profile=settings.profile,
                    priority=priority.get(posting.company, 2),
                ),
            )
            count += 1
    return count, resumes
