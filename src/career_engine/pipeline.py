"""Ingest orchestration: fetch every board, dedup, gate, persist."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime

from . import db
from .config import Settings
from .filters import evaluate
from .models import JobPosting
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


async def fetch_all(settings: Settings) -> tuple[list[JobPosting], list[tuple[str, str]]]:
    postings, failures = await gather_targets(ADAPTERS, settings.companies)
    return postings, [(t.name, err) for t, err in failures]


def ingest(settings: Settings) -> RunReport:
    """One full pass: fetch, store, evaluate. Safe to run repeatedly."""
    db.init(settings.db_path)
    postings, failures = asyncio.run(fetch_all(settings))
    report = RunReport(fetched=len(postings), failures=failures)

    with db.connect(settings.db_path) as conn:
        started = datetime.utcnow().isoformat(timespec="seconds")
        cur = conn.execute(
            "INSERT INTO runs (started_at, failures) VALUES (?,?)",
            (started, json.dumps(failures)),
        )
        run_id = cur.lastrowid

        _, new = db.upsert_jobs(conn, postings)
        report.new_jobs = new

        # Re-evaluate everything: the rules change more often than the postings,
        # and a full pass over a few thousand rows is milliseconds.
        for row in conn.execute("SELECT * FROM jobs"):
            posting = db.row_to_posting(row)
            result = evaluate(posting, settings.profile)
            db.save_eligibility(conn, row["job_id"], result)
            if result.eligible:
                report.eligible += 1
            else:
                report.rejected += 1
                for reason in result.reasons:
                    report.reasons[reason.value] = report.reasons.get(reason.value, 0) + 1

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
