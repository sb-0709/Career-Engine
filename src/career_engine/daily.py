"""The unattended daily run, and the digest that reports what it changed.

A scheduled run has nobody watching it, so the two things that matter are that
it cannot corrupt state when something fails halfway, and that it produces a
short readable account of what moved. A log of 17,000 fetched postings is not
that account: what you want each morning is the handful of roles that appeared
overnight, the ones that closed, and what you owe someone a reply on.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import subprocess
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, Field

from . import db, pipeline, tracker
from . import enrich as enrich_mod
from . import sheets as sheets_mod
from .config import Settings

# A posting missing from this many consecutive daily runs is treated as closed.
# One run is not enough: a board that 500s for a morning would otherwise report
# its whole company as closed, which is the kind of false alarm that teaches
# you to stop reading the digest.
STALE_AFTER_DAYS = 3


class Listing(BaseModel):
    """One role, flattened for the digest."""

    job_id: str
    company: str
    title: str
    location: str = ""
    score: int = 0
    coverage: int = 0
    variant: str = ""
    region: str = ""
    apply_url: str = ""


class Digest(BaseModel):
    """What one daily run changed. Rendered to markdown, stored as JSON."""

    ran_at: datetime = Field(default_factory=datetime.utcnow)
    fetched: int = 0
    new_jobs: int = 0
    eligible: int = 0
    rejected: int = 0
    enriched: int = 0
    scored: int = 0
    synced: int = 0
    # Eligible roles `sheets.limit` kept off the sheet.
    withheld: int = 0
    # Bytes of rejected-posting text discarded to keep the file under the push
    # limit the scheduled run has to live inside.
    pruned: int = 0
    new_roles: list[Listing] = Field(default_factory=list)
    closed: list[Listing] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)
    failures: list[tuple[str, str]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def headline(self) -> str:
        parts = [f"{len(self.new_roles)} new"]
        if self.closed:
            parts.append(f"{len(self.closed)} closed")
        if self.follow_ups:
            parts.append(f"{len(self.follow_ups)} to follow up")
        return ", ".join(parts)


def _listing(row: sqlite3.Row) -> Listing:
    return Listing(
        job_id=row["job_id"],
        company=row["company"],
        title=row["title"],
        location=row["location"] or "",
        score=row["total"] or 0,
        coverage=round((row["coverage"] or 0) * 100),
        variant=row["variant"] or "",
        region=row["region"] or "",
        apply_url=row["apply_url"],
    )


def previous_run(conn: sqlite3.Connection) -> str | None:
    """When the run before the current one started.

    The current run has already inserted its own row by the time the digest is
    built, so this deliberately takes the second most recent.
    """
    rows = conn.execute(
        "SELECT started_at FROM runs ORDER BY run_id DESC LIMIT 2"
    ).fetchall()
    return rows[1]["started_at"] if len(rows) > 1 else None


def new_since(conn: sqlite3.Connection, since: str | None, limit: int = 25) -> list[Listing]:
    """Eligible roles first seen since the previous run, best fit first."""
    if since is None:
        # The first ever run: everything is new, which is not news.
        return []
    rows = conn.execute(
        """SELECT j.*, e.region, s.total, s.coverage, s.variant
           FROM jobs j
           JOIN eligibility e ON e.job_id = j.job_id
           LEFT JOIN scores s ON s.job_id = j.job_id
           WHERE e.verdict = 'eligible' AND j.first_seen >= ?
           ORDER BY COALESCE(s.total, 0) DESC""",
        (since,),
    ).fetchall()
    return [_listing(row) for row in rows[:limit]]


def closed_since(
    conn: sqlite3.Connection, now: datetime | None = None, limit: int = 25
) -> list[Listing]:
    """Roles you were tracking that have dropped off their board.

    Only ones you had marked - a role you never looked at closing is not worth
    telling you about, but one you meant to apply to is.
    """
    cutoff = ((now or datetime.utcnow()) - timedelta(days=STALE_AFTER_DAYS)).isoformat(
        timespec="seconds"
    )
    rows = conn.execute(
        """SELECT j.*, e.region, s.total, s.coverage, s.variant
           FROM jobs j
           JOIN eligibility e ON e.job_id = j.job_id
           JOIN applications a ON a.job_id = j.job_id
           LEFT JOIN scores s ON s.job_id = j.job_id
           WHERE j.last_seen < ?
             AND a.status NOT IN ('', 'skipped', 'rejected', 'offer')
           ORDER BY COALESCE(s.total, 0) DESC""",
        (cutoff,),
    ).fetchall()
    return [_listing(row) for row in rows[:limit]]


def build_digest(settings: Settings, report: pipeline.RunReport, **counts) -> Digest:
    with db.connect(settings.db_path) as conn:
        titles = {
            row["job_id"]: f"{row['company']} - {row['title']}"
            for row in conn.execute("SELECT job_id, company, title FROM jobs")
        }
        due = sheets_mod.due_follow_ups(conn)
        digest = Digest(
            fetched=report.fetched,
            new_jobs=report.new_jobs,
            eligible=report.eligible,
            rejected=report.rejected,
            scored=report.scored,
            failures=report.failures,
            new_roles=new_since(conn, previous_run(conn)),
            closed=closed_since(conn),
            follow_ups=[
                f"{record.follow_up_on} - {titles.get(record.job_id, record.job_id)}"
                f" ({record.status})"
                for record in sorted(due, key=lambda a: a.follow_up_on or date.max)
            ],
            **counts,
        )
    return digest


def render(digest: Digest) -> str:
    """Markdown, because it reads fine as plain text and renders in a job summary."""
    out = [
        f"# Career Engine - {digest.ran_at:%Y-%m-%d}",
        "",
        f"**{digest.headline}**",
        "",
        f"{digest.fetched} fetched, {digest.new_jobs} new postings, "
        f"{digest.eligible} eligible, {digest.rejected} filtered out.",
    ]
    if digest.enriched:
        out.append(f"{digest.enriched} descriptions fetched.")
    if digest.synced:
        out.append(f"{digest.synced} rows written to the sheet.")
    if digest.withheld:
        out.append(
            f"{digest.withheld} eligible roles were not published - sheets.limit "
            "is capping the sheet. Set it to 0 to publish every one."
        )
    # Only worth a line the first time; after that a day's rejections are a
    # rounding error and the digest should not fill up with 0MB.
    if digest.pruned >= 1_000_000:
        out.append(f"{digest.pruned // 1_000_000}MB of rejected-posting text discarded.")

    if digest.new_roles:
        out += ["", "## New since the last run", "", "| fit | company | role | where | resume |",
                "| ---: | --- | --- | --- | --- |"]
        for role in digest.new_roles:
            out.append(
                f"| {role.score} | {role.company} | [{role.title}]({role.apply_url}) "
                f"| {role.location} | {role.variant} |"
            )

    if digest.follow_ups:
        out += ["", "## Follow up", ""] + [f"- {line}" for line in digest.follow_ups]

    if digest.closed:
        out += [
            "",
            "## Gone from the board",
            "",
            "You had these marked and they are no longer listed:",
            "",
        ] + [f"- {role.company} - {role.title}" for role in digest.closed]

    if digest.failures:
        out += ["", "## Boards that failed", ""] + [
            f"- `{name}`: {error}" for name, error in digest.failures
        ]
    if digest.errors:
        out += ["", "## Errors", ""] + [f"- {error}" for error in digest.errors]

    return "\n".join(out) + "\n"


def save(settings: Settings, digest: Digest) -> Path:
    directory = Path(settings.artifacts) / "digests"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest.ran_at:%Y-%m-%d}.md"
    path.write_text(render(digest))
    (directory / f"{digest.ran_at:%Y-%m-%d}.json").write_text(digest.model_dump_json(indent=2))
    (directory / "latest.md").write_text(render(digest))
    return path


def run(
    settings: Settings,
    enrich: bool = True,
    sync: bool = True,
    prune_after: bool = True,
    on_step: Callable[[str], None] = lambda _: None,
) -> Digest:
    """Ingest, enrich, score, sync. Returns the digest; never raises for a
    partial failure.

    A board being down, or the sheet credentials having expired, must not cost
    you the rest of the run - the parts that did work are still worth keeping,
    and the digest names what did not.

    `on_step` is called before each stage. The whole run takes minutes, most of
    it waiting on other people's servers, and a command that prints nothing for
    that long is indistinguishable from one that has hung.
    """
    db.init(settings.db_path)
    on_step(f"fetching {len(settings.companies)} boards")
    report = pipeline.ingest(settings)
    on_step(f"{report.fetched} fetched, {report.eligible} eligible")
    errors: list[str] = []
    enriched = 0

    if enrich:
        try:
            on_step("fetching missing descriptions")
            _, enriched = enrich_mod.enrich(settings)
            if enriched:
                # A description that was empty when first gated can turn out to
                # refuse sponsorship, so the verdict has to be revisited.
                on_step(f"{enriched} descriptions fetched, re-gating")
                second = pipeline.reevaluate(settings)
                report.eligible = second.eligible
                report.rejected = second.rejected
                report.scored = second.scored
        except Exception as exc:  # noqa: BLE001 - a scheduled run reports, never crashes
            errors.append(f"enrich failed: {exc}")

    synced = 0
    withheld = 0
    if sync and settings.sheets.spreadsheet:
        try:
            on_step("syncing the sheet")
            sync_report = sheets_mod.sync(settings, limit=settings.sheets.limit)
            synced, withheld = sync_report.pushed, sync_report.withheld
        except Exception as exc:  # noqa: BLE001
            errors.append(f"sheet sync failed: {exc}")

    digest = build_digest(settings, report, enriched=enriched, synced=synced)
    digest.withheld = withheld

    # Last, so the digest is built while the descriptions are still there and
    # the sheet already has what it needs from them.
    if prune_after:
        try:
            on_step("reclaiming space")
            digest.pruned = prune(settings).freed
        except Exception as exc:
            errors.append(f"prune failed: {exc}")

    digest.errors = errors
    return digest


class PruneReport(BaseModel):
    postings: int = 0
    freed: int = 0
    before: int = 0
    after: int = 0


def prune(settings: Settings, vacuum: bool = True) -> PruneReport:
    """Discard the descriptions of rejected postings and reclaim the space.

    Measured on a real database: of 87MB of description text, 82MB belonged to
    postings the gate had already rejected and 5MB to the roles you can
    actually see. So the thing worth deleting is not the roles you have applied
    to - deleting those would reclaim nothing and lose the dedup key that stops
    the same role reappearing tomorrow - it is the 16,000 you will never open.

    The row itself stays, with its verdict and the sentence that caused it, so
    `ce why` still explains the rejection and the posting is not re-reported as
    new next week. Only the description body goes.
    """
    report = PruneReport()
    path = Path(settings.db_path)
    # A database from before this feature has no `pruned` column; init is
    # additive and adds it rather than failing on the first query.
    db.init(path)
    report.before = path.stat().st_size if path.exists() else 0
    with db.connect(path) as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS n, COALESCE(SUM(LENGTH(j.description)), 0) AS bytes
               FROM jobs j JOIN eligibility e ON e.job_id = j.job_id
               WHERE e.verdict != 'eligible' AND j.pruned = 0 AND j.description != ''"""
        ).fetchone()
        report.postings, report.freed = row["n"], row["bytes"]
        conn.execute(
            """UPDATE jobs SET description = '', pruned = 1
               WHERE job_id IN (SELECT job_id FROM eligibility WHERE verdict != 'eligible')"""
        )
    if vacuum:
        # SQLite keeps freed pages for reuse, so the file does not shrink until
        # it is rewritten - and the file size is what the 100MB push limit sees.
        connection = sqlite3.connect(path)
        connection.execute("VACUUM")
        connection.close()
    report.after = path.stat().st_size if path.exists() else 0
    return report


def pull(settings: Settings, branch: str = "data") -> Path:
    """Replace the local database with the one the scheduled run produced.

    The old file is moved aside rather than deleted. Callers are expected to
    have checked `unsynced_applications` first: the runner's copy knows nothing
    about a status you set locally and never pushed to the sheet.
    """
    path = Path(settings.db_path)
    backup = path.with_suffix(".db.backup")
    subprocess.run(["git", "fetch", "origin", branch, "--depth", "1"], check=True)
    blob = subprocess.run(
        ["git", "show", f"origin/{branch}:career.db.gz"], check=True, capture_output=True
    ).stdout
    if path.exists():
        path.replace(backup)
    path.write_bytes(gzip.decompress(blob))
    return backup


def unsynced_applications(settings: Settings) -> list[str]:
    """Application rows that exist locally and would be lost by a pull.

    The scheduled run rebuilds everything except your application history,
    which only it has. That history reaches the runner through the sheet, so
    anything not yet pushed there is genuinely at risk.
    """
    if not Path(settings.db_path).exists():
        return []
    with db.connect(settings.db_path) as conn:
        titles = {
            row["job_id"]: f"{row['company']} - {row['title']}"
            for row in conn.execute("SELECT job_id, company, title FROM jobs")
        }
        return [
            titles.get(record.job_id, record.job_id)
            for record in tracker.load(conn).values()
            if record.status
        ]


def load_latest(settings: Settings) -> Digest | None:
    path = Path(settings.artifacts) / "digests" / "latest.md"
    directory = path.parent
    if not directory.exists():
        return None
    files = sorted(directory.glob("20*.json"))
    if not files:
        return None
    return Digest(**json.loads(files[-1].read_text()))
