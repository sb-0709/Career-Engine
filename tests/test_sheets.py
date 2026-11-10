"""Sheet reconciliation.

Everything here runs against an in-memory database and plain lists of strings.
The one thing worth protecting is that a sync can never lose an application, so
most of these are loss tests rather than formatting tests.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

from career_engine import db, sheets, tracker
from career_engine.config import Profile, Settings
from career_engine.models import Eligibility, JobPosting, Region, Source, Track, Verdict
from career_engine.scoring import Score
from career_engine.tracker import Application


def settings(tmp_path: Path, known: list[str] | None = None) -> Settings:
    return Settings(
        profile=Profile(known_skills=known or []),
        db_path=tmp_path / "career.db",
    )


def seed(tmp_path: Path, count: int = 3) -> tuple[Settings, list[str]]:
    conf = settings(tmp_path)
    db.init(conf.db_path)
    ids = []
    with db.connect(conf.db_path) as conn:
        for i in range(count):
            posting = JobPosting(
                company=f"Company {i}",
                title="Software Engineer",
                location="New York, NY",
                description="Requirements: Python, Kubernetes",
                apply_url=f"https://boards.example.com/{i}",
                source=Source.GREENHOUSE,
                posted_at=date.today(),
            )
            db.upsert_jobs(conn, [posting])
            db.save_eligibility(
                conn,
                posting.job_id,
                Eligibility(
                    verdict=Verdict.ELIGIBLE, tracks=[Track.SWE], region=Region.US, evidence={}
                ),
            )
            db.save_score(
                conn,
                Score(
                    job_id=posting.job_id,
                    total=90 - i,
                    variant="swe",
                    coverage=0.8,
                    signal=8,
                    matched=["python"],
                    missing=["kubernetes", "linux"],
                    missing_preferred=[],
                    components={},
                ),
            )
            ids.append(posting.job_id)
    return conf, ids


def test_first_sync_publishes_the_ranking_with_empty_user_columns(tmp_path):
    conf, ids = seed(tmp_path)
    with db.connect(conf.db_path) as conn:
        grid, report = sheets.reconcile(conn, conf, [])
    assert grid[0] == sheets.HEADER
    assert report.pushed == 3
    assert report.pulled == 0
    # Best score first, and every column you own starts blank.
    assert grid[1][0] == ids[0]
    assert grid[1][-len(sheets.EDITABLE) :] == [""] * len(sheets.EDITABLE)


def test_edits_made_in_the_sheet_are_read_into_the_database(tmp_path):
    conf, ids = seed(tmp_path)
    with db.connect(conf.db_path) as conn:
        grid, _ = sheets.reconcile(conn, conf, [])
        row = grid[1]
        row[sheets.HEADER.index("status")] = "applied"
        row[sheets.HEADER.index("applied on")] = "2026-02-01"
        row[sheets.HEADER.index("notes")] = "referred by Priya"
        grid, report = sheets.reconcile(conn, conf, grid)
        stored = tracker.load(conn)[ids[0]]

    assert report.pulled == 1
    assert stored.status == "applied"
    assert stored.applied_on == date(2026, 2, 1)
    assert stored.notes == "referred by Priya"
    # And they survive the round trip back up into the sheet.
    assert grid[1][sheets.HEADER.index("status")] == "applied"


def test_a_status_may_not_move_backwards(tmp_path):
    """A stray edit on a phone must not erase the fact that you interviewed."""
    conf, ids = seed(tmp_path)
    with db.connect(conf.db_path) as conn:
        tracker.save(conn, Application(job_id=ids[0], status="interview"))
        grid, _ = sheets.reconcile(conn, conf, [])
        grid[1][sheets.HEADER.index("status")] = "to apply"
        _, report = sheets.reconcile(conn, conf, grid)
        assert tracker.load(conn)[ids[0]].status == "interview"
    assert report.conflicts and "moves backwards" in report.conflicts[0]


def test_forward_progress_is_applied(tmp_path):
    conf, ids = seed(tmp_path)
    with db.connect(conf.db_path) as conn:
        tracker.save(conn, Application(job_id=ids[0], status="applied"))
        grid, _ = sheets.reconcile(conn, conf, [])
        grid[1][sheets.HEADER.index("status")] = "interview"
        _, report = sheets.reconcile(conn, conf, grid)
        assert tracker.load(conn)[ids[0]].status == "interview"
    assert not report.conflicts


def test_a_blank_cell_does_not_erase_a_recorded_value(tmp_path):
    conf, ids = seed(tmp_path)
    with db.connect(conf.db_path) as conn:
        tracker.save(
            conn,
            Application(job_id=ids[0], status="applied", notes="phone screen booked"),
        )
        grid, _ = sheets.reconcile(conn, conf, [])
        grid[1][sheets.HEADER.index("notes")] = ""
        sheets.reconcile(conn, conf, grid)
        assert tracker.load(conn)[ids[0]].notes == "phone screen booked"


def test_a_touched_row_is_kept_even_when_it_falls_below_the_cut(tmp_path):
    """Truncating the sheet must never drop a job you have applied to."""
    conf, ids = seed(tmp_path, count=3)
    with db.connect(conf.db_path) as conn:
        tracker.save(conn, Application(job_id=ids[2], status="applied"))
        grid, _ = sheets.reconcile(conn, conf, [], limit=1)
    published = [row[0] for row in grid[1:]]
    assert ids[0] in published  # the top-ranked one
    assert ids[2] in published  # and the one you acted on, rank notwithstanding
    assert ids[1] not in published


def test_a_limit_of_zero_publishes_every_eligible_role(tmp_path):
    """The sheet as system of record, not shortlist."""
    conf, ids = seed(tmp_path, count=3)
    with db.connect(conf.db_path) as conn:
        grid, report = sheets.reconcile(conn, conf, [], limit=0)
    assert report.pushed == 3
    assert set(ids) == {row[0] for row in grid[1:]}


class FakeSheet:
    """Enough of a worksheet to see whether the grid was grown."""

    def __init__(self, rows: int = 1000):
        self.row_count = rows
        self.written: list[list[str]] = []
        self.resized_to: int | None = None

    def get_all_values(self):
        return []

    def clear(self):
        self.written = []

    def update(self, values, range_name):
        # Sheets rejects a write past the grid's edge instead of growing it.
        if len(values) > self.row_count:
            raise RuntimeError("exceeds grid limits")
        self.written = values

    def freeze(self, rows=0, cols=0):
        pass

    def resize(self, rows=None, cols=None):
        self.row_count = rows


def test_publishing_more_rows_than_the_sheet_has_grows_it_first(tmp_path):
    """A new sheet is 1,000 rows and a write past that is rejected outright."""
    sheet = FakeSheet(rows=1000)
    sheets._write(sheet, [["header"]] + [["row"] for _ in range(1500)])
    assert sheet.row_count >= 1501
    assert len(sheet.written) == 1501


def test_a_sheet_that_is_already_big_enough_is_left_alone(tmp_path):
    sheet = FakeSheet(rows=5000)
    sheets._write(sheet, [["header"], ["row"]])
    assert sheet.row_count == 5000


def test_columns_are_located_by_name_not_position(tmp_path):
    """Reordering columns in the sheet must not corrupt the read."""
    order = ["notes", "job id", "status", "resume used", "applied on", "deadline", "follow up",
             "contact"]
    values = [order, ["", "abc123", "applied", "swe", "", "", "", ""]]
    edits = sheets.parse_edits(values)
    assert edits["abc123"].status == "applied"
    assert edits["abc123"].resume_used == "swe"


def test_a_sheet_without_the_expected_header_is_ignored_rather_than_guessed(tmp_path):
    assert sheets.parse_edits([["some", "other", "sheet"], ["a", "b", "c"]]) == {}
    assert sheets.parse_edits([]) == {}


def test_a_malformed_date_is_dropped_not_crashed(tmp_path):
    values = [["job id", *sheets.EDITABLE], ["abc", "applied", "", "not a date", "", "", "", ""]]
    assert sheets.parse_edits(values)["abc"].applied_on is None


def test_missing_skills_split_by_what_you_declared(tmp_path):
    conf, _ = seed(tmp_path)
    conf.profile = Profile(known_skills=["linux"])
    with db.connect(conf.db_path) as conn:
        grid, _ = sheets.reconcile(conn, conf, [])
    assert grid[1][sheets.HEADER.index("missing required")] == "kubernetes"
    assert grid[1][sheets.HEADER.index("add to resume")] == "linux"


def test_follow_ups_come_due_and_closed_ones_drop_off(tmp_path):
    conf, ids = seed(tmp_path)
    yesterday = datetime.utcnow().date() - timedelta(days=1)
    with db.connect(conf.db_path) as conn:
        tracker.save(conn, Application(job_id=ids[0], status="applied", follow_up_on=yesterday))
        tracker.save(conn, Application(job_id=ids[1], status="rejected", follow_up_on=yesterday))
        tracker.save(
            conn,
            Application(
                job_id=ids[2],
                status="applied",
                follow_up_on=datetime.utcnow().date() + timedelta(days=5),
            ),
        )
        due = [a.job_id for a in sheets.due_follow_ups(conn)]
    assert due == [ids[0]]


def test_application_rows_survive_a_reingest(tmp_path):
    """`db.init` runs on every ingest; it must be additive."""
    conf, ids = seed(tmp_path)
    with db.connect(conf.db_path) as conn:
        tracker.save(conn, Application(job_id=ids[0], status="offer"))
    db.init(conf.db_path)
    with db.connect(conf.db_path) as conn:
        assert tracker.load(conn)[ids[0]].status == "offer"


def test_a_capped_sheet_reports_what_it_left_off(tmp_path):
    """377 rows out of 1,679 must read as a setting, not as data loss."""
    conf, _ = seed(tmp_path, count=3)
    with db.connect(conf.db_path) as conn:
        _, report = sheets.reconcile(conn, conf, [], limit=1)
    assert report.pushed == 1
    assert report.withheld == 2


def test_an_uncapped_sheet_withholds_nothing(tmp_path):
    conf, _ = seed(tmp_path, count=3)
    with db.connect(conf.db_path) as conn:
        _, report = sheets.reconcile(conn, conf, [], limit=0)
    assert report.withheld == 0


class PullBook:
    def __init__(self, values):
        self.sheet = FakeSheet()
        self.sheet.get_all_values = lambda: values

    def worksheet(self, title):
        return self.sheet


def test_a_pull_never_overrides_a_verdict_the_database_already_made(tmp_path, monkeypatch):
    """`ce serve` pulls every few minutes. Copying 'eligible' back from the sheet
    re-promoted every role rejected since the last sync, and refreshing
    last_seen made closed roles look live."""
    conf, ids = seed(tmp_path, count=1)
    with db.connect(conf.db_path) as conn:
        grid, _ = sheets.reconcile(conn, conf, [])
        conn.execute("UPDATE jobs SET last_seen = '2026-01-01T00:00:00'")
        db.save_eligibility(
            conn, ids[0], Eligibility(verdict=Verdict.REJECTED, region=Region.US)
        )
    monkeypatch.setattr(sheets, "open_sheet", lambda _: PullBook(grid))
    sheets.pull(conf)
    with db.connect(conf.db_path) as conn:
        row = conn.execute(
            "SELECT e.verdict, j.last_seen FROM jobs j JOIN eligibility e USING (job_id)"
        ).fetchone()
    assert row["verdict"] == "rejected"
    assert row["last_seen"] == "2026-01-01T00:00:00"
