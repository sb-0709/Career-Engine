"""The unattended daily run and its digest."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from career_engine import daily, db, tracker
from career_engine.config import Profile, Settings
from career_engine.models import Eligibility, JobPosting, Region, Source, Track, Verdict
from career_engine.pipeline import RunReport
from career_engine.scoring import Score


def make_job(company: str, title: str = "Software Engineer") -> JobPosting:
    return JobPosting(
        company=company,
        title=title,
        location="New York, NY",
        description="Requirements: Python.",
        apply_url=f"https://boards.example.com/{company}",
        source=Source.GREENHOUSE,
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    path = tmp_path / "career.db"
    db.init(path)
    return Settings(
        profile=Profile(graduation=date(2026, 12, 15)),
        db_path=path,
        artifacts=tmp_path / "artifacts",
    )


def store_job(settings: Settings, job: JobPosting, *, seen: str = "", total: int = 80) -> None:
    with db.connect(settings.db_path) as conn:
        db.upsert_jobs(conn, [job])
        if seen:
            conn.execute(
                "UPDATE jobs SET first_seen = ?, last_seen = ? WHERE job_id = ?",
                (seen, seen, job.job_id),
            )
        db.save_eligibility(
            conn,
            job.job_id,
            Eligibility(verdict=Verdict.ELIGIBLE, tracks=[Track.SWE], region=Region.US),
        )
        db.save_score(
            conn, Score(job_id=job.job_id, total=total, variant="swe", coverage=0.8, signal=8)
        )


def record_run(settings: Settings, started: str) -> None:
    with db.connect(settings.db_path) as conn:
        conn.execute("INSERT INTO runs (started_at) VALUES (?)", (started,))


def test_the_first_run_reports_nothing_as_new(settings):
    """Everything being new is not news, and a 1,500-row digest is unreadable."""
    store_job(settings, make_job("Cohere"))
    record_run(settings, "2026-07-31T10:00:00")
    with db.connect(settings.db_path) as conn:
        assert daily.new_since(conn, daily.previous_run(conn)) == []


def test_only_roles_first_seen_since_the_previous_run_are_new(settings):
    store_job(settings, make_job("Old"), seen="2026-07-01T10:00:00")
    record_run(settings, "2026-07-30T10:00:00")
    store_job(settings, make_job("Fresh"), seen="2026-07-31T09:00:00")
    record_run(settings, "2026-07-31T10:00:00")

    with db.connect(settings.db_path) as conn:
        new = daily.new_since(conn, daily.previous_run(conn))
    assert [role.company for role in new] == ["Fresh"]


def test_new_roles_come_back_best_fit_first(settings):
    record_run(settings, "2026-07-01T10:00:00")
    store_job(settings, make_job("Low"), seen="2026-07-31T09:00:00", total=40)
    store_job(settings, make_job("High"), seen="2026-07-31T09:00:00", total=95)
    record_run(settings, "2026-07-31T10:00:00")
    with db.connect(settings.db_path) as conn:
        new = daily.new_since(conn, daily.previous_run(conn))
    assert [role.company for role in new] == ["High", "Low"]


def test_a_role_you_never_marked_is_not_reported_as_closed(settings):
    """Otherwise every digest is hundreds of closures you never cared about."""
    job = make_job("Ignored")
    store_job(settings, job, seen="2026-06-01T10:00:00")
    assert daily_closed(settings) == []


def test_a_role_you_were_pursuing_is_reported_when_it_disappears(settings):
    job = make_job("Cohere")
    store_job(settings, job, seen="2026-06-01T10:00:00")
    with db.connect(settings.db_path) as conn:
        tracker.save(conn, tracker.Application(job_id=job.job_id, status="to apply"))
    assert [role.company for role in daily_closed(settings)] == ["Cohere"]


def test_a_role_seen_this_morning_is_not_closed(settings):
    job = make_job("Cohere")
    store_job(settings, job)  # last_seen is now
    with db.connect(settings.db_path) as conn:
        tracker.save(conn, tracker.Application(job_id=job.job_id, status="to apply"))
    assert daily_closed(settings) == []


def test_a_rejection_is_not_reported_as_a_closure(settings):
    """You already know. Repeating it every morning is noise."""
    job = make_job("Cohere")
    store_job(settings, job, seen="2026-06-01T10:00:00")
    with db.connect(settings.db_path) as conn:
        tracker.save(conn, tracker.Application(job_id=job.job_id, status="rejected"))
    assert daily_closed(settings) == []


def daily_closed(settings: Settings):
    with db.connect(settings.db_path) as conn:
        return daily.closed_since(conn)


def test_a_board_down_for_one_morning_does_not_close_its_roles(settings):
    """One missed run is a blip; STALE_AFTER_DAYS is what makes it a closure."""
    job = make_job("Cohere")
    yesterday = (datetime.utcnow() - timedelta(days=1)).isoformat(timespec="seconds")
    store_job(settings, job, seen=yesterday)
    with db.connect(settings.db_path) as conn:
        tracker.save(conn, tracker.Application(job_id=job.job_id, status="to apply"))
    assert daily_closed(settings) == []


def test_follow_ups_due_appear_in_the_digest(settings):
    job = make_job("Cohere")
    store_job(settings, job)
    with db.connect(settings.db_path) as conn:
        tracker.save(
            conn,
            tracker.Application(
                job_id=job.job_id, status="applied", follow_up_on=date.today()
            ),
        )
    digest = daily.build_digest(settings, RunReport())
    assert any("Cohere" in line for line in digest.follow_ups)


def test_the_run_survives_a_failing_sheet_sync(settings, monkeypatch):
    """A partial failure must not cost the ingest that already succeeded."""
    monkeypatch.setattr(daily.pipeline, "ingest", lambda s: RunReport(fetched=10, eligible=4))
    monkeypatch.setattr(daily.enrich_mod, "enrich", lambda s: (0, 0))

    def broken(*a, **k):
        raise RuntimeError("the service account cannot open that sheet")

    monkeypatch.setattr(daily.sheets_mod, "sync", broken)
    settings.sheets.spreadsheet = "https://docs.google.com/spreadsheets/d/abc"

    digest = daily.run(settings)
    assert digest.eligible == 4
    assert any("cannot open that sheet" in error for error in digest.errors)


def test_the_run_survives_a_failing_enrich(settings, monkeypatch):
    monkeypatch.setattr(daily.pipeline, "ingest", lambda s: RunReport(fetched=10, eligible=4))

    def broken(*a, **k):
        raise RuntimeError("boards.example.com timed out")

    monkeypatch.setattr(daily.enrich_mod, "enrich", broken)
    digest = daily.run(settings, sync=False)
    assert digest.eligible == 4
    assert any("timed out" in error for error in digest.errors)


def test_the_digest_renders_as_markdown(settings):
    digest = daily.Digest(
        fetched=17843,
        eligible=1553,
        new_roles=[
            daily.Listing(
                job_id="a1", company="Cohere", title="Forward Deployed Engineer",
                score=90, variant="ml", apply_url="https://example.com/a1",
            )
        ],
        failures=[("stripe", "429 Too Many Requests")],
    )
    text = daily.render(digest)
    assert "Forward Deployed Engineer" in text
    assert "https://example.com/a1" in text
    assert "429 Too Many Requests" in text
    assert text.startswith("# Career Engine")


def test_a_digest_is_saved_and_reloaded(settings):
    digest = daily.Digest(fetched=5, eligible=2)
    path = daily.save(settings, digest)
    assert path.exists()
    assert (path.parent / "latest.md").exists()
    assert daily.load_latest(settings).fetched == 5


def test_no_digest_yet_is_not_an_error(settings):
    assert daily.load_latest(settings) is None


def test_a_local_only_application_is_reported_before_a_pull(settings):
    """The runner has never seen it, so a pull would silently erase it."""
    job = make_job("Cohere")
    store_job(settings, job)
    with db.connect(settings.db_path) as conn:
        tracker.save(conn, tracker.Application(job_id=job.job_id, status="applied"))
    assert daily.unsynced_applications(settings) == ["Cohere - Software Engineer"]


def test_an_untouched_database_has_nothing_to_lose(settings):
    store_job(settings, make_job("Cohere"))
    assert daily.unsynced_applications(settings) == []


def test_a_pull_keeps_the_old_database(settings, monkeypatch, tmp_path):
    import gzip as gziplib

    store_job(settings, make_job("Cohere"))
    payload = gziplib.compress(b"new database contents")

    class Result:
        stdout = payload

    monkeypatch.setattr(daily.subprocess, "run", lambda *a, **k: Result())
    backup = daily.pull(settings)
    assert backup.exists()
    assert Path(settings.db_path).read_bytes() == b"new database contents"


def reject(settings: Settings, job: JobPosting) -> None:
    with db.connect(settings.db_path) as conn:
        db.upsert_jobs(conn, [job])
        db.save_eligibility(
            conn, job.job_id, Eligibility(verdict=Verdict.REJECTED, region=Region.US)
        )


def description_of(settings: Settings, job_id: str) -> str:
    with db.connect(settings.db_path) as conn:
        return conn.execute(
            "SELECT description FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()["description"]


def test_pruning_discards_a_rejected_description(settings):
    job = make_job("Oracle", "Senior Staff Engineer")
    reject(settings, job)
    report = daily.prune(settings)
    assert report.postings == 1
    assert description_of(settings, job.job_id) == ""


def test_pruning_keeps_the_row_and_its_verdict(settings):
    """`ce why` must still explain the rejection; only the body is disposable."""
    job = make_job("Oracle", "Senior Staff Engineer")
    reject(settings, job)
    daily.prune(settings)
    with db.connect(settings.db_path) as conn:
        row = conn.execute(
            "SELECT verdict FROM eligibility WHERE job_id = ?", (job.job_id,)
        ).fetchone()
    assert row["verdict"] == "rejected"


def test_pruning_never_touches_a_role_you_can_see(settings):
    job = make_job("Cohere")
    store_job(settings, job)
    daily.prune(settings)
    assert description_of(settings, job.job_id) == job.description


def test_a_pruned_posting_is_not_re_gated_into_eligibility(settings):
    """An empty description passes every rule, which would be a false positive."""
    job = make_job("Oracle", "Senior Staff Engineer")
    reject(settings, job)
    daily.prune(settings)

    from career_engine import pipeline

    pipeline.reevaluate(settings)
    with db.connect(settings.db_path) as conn:
        row = conn.execute(
            "SELECT verdict FROM eligibility WHERE job_id = ?", (job.job_id,)
        ).fetchone()
    assert row["verdict"] == "rejected"


def test_an_ingest_does_not_undo_the_pruning(settings):
    """Otherwise every morning restores the 82MB the prune just reclaimed."""
    job = make_job("Oracle", "Senior Staff Engineer")
    reject(settings, job)
    daily.prune(settings)
    with db.connect(settings.db_path) as conn:
        db.upsert_jobs(conn, [job])
    assert description_of(settings, job.job_id) == ""


def test_reset_lets_the_next_ingest_restore_the_text(settings):
    job = make_job("Oracle", "Senior Staff Engineer")
    reject(settings, job)
    daily.prune(settings)
    with db.connect(settings.db_path) as conn:
        conn.execute("UPDATE jobs SET pruned = 0")
    with db.connect(settings.db_path) as conn:
        db.upsert_jobs(conn, [job])
    assert description_of(settings, job.job_id) == job.description


def test_pruning_twice_reports_nothing_the_second_time(settings):
    reject(settings, make_job("Oracle", "Senior Staff Engineer"))
    daily.prune(settings)
    assert daily.prune(settings).postings == 0


def test_the_daily_run_prunes_after_building_the_digest(settings, monkeypatch):
    job = make_job("Oracle", "Senior Staff Engineer")
    reject(settings, job)
    monkeypatch.setattr(daily.pipeline, "ingest", lambda s: RunReport(fetched=1))
    monkeypatch.setattr(daily.enrich_mod, "enrich", lambda s: (0, 0))
    digest = daily.run(settings, sync=False)
    assert digest.pruned > 0
    assert description_of(settings, job.job_id) == ""


def test_pruning_can_be_turned_off(settings, monkeypatch):
    job = make_job("Oracle", "Senior Staff Engineer")
    reject(settings, job)
    monkeypatch.setattr(daily.pipeline, "ingest", lambda s: RunReport(fetched=1))
    monkeypatch.setattr(daily.enrich_mod, "enrich", lambda s: (0, 0))
    daily.run(settings, sync=False, prune_after=False)
    assert description_of(settings, job.job_id) == job.description


def test_the_run_reports_each_stage_as_it_starts(settings, monkeypatch):
    """Silence for eight minutes is indistinguishable from a hang."""
    monkeypatch.setattr(daily.pipeline, "ingest", lambda s: RunReport(fetched=10))
    monkeypatch.setattr(daily.enrich_mod, "enrich", lambda s: (0, 0))
    steps: list[str] = []
    daily.run(settings, sync=False, on_step=steps.append)
    assert any("fetching" in step for step in steps)
    assert any("descriptions" in step for step in steps)


def test_the_sheet_url_can_come_from_the_environment(tmp_path, monkeypatch):
    """The runner has no config file of its own."""
    monkeypatch.setenv("CE_SPREADSHEET", "https://docs.google.com/spreadsheets/d/xyz")
    loaded = Settings.load(tmp_path / "missing.yaml", tmp_path / "missing.yaml")
    assert loaded.sheets.spreadsheet.endswith("xyz")


def test_the_environment_overrides_the_committed_credentials_path(tmp_path, monkeypatch):
    """`config.yaml` describes a laptop; the runner's own path has to win.

    Deferring to the file made the scheduled run look for the key at a path
    that only exists on the laptop, and fail after ten minutes of fetching.
    """
    config = tmp_path / "config.yaml"
    config.write_text("sheets:\n  credentials: ~/.config/career-engine/key.json\n")
    monkeypatch.setenv("CE_SHEETS_CREDENTIALS", "/runner/key.json")
    loaded = Settings.load(config, tmp_path / "missing.yaml")
    assert loaded.sheets.credentials == "/runner/key.json"


def test_the_environment_wins_over_the_config_file(tmp_path, monkeypatch):
    """Reversed deliberately: this precedence broke the first scheduled run.

    `config.yaml` is committed, so what it says is true of the laptop that
    wrote it. Only the environment knows where the runner put the key.
    """
    config = tmp_path / "config.yaml"
    config.write_text("sheets:\n  spreadsheet: from-the-file\n")
    monkeypatch.setenv("CE_SPREADSHEET", "from-the-environment")
    loaded = Settings.load(config, tmp_path / "none.yaml")
    assert loaded.sheets.spreadsheet == "from-the-environment"


# ------------------------------------------------------------- closed postings


def verdict_of(settings: Settings, job_id: str) -> tuple[str, list[str]]:
    import json

    with db.connect(settings.db_path) as conn:
        row = conn.execute(
            "SELECT verdict, reasons FROM eligibility WHERE job_id = ?", (job_id,)
        ).fetchone()
    return row["verdict"], json.loads(row["reasons"])


def two_postings(settings: Settings, gone_seen: str, live_seen: str):
    from career_engine import pipeline

    gone = make_job("Acme", "Software Engineer, New Grad")
    live = make_job("Acme", "Backend Engineer, New Grad").model_copy(
        update={"apply_url": "https://boards.example.com/Acme/2"}
    )
    store_job(settings, gone, seen=gone_seen)
    store_job(settings, live, seen=live_seen)
    pipeline.reevaluate(settings)
    return gone, live


def test_a_posting_missing_from_a_board_that_was_read_is_closed(settings):
    gone, live = two_postings(settings, "2026-11-01T10:00:00", "2026-11-10T10:00:00")
    assert verdict_of(settings, gone.job_id) == ("rejected", ["closed"])
    assert verdict_of(settings, live.job_id)[0] == "eligible"


def test_a_board_that_failed_closes_nothing(settings):
    """Every posting on it is equally stale, which says the board, not the
    postings, went away."""
    other = make_job("Other")
    store_job(settings, other, seen="2026-11-10T10:00:00")
    gone, live = two_postings(settings, "2026-11-07T10:00:00", "2026-11-07T10:00:00")
    assert verdict_of(settings, gone.job_id)[0] == "eligible"
    assert verdict_of(settings, live.job_id)[0] == "eligible"


def test_a_board_unreadable_for_weeks_vouches_for_nothing(settings):
    other = make_job("Other")
    store_job(settings, other, seen="2026-11-10T10:00:00")
    gone, live = two_postings(settings, "2026-10-01T10:00:00", "2026-10-01T10:00:00")
    assert verdict_of(settings, gone.job_id)[1] == ["closed"]
    assert verdict_of(settings, live.job_id)[1] == ["closed"]


def test_a_closed_posting_that_reappears_is_judged_again(settings):
    from career_engine import pipeline

    gone, _ = two_postings(settings, "2026-11-01T10:00:00", "2026-11-10T10:00:00")
    daily.prune(settings)
    assert description_of(settings, gone.job_id) == ""
    with db.connect(settings.db_path) as conn:
        db.upsert_jobs(conn, [gone])
    assert description_of(settings, gone.job_id) == gone.description
    pipeline.reevaluate(settings)
    assert verdict_of(settings, gone.job_id)[0] == "eligible"


def test_an_enriched_list_row_gets_its_sponsorship_line_back(settings):
    """Enrichment used to overwrite the list's own facts with the ad text."""
    listed = JobPosting(
        company="Acme",
        title="Software Engineer, New Grad",
        location="New York, NY",
        description="This position is not eligible for visa sponsorship.",
        apply_url="https://boards.example.com/listed",
        source=Source.GITHUB_LIST,
    )
    with db.connect(settings.db_path) as conn:
        db.upsert_jobs(conn, [listed])
        conn.execute(
            "UPDATE jobs SET description = 'The real ad.', enriched_at = '2026-11-01'"
        )
        db.upsert_jobs(conn, [listed])
        db.upsert_jobs(conn, [listed])  # and only once
    text = description_of(settings, listed.job_id)
    assert text == "The real ad.\n\nThis position is not eligible for visa sponsorship."
