"""The local web app.

Driven through FastAPI's test client against a real temporary database, with
the LLM stubbed - so these exercise the routing, the filtering and the
persistence, and never the network.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from career_engine import db, store, tracker, web, writer
from career_engine.config import Profile, Settings
from career_engine.models import Eligibility, JobPosting, Region, Source, Track, Verdict
from career_engine.scoring import Score

RESUME = """SANSKRITI BANSAL
TECHNICAL SKILLS
Languages: Python, SQL
WORK EXPERIENCE
Cut incident investigation time by 90% across 6 systems
"""


def make_job(company: str, title: str, **kwargs) -> JobPosting:
    return JobPosting(
        company=company,
        title=title,
        location=kwargs.get("location", "New York, NY"),
        description=kwargs.get("description", "Requirements: Python, Kubernetes."),
        apply_url=kwargs.get("url", f"https://boards.example.com/{company}/{title}"),
        source=Source.GREENHOUSE,
        posted_at=date(2026, 7, 1),
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    """A populated database, a resume on disk, and a client over both."""
    resume_path = tmp_path / "resume.txt"
    resume_path.write_text(RESUME)
    db_path = tmp_path / "career.db"
    db.init(db_path)

    jobs = [
        make_job("Cohere", "Software Engineer, New Grad"),
        make_job("Jane Street", "Quant Trader", location="London, UK"),
        make_job("Sarvam AI", "ML Engineer", location="Bengaluru, India"),
    ]
    with db.connect(db_path) as conn:
        db.upsert_jobs(conn, jobs)
        for job, region, track, total in zip(
            jobs,
            [Region.US, Region.TIER2, Region.HOME],
            [Track.SWE, Track.QUANT, Track.ML],
            [90, 70, 50],
            strict=True,
        ):
            db.save_eligibility(
                conn,
                job.job_id,
                Eligibility(verdict=Verdict.ELIGIBLE, tracks=[track], region=region),
            )
            db.save_score(
                conn,
                Score(
                    job_id=job.job_id,
                    total=total,
                    variant="swe",
                    coverage=0.5,
                    signal=8,
                    matched=["python"],
                    missing=["kubernetes", "go"],
                ),
            )

    settings = Settings(
        profile=Profile(graduation=date(2026, 12, 15), resumes={"swe": resume_path}),
        db_path=db_path,
        artifacts=tmp_path / "artifacts",
    )
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls, *a, **k: settings))
    return settings, jobs, TestClient(web.create_app())


def test_the_list_is_ranked_best_first(env):
    _, jobs, client = env
    body = client.get("/").text
    assert body.index("Cohere") < body.index("Jane Street") < body.index("Sarvam AI")


def test_filtering_by_region(env):
    _, _, client = env
    body = client.get("/?region=tier2").text
    assert "Jane Street" in body and "Cohere" not in body


def test_filtering_by_track(env):
    _, _, client = env
    body = client.get("/?track=ml").text
    assert "Sarvam AI" in body and "Cohere" not in body


def test_searching_by_company(env):
    _, _, client = env
    assert "Cohere" in client.get("/?q=cohere").text
    assert "Jane Street" not in client.get("/?q=cohere").text


def test_a_job_page_shows_its_gaps(env):
    _, jobs, client = env
    body = client.get(f"/job/{jobs[0].job_id}").text
    assert "kubernetes" in body
    assert "Cover letter" in body and "Recruiter email" in body


def test_an_unknown_job_is_a_404(env):
    _, _, client = env
    assert client.get("/job/nope").status_code == 404


def stub_model(monkeypatch, payload: dict) -> None:
    """Answer as the model would, leaving the real generation path intact.

    Stubbing `cover_letter` instead would skip the verification step, which is
    the only part worth testing here.
    """
    monkeypatch.setattr(web, "build_provider", lambda config: object())
    monkeypatch.setattr(writer, "complete_json", lambda provider, system, prompt: payload)


def test_generating_a_draft_stores_and_shows_it(env, monkeypatch):
    settings, jobs, client = env
    stub_model(
        monkeypatch,
        {"subject": "Application", "body": "I cut investigation time by 90%."},
    )
    response = client.post(f"/job/{jobs[0].job_id}/generate", data={"kind": "cover"})
    assert response.status_code == 200  # followed the redirect
    assert "I cut investigation time by 90%." in response.text
    assert "every claim is backed by your resume" in response.text

    with db.connect(settings.db_path) as conn:
        assert store.get(conn, jobs[0].job_id, "cover") is not None


def test_a_flagged_draft_is_shown_with_its_warning(env, monkeypatch):
    _, jobs, client = env
    stub_model(
        monkeypatch,
        {"subject": "s", "body": "I scaled the platform to 900 nodes with Kubernetes."},
    )
    body = client.post(f"/job/{jobs[0].job_id}/generate", data={"kind": "cover"}).text
    assert "Unverified claims" in body
    assert "900" in body and "kubernetes" in body


def test_a_provider_error_is_shown_not_crashed(env, monkeypatch):
    from career_engine.llm import LLMError

    _, jobs, client = env

    def boom(*a, **k):
        raise LLMError("rate limited by the provider")

    monkeypatch.setattr(web, "build_provider", lambda config: object())
    monkeypatch.setattr(writer, "complete_json", boom)
    body = client.post(f"/job/{jobs[0].job_id}/generate", data={"kind": "cover"}).text
    assert "rate limited" in body


def test_a_stored_draft_is_reused_rather_than_regenerated(env):
    """Drafts cost quota, so revisiting a page must not spend it again."""
    settings, jobs, client = env
    with db.connect(settings.db_path) as conn:
        store.save(
            conn,
            store.Generation(
                job_id=jobs[0].job_id, kind="cover", subject="Stored", body="From the database."
            ),
        )
    body = client.get(f"/job/{jobs[0].job_id}").text
    assert "From the database." in body
    assert "Regenerate cover letter" in body


def test_saving_a_status_persists_it(env):
    settings, jobs, client = env
    client.post(
        f"/job/{jobs[0].job_id}/status",
        data={"status": "applied", "notes": "referred by Priya"},
    )
    with db.connect(settings.db_path) as conn:
        stored = tracker.load(conn)[jobs[0].job_id]
    assert stored.status == "applied"
    assert stored.notes == "referred by Priya"
    assert stored.applied_on == date.today()


def test_the_browser_cannot_walk_a_status_backwards(env):
    """The same rule the sheet sync enforces - an accidental click is not history."""
    settings, jobs, client = env
    client.post(f"/job/{jobs[0].job_id}/status", data={"status": "interview"})
    client.post(f"/job/{jobs[0].job_id}/status", data={"status": "to apply"})
    with db.connect(settings.db_path) as conn:
        assert tracker.load(conn)[jobs[0].job_id].status == "interview"


def test_a_drafted_job_is_marked_in_the_list(env):
    settings, jobs, client = env
    with db.connect(settings.db_path) as conn:
        store.save(conn, store.Generation(job_id=jobs[0].job_id, kind="cover", body="x"))
    assert "drafted" in client.get("/").text


def test_tailoring_is_rendered_from_its_stored_payload(env):
    settings, jobs, client = env
    advice = writer.Tailoring(
        job_id=jobs[0].job_id,
        variant="swe",
        summary="Strong fit on the data side.",
        emphasise=["the Medidata incident work"],
        bullets=[
            writer.BulletEdit(
                original="Cut incident investigation time by 90%",
                rewritten="Cut investigation time 90% by building the pipeline",
                reason="leads with the outcome",
            )
        ],
        honest_gaps=["no Kubernetes in production"],
    )
    with db.connect(settings.db_path) as conn:
        store.save(
            conn,
            store.Generation(job_id=jobs[0].job_id, kind="tailor", payload=advice.model_dump()),
        )
    body = client.get(f"/job/{jobs[0].job_id}").text
    assert "Strong fit on the data side." in body
    assert "leads with the outcome" in body
    assert "no Kubernetes in production" in body


def test_generations_survive_a_reinit(env):
    """`ce ingest` must never destroy something an API call was paid for."""
    settings, jobs, client = env
    with db.connect(settings.db_path) as conn:
        store.save(conn, store.Generation(job_id=jobs[0].job_id, kind="cover", body="kept"))
    db.init(settings.db_path)
    with db.connect(settings.db_path) as conn:
        assert store.get(conn, jobs[0].job_id, "cover").body == "kept"


def test_stored_payloads_round_trip():
    generation = store.Generation(
        job_id="x", kind="tailor", payload={"summary": "s"}, flagged=True,
        created_at=datetime(2026, 7, 31, 12, 0),
    )
    assert json.loads(generation.model_dump_json())["flagged"] is True


def test_the_web_app_refreshes_from_sheets_on_startup(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "career.db"
    db.init(db_path)
    settings = Settings(
        profile=Profile(),
        sheets={"spreadsheet": "sheet-id", "limit": 300},
        db_path=db_path,
        artifacts=tmp_path / "artifacts",
    )
    calls: list[object] = []

    def fake_pull(config):
        calls.append(config)
        return type("SyncReport", (), {"pulled": 0, "pushed": 0, "withheld": 0, "conflicts": []})()

    monkeypatch.setattr(Settings, "load", classmethod(lambda cls, *a, **k: settings))
    monkeypatch.setattr(web.sheets_mod, "pull", fake_pull)

    with TestClient(web.create_app(refresh_interval_seconds=0)):
        pass

    assert calls == [settings]
