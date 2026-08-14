"""A local web app over the same engine the CLI drives.

Runs on localhost only. There is no authentication and none is wanted: it reads
your resume and your application history, so it must never be exposed. The
server binds 127.0.0.1 and refuses anything else unless you deliberately
override it.

The routes are thin. Everything of substance - scoring, verification, artifact
generation - lives in the modules the CLI already uses, so the browser cannot
take a shortcut past the truth checks.
"""

from __future__ import annotations

import logging
import json
import sqlite3
import threading
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from . import daily, db, sheets as sheets_mod, store, tracker, writer
from .config import DEFAULT_COMPANIES, DEFAULT_CONFIG, Settings
from .llm import LLMError
from .llm import build as build_provider
from .models import Region, Track
from .resume import load_resumes
from .tracker import STATUSES, Application

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def _job_view(row: sqlite3.Row, known: set[str]) -> dict[str, Any]:
    """One row flattened for a template, with the two kinds of gap separated."""
    missing = json.loads(row["missing"] or "[]") if "missing" in row.keys() else []
    coverage = row["coverage"]
    return {
        "job_id": row["job_id"],
        "company": row["company"],
        "title": row["title"],
        "location": row["location"] or "",
        "region": Region(row["region"]).value,
        "tracks": json.loads(row["tracks"]),
        "posted": row["posted_at"] or "",
        "apply_url": row["apply_url"],
        "score": row["total"] or 0,
        "variant": row["variant"] or "",
        "coverage": round((coverage or 0) * 100),
        # Below this many stated requirements the percentage is a guess, and
        # the template says so rather than showing a confident number.
        "thin": (row["signal"] or 0) < 6,
        "reword": [s for s in missing if s in known],
        "missing": [s for s in missing if s not in known],
    }


def create_app(
    config_path=DEFAULT_CONFIG,
    companies_path=DEFAULT_COMPANIES,
    refresh_interval_seconds: int = 300,
) -> FastAPI:
    settings = Settings.load(config_path, companies_path)
    # An existing database predates the generations table; init is additive and
    # applies the migrations rather than making the first page load a 500.
    db.init(settings.db_path)
    app = FastAPI(title="Career Engine")
    logger = logging.getLogger(__name__)
    refresh_stop = threading.Event()
    refresh_thread: threading.Thread | None = None

    def refresh_from_sheets() -> None:
        if not settings.sheets.spreadsheet:
            return
        sheets_mod.pull(settings)

    def refresh_loop() -> None:
        while not refresh_stop.wait(refresh_interval_seconds):
            try:
                refresh_from_sheets()
            except Exception:
                logger.exception("automatic Sheets refresh failed")

    @app.on_event("startup")
    def _refresh_on_startup() -> None:
        if not settings.sheets.spreadsheet:
            return
        try:
            refresh_from_sheets()
        except Exception:
            logger.exception("initial Sheets refresh failed")
        if refresh_interval_seconds > 0:
            nonlocal refresh_thread
            refresh_thread = threading.Thread(
                target=refresh_loop,
                name="career-engine-sheet-refresh",
                daemon=True,
            )
            refresh_thread.start()

    @app.on_event("shutdown")
    def _stop_refresh() -> None:
        refresh_stop.set()
        if refresh_thread and refresh_thread.is_alive():
            refresh_thread.join(timeout=2)

    def conn() -> sqlite3.Connection:
        connection = sqlite3.connect(settings.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request,
        track: str = "",
        region: str = "",
        status: str = "",
        q: str = "",
        limit: int = 100,
    ) -> Any:
        known = set(settings.profile.known_skills)
        connection = conn()
        try:
            rows = db.eligible_jobs(
                connection, Track(track) if track else None
            )
            apps = tracker.load(connection)
            drafted = store.jobs_with_drafts(connection)
        finally:
            connection.close()

        jobs = [_job_view(row, known) for row in rows]
        if region:
            jobs = [j for j in jobs if j["region"] == region]
        if q:
            needle = q.lower()
            jobs = [
                j for j in jobs if needle in j["company"].lower() or needle in j["title"].lower()
            ]
        for job in jobs:
            app_row = apps.get(job["job_id"])
            job["status"] = app_row.status if app_row else ""
            job["drafted"] = job["job_id"] in drafted
        if status:
            jobs = [j for j in jobs if j["status"] == status]

        return TEMPLATES.TemplateResponse(
            request,
            "index.html",
            {
                "jobs": jobs[:limit],
                "total": len(jobs),
                "tracks": [t.value for t in Track],
                "regions": [r.value for r in Region],
                "statuses": [s for s in STATUSES if s],
                "filters": {"track": track, "region": region, "status": status, "q": q},
            },
        )

    @app.get("/digest", response_class=HTMLResponse)
    def digest(request: Request) -> Any:
        """What the last scheduled run changed."""
        latest = daily.load_latest(settings)
        return TEMPLATES.TemplateResponse(
            request,
            "digest.html",
            {"digest": latest, "markdown": daily.render(latest) if latest else ""},
        )

    @app.get("/job/{job_id}", response_class=HTMLResponse)
    def detail(request: Request, job_id: str) -> Any:
        known = set(settings.profile.known_skills)
        connection = conn()
        try:
            row = connection.execute(
                """SELECT j.*, e.tracks, e.region,
                          s.total, s.variant, s.coverage, s.signal, s.missing
                   FROM jobs j
                   JOIN eligibility e ON e.job_id = j.job_id
                   LEFT JOIN scores s ON s.job_id = j.job_id
                   WHERE j.job_id = ?""",
                (job_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "no such job")
            drafts = store.for_job(connection, job_id)
            application = tracker.load(connection).get(job_id) or Application(job_id=job_id)
        finally:
            connection.close()

        return TEMPLATES.TemplateResponse(
            request,
            "job.html",
            {
                "job": _job_view(row, known),
                "description": row["description"] or "",
                "drafts": drafts,
                "tailoring": drafts["tailor"].payload if "tailor" in drafts else None,
                "application": application,
                "statuses": STATUSES,
                "model": f"{settings.llm.provider}",
            },
        )

    @app.post("/job/{job_id}/generate")
    def generate(
        job_id: str,
        kind: str = Form(...),
        contact: str = Form(""),
        relationship: str = Form("a former colleague"),
        variant: str = Form(""),
    ) -> Any:
        connection = conn()
        try:
            job, score = writer.load_job(connection, job_id)
            resumes = load_resumes(settings.profile.resumes)
            if not resumes:
                raise HTTPException(400, "no resumes configured - set profile.resumes")
            name = variant or (score.variant if score else "") or next(iter(resumes))
            provider = build_provider(settings.llm)
            try:
                writer.generate(
                    connection,
                    settings,
                    provider,
                    job,
                    resumes[name],
                    score,
                    kind,
                    contact=contact,
                    relationship=relationship,
                )
            except (LLMError, LookupError, ValueError) as exc:
                # Shown on the job page rather than as a stack trace: a quota
                # limit or a missing key is a normal thing to hit.
                return RedirectResponse(
                    f"/job/{job_id}?error={str(exc)[:300]}", status_code=303
                )
        finally:
            connection.close()
        return RedirectResponse(f"/job/{job_id}#{kind}", status_code=303)

    @app.post("/job/{job_id}/status")
    def set_status(
        job_id: str,
        status: str = Form(""),
        notes: str = Form(""),
        contact: str = Form(""),
        deadline: str = Form(""),
        follow_up: str = Form(""),
    ) -> Any:
        connection = conn()
        try:
            stored = tracker.load(connection).get(job_id)
            edited = Application(
                job_id=job_id,
                status=status.lower(),
                notes=notes,
                contact=contact,
                deadline=tracker._as_date(deadline),
                follow_up_on=tracker._as_date(follow_up),
                applied_on=date.today() if status.lower() == "applied" else None,
            )
            # The same merge the sheet sync uses, so the browser cannot walk a
            # status backwards either.
            outcome = tracker.merge(stored, edited)
            tracker.save(connection, outcome.result)
            connection.commit()
        finally:
            connection.close()
        return RedirectResponse(f"/job/{job_id}", status_code=303)

    return app


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    refresh_interval_seconds: int = 300,
    **kwargs,
) -> None:
    import uvicorn

    uvicorn.run(
        create_app(refresh_interval_seconds=refresh_interval_seconds, **kwargs),
        host=host,
        port=port,
    )
