"""Fetch the real job description for postings that arrived without one.

The community lists are the fastest source there is, but their JSON carries only
a title, a link and a few flags - no description. That makes them unrankable:
the scorer has nothing to compare the resume against, and a posting that states
nothing cannot be told apart from one that fits perfectly.

Their links, though, point straight at real ATS boards. So the fix is to follow
the link and read the description from the same public endpoints the board
adapters already use. Roughly two thirds of the community entries resolve this
way; the rest (Tesla, Amazon, TikTok and other bespoke portals) keep an empty
description and stay flagged as thin rather than being guessed at.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime
from urllib.parse import urlsplit

import httpx

from . import db
from .config import Settings
from .sources.base import make_client
from .sources.greenhouse import strip_html

log = logging.getLogger(__name__)

CONCURRENCY = 6

_GREENHOUSE = re.compile(r"(?:job-boards|boards)\.greenhouse\.io/([^/]+)/jobs/(\d+)")
_LEVER = re.compile(r"jobs\.lever\.co/([^/]+)/([0-9a-f-]{16,})")
_ASHBY = re.compile(r"jobs\.ashbyhq\.com/([^/]+)/([0-9a-f-]{16,})")
_SMARTRECRUITERS = re.compile(r"jobs\.smartrecruiters\.com/([^/]+)/(\d+)")
_WORKDAY = re.compile(r"https://([^.]+)\.wd(\d+)\.myworkdayjobs\.com/([^/]+)(/job/.+)$")


async def _text(client: httpx.AsyncClient, url: str, **kwargs) -> dict:
    resp = await client.get(url, **kwargs)
    resp.raise_for_status()
    return resp.json()


async def _greenhouse(client: httpx.AsyncClient, board: str, job_id: str) -> str:
    data = await _text(
        client, f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}"
    )
    return strip_html(data.get("content", ""))


async def _lever(client: httpx.AsyncClient, org: str, job_id: str) -> str:
    data = await _text(client, f"https://api.lever.co/v0/postings/{org}/{job_id}")
    lists = "\n".join(
        f"{item.get('text', '')}\n{strip_html(item.get('content', ''))}"
        for item in (data.get("lists") or [])
    )
    return "\n\n".join(
        part
        for part in (data.get("descriptionPlain", ""), lists, data.get("additionalPlain", ""))
        if part
    )


# One request per org serves every posting on that board, so the fetched board
# is cached for the duration of the run.
_ashby_cache: dict[str, dict[str, str]] = {}
_ashby_lock = asyncio.Lock()


async def _ashby(client: httpx.AsyncClient, org: str, job_id: str) -> str:
    async with _ashby_lock:
        if org not in _ashby_cache:
            data = await _text(
                client,
                f"https://api.ashbyhq.com/posting-api/job-board/{org}",
                params={"includeCompensation": "false"},
            )
            _ashby_cache[org] = {
                str(job.get("id")): job.get("descriptionPlain")
                or strip_html(job.get("descriptionHtml", ""))
                for job in data.get("jobs", [])
            }
    return _ashby_cache[org].get(job_id, "")


async def _smartrecruiters(client: httpx.AsyncClient, company: str, job_id: str) -> str:
    data = await _text(
        client, f"https://api.smartrecruiters.com/v1/companies/{company}/postings/{job_id}"
    )
    ad = (data.get("jobAd") or {}).get("sections") or {}
    parts = []
    for key in ("companyDescription", "jobDescription", "qualifications", "additionalInformation"):
        section = ad.get(key) or {}
        title, text = section.get("title", ""), section.get("text", "")
        if text:
            parts.append(f"{title}\n{strip_html(text)}")
    return "\n\n".join(parts)


async def _workday(
    client: httpx.AsyncClient, tenant: str, num: str, site: str, path: str
) -> str:
    data = await _text(
        client,
        f"https://{tenant}.wd{num}.myworkdayjobs.com/wday/cxs/{tenant}/{site}{path}",
        headers={"Accept": "application/json"},
    )
    info = data.get("jobPostingInfo") or {}
    return strip_html(info.get("jobDescription", ""))


async def fetch_description(client: httpx.AsyncClient, url: str) -> str:
    """Description for one posting URL, or "" if its board is not supported."""
    if m := _GREENHOUSE.search(url):
        return await _greenhouse(client, m.group(1), m.group(2))
    if m := _LEVER.search(url):
        return await _lever(client, m.group(1), m.group(2))
    if m := _ASHBY.search(url):
        return await _ashby(client, m.group(1), m.group(2))
    if m := _SMARTRECRUITERS.search(url):
        return await _smartrecruiters(client, m.group(1), m.group(2))
    if m := _WORKDAY.match(url):
        return await _workday(client, m.group(1), m.group(2), m.group(3), m.group(4))
    return ""


def is_supported(url: str) -> bool:
    return any(
        pattern.search(url)
        for pattern in (_GREENHOUSE, _LEVER, _ASHBY, _SMARTRECRUITERS, _WORKDAY)
    )


async def _run(rows: list[tuple[str, str]]) -> dict[str, str]:
    found: dict[str, str] = {}
    sem = asyncio.Semaphore(CONCURRENCY)
    async with make_client() as client:

        async def one(job_id: str, url: str) -> None:
            async with sem:
                try:
                    text = await fetch_description(client, url)
                except Exception as exc:  # noqa: BLE001 - a dead posting must not stop the run
                    log.info("enrich %s failed: %s", urlsplit(url).netloc, exc)
                    return
            if text:
                found[job_id] = text

        await asyncio.gather(*(one(job_id, url) for job_id, url in rows))
    return found


def enrich(settings: Settings, limit: int | None = None) -> tuple[int, int]:
    """Fill in missing descriptions. Returns (attempted, filled).

    Only postings with no description are touched, so this is cheap to re-run:
    a posting enriched yesterday is not fetched again.
    """
    db.init(settings.db_path)
    with db.connect(settings.db_path) as conn:
        candidates = [
            (row["job_id"], row["apply_url"])
            for row in conn.execute(
                # Community-list rows always need this: their "description" is a
                # few synthesised metadata sentences, never the real posting.
                """SELECT j.job_id, j.apply_url FROM jobs j
                   JOIN eligibility e ON e.job_id = j.job_id
                   WHERE e.verdict = 'eligible'
                     AND j.enriched_at IS NULL
                     AND (j.source = 'github_list'
                          OR j.description IS NULL
                          OR length(j.description) < 400)"""
            )
            if is_supported(row["apply_url"])
        ]
    if limit:
        candidates = candidates[:limit]
    if not candidates:
        return 0, 0

    found = asyncio.run(_run(candidates))
    now = datetime.utcnow().isoformat(timespec="seconds")
    with db.connect(settings.db_path) as conn:
        for job_id, text in found.items():
            # Appended, not replaced: a list row's own text carries structured
            # facts the real ad may not state (sponsorship, degrees accepted).
            conn.execute(
                """UPDATE jobs SET enriched_at = ?,
                       description = ? || CASE WHEN COALESCE(description, '') = ''
                                           THEN '' ELSE char(10) || char(10) || description END
                   WHERE job_id = ?""",
                (now, text, job_id),
            )
    return len(candidates), len(found)
