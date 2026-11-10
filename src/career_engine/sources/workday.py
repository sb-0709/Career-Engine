"""Workday adapter.

Workday hosts a separate tenant per employer, so there is no single API - the
endpoint is derived from three values that together identify the career site:

    https://<tenant>.wd<N>.myworkdayjobs.com/wday/cxs/<tenant>/<site>/jobs

Those are given in `companies.yaml` as one colon-separated slug,
``tenant:wdN:site`` (for example ``nvidia:wd5:NVIDIAExternalCareerSite``). Find
them by opening the company's career page and reading the URL.

Two things make Workday more expensive than Greenhouse or Lever:

* the search endpoint caps `limit` at 20, so a large employer needs dozens of
  paged requests;
* the listing carries no job description, so the full text needs a second
  request per posting.

Both are handled by filtering on the title - which the listing *does* carry -
before fetching any descriptions. A tenant with 2,000 open reqs typically has a
few dozen that could plausibly match, which turns ~2,000 detail requests into
~40.
"""

from __future__ import annotations

import asyncio
import re
from datetime import date, timedelta

import httpx

from ..config import CompanyTarget
from ..filters import is_engineering_role
from ..models import JobPosting, Source
from .greenhouse import strip_html

LISTING = "https://{tenant}.wd{num}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs"
DETAIL = "https://{tenant}.wd{num}.myworkdayjobs.com/wday/cxs/{tenant}/{site}{path}"

PAGE_SIZE = 20  # Workday rejects anything larger with a 400.
MAX_PAGES = 60
DETAIL_CONCURRENCY = 4
# Workday answers 429 to a burst of requests, so retries back off and a tenant
# that is still refusing is skipped rather than allowed to fail the run.
MAX_RETRIES = 4
BACKOFF_BASE = 1.5

# Titles worth spending a detail request on. Deliberately broader than the
# eligibility gate: this only decides what to download, so a false positive
# costs one request while a false negative loses a role permanently.
CANDIDATE_TITLE = re.compile(
    r"\b(software|engineer|engineering|developer|sde|swe|programmer|"
    r"machine\s+learning|ml\b|ai\b|artificial\s+intelligence|deep\s+learning|llm|"
    r"data\s+(scientist|science|engineer|analyst)|analytics|scientist|research|"
    r"quant\w*|backend|back[- ]end|frontend|front[- ]end|full[- ]?stack|platform|"
    r"infrastructure|systems|cloud|devops|sre\b|reliability|security|"
    r"intern|internship|co-?op|new\s*grad|graduate|university|campus|early\s+career)\b",
    re.I,
)

# "Posted 24 Days Ago", "Posted Yesterday", "Posted Today"
_RELATIVE = re.compile(
    r"posted\s+(?:(\d+)(\+)?\s+(day|month|year)s?\s+ago|(today|yesterday))", re.I
)


async def _request(client: httpx.AsyncClient, method: str, url: str, **kwargs) -> httpx.Response:
    """Issue one request, retrying with exponential backoff on 429 and 5xx."""
    for attempt in range(MAX_RETRIES):
        resp = await client.request(method, url, **kwargs)
        if resp.status_code != 429 and resp.status_code < 500:
            resp.raise_for_status()
            return resp
        if attempt == MAX_RETRIES - 1:
            resp.raise_for_status()
        retry_after = resp.headers.get("Retry-After")
        delay = float(retry_after) if (retry_after or "").isdigit() else BACKOFF_BASE**attempt
        await asyncio.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover


def parse_tenant(slug: str) -> tuple[str, str, str]:
    """Split ``tenant:wdN:site`` into its parts."""
    parts = slug.split(":")
    if len(parts) != 3:
        raise ValueError(
            f"workday slug must be 'tenant:wdN:site', got {slug!r} "
            "(e.g. nvidia:wd5:NVIDIAExternalCareerSite)"
        )
    tenant, wd, site = parts
    num = wd.lower().removeprefix("wd")
    if not num.isdigit():
        raise ValueError(f"workday slug middle part must look like 'wd5', got {wd!r}")
    return tenant, num, site


def parse_posted_on(text: str, today: date | None = None) -> date | None:
    """Turn Workday's relative "Posted 24 Days Ago" into a date.

    Only the listing carries this; the detail response has an exact `startDate`
    which is preferred when available.
    """
    match = _RELATIVE.search(text or "")
    if not match:
        return None
    today = today or date.today()
    if match.group(4):
        return today if match.group(4).lower() == "today" else today - timedelta(days=1)
    amount, unit = int(match.group(1)), match.group(3).lower()
    days = {"day": 1, "month": 30, "year": 365}[unit] * amount
    # Workday caps the label at "30+ Days Ago" however old the req is. Read as
    # exactly 30, every old req would sit on the edge of a 30-day cutoff and
    # never fall past it, so "+" is taken to mean strictly older.
    if match.group(2):
        days += 1
    return today - timedelta(days=days)


class WorkdaySource:
    def __init__(self, max_pages: int = MAX_PAGES) -> None:
        self.max_pages = max_pages

    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
        tenant, num, site = parse_tenant(target.slug)
        listing_url = LISTING.format(tenant=tenant, num=num, site=site)

        candidates: list[dict] = []
        for page in range(self.max_pages):
            resp = await _request(
                client,
                "POST",
                listing_url,
                json={
                    "appliedFacets": {},
                    "limit": PAGE_SIZE,
                    "offset": page * PAGE_SIZE,
                    "searchText": "",
                },
                headers={"Content-Type": "application/json"},
            )
            body = resp.json()
            batch = body.get("jobPostings") or []
            if not batch:
                break
            for job in batch:
                title = job.get("title") or ""
                path = job.get("externalPath") or ""
                if not path or not title:
                    continue
                if CANDIDATE_TITLE.search(title) and is_engineering_role(title):
                    candidates.append(job)
            if len(batch) < PAGE_SIZE:
                break

        sem = asyncio.Semaphore(DETAIL_CONCURRENCY)

        async def detail(job: dict) -> JobPosting | None:
            async with sem:
                try:
                    resp = await _request(
                        client,
                        "GET",
                        DETAIL.format(tenant=tenant, num=num, site=site, path=job["externalPath"]),
                    )
                    info = resp.json().get("jobPostingInfo") or {}
                except (httpx.HTTPError, ValueError):
                    # One unavailable req must not lose the rest of the tenant.
                    return None
            url = info.get("externalUrl")
            if not url:
                return None
            posted = None
            raw = info.get("startDate")
            if raw:
                try:
                    posted = date.fromisoformat(raw[:10])
                except ValueError:
                    posted = None
            posted = posted or parse_posted_on(info.get("postedOn") or job.get("postedOn", ""))
            return JobPosting(
                company=target.name,
                title=info.get("title") or job.get("title", ""),
                location=info.get("location") or job.get("locationsText", ""),
                description=strip_html(info.get("jobDescription", "")),
                apply_url=url,
                source=Source.WORKDAY,
                source_job_id=str(info.get("jobReqId") or info.get("jobPostingId") or ""),
                posted_at=posted,
            )

        results = await asyncio.gather(*(detail(j) for j in candidates))
        return [r for r in results if r is not None]
