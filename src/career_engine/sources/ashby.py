"""Ashby job board adapter.

Ashby is where most recent AI labs and fast-growing startups post. Its public
board endpoint returns plain-text descriptions and a structured address, which
gives a more reliable location than the free-text `location` field alone.
"""

from __future__ import annotations

from datetime import datetime

import httpx

from ..config import CompanyTarget
from ..models import JobPosting, Source

API = "https://api.ashbyhq.com/posting-api/job-board/{slug}"


def _location(job: dict) -> str:
    """Prefer the structured postal address; fall back to the display string."""
    address = ((job.get("address") or {}).get("postalAddress")) or {}
    parts = [
        address.get("addressLocality"),
        address.get("addressRegion"),
        address.get("addressCountry"),
    ]
    structured = ", ".join(p for p in parts if p)
    display = job.get("location") or ""
    if structured and display and structured.lower() not in display.lower():
        return f"{display} ({structured})"
    return structured or display


class AshbySource:
    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
        resp = await client.get(API.format(slug=target.slug))
        resp.raise_for_status()
        out: list[JobPosting] = []
        for job in resp.json().get("jobs", []):
            if job.get("isListed") is False:
                continue
            url = job.get("jobUrl") or job.get("applyUrl")
            if not url:
                continue
            posted = None
            if job.get("publishedAt"):
                try:
                    posted = datetime.fromisoformat(
                        job["publishedAt"].replace("Z", "+00:00")
                    ).date()
                except ValueError:
                    posted = None
            out.append(
                JobPosting(
                    company=target.name,
                    title=job.get("title", ""),
                    location=_location(job),
                    description=job.get("descriptionPlain", ""),
                    apply_url=url,
                    source=Source.ASHBY,
                    source_job_id=str(job.get("id", "")),
                    posted_at=posted,
                    department=job.get("team") or job.get("department") or "",
                )
            )
        return out
