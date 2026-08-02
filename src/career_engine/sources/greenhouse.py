"""Greenhouse job board adapter.

Greenhouse exposes every company's open reqs at a public, unauthenticated
endpoint, and `content=true` returns the full HTML job description in the same
response - so one request per company yields everything the analyser needs.
"""

from __future__ import annotations

import html
import re
from datetime import datetime

import httpx

from ..config import CompanyTarget
from ..models import JobPosting, Source

API = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t\r\f\v]+")
_BLANKS = re.compile(r"\n{3,}")


def strip_html(raw: str) -> str:
    """Job descriptions arrive as escaped HTML; the analyser wants plain text."""
    text = html.unescape(raw or "")
    text = re.sub(r"<(br|/p|/div|/li|/h[1-6])\s*/?>", "\n", text, flags=re.I)
    text = _TAG.sub("", text)
    text = html.unescape(text)
    return _BLANKS.sub("\n\n", _WS.sub(" ", text)).strip()


class GreenhouseSource:
    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
        resp = await client.get(API.format(slug=target.slug), params={"content": "true"})
        resp.raise_for_status()
        out: list[JobPosting] = []
        for job in resp.json().get("jobs", []):
            url = job.get("absolute_url")
            if not url:
                continue
            posted = None
            raw_date = job.get("first_published") or job.get("updated_at")
            if raw_date:
                try:
                    posted = datetime.fromisoformat(raw_date.replace("Z", "+00:00")).date()
                except ValueError:
                    posted = None
            departments = job.get("departments") or []
            out.append(
                JobPosting(
                    company=target.name,
                    title=job.get("title", ""),
                    location=(job.get("location") or {}).get("name", ""),
                    description=strip_html(job.get("content", "")),
                    apply_url=url,
                    source=Source.GREENHOUSE,
                    source_job_id=str(job.get("id", "")),
                    posted_at=posted,
                    department=departments[0].get("name", "") if departments else "",
                )
            )
        return out
