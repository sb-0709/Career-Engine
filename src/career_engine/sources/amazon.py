"""Amazon jobs adapter.

Amazon does not use a third-party board. It runs its own search at
``amazon.jobs``, which backs the site with a public JSON endpoint:

    https://www.amazon.jobs/en/search.json?base_query=...&offset=...

Two properties make it unusually good to work with, and shape this adapter:

* the response carries the **full description** plus `basic_qualifications` and
  `preferred_qualifications` inline, so no per-job detail request is needed -
  unlike Workday, one page yields 100 complete postings;
* those two qualification fields are exactly what the eligibility gate and the
  skills matcher want, and Amazon separates them cleanly, which most boards do
  not. They are appended to the description so "required vs preferred" survives.

The slug in `companies.yaml` is the **search query**, not a company id, because
that is the only lever the endpoint offers: Amazon posts tens of thousands of
warehouse and operations roles, and fetching all of them to discard 95% would
be slow and rude. `slug: "software development engineer"` keeps it to the reqs
worth gating.
"""

from __future__ import annotations

import asyncio
import re
from datetime import date, datetime

import httpx

from ..config import CompanyTarget
from ..models import JobPosting, Source
from .greenhouse import strip_html

API = "https://www.amazon.jobs/en/search.json"
BASE = "https://www.amazon.jobs"
PAGE_SIZE = 100  # The endpoint's maximum; larger values are silently clamped.
MAX_PAGES = 10
# Amazon throttles a fast loop, and this is one employer out of ninety.
PAGE_PAUSE = 0.4

# Amazon's own category for warehouse, delivery and physical operations work.
# It is by far the largest source of postings and none of it is relevant.
EXCLUDED_CATEGORIES = {
    "fulfillment & operations management",
    "operations, it, & support engineering",
    "human resources",
    "sales, advertising, & account management",
    "customer service",
    "facilities, maintenance, & real estate",
    "supply chain/transportation management",
}


def parse_posted(raw: str) -> date | None:
    """Amazon writes dates as ``August  7, 2026`` - note the double space."""
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw).strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def build_description(job: dict) -> str:
    """Join the three text fields, keeping the required/preferred split.

    The gate reads "basic qualifications" for years-of-experience and degree
    rules, and the scorer weights required skills above preferred ones - so
    flattening these into one blob would lose real signal.
    """
    parts = [strip_html(job.get("description") or "")]
    basic = strip_html(job.get("basic_qualifications") or "")
    preferred = strip_html(job.get("preferred_qualifications") or "")
    if basic:
        parts.append(f"Basic Qualifications\n{basic}")
    if preferred:
        parts.append(f"Preferred Qualifications\n{preferred}")
    return "\n\n".join(part for part in parts if part).strip()


class AmazonSource:
    def __init__(self, max_pages: int = MAX_PAGES, pause: float = PAGE_PAUSE) -> None:
        self.max_pages = max_pages
        self.pause = pause

    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
        out: list[JobPosting] = []
        seen: set[str] = set()
        for page in range(self.max_pages):
            resp = await client.get(
                API,
                params={
                    "base_query": target.slug,
                    "result_limit": PAGE_SIZE,
                    "offset": page * PAGE_SIZE,
                    "sort": "recent",
                },
            )
            resp.raise_for_status()
            jobs = resp.json().get("jobs") or []
            if not jobs:
                break
            for job in jobs:
                posting = self._posting(target, job)
                if posting and posting.source_job_id not in seen:
                    seen.add(posting.source_job_id)
                    out.append(posting)
            if len(jobs) < PAGE_SIZE:
                break
            if self.pause:
                await asyncio.sleep(self.pause)
        return out

    def _posting(self, target: CompanyTarget, job: dict) -> JobPosting | None:
        path = job.get("job_path") or ""
        job_id = str(job.get("id_icims") or job.get("id") or "")
        title = job.get("title") or ""
        if not path or not job_id or not title:
            return None
        category = (job.get("job_category") or "").strip().lower()
        if category in EXCLUDED_CATEGORIES:
            return None
        return JobPosting(
            # `company_name` is the legal entity - "Amazon Japan G.K.",
            # "Amazon Web Services EMEA" - which would fragment one employer
            # into dozens in the tracker. The configured name is used instead.
            company=target.name,
            title=title,
            location=job.get("normalized_location") or job.get("location") or "",
            description=build_description(job),
            apply_url=f"{BASE}{path}",
            source=Source.AMAZON,
            source_job_id=job_id,
            posted_at=parse_posted(job.get("posted_date") or ""),
            department=job.get("job_family") or job.get("job_category") or "",
        )
