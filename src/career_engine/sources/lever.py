"""Lever job board adapter.

Lever returns the full posting list for an org in a single JSON document,
including a plain-text rendering of the description (`descriptionPlain`), which
saves the HTML strip that Greenhouse needs.
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..config import CompanyTarget
from ..models import JobPosting, Source

API = "https://api.lever.co/v0/postings/{slug}"


class LeverSource:
    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
        resp = await client.get(API.format(slug=target.slug), params={"mode": "json"})
        resp.raise_for_status()
        payload = resp.json()
        # Lever answers 200 with {"ok": false} for an unknown org.
        if isinstance(payload, dict):
            raise ValueError(payload.get("error", "unexpected Lever response"))

        out: list[JobPosting] = []
        for job in payload:
            url = job.get("hostedUrl") or job.get("applyUrl")
            if not url:
                continue
            posted = None
            if job.get("createdAt"):
                posted = datetime.fromtimestamp(job["createdAt"] / 1000, tz=timezone.utc).date()
            cats = job.get("categories") or {}
            body = "\n\n".join(
                part
                for part in (
                    job.get("descriptionPlain", ""),
                    "\n".join(
                        s.get("text", "") + "\n" + s.get("content", "")
                        for s in (job.get("lists") or [])
                    ),
                    job.get("additionalPlain", ""),
                )
                if part
            )
            out.append(
                JobPosting(
                    company=target.name,
                    title=job.get("text", ""),
                    location=cats.get("location", "") or "",
                    description=body,
                    apply_url=url,
                    source=Source.LEVER,
                    source_job_id=str(job.get("id", "")),
                    posted_at=posted,
                    department=cats.get("team", "") or cats.get("department", "") or "",
                )
            )
        return out
