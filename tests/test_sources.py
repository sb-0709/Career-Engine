import httpx
import pytest

from career_engine.config import CompanyTarget
from career_engine.models import Source
from career_engine.sources.greenhouse import GreenhouseSource, strip_html
from career_engine.sources.lever import LeverSource

GREENHOUSE_PAYLOAD = {
    "jobs": [
        {
            "id": 4567,
            "title": "Software Engineer, New Grad",
            "absolute_url": "https://boards.greenhouse.io/acme/jobs/4567?gh_src=abc",
            "location": {"name": "New York, NY"},
            "first_published": "2026-07-01T12:00:00-04:00",
            "departments": [{"name": "Engineering"}],
            "content": (
                "&lt;p&gt;Build &lt;b&gt;things&lt;/b&gt;.&lt;/p&gt;"
                "&lt;li&gt;0-2 years&lt;/li&gt;"
            ),
        }
    ]
}

LEVER_PAYLOAD = [
    {
        "id": "abc-123",
        "text": "Machine Learning Engineer",
        "hostedUrl": "https://jobs.lever.co/acme/abc-123",
        "categories": {"location": "Remote", "team": "ML"},
        "createdAt": 1780000000000,
        "descriptionPlain": "Train models.",
        "lists": [{"text": "Requirements", "content": "2 years experience"}],
        "additionalPlain": "We offer benefits.",
    }
]


def _client(payload, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_strip_html_unescapes_and_flattens():
    out = strip_html("&lt;p&gt;Hello&lt;/p&gt;&lt;li&gt;World&lt;/li&gt;")
    assert "Hello" in out and "World" in out
    assert "<" not in out


@pytest.mark.asyncio
async def test_greenhouse_normalises():
    target = CompanyTarget(name="Acme", source=Source.GREENHOUSE, slug="acme")
    async with _client(GREENHOUSE_PAYLOAD) as client:
        jobs = await GreenhouseSource().fetch(client, target)
    assert len(jobs) == 1
    job = jobs[0]
    assert job.company == "Acme"
    assert job.title == "Software Engineer, New Grad"
    assert job.location == "New York, NY"
    assert job.department == "Engineering"
    assert job.posted_at.isoformat() == "2026-07-01"
    assert "gh_src" not in job.apply_url  # tracking param stripped
    assert "0-2 years" in job.description


@pytest.mark.asyncio
async def test_lever_normalises_and_merges_description_parts():
    target = CompanyTarget(name="Acme", source=Source.LEVER, slug="acme")
    async with _client(LEVER_PAYLOAD) as client:
        jobs = await LeverSource().fetch(client, target)
    job = jobs[0]
    assert job.title == "Machine Learning Engineer"
    assert job.location == "Remote"
    assert "Train models." in job.description
    assert "2 years experience" in job.description
    assert job.source is Source.LEVER


@pytest.mark.asyncio
async def test_lever_unknown_org_raises_rather_than_returning_junk():
    target = CompanyTarget(name="Nope", source=Source.LEVER, slug="nope")
    async with _client({"ok": False, "error": "Document not found"}) as client:
        with pytest.raises(ValueError):
            await LeverSource().fetch(client, target)


ASHBY_PAYLOAD = {
    "jobs": [
        {
            "id": "uuid-1",
            "title": "Software Engineer, New Grad",
            "team": "Engineering",
            "location": "North America",
            "isListed": True,
            "publishedAt": "2026-07-01T22:09:00.990+00:00",
            "jobUrl": "https://jobs.ashbyhq.com/acme/uuid-1",
            "descriptionPlain": "Build things. 0-2 years experience.",
            "address": {
                "postalAddress": {
                    "addressLocality": "San Francisco",
                    "addressRegion": "California",
                    "addressCountry": "USA",
                }
            },
        },
        {"id": "uuid-2", "title": "Hidden", "isListed": False, "jobUrl": "https://x/y"},
    ]
}


@pytest.mark.asyncio
async def test_ashby_normalises_and_skips_unlisted():
    from career_engine.sources.ashby import AshbySource

    target = CompanyTarget(name="Acme", source=Source.ASHBY, slug="acme")
    async with _client(ASHBY_PAYLOAD) as client:
        jobs = await AshbySource().fetch(client, target)
    assert len(jobs) == 1
    job = jobs[0]
    # The vague display location is enriched with the structured address so the
    # location filter has something concrete to match on.
    assert "San Francisco" in job.location and "USA" in job.location
    assert job.department == "Engineering"
    assert job.posted_at.isoformat() == "2026-07-01"
