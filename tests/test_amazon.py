"""Amazon adapter tests, against captured shapes of the real search.json."""

from __future__ import annotations

from datetime import date

import httpx
import pytest

from career_engine.config import CompanyTarget
from career_engine.models import Source
from career_engine.sources.amazon import AmazonSource, build_description, parse_posted


def job(**over) -> dict:
    base = {
        "id_icims": "10495479",
        "id": "4fcf36e1",
        "title": "Software Development Engineer I",
        "job_path": "/en/jobs/10495479/software-development-engineer",
        "normalized_location": "Seattle, Washington, USA",
        "location": "US, WA, Seattle",
        "posted_date": "August  7, 2026",
        "company_name": "Amazon.com Services LLC",
        "job_category": "Software Development",
        "job_family": "Software Development",
        "description": "<p>Build things.</p>",
        "basic_qualifications": "- Bachelor's degree<br/>- Java",
        "preferred_qualifications": "- AWS experience",
    }
    base.update(over)
    return base


def transport(pages: list[list[dict]]):
    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params.get("offset", 0))
        limit = int(request.url.params.get("result_limit", 100))
        index = offset // limit
        batch = pages[index] if index < len(pages) else []
        return httpx.Response(200, json={"hits": sum(len(p) for p in pages), "jobs": batch})

    return httpx.MockTransport(handler)


async def fetch(pages: list[list[dict]], **kwargs):
    target = CompanyTarget(name="Amazon", source=Source.AMAZON, slug="sde", priority=1)
    async with httpx.AsyncClient(transport=transport(pages)) as client:
        return await AmazonSource(pause=0, **kwargs).fetch(client, target)


def test_the_double_spaced_date_amazon_actually_sends_parses():
    assert parse_posted("August  7, 2026") == date(2026, 8, 7)
    assert parse_posted("Aug 7, 2026") == date(2026, 8, 7)
    assert parse_posted("") is None
    assert parse_posted("whenever") is None


def test_required_and_preferred_stay_separable():
    """Flattening these would cost the scorer its required/preferred weighting."""
    text = build_description(job())
    assert "Build things." in text
    assert "Basic Qualifications" in text
    assert "Java" in text
    assert "Preferred Qualifications" in text
    assert text.index("Basic Qualifications") < text.index("Preferred Qualifications")


def test_a_posting_with_no_qualifications_still_yields_its_description():
    text = build_description(job(basic_qualifications="", preferred_qualifications=""))
    assert text == "Build things."
    assert "Qualifications" not in text


@pytest.mark.asyncio
async def test_a_posting_is_mapped_completely():
    [posting] = await fetch([[job()]])
    assert posting.title == "Software Development Engineer I"
    assert posting.location == "Seattle, Washington, USA"
    # `www.` is stripped by the model's URL canonicalisation, which is what
    # makes the job id stable across sources.
    assert posting.apply_url == "https://amazon.jobs/en/jobs/10495479/software-development-engineer"
    assert posting.source is Source.AMAZON
    assert posting.source_job_id == "10495479"
    assert posting.posted_at == date(2026, 8, 7)


@pytest.mark.asyncio
async def test_the_legal_entity_does_not_fragment_the_employer():
    """`company_name` is "Amazon Japan G.K." and would split one employer."""
    [posting] = await fetch([[job(company_name="Amazon Japan G.K.")]])
    assert posting.company == "Amazon"


@pytest.mark.asyncio
async def test_warehouse_and_operations_reqs_are_dropped():
    postings = await fetch(
        [
            [
                job(job_category="Fulfillment & Operations Management"),
                job(id_icims="2", job_path="/en/jobs/2/x", job_category="Software Development"),
            ]
        ]
    )
    assert [p.source_job_id for p in postings] == ["2"]


@pytest.mark.asyncio
async def test_a_posting_missing_its_path_is_skipped_not_crashed_on():
    assert await fetch([[job(job_path="")]]) == []


@pytest.mark.asyncio
async def test_paging_stops_on_a_short_page():
    full = [job(id_icims=str(i), job_path=f"/en/jobs/{i}/x") for i in range(100)]
    postings = await fetch([full, [job(id_icims="900", job_path="/en/jobs/900/x")]])
    assert len(postings) == 101


@pytest.mark.asyncio
async def test_the_same_job_on_two_pages_is_returned_once():
    postings = await fetch([[job(), job()]])
    assert len(postings) == 1


@pytest.mark.asyncio
async def test_paging_is_capped():
    pages = [
        [job(id_icims=f"{p}-{i}", job_path=f"/en/jobs/{p}-{i}/x") for i in range(100)]
        for p in range(5)
    ]
    assert len(await fetch(pages, max_pages=2)) == 200
