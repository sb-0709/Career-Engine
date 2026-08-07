"""SpeedyApply adapter tests, against captured shapes of the real markdown."""

from __future__ import annotations

from datetime import date

import httpx
import pytest

from career_engine.config import CompanyTarget
from career_engine.models import Source
from career_engine.sources.speedyapply import SpeedyApplySource, parse_age, parse_row

APPLY = '<a href="{url}"><img src="https://i.imgur.com/x.png" alt="Apply" width="70"/></a>'

WITH_SALARY = (
    '| <a href="https://www.roblox.com"><strong>Roblox</strong></a> '
    "| 2027 Software Engineer - Early Career | San Mateo, CA | $150k/yr | "
    + APPLY.format(url="https://careers.roblox.com/jobs/8072244")
    + " | 3d |"
)
WITHOUT_SALARY = (
    '| <a href="https://appliedintuition.com"><strong>Applied Intuition</strong></a> '
    "| Android Software Engineer | Sunnyvale, CA | "
    + APPLY.format(url="https://jobs.ashbyhq.com/applied/ffd8635d")
    + " | 0d |"
)
CONTINUED = (
    "| ↳ | Backend Engineer - 2027 Start | Seattle, WA | $202k/yr | "
    + APPLY.format(url="https://careers.roblox.com/jobs/999")
    + " | 1d |"
)
HEADER = "| Company | Position | Location | Salary | Posting | Age |"
SEPARATOR = "|---|---|---|---|---|---|"


def fetch_text(text: str, slug: str = "speedyapply/2027-SWE-College-Jobs@README.md"):
    target = CompanyTarget(name="SpeedyApply", source=Source.SPEEDYAPPLY, slug=slug, priority=1)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=text))
    return target, transport


async def fetch(lines: list[str], **kwargs):
    target, transport = fetch_text("\n".join(lines), **kwargs)
    async with httpx.AsyncClient(transport=transport) as client:
        return await SpeedyApplySource().fetch(client, target)


def test_the_relative_age_column_becomes_a_date():
    today = date(2026, 8, 7)
    assert parse_age("0d", today) == today
    assert parse_age("3d", today) == date(2026, 8, 4)
    assert parse_age("4mo", today) == date(2026, 4, 9)
    assert parse_age("1y", today) == date(2025, 8, 7)


def test_an_unreadable_age_is_left_unset_rather_than_guessed():
    """Recency feeds the score, so a wrong date is worse than no date."""
    assert parse_age("recently") is None
    assert parse_age("") is None


def test_the_header_and_separator_are_not_postings():
    assert parse_row(HEADER) is None
    assert parse_row(SEPARATOR) is None
    assert parse_row("### FAANG+") is None
    assert parse_row("") is None


def test_a_row_with_no_apply_link_is_skipped():
    assert parse_row("| A | B | C | D | E | 0d |") is None


@pytest.mark.asyncio
async def test_a_salaried_row_is_mapped_completely():
    [posting] = await fetch([HEADER, SEPARATOR, WITH_SALARY])
    assert posting.company == "Roblox"
    assert posting.title == "2027 Software Engineer - Early Career"
    assert posting.location == "San Mateo, CA"
    assert posting.apply_url == "https://careers.roblox.com/jobs/8072244"
    assert posting.source is Source.SPEEDYAPPLY
    assert "$150k/yr" in posting.description


@pytest.mark.asyncio
async def test_the_salaryless_other_section_parses_too():
    """FAANG+/Quant carry a salary column and "Other" does not."""
    [posting] = await fetch([WITHOUT_SALARY])
    assert posting.company == "Applied Intuition"
    assert posting.title == "Android Software Engineer"
    assert "compensation" not in posting.description


@pytest.mark.asyncio
async def test_a_continuation_row_inherits_the_company_above_it():
    postings = await fetch([WITH_SALARY, CONTINUED])
    assert [p.company for p in postings] == ["Roblox", "Roblox"]
    assert postings[1].title == "Backend Engineer - 2027 Start"


@pytest.mark.asyncio
async def test_a_continuation_with_nothing_above_it_is_dropped_not_named_arrow():
    assert await fetch([CONTINUED]) == []


@pytest.mark.asyncio
async def test_the_same_url_twice_yields_one_posting():
    postings = await fetch([WITH_SALARY, WITH_SALARY])
    assert len(postings) == 1


@pytest.mark.asyncio
async def test_prose_and_badges_around_the_table_are_ignored():
    postings = await fetch(
        [
            "# 2027 Software Engineering Positions",
            "",
            "This repository is a list of jobs.",
            '<div align="center"><img src="chart.png"/></div>',
            "### FAANG+",
            HEADER,
            SEPARATOR,
            WITH_SALARY,
        ]
    )
    assert len(postings) == 1


@pytest.mark.asyncio
async def test_the_slug_selects_the_cohort_file():
    target, _ = fetch_text("", slug="speedyapply/2027-AI-College-Jobs@NEW_GRAD_USA.md#dev")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, text="")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await SpeedyApplySource().fetch(client, target)
    assert seen == [
        "https://raw.githubusercontent.com/speedyapply/2027-AI-College-Jobs/dev/NEW_GRAD_USA.md"
    ]
