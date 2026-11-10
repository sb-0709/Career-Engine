import asyncio
import json
from datetime import date, timedelta

import httpx
import pytest

from career_engine.config import CompanyTarget, Profile
from career_engine.filters import detect_tracks, evaluate
from career_engine.models import JobPosting, RejectionReason, Source
from career_engine.sources import workday as workday_mod
from career_engine.sources.base import gather_targets
from career_engine.sources.github_list import GithubListSource, build_description
from career_engine.sources.greenhouse import GreenhouseSource, strip_html
from career_engine.sources.lever import LeverSource
from career_engine.sources.workday import WorkdaySource, parse_posted_on, parse_tenant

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
                "&lt;p&gt;Build &lt;b&gt;things&lt;/b&gt;.&lt;/p&gt;&lt;li&gt;0-2 years&lt;/li&gt;"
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


# ------------------------------------------------------------------ workday


def _workday_client(pages: list[list[dict]], details: dict[str, dict]):
    """Mock a Workday tenant: paged POST listing plus a GET per job detail."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            offset = json.loads(request.content)["offset"]
            page = offset // 20
            batch = pages[page] if page < len(pages) else []
            return httpx.Response(200, json={"total": 999, "jobPostings": batch})
        for path, info in details.items():
            if request.url.path.endswith(path):
                return httpx.Response(200, json={"jobPostingInfo": info})
        return httpx.Response(404, json={})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_parse_tenant():
    assert parse_tenant("nvidia:wd5:NVIDIAExternalCareerSite") == (
        "nvidia",
        "5",
        "NVIDIAExternalCareerSite",
    )


@pytest.mark.parametrize("slug", ["nvidia", "nvidia:wd5", "nvidia:five:Site", "a:b:c:d"])
def test_parse_tenant_rejects_malformed_slug(slug):
    with pytest.raises(ValueError, match="workday slug"):
        parse_tenant(slug)


@pytest.mark.parametrize(
    "text,expected_days",
    [
        ("Posted 24 Days Ago", 24),
        ("Posted 30+ Days Ago", 31),  # capped label: strictly older
        ("Posted Today", 0),
        ("Posted Yesterday", 1),
        ("Posted 2 Months Ago", 60),
    ],
)
def test_parse_posted_on(text, expected_days):
    today = date(2026, 7, 31)
    assert parse_posted_on(text, today) == today - timedelta(days=expected_days)


def test_parse_posted_on_unparseable_is_none():
    assert parse_posted_on("Posted recently") is None


@pytest.mark.asyncio
async def test_workday_normalises_and_pages():
    pages = [
        [
            {
                "title": "Software Engineer, New Grad",
                "externalPath": "/job/NY/swe_JR1",
                "postedOn": "Posted 3 Days Ago",
            }
        ]
        * 20,
        [
            {
                "title": "Software Engineer, New Grad",
                "externalPath": "/job/NY/swe_JR1",
                "postedOn": "Posted 3 Days Ago",
            }
        ],
    ]
    details = {
        "/job/NY/swe_JR1": {
            "title": "Software Engineer, New Grad",
            "location": "New York, NY",
            "jobDescription": "&lt;p&gt;0-2 years of experience.&lt;/p&gt;",
            "startDate": "2026-07-28",
            "jobReqId": "JR1",
            "externalUrl": "https://acme.wd5.myworkdayjobs.com/External/job/NY/swe_JR1",
        }
    }
    target = CompanyTarget(name="Acme", source=Source.WORKDAY, slug="acme:wd5:External")
    async with _workday_client(pages, details) as client:
        jobs = await WorkdaySource().fetch(client, target)
    # A short final page ends pagination: 20 + 1 candidates.
    assert len(jobs) == 21
    job = jobs[0]
    assert job.source is Source.WORKDAY
    assert job.location == "New York, NY"
    assert job.posted_at == date(2026, 7, 28)
    assert "0-2 years of experience." in job.description
    assert "<p>" not in job.description


@pytest.mark.asyncio
async def test_workday_skips_non_candidate_titles_without_fetching_details():
    # The listing is the only cheap filter available, so a title that cannot
    # match must not cost a detail request.
    pages = [[{"title": "Warehouse Associate", "externalPath": "/job/NY/wh_JR9"}]]
    target = CompanyTarget(name="Acme", source=Source.WORKDAY, slug="acme:wd5:External")
    async with _workday_client(pages, {}) as client:
        assert await WorkdaySource().fetch(client, target) == []


@pytest.mark.asyncio
async def test_workday_survives_an_unavailable_detail():
    pages = [[{"title": "Software Engineer", "externalPath": "/job/NY/gone_JR2"}]]
    target = CompanyTarget(name="Acme", source=Source.WORKDAY, slug="acme:wd5:External")
    async with _workday_client(pages, {}) as client:  # every detail 404s
        assert await WorkdaySource().fetch(client, target) == []


# -------------------------------------------------------------- github list

LIST_PAYLOAD = [
    {
        "id": "aaa",
        "company_name": "Acme",
        "title": "Software Engineer Intern",
        "url": "https://jobs.ashbyhq.com/acme/aaa",
        "locations": ["New York, NY", "Remote"],
        "category": "Software",
        "terms": ["Fall 2026"],
        "degrees": ["Bachelor's", "Master's"],
        "sponsorship": "Other",
        "active": True,
        "is_visible": True,
        "date_posted": 1785000000,
        "source": "Simplify",
    },
    {  # closed reqs stay in the file forever
        "id": "bbb",
        "company_name": "Acme",
        "title": "Closed Role",
        "url": "https://jobs.ashbyhq.com/acme/bbb",
        "active": False,
        "is_visible": True,
    },
    {  # not a role in any track
        "id": "ccc",
        "company_name": "Acme",
        "title": "Product Manager",
        "url": "https://jobs.ashbyhq.com/acme/ccc",
        "category": "Product",
        "active": True,
        "is_visible": True,
    },
    {  # PhD only
        "id": "ddd",
        "company_name": "Acme",
        "title": "Research Scientist",
        "url": "https://jobs.ashbyhq.com/acme/ddd",
        "category": "AI/ML/Data",
        "degrees": ["PhD"],
        "sponsorship": "Does Not Offer Sponsorship",
        "active": True,
        "is_visible": True,
    },
]


@pytest.mark.asyncio
async def test_github_list_normalises_and_skips_closed_and_product():
    target = CompanyTarget(
        name="Simplify", source=Source.GITHUB_LIST, slug="SimplifyJobs/New-Grad-Positions"
    )
    async with _client(LIST_PAYLOAD) as client:
        jobs = await GithubListSource().fetch(client, target)
    titles = {j.title for j in jobs}
    assert titles == {"Software Engineer Intern", "Research Scientist"}

    intern = next(j for j in jobs if j.title == "Software Engineer Intern")
    assert intern.location == "New York, NY, Remote"
    assert intern.source is Source.GITHUB_LIST
    assert "Fall 2026" in intern.description
    assert intern.posted_at is not None


def test_github_list_renders_structured_fields_the_gate_can_read():
    profile = Profile(graduation=date(2026, 12, 31))
    entry = LIST_PAYLOAD[3]
    posting = JobPosting(
        company="Acme",
        title="Research Scientist",
        apply_url="https://x.com/1",
        source=Source.GITHUB_LIST,
        location="New York, NY",
        description=build_description(entry),
    )
    result = evaluate(posting, profile)
    # A PhD-only req that refuses sponsorship must fail on both counts, using
    # the same rules that read real job ads.
    assert RejectionReason.DEGREE in result.reasons
    assert RejectionReason.SPONSORSHIP in result.reasons


def test_a_graduate_degree_listed_alongside_a_bachelors_is_not_a_barrier():
    assert build_description({"degrees": ["Bachelor's", "PhD"]}).count("Requires a") == 0
    assert "Requires a PhD" in build_description({"degrees": ["PhD"]})


def test_github_list_category_does_not_grant_a_track():
    # "AI/ML/Data" is a coarse category label, not a team name, and it matches
    # the AI track pattern - passing it as the department would give every entry
    # in the category an AI track whatever its title said.
    target = CompanyTarget(
        name="Simplify", source=Source.GITHUB_LIST, slug="SimplifyJobs/New-Grad-Positions"
    )
    entry = {
        "id": "eee",
        "company_name": "Faculty",
        "title": "Civilian Work Attachment",
        "url": "https://x.com/eee",
        "category": "AI/ML/Data",
        "active": True,
        "is_visible": True,
    }

    async def run():
        async with _client([entry]) as client:
            return await GithubListSource().fetch(client, target)

    posting = asyncio.run(run())[0]
    assert posting.department == ""
    assert detect_tracks(posting) == []


@pytest.mark.asyncio
async def test_workday_retries_a_rate_limited_listing(monkeypatch):
    # Workday answers 429 to a burst; a transient one must not lose the tenant.
    monkeypatch.setattr(workday_mod, "BACKOFF_BASE", 0)
    calls = {"n": 0}
    detail = {
        "title": "Software Engineer",
        "location": "New York, NY",
        "jobDescription": "Build things.",
        "externalUrl": "https://acme.wd5.myworkdayjobs.com/External/job/NY/swe_JR1",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, json={})
            return httpx.Response(
                200,
                json={
                    "jobPostings": [{"title": "Software Engineer", "externalPath": "/job/NY/swe"}]
                },
            )
        return httpx.Response(200, json={"jobPostingInfo": detail})

    target = CompanyTarget(name="Acme", source=Source.WORKDAY, slug="acme:wd5:External")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        jobs = await WorkdaySource().fetch(client, target)
    assert calls["n"] == 2
    assert len(jobs) == 1


@pytest.mark.asyncio
async def test_workday_gives_up_after_persistent_rate_limiting(monkeypatch):
    monkeypatch.setattr(workday_mod, "BACKOFF_BASE", 0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={})

    target = CompanyTarget(name="Acme", source=Source.WORKDAY, slug="acme:wd5:External")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await WorkdaySource().fetch(client, target)


class FlakyBoard:
    """429s on the first call for a named company, succeeds on the retry."""

    def __init__(self, fails: set[str]):
        self.fails = fails
        self.calls: list[str] = []

    async def fetch(self, client, target):
        self.calls.append(target.name)
        if target.name in self.fails:
            self.fails.discard(target.name)
            raise httpx.HTTPStatusError(
                "Client error '429 Too Many Requests'", request=None, response=None
            )
        return [
            JobPosting(
                job_id=target.name,
                source=Source.GREENHOUSE,
                company=target.name,
                title="Engineer",
                apply_url=f"https://example.com/{target.name}",
            )
        ]


def _targets(*names):
    return [
        CompanyTarget(name=n, source=Source.GREENHOUSE, slug=n, region="us") for n in names
    ]


def test_a_rate_limited_board_is_retried_once_and_recovered():
    """A 429 must not silently cost a whole employer for the day."""
    board = FlakyBoard(fails={"NVIDIA"})
    postings, failures = asyncio.run(
        gather_targets({Source.GREENHOUSE: board}, _targets("NVIDIA", "Stripe"), retry_pause=0)
    )
    assert failures == []
    assert {p.company for p in postings} == {"NVIDIA", "Stripe"}
    assert board.calls.count("NVIDIA") == 2


def test_a_board_that_is_still_limited_is_reported_not_lost():
    board = FlakyBoard(fails=set())

    class Always(FlakyBoard):
        async def fetch(self, client, target):
            raise httpx.HTTPStatusError("429 Too Many Requests", request=None, response=None)

    postings, failures = asyncio.run(
        gather_targets({Source.GREENHOUSE: Always(set())}, _targets("Micron"), retry_pause=0)
    )
    assert postings == []
    assert len(failures) == 1 and "429" in failures[0][1]
    assert board.calls == []


def test_a_404_is_not_retried():
    """A wrong slug will still be wrong in thirty seconds."""

    class Missing:
        def __init__(self):
            self.calls = 0

        async def fetch(self, client, target):
            self.calls += 1
            raise httpx.HTTPStatusError("404 Not Found", request=None, response=None)

    board = Missing()
    _, failures = asyncio.run(
        gather_targets({Source.GREENHOUSE: board}, _targets("Gone"), retry_pause=0)
    )
    assert board.calls == 1
    assert len(failures) == 1
