"""Community new-grad and internship list adapter.

Repositories like SimplifyJobs/New-Grad-Positions are maintained by bots that
watch company boards and open a pull request within hours of a req appearing.
For a new-grad search they are the lowest-latency source available, and they
reach far beyond any fixed company list - roughly 2,500 live new-grad reqs and
1,400 internships across thousands of employers.

The `README.md` tables everyone reads are generated from a JSON file in the
repo, so this adapter reads that file rather than parsing markdown:

    https://raw.githubusercontent.com/<repo>/<branch>/.github/scripts/listings.json

The trade-off is that a listing carries no job description - only title,
location, and a few structured fields. Those structured fields are rendered into
a short description so the existing eligibility gate can read them the same way
it reads a real posting, but a role found here has less evidence behind its
verdict than one fetched from a board directly. Where the same req appears in
both, dedup on the canonical URL keeps one row.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import httpx

from ..config import CompanyTarget
from ..models import JobPosting, Source

RAW = "https://raw.githubusercontent.com/{repo}/{branch}/.github/scripts/listings.json"
DEFAULT_BRANCH = "dev"

# Categories these lists use that are not roles you would apply to. "Hardware"
# is excluded because it is overwhelmingly ASIC/PCB/firmware work.
SKIP_CATEGORIES = {"Product", "Product Management", "Hardware", "Hardware Engineering"}

GRADUATE_DEGREES = {"PhD", "MBA", "MD", "JD"}


def _sponsorship_sentence(value: str) -> str:
    """Render the list's sponsorship enum as text the gate already understands."""
    mapping = {
        "Does Not Offer Sponsorship": "This position is not eligible for visa sponsorship.",
        "U.S. Citizenship is Required": "U.S. Citizenship is required for this position.",
        "Offers Sponsorship": "Visa sponsorship is available for this position.",
    }
    return mapping.get(value, "")


def _degree_sentence(degrees: list[str]) -> str:
    """Only flag a graduate degree when no undergraduate one is accepted.

    A req listing both PhD and Bachelor's is open to you; one listing PhD alone
    is not.
    """
    if not degrees:
        return ""
    if set(degrees) <= GRADUATE_DEGREES:
        return f"Requires a {'/'.join(sorted(degrees))}."
    return ""


def build_description(entry: dict) -> str:
    """Synthesise a description from the structured fields.

    The gate reads prose, so the structured metadata is rendered as sentences
    rather than given a second parsing path. The provenance line is included so
    `ce why` makes it obvious the evidence came from a list, not a job ad.
    """
    lines = [f"Listed by the {entry.get('source', 'community')} new-grad list."]
    if category := entry.get("category"):
        lines.append(f"Category: {category}.")
    if terms := entry.get("terms"):
        lines.append(f"Term: {', '.join(terms)}.")
    if degrees := entry.get("degrees"):
        lines.append(f"Degrees accepted: {', '.join(degrees)}.")
    for sentence in (
        _degree_sentence(entry.get("degrees") or []),
        _sponsorship_sentence(entry.get("sponsorship") or ""),
    ):
        if sentence:
            lines.append(sentence)
    return "\n".join(lines)


def _posted(entry: dict) -> date | None:
    stamp = entry.get("date_posted") or entry.get("date_updated")
    if not isinstance(stamp, int | float):
        return None
    try:
        return datetime.fromtimestamp(stamp, tz=timezone.utc).date()
    except (OverflowError, OSError, ValueError):
        return None


class GithubListSource:
    """Read one community listings repo.

    The company slug is the repo path, optionally with a branch:
    ``SimplifyJobs/New-Grad-Positions`` or ``owner/repo@main``.
    """

    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
        repo, _, branch = target.slug.partition("@")
        resp = await client.get(RAW.format(repo=repo, branch=branch or DEFAULT_BRANCH))
        resp.raise_for_status()

        out: list[JobPosting] = []
        for entry in resp.json():
            # Closed reqs stay in the file forever; only live ones are useful.
            if not (entry.get("active") and entry.get("is_visible", True)):
                continue
            if entry.get("category") in SKIP_CATEGORIES:
                continue
            url = entry.get("url")
            company = entry.get("company_name")
            title = entry.get("title")
            if not (url and company and title):
                continue
            out.append(
                JobPosting(
                    company=company,
                    title=title,
                    location=", ".join(entry.get("locations") or []),
                    description=build_description(entry),
                    apply_url=url,
                    source=Source.GITHUB_LIST,
                    source_job_id=str(entry.get("id", "")),
                    posted_at=_posted(entry),
                    # `category` is deliberately not passed as the department.
                    # It is a coarse label rather than a team name, and values
                    # like "AI/ML/Data" match the track patterns, which would
                    # give every entry in that category an AI track whatever its
                    # title says. It goes in the description instead.
                    department="",
                )
            )
        return out
