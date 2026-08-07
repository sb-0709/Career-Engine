"""SpeedyApply college-jobs list adapter.

A second family of community lists, and the one that actually reaches the
employers with no public API - Google, Meta, Apple, Microsoft and TikTok all
appear here with links straight to their own career sites, which is exactly the
gap their bot protection leaves in this pipeline.

Unlike the SimplifyJobs family (`github_list`), these repos publish no JSON:
the markdown table *is* the data. Each repo splits into four files by cohort
and region, which is why a target's slug names one file:

    speedyapply/2027-SWE-College-Jobs@README.md        US internships
    speedyapply/2027-SWE-College-Jobs@NEW_GRAD_USA.md  US new grad
    speedyapply/2027-SWE-College-Jobs@INTERN_INTL.md   international interns
    speedyapply/2027-SWE-College-Jobs@NEW_GRAD_INTL.md international new grad

Two shapes of row exist and both must be handled, because they are the same
data: the FAANG+ and Quant sections carry a salary column and the "Other"
section does not.

    | <a href=".."><strong>Roblox</strong></a> | 2027 SWE - Early Career |
      San Mateo, CA | $150k/yr | <a href="apply-url"><img ../></a> | 0d |

A continuation row repeats a company as `↳`, so the company is carried down
from the row above rather than being read as a literal arrow.

As with the other lists there is no job description, so the same approach is
used: the structured fields are rendered into sentences the existing gate reads
the way it reads a real ad, and provenance is stated so `ce why` cannot imply
more evidence than exists.
"""

from __future__ import annotations

import html
import re
from datetime import date, timedelta

import httpx

from ..config import CompanyTarget
from ..models import JobPosting, Source

RAW = "https://raw.githubusercontent.com/{repo}/{branch}/{path}"
DEFAULT_BRANCH = "main"
DEFAULT_PATH = "README.md"

CONTINUATION = "↳"
_ANCHOR = re.compile(r'<a\s+href="([^"]+)"', re.I)
_TAG = re.compile(r"<[^>]+>")
# "0d", "3d", "4mo", "2h" - the age column, relative to the file's build.
_AGE = re.compile(r"^(\d+)\s*(h|d|w|mo|y)$", re.I)
_AGE_UNITS = {"h": 0, "d": 1, "w": 7, "mo": 30, "y": 365}


def _text(cell: str) -> str:
    return html.unescape(_TAG.sub("", cell)).strip()


def parse_age(cell: str, today: date | None = None) -> date | None:
    """Turn the relative age column into a date.

    These lists carry no absolute posting date, so this is the only recency
    signal available - and recency is a scoring input, so guessing would be
    worse than leaving it unset.
    """
    match = _AGE.match(_text(cell))
    if not match:
        return None
    amount, unit = int(match.group(1)), match.group(2).lower()
    return (today or date.today()) - timedelta(days=amount * _AGE_UNITS[unit])


def parse_row(line: str) -> dict | None:
    """Split one markdown table row into its fields.

    Returns None for the header, the separator, and anything that is not a
    posting - the files also contain prose, badges and section headings.
    """
    if not line.startswith("|"):
        return None
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    # 6 cells with a salary, 5 without.
    if len(cells) not in (5, 6):
        return None
    company_cell, title_cell = cells[0], cells[1]
    location_cell, age_cell = cells[2], cells[-1]
    apply_cell = cells[-2]
    if not company_cell or company_cell.lower() == "company":
        return None
    if set(company_cell) <= set("- :"):
        return None
    apply_match = _ANCHOR.search(apply_cell)
    if not apply_match:
        return None
    salary = _text(cells[3]) if len(cells) == 6 else ""
    return {
        "company": _text(company_cell),
        "title": _text(title_cell),
        "location": _text(location_cell),
        "salary": salary,
        "apply_url": html.unescape(apply_match.group(1)),
        "age": age_cell,
    }


def build_description(row: dict, source_name: str) -> str:
    """Synthesise the little that is known, and say where it came from."""
    lines = [f"Listed by the {source_name} college jobs list."]
    if row["location"]:
        lines.append(f"Location: {row['location']}.")
    if row["salary"]:
        lines.append(f"Advertised compensation: {row['salary']}.")
    return "\n".join(lines)


class SpeedyApplySource:
    """Read one markdown file from a SpeedyApply repo.

    The slug is ``owner/repo``, optionally ``owner/repo@FILE.md`` to pick a
    cohort file, and ``owner/repo@FILE.md#branch`` to pin a branch.
    """

    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
        repo, _, rest = target.slug.partition("@")
        path, _, branch = rest.partition("#")
        resp = await client.get(
            RAW.format(repo=repo, branch=branch or DEFAULT_BRANCH, path=path or DEFAULT_PATH)
        )
        resp.raise_for_status()

        out: list[JobPosting] = []
        seen: set[str] = set()
        company = ""
        for line in resp.text.splitlines():
            row = parse_row(line)
            if row is None:
                continue
            if row["company"] == CONTINUATION:
                # A repeat of the employer above; skip it if there is no
                # "above", which happens when a section starts mid-continuation.
                if not company:
                    continue
                row["company"] = company
            else:
                company = row["company"]
            if not row["title"] or row["apply_url"] in seen:
                continue
            seen.add(row["apply_url"])
            out.append(
                JobPosting(
                    company=row["company"],
                    title=row["title"],
                    location=row["location"],
                    description=build_description(row, target.name),
                    apply_url=row["apply_url"],
                    source=Source.SPEEDYAPPLY,
                    # These lists carry no stable id of their own, so the URL
                    # is the identity - which is also what `job_id` hashes.
                    source_job_id="",
                    posted_at=parse_age(row["age"]),
                    department="",
                )
            )
        return out
