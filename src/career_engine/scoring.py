"""Rank eligible postings against the resume, deterministically.

The eligibility gate answers "may I apply". This answers "should I, and in what
order" - which matters because a gate that returns 1,600 roles has only moved
the problem.

Deliberately no LLM here. Keyword coverage is countable, so it is counted: the
same posting always yields the same number, every rule is testable, and `ce show`
can name the exact requirement you fail. A model's judgement belongs one stage
later, on the parts that are genuinely subjective - reading seniority out of
prose, and writing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date

from pydantic import BaseModel, Field

from . import skills as skills_mod
from .config import Profile
from .models import JobPosting, Region, Track
from .resume import Evidence, Resume

# Headings that introduce hard requirements, and headings that describe the work
# itself. Both feed the required set: a responsibility saying "you will build
# distributed services in Go" is asking for Go just as plainly as a bullet under
# Requirements would.
_REQUIRED_HEAD = re.compile(
    r"\b(requirements?|require[sd]?|qualifications?|must\s+have|essential|"
    r"what\s+we'?re\s+looking\s+for|who\s+you\s+are|you\s+(bring|have|are|should\s+have)|"
    r"to\s+thrive|ideal\s+candidate|we'?d\s+love|skills?\s+(and|&)\s+experience|"
    r"your\s+(profile|background|experience)|we\s+expect|"
    # Responsibilities.
    r"responsibilit\w+|what\s+you'?ll\s+(do|be\s+doing|need)|your\s+(role|impact)|"
    r"in\s+this\s+role|day\s+to\s+day|the\s+(job|opportunity)|you\s+will)\b",
    re.I,
)

# Headings that introduce optional extras. Checked first: "Preferred
# Qualifications" contains "Qualifications" and is emphatically not required.
_PREFERRED_HEAD = re.compile(
    r"\b(preferred|nice\s+to\s+have|nice[- ]to[- ]haves|bonus|plus(es)?|desired|"
    r"additionally|also\s+great|even\s+better|advantageous|would\s+be\s+great)\b",
    re.I,
)

# Headings that describe the job or the company rather than the candidate.
_IGNORE_HEAD = re.compile(
    r"\b(about\s+(us|the\s+(company|team|role))|benefits?|perks?|compensation|salary|"
    r"equal\s+opportunit\w+|eeo\b|our\s+(mission|values)|why\s+join|"
    r"interview\s+process|how\s+to\s+apply|accommodations?)\b",
    re.I,
)


class Section(BaseModel):
    required: bool
    text: str


def split_description(text: str) -> tuple[str, str]:
    """Split a job description into (required text, preferred text).

    Headings are the only reliable signal for which side of the line a skill
    falls on, and getting it wrong is expensive in both directions: treating a
    "nice to have" as required invents gaps you do not have, and the reverse
    hides the ones you do.
    """
    required: list[str] = []
    preferred: list[str] = []
    bucket: list[str] | None = None
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        # Headings are short and unpunctuated; a bullet naming a "bonus" is not
        # a heading.
        is_heading = len(line) <= 80 and not line.endswith((".", ";", ","))
        if is_heading:
            if _PREFERRED_HEAD.search(line):
                bucket = preferred
                continue
            if _REQUIRED_HEAD.search(line):
                bucket = required
                continue
            if _IGNORE_HEAD.search(line):
                bucket = None
                continue
        if bucket is not None:
            bucket.append(line)
    if not required and not preferred:
        # No recognisable structure - treat the whole posting as requirements
        # rather than scoring it as having none.
        return text or "", ""
    return "\n".join(required), "\n".join(preferred)


class Requirements(BaseModel):
    """What a posting asks for, in canonical skill names."""

    required: set[str] = Field(default_factory=set)
    preferred: set[str] = Field(default_factory=set)

    @property
    def all(self) -> set[str]:
        return self.required | self.preferred


def extract_requirements(posting: JobPosting) -> Requirements:
    required_text, preferred_text = split_description(posting.description)
    required = skills_mod.extract(f"{posting.title}\n{required_text}")
    preferred = skills_mod.extract(preferred_text) - required
    return Requirements(required=required, preferred=preferred)


class Score(BaseModel):
    """One posting scored against one candidate."""

    job_id: str
    total: int  # 0-100, what the list is ordered by
    variant: str  # resume to send
    coverage: float  # fraction of required skills you can evidence
    signal: int = 0  # how many required skills the posting actually stated
    matched: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    missing_preferred: list[str] = Field(default_factory=list)
    # Component breakdown, so a surprising total can always be explained.
    components: dict[str, float] = Field(default_factory=dict)


# Weight of the resume evidence behind a matched skill. Employment experience
# is what a recruiter believes; a skills-list mention is the weakest claim you
# can make, so it counts as a partial match rather than a full one.
_EVIDENCE_CREDIT = {
    Evidence.EMPLOYMENT: 1.0,
    Evidence.PROJECT: 0.9,
    Evidence.COURSEWORK: 0.7,
    Evidence.LISTED: 0.6,
    Evidence.NONE: 0.0,
}

# Score weights. Coverage dominates: everything else is a tie-break.
# A posting naming two skills is not evidence of a 100% match - it is evidence
# of a thin description. Community-list entries carry no job description at all,
# so without this they would sweep the top of the ranking by saying nothing.
# Coverage is scaled down until a posting has stated at least this many
# requirements.
MIN_SIGNAL = 6

W_COVERAGE = 60.0
W_RECENCY = 20.0
W_REGION = 12.0
W_PRIORITY = 8.0

_REGION_CREDIT = {
    Region.US: 1.0,
    Region.TIER2: 0.7,
    Region.HOME: 0.5,
    Region.TIER3: 0.4,
    Region.OTHER: 0.2,
}


def coverage_for(requirements: Requirements, resume: Resume) -> tuple[float, list[str], list[str]]:
    """Weighted fraction of required skills the resume can evidence."""
    if not requirements.required:
        return 0.0, [], []
    matched, missing, credit = [], [], 0.0
    for skill in sorted(requirements.required):
        evidence = resume.evidence_for(skill)
        if evidence:
            matched.append(skill)
            credit += _EVIDENCE_CREDIT[evidence]
        else:
            missing.append(skill)
    return credit / len(requirements.required), matched, missing


# What to assume about a requirement the posting never stated: a coin flip.
UNKNOWN_PRIOR = 0.5


def confidence(required_count: int) -> float:
    """How much to trust a coverage number, given how much the posting said."""
    return min(1.0, required_count / MIN_SIGNAL)


def shrunk_coverage(coverage: float, required_count: int) -> float:
    """Coverage pulled towards neutral for postings that stated very little.

    A posting naming two skills you happen to have is not a 100% match, and one
    naming none is not a 0% match - both are silences. So the unstated part of a
    thin posting is scored at UNKNOWN_PRIOR instead of being counted for or
    against you. A description-less community-list entry therefore lands in the
    middle of the ranking, where the honest answer is 'unknown', rather than
    sweeping the top or being buried.
    """
    if required_count >= MIN_SIGNAL:
        return coverage
    credit = coverage * required_count + UNKNOWN_PRIOR * (MIN_SIGNAL - required_count)
    return credit / MIN_SIGNAL


def recency_credit(posted: date | None, stale_after_days: int, today: date | None = None) -> float:
    """New-grad reqs fill in days, so freshness is worth real points.

    An unknown posting date scores mid-range rather than zero: several sources
    do not publish one, and punishing them would bury an entire source.
    """
    if posted is None:
        return 0.5
    age = ((today or date.today()) - posted).days
    if age <= 3:
        return 1.0
    if age >= stale_after_days:
        return 0.1
    return 1.0 - 0.9 * (age - 3) / max(1, stale_after_days - 3)


def pick_variant(
    requirements: Requirements, resumes: dict[str, Resume], tracks: list[Track]
) -> tuple[str, float, list[str], list[str]]:
    """Choose the resume variant that covers the posting best.

    Ties break towards the variant matching the role's track, because two
    resumes covering the same keywords still read differently to a human - an
    ML-framed resume for an ML role tells a more coherent story.
    """
    best: tuple[str, float, list[str], list[str]] | None = None
    preferred = "ml" if ({Track.ML, Track.AI, Track.DATA} & set(tracks)) else "swe"
    for variant, resume in sorted(resumes.items()):
        cov, matched, missing = coverage_for(requirements, resume)
        tie = best is not None and abs(cov - best[1]) < 1e-9
        if best is None or cov > best[1] + 1e-9 or (tie and variant == preferred):
            best = (variant, cov, matched, missing)
    return best or ("", 0.0, [], [])


def score(
    posting: JobPosting,
    *,
    job_id: str,
    region: Region,
    tracks: list[Track],
    resumes: dict[str, Resume],
    profile: Profile,
    priority: int = 2,
    today: date | None = None,
) -> Score:
    """Score one eligible posting. Pure function of its inputs."""
    requirements = extract_requirements(posting)
    variant, cov, matched, missing = pick_variant(requirements, resumes, tracks)
    resume = resumes.get(variant)
    missing_pref = (
        sorted(s for s in requirements.preferred if not resume.has(s)) if resume else []
    )

    components = {
        "coverage": W_COVERAGE * shrunk_coverage(cov, len(requirements.required)),
        "recency": W_RECENCY * recency_credit(posting.posted_at, profile.stale_after_days, today),
        "region": W_REGION * _REGION_CREDIT.get(region, 0.2),
        # priority 1 is a company you actually want; 3 is the long tail.
        "priority": W_PRIORITY * {1: 1.0, 2: 0.6, 3: 0.3}.get(priority, 0.5),
    }
    return Score(
        job_id=job_id,
        total=round(sum(components.values())),
        variant=variant,
        coverage=round(cov, 3),
        signal=len(requirements.required),
        matched=matched,
        missing=missing,
        missing_preferred=missing_pref,
        components={k: round(v, 1) for k, v in components.items()},
    )


def split_missing(
    missing: list[str], known: Iterable[str]
) -> tuple[list[str], list[str]]:
    """Separate "my resume does not say this" from "I cannot do this".

    The scorer can only see the resume, so every gap looks the same to it. Given
    what you have declared you actually know, the two become different problems
    with different fixes: reword a bullet, or go and learn the thing.
    """
    have = set(known)
    on_resume = [s for s in missing if s in have]
    return on_resume, [s for s in missing if s not in have]


def aggregate_gaps(
    scores: list[Score], limit: int = 20, known: Iterable[str] = ()
) -> list[tuple[str, int, str, bool]]:
    """Skills missing most often across scored roles, with their family.

    This turns "what should I learn next" into a counted question instead of a
    guess: a skill blocking 40 otherwise-strong roles is worth a weekend. The
    final flag marks the cheap ones - skills you already claim, so the fix is a
    resume edit rather than a month of study.
    """
    have = set(known)
    counts: dict[str, int] = {}
    for item in scores:
        for skill in item.missing:
            counts[skill] = counts.get(skill, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [
        (skill, count, skills_mod.FAMILY_OF.get(skill, ""), skill in have)
        for skill, count in ranked
    ]
