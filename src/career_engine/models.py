"""Core domain models.

Every source adapter normalises into `JobPosting`, so the rest of the pipeline
never needs to know which ATS a posting came from.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from enum import Enum
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field, field_validator


class Track(str, Enum):
    """Role families searched for. A posting may match more than one."""

    SWE = "swe"
    AI = "ai"
    ML = "ml"
    DATA = "data"
    QUANT = "quant"
    INTERN = "intern"


class Source(str, Enum):
    GREENHOUSE = "greenhouse"
    LEVER = "lever"
    ASHBY = "ashby"
    WORKDAY = "workday"
    AMAZON = "amazon"
    SMARTRECRUITERS = "smartrecruiters"
    GITHUB_LIST = "github_list"
    SPEEDYAPPLY = "speedyapply"
    CAREERS_PAGE = "careers_page"
    WEB_SEARCH = "web_search"


class Region(str, Enum):
    """Where a role is, ranked by how straightforward it is to take.

    An international student on OPT can work in the US immediately and needs no
    visa at all for their home country; the other tiers are viable but require
    employer sponsorship, so they are ranked rather than filtered out.
    """

    US = "us"
    HOME = "home"  # citizenship country - no visa needed
    TIER2 = "tier2"  # sponsorship routine: UK, Canada, EU
    TIER3 = "tier3"  # sponsorship possible but slower
    OTHER = "other"

    @property
    def rank(self) -> int:
        order = {
            Region.US: 0,
            Region.TIER2: 1,
            Region.HOME: 2,
            Region.TIER3: 3,
            Region.OTHER: 4,
        }
        return order[self]


class Verdict(str, Enum):
    """Outcome of the deterministic eligibility gate."""

    ELIGIBLE = "eligible"
    REJECTED = "rejected"


# Tracking parameters that differ per referral but denote the same posting.
_TRACKING_PARAMS = re.compile(
    r"^(gh_src|utm_[a-z]+|src|source|ref|referrer|trk|lever-source.*)$", re.I
)


def canonical_url(url: str) -> str:
    """Strip tracking noise so the same posting shared two ways dedups to one row.

    Query parameters that identify the posting (``gh_jid``, ``jobId``) are kept;
    everything that only records how you arrived is dropped.
    """
    parts = urlsplit(url.strip())
    kept = []
    for pair in parts.query.split("&"):
        if not pair:
            continue
        key = pair.split("=", 1)[0]
        if not _TRACKING_PARAMS.match(key):
            kept.append(pair)
    path = parts.path.rstrip("/") or "/"
    netloc = parts.netloc.lower().removeprefix("www.")
    return urlunsplit((parts.scheme.lower(), netloc, path, "&".join(sorted(kept)), ""))


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


class JobPosting(BaseModel):
    """One posting, normalised across every source."""

    company: str
    title: str
    location: str = ""
    description: str = ""
    apply_url: str
    source: Source
    source_job_id: str = ""
    posted_at: date | None = None
    department: str = ""
    tracks: list[Track] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("apply_url")
    @classmethod
    def _canonicalise(cls, v: str) -> str:
        return canonical_url(v)

    @field_validator("company", "title", "location", "department")
    @classmethod
    def _tidy(cls, v: str) -> str:
        return re.sub(r"\s+", " ", v or "").strip()

    @property
    def job_id(self) -> str:
        """Stable primary key. Derived from the canonical URL, so re-ingesting
        the same posting from a different source still collapses to one row."""
        return hashlib.sha256(self.apply_url.encode()).hexdigest()[:16]

    @property
    def fuzzy_key(self) -> str:
        """Secondary dedup key for the case where one role is posted at two URLs."""
        return f"{_slug(self.company)}|{_slug(self.title)}|{_slug(self.location)}"

    @property
    def age_days(self) -> int | None:
        if self.posted_at is None:
            return None
        return (date.today() - self.posted_at).days


class RejectionReason(str, Enum):
    SENIORITY = "seniority"
    EXPERIENCE = "experience_required"
    SPONSORSHIP = "no_sponsorship"
    CLEARANCE = "clearance_required"
    GRADUATION = "graduation_ineligible"
    TERM = "wrong_term"
    LOCATION = "location"
    NO_TRACK = "no_track_match"
    DEGREE = "degree_mismatch"
    CONTRACT = "contract_role"
    STALE = "posting_too_old"
    INTERNSHIP = "internship"
    RESEARCH = "research_role"
    # No longer listed on the board it came from.
    CLOSED = "closed"


class Eligibility(BaseModel):
    """Why a posting passed or failed the gate.

    Rejections are persisted rather than discarded: over-filtering is the
    failure mode you cannot see, so `ce why` can always explain a decision.
    """

    verdict: Verdict
    reasons: list[RejectionReason] = Field(default_factory=list)
    evidence: dict[str, str] = Field(default_factory=dict)
    tracks: list[Track] = Field(default_factory=list)
    region: Region = Region.OTHER

    @property
    def eligible(self) -> bool:
        return self.verdict is Verdict.ELIGIBLE
