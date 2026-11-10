"""User-editable search profile and the company target list."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from .models import Region, Source, Track
from .skills import ALL_SKILLS, canonicalise

DEFAULT_CONFIG = Path("config.yaml")
DEFAULT_COMPANIES = Path("companies.yaml")


class Profile(BaseModel):
    """Who you are and what you are looking for."""

    name: str = ""
    email: str = ""
    graduation: date = date(2026, 12, 31)
    # A req demanding more than this many years of experience is a hard fail.
    max_years_experience: int = 2
    # Regions to include, ranked by how straightforward each is to take:
    #   us     - work immediately on OPT, no employer paperwork
    #   tier2  - UK / Canada / EU, sponsorship routine and lottery-free
    #   home   - country of citizenship, no visa needed
    #   tier3  - Australia / Singapore / Japan, sponsorship slower
    #   other  - everywhere else
    # Remove a value to filter that region out entirely.
    regions: list[str] = Field(
        default_factory=lambda: [Region.US.value, Region.TIER2.value, Region.HOME.value]
    )

    # Postings older than this are deprioritised: new-grad reqs fill fast.
    stale_after_days: int = 21
    # Postings older than this are rejected outright. 0 disables it, which is
    # the default on purpose: a board's "posted" date is when the req was first
    # opened, and employers keep evergreen pipelines open for years - Virtu's
    # *2027* internship is dated 2021, and Palantir's new-grad req 2009. They
    # are open and applicable, so a naive cutoff deletes live roles. Age is
    # already a ranking penalty via `stale_after_days`, which is the safer
    # instrument. Set this only if you would rather not see them at all; a req
    # whose title names a future year is exempt either way.
    reject_after_days: int = 0
    # Internships, co-ops and apprenticeships. Off means rejected outright,
    # whatever track the title also matches.
    allow_internships: bool = True
    # Research roles: research engineer/scientist, quant researcher, residencies
    # and fellowships.
    allow_research: bool = True
    # Resume variants, keyed by the name used in `ce list --variant`. Each is
    # scored against every posting and the better-covering one is recommended.
    resumes: dict[str, Path] = Field(default_factory=dict)
    # Skills you can honestly claim but that your resume does not currently
    # name. Without this the engine cannot tell a resume gap (a ten-minute
    # edit) from a real skills gap (a month of learning) - and the first is the
    # cheapest way there is to raise your callback rate.
    known_skills: list[str] = Field(default_factory=list)
    needs_sponsorship: bool = True
    # Contract, temp and agency postings rarely sponsor a visa.
    allow_contract: bool = False
    tracks: list[Track] = Field(
        default_factory=lambda: [
            Track.SWE,
            Track.AI,
            Track.ML,
            Track.DATA,
            Track.QUANT,
            Track.INTERN,
        ]
    )

    @field_validator("regions")
    @classmethod
    def _known_regions(cls, values: list[str]) -> list[str]:
        """Fail loudly on an unknown region.

        Silently ignoring a typo - or a country name like "United Kingdom" -
        would quietly filter out every role in that region, which stays
        invisible until you notice missing roles weeks later.
        """
        allowed = {r.value for r in Region}
        unknown = [v for v in values if v not in allowed]
        if unknown:
            raise ValueError(
                f"unknown region(s) {unknown} in config.yaml - use one of: "
                f"{', '.join(sorted(allowed))}. Countries map to tiers: "
                "UK/Canada/EU = tier2, India = home, Australia/Singapore/Japan = tier3."
            )
        return values


    @field_validator("known_skills")
    @classmethod
    def _known_vocabulary(cls, values: list[str]) -> list[str]:
        """Map each declared skill to a canonical name, or say why it cannot.

        A skill outside the vocabulary can never be matched against a posting,
        so accepting it silently would promise coverage the engine cannot see.
        """
        resolved, unknown = [], []
        for value in values:
            canonical = canonicalise(value)
            (resolved if canonical else unknown).append(canonical or value)
        if unknown:
            raise ValueError(
                f"unknown skill(s) {unknown} in known_skills - `ce vocab` lists every "
                f"name the engine can match ({len(ALL_SKILLS)} of them)."
            )
        return sorted(set(resolved))


class SheetsConfig(BaseModel):
    """Where the tracker spreadsheet lives.

    The credential is referenced by path, never stored in the repo: the JSON
    key is a password to a Google account and belongs outside version control.
    """

    # Path to the service-account JSON key, e.g. ~/.config/career-engine/gsa.json
    credentials: str = ""
    # The sheet's URL, or just its key (the long id in the middle of the URL).
    spreadsheet: str = ""
    # Rows to publish. A sheet with every eligible role in it is as unreadable
    # as the database; anything you have already touched is kept regardless.
    limit: int = 300


class LLMConfig(BaseModel):
    """Which model writes the tailoring advice and outreach.

    Provider-agnostic on purpose: the free tier you start on is unlikely to be
    the one you finish on, and that should be a one-line change.
    """

    provider: str = "gemini"  # gemini | anthropic | openai
    model: str = ""  # blank = that provider's sensible default
    # The environment variable holding the key. The key itself is never written
    # to this file, which is committed.
    api_key_env: str = ""
    # For OpenAI-compatible endpoints: Groq, OpenRouter, or a local server.
    base_url: str = ""
    temperature: float = 0.3
    # A tailoring pass returns a JSON object with four bullet rewrites in it;
    # 2048 truncates that often enough to be the wrong default.
    max_tokens: int = 4096

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        allowed = {"gemini", "anthropic", "openai"}
        if value not in allowed:
            raise ValueError(
                f"unknown llm.provider {value!r} - use one of: {', '.join(sorted(allowed))}. "
                "Groq and OpenRouter are OpenAI-compatible: use 'openai' with a base_url."
            )
        return value


class CompanyTarget(BaseModel):
    name: str
    source: Source
    # Board identifier: the Greenhouse/Lever/Ashby org slug, or a Workday tenant.
    slug: str
    priority: int = 2  # 1 = check first, 3 = long tail
    notes: str = ""


class Settings(BaseModel):
    profile: Profile = Field(default_factory=Profile)
    companies: list[CompanyTarget] = Field(default_factory=list)
    sheets: SheetsConfig = Field(default_factory=SheetsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    db_path: Path = Path("career.db")
    # Where generated letters and messages are written. Gitignored.
    artifacts: Path = Path("artifacts")

    @classmethod
    def load(
        cls,
        config_path: Path = DEFAULT_CONFIG,
        companies_path: Path = DEFAULT_COMPANIES,
    ) -> Settings:
        data: dict = {}
        if config_path.exists():
            data = yaml.safe_load(config_path.read_text()) or {}
        profile = Profile(**(data.get("profile") or {}))
        # Resume paths are written relative to the config file, so the repo can
        # be checked out anywhere.
        profile.resumes = {
            variant: path if path.is_absolute() else (config_path.parent / path)
            for variant, path in profile.resumes.items()
        }
        sheets = SheetsConfig(**(data.get("sheets") or {}))
        # The environment wins over the file for both of these. `config.yaml`
        # is committed, so the path in it describes *your laptop* - a scheduled
        # runner that deferred to it would look for the key somewhere that only
        # exists on your machine and fail after ten minutes of fetching.
        sheets.spreadsheet = os.environ.get("CE_SPREADSHEET") or sheets.spreadsheet
        sheets.credentials = os.environ.get("CE_SHEETS_CREDENTIALS") or sheets.credentials

        companies: list[CompanyTarget] = []
        if companies_path.exists():
            raw = yaml.safe_load(companies_path.read_text()) or {}
            for entry in raw.get("companies", []):
                companies.append(CompanyTarget(**entry))
        return cls(
            profile=profile,
            companies=companies,
            sheets=sheets,
            llm=LLMConfig(**(data.get("llm") or {})),
            db_path=Path(data.get("db_path", "career.db")),
            artifacts=Path(data.get("artifacts", "artifacts")),
        )
