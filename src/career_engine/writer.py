"""Tailoring advice, cover letters, and outreach - with a truth check.

The failure mode of an LLM on a resume is not bad prose, it is a confident
invention: a metric you never measured, a framework you have never opened. You
have to defend every line of this in an interview, so nothing the model writes
is trusted on its own. Two deterministic checks run over every generation:

* **skills** - any technology named in the output that is neither in your
  resume nor in `known_skills` is flagged as unsupported;
* **numbers** - any figure that does not already appear in your resume is
  flagged, because a plausible-looking number is the single most damaging
  thing a model can add.

Flagged output is still shown, clearly marked. Silently dropping it would hide
a model that keeps overreaching; silently keeping it would put a lie in front
of a recruiter.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from . import db, store
from . import skills as skills_mod
from .config import Settings
from .llm import Provider, complete_json
from .models import JobPosting
from .resume import Resume
from .scoring import Score

# Numbers that carry no claim: years, small counts, percentages of the form
# "top 3". Flagging "5 Whys" as an invented metric would train you to ignore
# the warnings, which is worse than not having them.
_TRIVIAL = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}
_NUMBER = re.compile(r"\d[\d,.]*\+?%?")


def numbers_in(text: str) -> set[str]:
    """Every figure in a block of text, normalised for comparison."""
    found = set()
    for raw in _NUMBER.findall(text):
        cleaned = raw.replace(",", "").rstrip("+%").rstrip(".")
        if cleaned and cleaned not in _TRIVIAL:
            found.add(cleaned)
    return found


class Check(BaseModel):
    """What the generated text claims that your resume cannot back up."""

    unsupported_skills: list[str] = Field(default_factory=list)
    unsupported_numbers: list[str] = Field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.unsupported_skills and not self.unsupported_numbers


def verify(text: str, resume: Resume, known: set[str]) -> Check:
    """Compare a generation against what you can actually evidence."""
    claimed = skills_mod.extract(text)
    unsupported = sorted(s for s in claimed if not resume.has(s) and s not in known)
    resume_numbers = numbers_in(resume.text)
    invented = sorted(n for n in numbers_in(text) if n not in resume_numbers)
    return Check(unsupported_skills=unsupported, unsupported_numbers=invented)


SYSTEM = """You help a candidate apply for engineering roles.

Absolute rules, in order of importance:
1. Never state anything the resume does not already support. No invented
   metrics, no technologies the resume does not name, no implied seniority.
2. If the resume cannot support a claim the job wants, say so plainly instead
   of writing around it.
3. Rephrase and re-emphasise what is there. You are re-cutting existing
   material to match a posting, not writing a new history.
4. Plain, specific, unadorned English. No "passionate", no "leverage", no
   "I am excited to". Short sentences.

Reply with JSON only, no prose around it, matching the schema you are given."""


def _job_block(job: JobPosting) -> str:
    body = job.description[:8000]
    return f"COMPANY: {job.company}\nTITLE: {job.title}\nLOCATION: {job.location}\n\n{body}"


def _resume_block(resume: Resume) -> str:
    return resume.text[:8000]


class BulletEdit(BaseModel):
    original: str
    rewritten: str
    reason: str = ""
    check: Check = Field(default_factory=Check)


class Tailoring(BaseModel):
    """Per-job advice on how to re-cut the resume you already have."""

    job_id: str
    variant: str
    summary: str = ""
    emphasise: list[str] = Field(default_factory=list)
    bullets: list[BulletEdit] = Field(default_factory=list)
    add_keywords: list[str] = Field(default_factory=list)
    honest_gaps: list[str] = Field(default_factory=list)
    flagged: int = 0


TAILOR_PROMPT = """Re-cut this resume for this posting.

{job}

--- RESUME ({variant}) ---
{resume}

--- DETERMINISTIC ANALYSIS (trust this over your own reading) ---
required skills the resume evidences: {matched}
required skills missing from the resume entirely: {missing}
skills the candidate has but the resume does not name: {reword}

Return JSON:
{{
  "summary": "two sentences on how well this fits and what to lead with",
  "emphasise": ["existing resume content to move up or expand, 3-5 items"],
  "bullets": [
    {{"original": "the bullet exactly as it appears in the resume",
      "rewritten": "same facts, same numbers, re-angled for this posting",
      "reason": "why this wording serves this posting better"}}
  ],
  "add_keywords": ["terms from the posting the candidate can honestly claim"],
  "honest_gaps": ["what this posting wants that the resume cannot support"]
}}

Rewrite at most 4 bullets. Every number in a rewritten bullet must appear in
the original. Put anything requiring a new claim in honest_gaps instead."""


def tailor(
    provider: Provider, job: JobPosting, resume: Resume, score: Score, known: set[str]
) -> Tailoring:
    data = complete_json(
        provider,
        SYSTEM,
        TAILOR_PROMPT.format(
            job=_job_block(job),
            variant=resume.variant,
            resume=_resume_block(resume),
            matched=", ".join(score.matched) or "none identified",
            missing=", ".join(s for s in score.missing if s not in known) or "none",
            reword=", ".join(s for s in score.missing if s in known) or "none",
        ),
    )
    bullets = []
    for item in data.get("bullets", []) or []:
        edit = BulletEdit(
            original=str(item.get("original", "")),
            rewritten=str(item.get("rewritten", "")),
            reason=str(item.get("reason", "")),
        )
        # A rewrite may only reuse the numbers already in the bullet it
        # replaces - that is a much tighter test than the whole-resume one.
        invented = sorted(numbers_in(edit.rewritten) - numbers_in(edit.original))
        claimed = skills_mod.extract(edit.rewritten)
        edit.check = Check(
            unsupported_skills=sorted(
                s for s in claimed if not resume.has(s) and s not in known
            ),
            unsupported_numbers=invented,
        )
        bullets.append(edit)

    result = Tailoring(
        job_id=job.job_id,
        variant=resume.variant,
        summary=str(data.get("summary", "")),
        emphasise=[str(x) for x in data.get("emphasise", []) or []],
        bullets=bullets,
        add_keywords=[str(x) for x in data.get("add_keywords", []) or []],
        honest_gaps=[str(x) for x in data.get("honest_gaps", []) or []],
    )
    result.flagged = sum(1 for b in result.bullets if not b.check.clean)
    return result


class Draft(BaseModel):
    """A generated message, and whether it can be defended."""

    kind: str  # cover | recruiter | referral
    job_id: str
    subject: str = ""
    body: str = ""
    check: Check = Field(default_factory=Check)


COVER_PROMPT = """Write a cover letter for this posting.

{job}

--- RESUME ---
{resume}

Under 300 words, four short paragraphs: why this role, the single most relevant
thing done before with its real number, one more piece of evidence, a plain
close. Name the company and the role. No metric that is not in the resume.

Return JSON: {{"subject": "...", "body": "..."}}"""

RECRUITER_PROMPT = """Write a short cold email to a recruiter about this posting.

{job}

--- RESUME ---
{resume}

Under 150 words. Say which role, give two concrete pieces of evidence with
their real numbers, ask one specific question, close. No flattery, no "I came
across your profile". The candidate is an international student graduating in
{graduation} who will hold {work_authorisation} - state that in one clause, as
a fact, not an apology.

Return JSON: {{"subject": "...", "body": "..."}}"""

REFERRAL_PROMPT = """Write a referral email to {contact}, who works at {company}.

{job}

--- RESUME ---
{resume}

Under 130 words, email register. Keep it warm, humble, polite, and natural,
like a real email from someone who knows the person. Do not sound like you are
immediately asking for a referral; open gently, give a little context, and
make it easy to say no. Name the role and its req link, include two lines of
relevant evidence, and assume the resume is already attached. Do not ask to
chat, and do not offer to send the resume. If the relationship is {relationship},
pitch it at that level of familiarity.

Return JSON: {{"subject": "...", "body": "..."}}"""


def _draft(
    provider: Provider,
    kind: str,
    prompt: str,
    job: JobPosting,
    resume: Resume,
    known: set[str],
) -> Draft:
    data = complete_json(provider, SYSTEM, prompt)
    draft = Draft(
        kind=kind,
        job_id=job.job_id,
        subject=str(data.get("subject", "")),
        body=str(data.get("body", "")),
    )
    draft.check = verify(draft.body, resume, known)
    return draft


def cover_letter(
    provider: Provider, job: JobPosting, resume: Resume, known: set[str]
) -> Draft:
    return _draft(
        provider,
        "cover",
        COVER_PROMPT.format(job=_job_block(job), resume=_resume_block(resume)),
        job,
        resume,
        known,
    )


def recruiter_email(
    provider: Provider,
    job: JobPosting,
    resume: Resume,
    known: set[str],
    graduation: str,
    work_authorisation: str = "F-1 OPT with a 24-month STEM extension",
) -> Draft:
    return _draft(
        provider,
        "recruiter",
        RECRUITER_PROMPT.format(
            job=_job_block(job),
            resume=_resume_block(resume),
            graduation=graduation,
            work_authorisation=work_authorisation,
        ),
        job,
        resume,
        known,
    )


def referral_message(
    provider: Provider,
    job: JobPosting,
    resume: Resume,
    known: set[str],
    contact: str,
    relationship: str = "a former colleague",
) -> Draft:
    return _draft(
        provider,
        "referral",
        REFERRAL_PROMPT.format(
            job=_job_block(job),
            resume=_resume_block(resume),
            contact=contact or "a contact",
            company=job.company,
            relationship=relationship,
        ),
        job,
        resume,
        known,
    )


def generate(
    conn: sqlite3.Connection,
    settings: Settings,
    provider: Provider,
    job: JobPosting,
    resume: Resume,
    score: Score | None,
    kind: str,
    contact: str = "",
    relationship: str = "a former colleague",
) -> store.Generation:
    """Produce one artifact and persist it.

    One entry point for both the CLI and the web app, so a draft made in the
    browser is the same object `ce write` produces, and neither can drift into
    skipping the verification step.
    """
    known = set(settings.profile.known_skills)
    graduation = settings.profile.graduation.strftime("%B %Y")

    if kind == "tailor":
        if score is None:
            raise LookupError("this posting has not been scored yet - run `ce score`")
        advice = tailor(provider, job, resume, score, known)
        result = store.Generation(
            job_id=job.job_id,
            kind=kind,
            payload=advice.model_dump(),
            flagged=bool(advice.flagged),
            model=getattr(provider, "model", ""),
        )
    elif kind == "cover":
        result = _stored(job, kind, cover_letter(provider, job, resume, known), provider)
    elif kind == "recruiter":
        result = _stored(
            job, kind, recruiter_email(provider, job, resume, known, graduation), provider
        )
    elif kind == "referral":
        result = _stored(
            job,
            kind,
            referral_message(provider, job, resume, known, contact, relationship),
            provider,
        )
    else:
        raise ValueError(f"unknown kind {kind!r} - one of: {', '.join(store.KINDS)}")

    store.save(conn, result)
    if result.body:
        save_draft(settings, job, Draft(kind=kind, job_id=job.job_id, **_draft_fields(result)))
    return result


def _draft_fields(generation: store.Generation) -> dict:
    return {
        "subject": generation.subject,
        "body": generation.body,
        "check": Check(**generation.payload.get("check", {})),
    }


def _stored(
    job: JobPosting, kind: str, draft: Draft, provider: Provider
) -> store.Generation:
    return store.Generation(
        job_id=job.job_id,
        kind=kind,
        subject=draft.subject,
        body=draft.body,
        payload={"check": draft.check.model_dump()},
        flagged=not draft.check.clean,
        model=getattr(provider, "model", ""),
    )


def artifact_path(settings: Settings, job: JobPosting, kind: str) -> Path:
    """Where a generated draft is written. Gitignored, one folder per company."""
    stamp = datetime.utcnow().strftime("%Y%m%d")
    safe = re.sub(r"[^a-z0-9]+", "-", f"{job.company} {job.title}".lower()).strip("-")[:60]
    folder = settings.artifacts / safe
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{kind}-{stamp}.md"


def save_draft(settings: Settings, job: JobPosting, draft: Draft) -> Path:
    path = artifact_path(settings, job, draft.kind)
    warning = ""
    if not draft.check.clean:
        # The warning goes in the file, not just the terminal: the file is what
        # gets copied into an email weeks later.
        warning = (
            "> UNVERIFIED CLAIMS - check before sending\n"
            f"> skills not in your resume: {', '.join(draft.check.unsupported_skills) or 'none'}\n"
            f"> figures not in your resume: {', '.join(draft.check.unsupported_numbers) or 'none'}"
            "\n\n"
        )
    path.write_text(
        f"# {job.company} - {job.title}\n\n{job.apply_url}\n\n"
        f"{warning}**Subject:** {draft.subject}\n\n{draft.body}\n"
    )
    return path


def load_job(conn: sqlite3.Connection, prefix: str) -> tuple[JobPosting, Score | None]:
    """One posting by id prefix, with its score if it has been scored."""
    row = conn.execute(
        "SELECT * FROM jobs WHERE job_id LIKE ?", (prefix + "%",)
    ).fetchone()
    if row is None:
        raise LookupError(f"no job matching {prefix!r}")
    score_row = conn.execute(
        "SELECT * FROM scores WHERE job_id = ?", (row["job_id"],)
    ).fetchone()
    return db.row_to_posting(row), db.row_to_score(score_row) if score_row else None
