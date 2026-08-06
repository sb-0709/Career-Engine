"""Tests for the resume parser, the skill vocabulary, and the ranking.

Every rule gets a case it must catch and a case it must not. Over-scoring is the
failure you notice (a bad role at the top); under-scoring is the one you do not
(a good role buried at rank 900), so the negative cases matter more.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from career_engine.config import Profile
from career_engine.enrich import is_supported
from career_engine.models import JobPosting, Region, Source, Track
from career_engine.resume import Evidence, Resume, split_sections
from career_engine.scoring import (
    MIN_SIGNAL,
    UNKNOWN_PRIOR,
    Score,
    aggregate_gaps,
    confidence,
    coverage_for,
    extract_requirements,
    pick_variant,
    recency_credit,
    score,
    shrunk_coverage,
    split_description,
    split_missing,
)
from career_engine.skills import extract

RESUME = """
SANSKRITI BANSAL
EDUCATION
Columbia University, New York, NY
MS in Computer Science, Machine Learning Track
Coursework: Computer Vision, Natural Language Processing, Statistics
EXPERIENCE
Software Engineer, Fareportal
Built a RAG pipeline in Python on AWS Bedrock serving [N] engineers.
Tuned PostgreSQL queries and shipped a Flask service behind CI/CD.
PROJECTS
Malware ensemble: trained a PyTorch model and quantised it with ONNX Runtime.
TECHNICAL SKILLS
Languages: Python, Java, SQL
Cloud & DevOps: Docker, Kubernetes, Terraform
"""


def _resume(text: str = RESUME, variant: str = "ml", tmp: Path | None = None) -> Resume:
    path = (tmp or Path("/tmp")) / f"resume_{variant}.md"
    path.write_text(text)
    return Resume.load(variant, path)


def _posting(description: str, title: str = "Software Engineer", **kwargs) -> JobPosting:
    return JobPosting(
        company=kwargs.pop("company", "Acme"),
        title=title,
        description=description,
        apply_url=kwargs.pop("apply_url", "https://example.com/jobs/1"),
        source=Source.GREENHOUSE,
        **kwargs,
    )


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------


def test_aliases_collapse_to_one_canonical_skill():
    assert "kubernetes" in extract("experience with k8s in production")
    assert "kubernetes" in extract("we run Kubernetes")
    assert "machine learning" in extract("a strong ML background")


def test_java_does_not_match_javascript():
    found = extract("Strong JavaScript skills required")
    assert "javascript" in found
    assert "java" not in found


def test_unrelated_prose_yields_no_skills():
    assert extract("We are a mission-driven team that values curiosity.") == set()


# --------------------------------------------------------------------------
# Resume parsing
# --------------------------------------------------------------------------


def test_sections_are_graded_by_evidence_strength(tmp_path):
    resume = _resume(tmp=tmp_path)
    # Paid work is the strongest claim available.
    assert resume.evidence_for("rag") is Evidence.EMPLOYMENT
    assert resume.evidence_for("postgresql") is Evidence.EMPLOYMENT
    # A project is weaker than employment but stronger than a bare list.
    assert resume.evidence_for("inference optimization") is Evidence.PROJECT
    # A class you took is weaker still.
    assert resume.evidence_for("computer vision") is Evidence.COURSEWORK
    # And a skills-list mention is the weakest.
    assert resume.evidence_for("kubernetes") is Evidence.LISTED


def test_skill_takes_its_strongest_section(tmp_path):
    """Python is in both an employment bullet and the skills list."""
    assert _resume(tmp=tmp_path).evidence_for("python") is Evidence.EMPLOYMENT


def test_bullet_starting_with_a_section_word_is_not_a_heading():
    text = "EXPERIENCE\nProjects included a Kubernetes migration across 40 services."
    sections = split_sections(text)
    assert "Kubernetes" in sections[Evidence.EMPLOYMENT]
    assert Evidence.PROJECT not in sections


def test_unknown_skill_reports_no_evidence(tmp_path):
    assert _resume(tmp=tmp_path).evidence_for("cobol") is Evidence.NONE


def test_placeholders_are_surfaced(tmp_path):
    assert "[N]" in _resume(tmp=tmp_path).placeholders


def test_pdf_is_refused_with_a_reason(tmp_path):
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="lossy"):
        Resume.load("ml", pdf)


# --------------------------------------------------------------------------
# Requirement extraction
# --------------------------------------------------------------------------

JD = """
About the role
You will join a team building payments infrastructure.
Requirements
- Proficiency in Python and Go
- Experience with Kubernetes
Preferred qualifications
- Familiarity with Rust
- Exposure to Terraform
Benefits
- Free Rust-branded socks and a Terraform tattoo
"""


def test_required_and_preferred_are_separated():
    requirements = extract_requirements(_posting(JD))
    assert {"python", "go", "kubernetes"} <= requirements.required
    assert {"rust", "terraform"} <= requirements.preferred
    # A preferred skill must not also count as required.
    assert not (requirements.required & {"rust"})


def test_benefits_section_is_ignored():
    """Perks name technologies too; scoring against them is nonsense."""
    _, preferred = split_description(JD)
    assert "socks" not in preferred


def test_preferred_heading_wins_over_the_word_qualifications():
    required, preferred = split_description(
        "Minimum Qualifications\n- Python\nPreferred Qualifications\n- Rust\n"
    )
    assert "Python" in required
    assert "Rust" in preferred


def test_responsibilities_count_as_requirements():
    """"You will build services in Go" is asking for Go."""
    requirements = extract_requirements(
        _posting("What you'll do\n- Build distributed services in Go and Kubernetes\n")
    )
    assert {"go", "kubernetes"} <= requirements.required


def test_unstructured_description_falls_back_to_the_whole_text():
    requirements = extract_requirements(
        _posting("We need someone comfortable with Python and Spark.")
    )
    assert {"python", "spark"} <= requirements.required


def test_title_contributes_requirements():
    requirements = extract_requirements(_posting("", title="Machine Learning Engineer"))
    assert "machine learning" in requirements.required


# --------------------------------------------------------------------------
# Coverage and scoring
# --------------------------------------------------------------------------


def test_coverage_counts_matches_and_gaps(tmp_path):
    resume = _resume(tmp=tmp_path)
    requirements = extract_requirements(_posting(JD))
    cov, matched, missing = coverage_for(requirements, resume)
    assert "python" in matched
    assert "go" in missing
    assert 0 < cov < 1


def test_employment_evidence_beats_a_listed_skill(tmp_path):
    strong = _resume("EXPERIENCE\nBuilt services in Go.", "strong", tmp_path)
    weak = _resume("TECHNICAL SKILLS\nLanguages: Go", "weak", tmp_path)
    requirements = extract_requirements(_posting("Requirements\n- Go\n"))
    assert coverage_for(requirements, strong)[0] > coverage_for(requirements, weak)[0]


def test_thin_posting_cannot_claim_a_confident_match():
    """A description stating almost nothing is not a perfect fit - it is unknown."""
    assert confidence(0) == 0.0
    assert confidence(MIN_SIGNAL) == 1.0
    assert confidence(2) < 0.5


def test_thin_posting_scores_below_a_detailed_one(tmp_path):
    resumes = {"ml": _resume(tmp=tmp_path)}
    profile = Profile()
    common = dict(
        region=Region.US,
        tracks=[Track.SWE],
        resumes=resumes,
        profile=profile,
        today=date(2026, 1, 10),
    )
    thin = score(
        _posting("Requirements\n- Python\n", posted_at=date(2026, 1, 9)),
        job_id="thin",
        **common,
    )
    detailed = score(
        _posting(
            "Requirements\n- Python, SQL, Docker, Kubernetes, Terraform, PostgreSQL, Flask\n",
            posted_at=date(2026, 1, 9),
        ),
        job_id="rich",
        **common,
    )
    assert thin.coverage == 1.0  # honest about what it matched
    assert thin.total < detailed.total  # but not trusted
    assert thin.signal < MIN_SIGNAL


def test_silence_is_scored_as_unknown_not_as_zero_or_perfect():
    """Thin postings regress towards the middle from both directions."""
    assert shrunk_coverage(1.0, MIN_SIGNAL) == 1.0
    assert shrunk_coverage(0.0, MIN_SIGNAL) == 0.0
    assert shrunk_coverage(1.0, 0) == UNKNOWN_PRIOR  # says nothing: unknown, not perfect
    assert UNKNOWN_PRIOR < shrunk_coverage(1.0, 2) < 1.0
    assert 0.0 < shrunk_coverage(0.0, 2) < UNKNOWN_PRIOR  # a missed skill still costs


def test_description_less_posting_ranks_between_good_and_bad_matches(tmp_path):
    resumes = {"ml": _resume(tmp=tmp_path)}
    common = dict(
        region=Region.US,
        tracks=[Track.SWE],
        resumes=resumes,
        profile=Profile(),
        today=date(2026, 1, 10),
    )
    reqs = "Requirements\n- Python, SQL, Docker, Kubernetes, Terraform, PostgreSQL\n"
    silent = score(_posting("Apply on our site.", posted_at=date(2026, 1, 9)), job_id="s", **common)
    good = score(_posting(reqs, posted_at=date(2026, 1, 9)), job_id="g", **common)
    bad = score(
        _posting(
            "Requirements\n- Rust, Scala, Ruby, Kafka, Spark, Snowflake\n",
            posted_at=date(2026, 1, 9),
        ),
        job_id="b",
        **common,
    )
    assert bad.total < silent.total < good.total


def test_resume_gaps_are_separated_from_real_gaps():
    """A skill you have but never wrote down is a wording fix, not a gap."""
    on_resume, to_learn = split_missing(["kubernetes", "rust"], known=["kubernetes"])
    assert on_resume == ["kubernetes"]
    assert to_learn == ["rust"]


def test_declared_skills_are_canonicalised_and_typos_rejected():
    declared = Profile(known_skills=["K8s", "kubernetes", " Golang "]).known_skills
    assert declared == ["go", "kubernetes"]
    with pytest.raises(ValidationError, match="unknown skill"):
        Profile(known_skills=["kuberentes"])


def test_aggregate_gaps_flags_the_cheap_fixes():
    scores = [
        Score(job_id="a", total=1, variant="ml", coverage=0.0, missing=["kubernetes", "rust"]),
        Score(job_id="b", total=1, variant="ml", coverage=0.0, missing=["kubernetes"]),
    ]
    rows = aggregate_gaps(scores, known=["kubernetes"])
    assert rows[0] == ("kubernetes", 2, "cloud", True)
    assert rows[1][3] is False


def test_recency_is_worth_points():
    fresh = recency_credit(date(2026, 1, 10), 21, today=date(2026, 1, 11))
    old = recency_credit(date(2025, 12, 1), 21, today=date(2026, 1, 11))
    assert fresh == 1.0
    assert old < 0.2


def test_unknown_posting_date_is_not_punished_to_zero():
    """Several sources publish no date; zeroing them would bury a whole source."""
    assert recency_credit(None, 21) == 0.5


def test_us_outranks_an_equivalent_foreign_role(tmp_path):
    resumes = {"ml": _resume(tmp=tmp_path)}
    common = dict(
        tracks=[Track.SWE],
        resumes=resumes,
        profile=Profile(),
        today=date(2026, 1, 10),
    )
    posting = _posting(JD, posted_at=date(2026, 1, 9))
    us = score(posting, job_id="a", region=Region.US, **common)
    tier3 = score(posting, job_id="b", region=Region.TIER3, **common)
    assert us.total > tier3.total


def test_variant_with_better_coverage_is_recommended(tmp_path):
    resumes = {
        "ml": _resume("EXPERIENCE\nTrained PyTorch models, ran NLP evals.", "ml", tmp_path),
        "swe": _resume("EXPERIENCE\nBuilt Go microservices on Kubernetes.", "swe", tmp_path),
    }
    ml_role = extract_requirements(_posting("Requirements\n- PyTorch and NLP\n"))
    swe_role = extract_requirements(_posting("Requirements\n- Go and Kubernetes\n"))
    assert pick_variant(ml_role, resumes, [Track.ML])[0] == "ml"
    assert pick_variant(swe_role, resumes, [Track.SWE])[0] == "swe"


def test_ties_break_towards_the_track(tmp_path):
    """Identical coverage still reads better when the framing matches the role."""
    resumes = {
        "ml": _resume("EXPERIENCE\nWrote Python.", "ml", tmp_path),
        "swe": _resume("EXPERIENCE\nWrote Python.", "swe", tmp_path),
    }
    requirements = extract_requirements(_posting("Requirements\n- Python\n"))
    assert pick_variant(requirements, resumes, [Track.ML])[0] == "ml"
    assert pick_variant(requirements, resumes, [Track.SWE])[0] == "swe"


def test_score_components_sum_to_the_total(tmp_path):
    result = score(
        _posting(JD, posted_at=date(2026, 1, 9)),
        job_id="x",
        region=Region.US,
        tracks=[Track.SWE],
        resumes={"ml": _resume(tmp=tmp_path)},
        profile=Profile(),
        today=date(2026, 1, 10),
    )
    assert result.total == round(sum(result.components.values()))
    assert set(result.components) == {"coverage", "recency", "region", "priority"}


def test_gaps_are_counted_across_roles(tmp_path):
    resumes = {"ml": _resume(tmp=tmp_path)}
    common = dict(
        region=Region.US, tracks=[Track.SWE], resumes=resumes, profile=Profile()
    )
    scores = [
        score(_posting("Requirements\n- Go and Rust\n"), job_id="a", **common),
        score(_posting("Requirements\n- Go\n"), job_id="b", **common),
    ]
    gaps = dict((skill, count) for skill, count, _, _ in aggregate_gaps(scores))
    assert gaps["go"] == 2
    assert gaps["rust"] == 1


# --------------------------------------------------------------------------
# Enrichment
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://job-boards.greenhouse.io/stripe/jobs/6789012",
        "https://boards.greenhouse.io/stripe/jobs/6789012",
        "https://jobs.lever.co/spotify/1f2e3d4c-5b6a-7890-abcd-ef1234567890",
        "https://jobs.ashbyhq.com/openai/1f2e3d4c-5b6a-7890-abcd-ef1234567890",
        "https://jobs.smartrecruiters.com/Canva/744000012345678",
        "https://nvidia.wd5.myworkdayjobs.com/Site/job/US-CA/Engineer_JR123",
    ],
)
def test_known_boards_can_be_enriched(url):
    assert is_supported(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.tesla.com/careers/search/job/12345",
        "https://amazon.jobs/en/jobs/12345",
        "https://lifeattiktok.com/search/12345",
        "https://simplify.jobs/p/abc-123",
    ],
)
def test_unknown_boards_are_left_alone(url):
    """Better an honest empty description than a scraped guess."""
    assert not is_supported(url)


def test_single_letter_language_at_a_line_end():
    # "R" as the last item of a skills row: the pattern is anchored, so the
    # anchor has to mean end-of-line, not end-of-document.
    text = "Languages: Python, Kotlin, R\nML / AI: PyTorch"
    assert "r" in extract(text)
