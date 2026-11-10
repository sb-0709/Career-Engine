from datetime import date, timedelta

import pytest

from career_engine.config import Profile
from career_engine.filters import (
    classify_region,
    detect_tracks,
    earliest_term_start,
    evaluate,
    required_years,
)
from career_engine.models import JobPosting, Region, RejectionReason, Source, Track, Verdict


def job(title: str, description: str = "", location: str = "New York, NY") -> JobPosting:
    return JobPosting(
        company="Acme",
        title=title,
        location=location,
        description=description,
        apply_url=f"https://acme.com/jobs/{abs(hash(title + description)) % 10**8}",
        source=Source.GREENHOUSE,
    )


@pytest.fixture
def profile() -> Profile:
    return Profile(graduation=date(2026, 12, 31), max_years_experience=2)


# --------------------------------------------------------------- track detection


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Software Engineer, New Grad", Track.SWE),
        ("Backend Engineer", Track.SWE),
        ("Machine Learning Engineer", Track.ML),
        ("Applied Scientist, Computer Vision", Track.ML),
        ("AI Engineer - GenAI Platform", Track.AI),
        ("Data Scientist", Track.DATA),
        ("Quantitative Developer", Track.QUANT),
        ("Software Engineer Intern, Fall 2026", Track.INTERN),
    ],
)
def test_detect_tracks(title, expected):
    assert expected in detect_tracks(job(title))


def test_unrelated_title_has_no_track(profile):
    result = evaluate(job("Sales Development Representative"), profile)
    assert RejectionReason.NO_TRACK in result.reasons


# ------------------------------------------------------------------- seniority


@pytest.mark.parametrize(
    "title",
    [
        "Senior Software Engineer",
        "Sr. Machine Learning Engineer",
        "Staff Backend Engineer",
        "Principal Data Scientist",
        "Engineering Manager, Platform",
        "Director of AI",
    ],
)
def test_seniority_rejected(title, profile):
    assert RejectionReason.SENIORITY in evaluate(job(title), profile).reasons


def test_new_grad_title_survives_incidental_seniority_keyword(profile):
    # "Lead" appears but the req is explicitly a new-grad role.
    result = evaluate(job("New Grad Software Engineer, Lead Generation Team"), profile)
    assert RejectionReason.SENIORITY not in result.reasons


# --------------------------------------------------------------------- years


@pytest.mark.parametrize(
    "text,expected",
    [
        ("5+ years of experience in backend development", 5),
        ("Minimum of 7 years professional experience", 7),
        ("3-5 years experience building distributed systems", 3),
        ("At least five years of experience", 5),
        ("0-2 years of experience", 0),
        ("We are looking for curious engineers.", None),
    ],
)
def test_required_years(text, expected):
    assert required_years(text)[0] == expected


def test_company_age_is_not_an_experience_requirement():
    text = "Acme has been in business for over 20 years and has grown fast."
    assert required_years(text)[0] is None


def test_experience_gate(profile):
    result = evaluate(job("Software Engineer", "6+ years of experience required"), profile)
    assert RejectionReason.EXPERIENCE in result.reasons


def test_new_grad_band_passes(profile):
    result = evaluate(job("Software Engineer, New Grad", "0-2 years of experience"), profile)
    assert result.eligible, result.reasons


# ------------------------------------------------------------- authorisation


@pytest.mark.parametrize(
    "text",
    [
        "We are unable to provide visa sponsorship for this role.",
        "This position is not eligible for visa sponsorship.",
        "No sponsorship is available.",
        "Candidates must be authorized to work in the US without sponsorship now or in the future.",
        (
            "Candidates do not now, or in the future, require visa sponsorship "
            "including H-1B, CPT/OPT/STEM."
        ),
        "Sponsorship is not available for this position.",
    ],
)
def test_sponsorship_rejected(text, profile):
    result = evaluate(job("Software Engineer, New Grad", text), profile)
    assert RejectionReason.SPONSORSHIP in result.reasons
    assert result.evidence.get("sponsorship")


def test_sponsorship_offered_is_not_rejected(profile):
    text = "We are happy to provide visa sponsorship for exceptional candidates."
    result = evaluate(job("Software Engineer, New Grad", text), profile)
    assert RejectionReason.SPONSORSHIP not in result.reasons


def test_sponsorship_negation_with_future_language_is_rejected(profile):
    text = (
        "This position is open only to individuals eligible for employment in the United States "
        "and who do not now, or in the future, require visa sponsorship."
    )
    result = evaluate(job("Software Engineer, New Grad", text), profile)
    assert RejectionReason.SPONSORSHIP in result.reasons


def test_clearance_rejected(profile):
    result = evaluate(
        job("Software Engineer", "Active TS/SCI security clearance required."), profile
    )
    assert RejectionReason.CLEARANCE in result.reasons


def test_phd_requirement_rejected(profile):
    result = evaluate(job("Research Engineer", "A PhD in Computer Science is required."), profile)
    assert RejectionReason.DEGREE in result.reasons


# -------------------------------------------------------------------- terms


def test_summer_internship_rejected(profile):
    result = evaluate(job("Software Engineer Intern, Summer 2027"), profile)
    assert RejectionReason.TERM in result.reasons


def test_fall_2026_internship_accepted(profile):
    result = evaluate(job("Software Engineering Co-op, Fall 2026"), profile)
    assert result.eligible, result.reasons


@pytest.mark.parametrize(
    "title",
    [
        # The same term written five ways, all of them after graduation.
        "Software Engineer Intern - Media Engine - 2027 Summer",
        "Summer Intern 2027 - Quantitative Trader",
        "2027 Internship - Quantitative Trading",
        "2027 Intern Software Engineer",
        "Spring Internship, Software Engineering",
    ],
)
def test_an_internship_starting_after_graduation_is_rejected(profile, title):
    """A December 2026 graduate cannot take a 2027 internship: by then they are
    not a student, and the role is a full-time hire's job."""
    result = evaluate(job(title), profile)
    assert RejectionReason.TERM in result.reasons


def test_a_span_of_years_is_read_at_its_earliest(profile):
    """"2026-2027" can start in 2026, so it stays - a kept doubtful req costs a
    glance, a dropped one costs the role."""
    result = evaluate(job("2026-2027 Software Engineer - Intern"), profile)
    assert RejectionReason.TERM not in result.reasons


def test_an_internship_naming_no_term_is_not_rejected_for_its_term(profile):
    result = evaluate(job("Software Engineering Intern"), profile)
    assert RejectionReason.TERM not in result.reasons


def test_a_full_time_role_in_2027_is_fine(profile):
    """The term rule applies to internships only. A new-grad req starting in
    2027 is exactly right for a December 2026 graduate."""
    result = evaluate(job("New Grad 2027: Software Engineer"), profile)
    assert RejectionReason.TERM not in result.reasons


def test_the_term_rule_prefers_the_earliest_term_named(profile):
    result = evaluate(job("Summer 2027 Internship - Fall 2026 cohort also available"), profile)
    assert RejectionReason.TERM not in result.reasons


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Fall 2026 Intern", date(2026, 8, 1)),
        ("Summer Intern 2027", date(2027, 5, 1)),
        ("2027 Summer Intern", date(2027, 5, 1)),
        ("2027 Internship", date(2027, 1, 1)),
        ("Software Engineering Intern", None),
    ],
)
def test_the_term_start_is_resolved_from_any_phrasing(text, expected):
    assert earliest_term_start(text, today=date(2026, 8, 7))[0] == expected


def test_a_season_with_no_year_means_the_one_now_running_then_the_next():
    """In August, "fall" is this year's and "spring" is next year's."""
    august = date(2026, 8, 7)
    assert earliest_term_start("Fall Co-op", today=august)[0] == date(2026, 8, 1)
    assert earliest_term_start("Spring Internship", today=august)[0] == date(2027, 1, 1)


def test_graduation_year_mismatch(profile):
    result = evaluate(
        job("Software Engineer, New Grad", "For candidates graduating in 2029."), profile
    )
    assert RejectionReason.GRADUATION in result.reasons


# ----------------------------------------------------------------- location


def test_india_role_is_home_region_and_eligible(profile):
    # No visa is needed in the country of citizenship, so it is ranked, not cut.
    result = evaluate(
        job("Software Engineer", "0-2 years of experience.", location="Bengaluru, India"), profile
    )
    assert result.region is Region.HOME
    assert result.eligible, result.reasons


def test_remote_accepted(profile):
    result = evaluate(
        job("Software Engineer, New Grad", "Fully remote role.", location="Remote"), profile
    )
    assert result.eligible, result.reasons


# ------------------------------------------------------------------ evidence


def test_rejection_records_the_triggering_text(profile):
    result = evaluate(
        job("Software Engineer", "You will need 8+ years of experience in Go."), profile
    )
    assert "8" in result.evidence["experience"]


# ---------------------------------------------------- location, second pass


@pytest.mark.parametrize(
    "location,expected",
    [
        ("Chicago, IL", Region.US),
        ("London, UK", Region.TIER2),
        ("Toronto, Canada", Region.TIER2),
        ("Amsterdam, Netherlands", Region.TIER2),
        ("Aarhus, Central Denmark Region", Region.TIER2),
        ("Bengaluru, India", Region.HOME),
        ("Sydney, Australia", Region.TIER3),
        ("Singapore", Region.TIER3),
        ("Sao Paulo, Brazil", Region.OTHER),
    ],
)
def test_region_classification(location, expected):
    assert classify_region(job("Software Engineer", location=location)) is expected


def test_location_field_beats_a_us_mention_in_the_body():
    # A New York office named in the body must not turn a London req into a US one.
    body = "Acme is headquartered in New York, United States, with offices worldwide."
    assert classify_region(job("Engineer", body, location="London, UK")) is Region.TIER2


def test_vague_location_falls_back_to_the_description():
    posting = job("Software Engineer", "This role is based in Austin, TX.", location="Worldwide")
    assert classify_region(posting, posting.description) is Region.US


def test_specific_foreign_location_is_not_overridden_by_us_boilerplate():
    # Stripe's Bucharest req: every Stripe description opens with US company
    # blurb, which used to drag specific foreign locations into the US bucket.
    body = "About Stripe. Millions of companies in the United States use Stripe."
    assert classify_region(job("Engineer", body, location="Bucharest, Romania")) is Region.TIER2
    assert classify_region(job("Engineer", body, location="Nairobi, Kenya")) is Region.OTHER


def test_remote_in_a_named_country_is_not_treated_as_us():
    assert classify_region(job("Engineer", location="Remote - Canada")) is Region.TIER2
    assert classify_region(job("Engineer", location="Remote, US")) is Region.US
    assert classify_region(job("Engineer", location="Remote")) is Region.US


def test_uk_role_is_eligible_but_ranked_below_us(profile):
    result = evaluate(job("Graduate Software Engineer", "Join us.", location="London, UK"), profile)
    assert result.eligible, result.reasons
    assert result.region.rank > Region.US.rank


def test_region_switched_off_in_the_profile_is_rejected(profile):
    profile.regions = ["us"]
    result = evaluate(job("Graduate Software Engineer", "Join us.", location="London, UK"), profile)
    assert RejectionReason.LOCATION in result.reasons
    assert "tier2" in result.evidence["location"]


def test_us_city_in_a_country_named_location_still_passes(profile):
    result = evaluate(
        job("Software Engineer, New Grad", "Great team.", location="Chicago, IL, United States"),
        profile,
    )
    assert result.eligible, result.reasons


def test_phd_in_title_rejected(profile):
    result = evaluate(
        job(
            "Quantitative Researcher (Ph.D.) - 2027 Graduate Program",
            "Join us.",
            location="Chicago, IL",
        ),
        profile,
    )
    assert RejectionReason.DEGREE in result.reasons


# ------------------------------------------------- non-engineering functions


@pytest.mark.parametrize(
    "title",
    [
        "Recruiter, Applied AI",
        "Technical Recruiter, Machine Learning",
        "Product Manager, AI Platform",
        "Technical Program Manager, Machine Learning",
        "Solutions Engineer, Data Platform",
        "Sales Engineer, AI",
        "Engineering Manager, Machine Learning",
        "UX Researcher, AI Products",
    ],
)
def test_non_engineering_titles_get_no_track(title, profile):
    # These titles name the technology they support, so a track keyword alone is
    # not evidence that the job is one you would actually do.
    assert detect_tracks(job(title)) == []
    assert RejectionReason.NO_TRACK in evaluate(job(title), profile).reasons


@pytest.mark.parametrize(
    "title",
    [
        "Software Engineer, Sales Platform",
        "Machine Learning Engineer, Marketing Science",
        "Backend Engineer, Recruiting Products",
        "Data Engineer, Finance Systems",
    ],
)
def test_engineering_roles_on_business_teams_survive(title):
    # The team a role supports must not disqualify the role itself.
    assert detect_tracks(job(title)) != []


def test_recruiter_in_the_engineering_department_is_still_rejected(profile):
    # The department is consulted for technology tracks but never for the
    # engineering test.
    posting = JobPosting(
        company="Acme",
        title="Recruiter, Applied AI",
        location="San Francisco, CA",
        description="Hire engineers.",
        apply_url="https://acme.com/jobs/recruiter",
        source=Source.GREENHOUSE,
        department="Engineering",
    )
    assert detect_tracks(posting) == []
    assert RejectionReason.NO_TRACK in evaluate(posting, profile).reasons


# ----------------------------------------------------------------- contract


@pytest.mark.parametrize(
    "title",
    [
        "Data Engineer - Contractor",
        "Software Engineer (Contract Role)",
        "Backend Developer, 6-month contract",
        "ML Engineer - Fixed-Term",
        "Software Engineer, Part-Time",
        "Freelance Frontend Developer",
    ],
)
def test_contract_roles_rejected(title, profile):
    result = evaluate(job(title), profile)
    assert RejectionReason.CONTRACT in result.reasons
    assert result.evidence.get("contract")


@pytest.mark.parametrize(
    "title",
    [
        "Software Engineer, Smart Contract Platform",
        "Backend Engineer - Contract Testing Tooling",
    ],
)
def test_contract_as_a_technical_term_is_not_a_contract_role(title, profile):
    assert RejectionReason.CONTRACT not in evaluate(job(title), profile).reasons


def test_internship_is_not_treated_as_a_contract_role(profile):
    # An internship is a fixed term by definition; the rule must not fire on it.
    result = evaluate(
        job("Software Engineer Intern, Fall 2026", "Fall 2026 co-op, 6-month contract."), profile
    )
    assert RejectionReason.CONTRACT not in result.reasons


def test_contract_allowed_when_profile_opts_in(profile):
    profile.allow_contract = True
    assert (
        RejectionReason.CONTRACT not in evaluate(job("Data Engineer - Contractor"), profile).reasons
    )


def test_marketing_data_analyst_contractor_is_rejected(profile):
    # The posting that prompted both of these rules.
    result = evaluate(job("Marketing Data Analyst - Contractor"), profile)
    assert not result.eligible
    assert RejectionReason.NO_TRACK in result.reasons


# ------------------------------------------------------------ region config


def test_country_name_in_regions_is_rejected_loudly():
    # Silently ignoring "United Kingdom" would filter out every UK role with no
    # visible symptom.
    with pytest.raises(ValueError, match="unknown region"):
        Profile(regions=["us", "United Kingdom"])


def test_valid_regions_accepted():
    assert Profile(regions=["us", "tier2", "home", "tier3"]).regions == [
        "us",
        "tier2",
        "home",
        "tier3",
    ]


def _aged(days: int, title: str = "Software Engineer, New Grad") -> JobPosting:
    return JobPosting(
        job_id="x",
        source=Source.GREENHOUSE,
        company="Acme",
        title=title,
        apply_url="https://example.com/x",
        location="New York, NY",
        posted_at=date.today() - timedelta(days=days),
        description="We are hiring a software engineer.",
    )


def test_age_is_not_a_rejection_by_default():
    """A board's date is when the req opened, not whether it is still live."""
    profile = Profile(regions=["us"], resumes={})
    assert evaluate(_aged(2000), profile).verdict is Verdict.ELIGIBLE


def test_an_old_posting_is_rejected_once_you_opt_in():
    profile = Profile(regions=["us"], resumes={}, reject_after_days=365)
    verdict = evaluate(_aged(2000), profile)
    assert verdict.verdict is Verdict.REJECTED
    assert RejectionReason.STALE in verdict.reasons


def test_a_recent_posting_survives_the_age_cutoff():
    profile = Profile(regions=["us"], resumes={}, reject_after_days=365)
    assert evaluate(_aged(30), profile).verdict is Verdict.ELIGIBLE


def test_a_future_year_in_the_title_does_not_dodge_the_age_cutoff():
    """An age cutoff with exemptions let years-old evergreen reqs through."""
    profile = Profile(
        regions=["us"], resumes={}, reject_after_days=30, graduation=date(2026, 12, 31)
    )
    posting = _aged(400, title="Software Engineer, New Grad 2027")
    assert RejectionReason.STALE in evaluate(posting, profile).reasons


def test_an_undated_posting_is_aged_from_when_it_was_first_seen():
    profile = Profile(regions=["us"], resumes={}, reject_after_days=30)
    posting = _aged(0).model_copy(update={"posted_at": None})
    old = evaluate(posting, profile, first_seen=date.today() - timedelta(days=45))
    assert RejectionReason.STALE in old.reasons
    assert "first seen" in old.evidence["age"]
    fresh = evaluate(posting, profile, first_seen=date.today() - timedelta(days=5))
    assert RejectionReason.STALE not in fresh.reasons


def test_closed_evidence_rejects_the_posting(profile):
    result = evaluate(job("Software Engineer, New Grad"), profile, closed="gone since 2026-11-01")
    assert result.verdict is Verdict.REJECTED
    assert result.reasons == [RejectionReason.CLOSED]


# ------------------------------------------------------- internships and research


@pytest.fixture
def full_time_only() -> Profile:
    return Profile(
        graduation=date(2026, 12, 31), allow_internships=False, allow_research=False
    )


@pytest.mark.parametrize(
    "title",
    [
        "Software Engineer Intern",
        "Machine Learning Internship - Summer 2026",
        "Data Science Co-op",
        "Software Engineering Apprentice",
    ],
)
def test_internships_are_rejected_when_switched_off(full_time_only, title):
    """Every one of these also matches a non-intern track, so the track rule
    alone would have let them through."""
    result = evaluate(job(title), full_time_only)
    assert RejectionReason.INTERNSHIP in result.reasons


def test_an_intern_or_new_grad_title_is_kept(full_time_only):
    result = evaluate(job("Software Engineer - Intern / New Grad"), full_time_only)
    assert RejectionReason.INTERNSHIP not in result.reasons


@pytest.mark.parametrize(
    "title",
    [
        "Research Engineer, Pretraining",
        "Research Scientist, NLP",
        "Quantitative Researcher",
        "Machine Learning Engineer, Research",
        "AI Residency Program",
    ],
)
def test_research_roles_are_rejected_when_switched_off(full_time_only, title):
    assert RejectionReason.RESEARCH in evaluate(job(title), full_time_only).reasons


@pytest.mark.parametrize(
    "title", ["Applied Scientist", "Machine Learning Engineer", "Data Scientist, New Grad"]
)
def test_applied_roles_are_not_research(full_time_only, title):
    assert RejectionReason.RESEARCH not in evaluate(job(title), full_time_only).reasons


def test_internships_and_research_are_allowed_by_default(profile):
    assert evaluate(job("Research Engineer Intern, Fall 2026"), profile).eligible


@pytest.mark.parametrize(
    "title,engineering",
    [
        ("Adoption Specialist - Infrastructure & Agentic", False),
        ("Generative AI Consultant", False),
        ("Consultant Data Engineer", True),
        ("Specialist - Data Engineer - Python", True),
    ],
)
def test_specialists_and_consultants_need_an_engineering_noun(title, engineering):
    from career_engine.filters import is_engineering_role

    assert is_engineering_role(title) is engineering
