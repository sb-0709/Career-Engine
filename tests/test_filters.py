from datetime import date

import pytest

from career_engine.config import Profile
from career_engine.filters import detect_tracks, evaluate, required_years
from career_engine.models import JobPosting, RejectionReason, Source, Track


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


def test_graduation_year_mismatch(profile):
    result = evaluate(
        job("Software Engineer, New Grad", "For candidates graduating in 2029."), profile
    )
    assert RejectionReason.GRADUATION in result.reasons


# ----------------------------------------------------------------- location


def test_non_us_location_rejected(profile):
    result = evaluate(
        job("Software Engineer", "Join our team.", location="Bengaluru, India"), profile
    )
    assert RejectionReason.LOCATION in result.reasons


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
    "location",
    [
        "Amsterdam, Netherlands",
        "Aarhus, Central Denmark Region",
        "London, UK",
        "Bengaluru, India",
        "Toronto, Canada",
        "Singapore",
    ],
)
def test_foreign_office_rejected_even_when_body_mentions_us(location, profile):
    body = "Acme is headquartered in New York, United States, with offices worldwide."
    result = evaluate(job("Graduate Software Engineer", body, location=location), profile)
    assert RejectionReason.LOCATION in result.reasons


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
