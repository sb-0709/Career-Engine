"""Deterministic eligibility gate.

This runs before anything expensive. Its job is to throw away the large
majority of postings using rules that are cheap, explainable, and auditable -
so that later stages only ever see roles you could actually accept.

Every rejection records its reason and the text that triggered it. Over-filtering
is the failure mode you cannot see, so `ce why <job_id>` must always be able to
show the exact sentence that killed a posting.
"""

from __future__ import annotations

import re
from datetime import date

from .config import Profile
from .models import Eligibility, JobPosting, Region, RejectionReason, Track, Verdict

# --------------------------------------------------------------------------
# Title-level signals
# --------------------------------------------------------------------------

SENIORITY = re.compile(
    r"\b(senior|sr\.?|staff|principal|lead|manager|director|head\s+of|vp|vice\s+president|"
    r"architect|distinguished|fellow|president|chief)\b",
    re.I,
)

# "Lead" is a false positive inside these phrases.
SENIORITY_EXCEPTIONS = re.compile(
    r"\b(lead\s+generation|leading\s+edge|team\s+lead\s+support)\b", re.I
)

INTERN_TITLE = re.compile(
    r"\b(intern|internship|co-?op|apprentice|placement|summer\s+analyst)\b", re.I
)

# Research roles, by title. "Machine Learning Engineer, Research" counts too.
RESEARCH_TITLE = re.compile(r"\b(research\w*|postdoc\w*|residency|fellowship)\b", re.I)

NEW_GRAD_TITLE = re.compile(
    r"\b(new\s*grad(uate)?|university\s+grad(uate)?|campus|early\s+career|entry[- ]level|"
    r"graduate\s+(program|scheme|engineer)|associate\s+software|20\d\d\s+grad)\b",
    re.I,
)

# Non-engineering functions. These titles routinely name the technology they
# support - "Recruiter, Applied AI", "Product Manager, Machine Learning" - so a
# track keyword alone is not evidence that a role is an engineering one.
NON_ENGINEERING = re.compile(
    r"\b(recruit\w*|talent\s+(acquisition|partner)|sourcer|people\s+(ops|partner)|hr\b|"
    r"product\s+manager|product\s+owner|program\s+manager|project\s+manager|"
    r"technical\s+program\s+manager|tpm\b|product\s+marketing|"
    r"sales|account\s+(executive|manager)|business\s+development|partnerships|"
    r"customer\s+success|solutions?\s+(consultant|architect|specialist)|"
    r"specialist|consultant|adoption|evangelist|advocate|"
    r"marketing|content\s+(writer|strategist)|copywriter|communications|"
    r"designer|design\s+(lead|manager)|ux\s+research\w*|"
    r"legal|counsel|paralegal|compliance\s+officer|finance|accountant|controller|"
    r"office\s+manager|executive\s+assistant|administrative|"
    r"teacher|instructor|curriculum|"
    r"support\s+(specialist|agent)|technical\s+writer|"
    r"trust\s+and\s+safety|policy\s+(analyst|manager)|"
    r"trading\s+(operations|support)|risk\s+manager)\b",
    re.I,
)

# An engineering noun in the title outweighs a non-engineering keyword, so
# "Software Engineer, Sales Platform" survives while "Recruiter, Applied AI"
# does not.
ENGINEERING_HEAD = re.compile(
    r"\b(engineer|engineering|developer|programmer|scientist|researcher|research\s+engineer|"
    r"architect\s+engineer|sde|swe)\b",
    re.I,
)

# Titles that contain an engineering noun but are not engineering jobs.
ALWAYS_NON_ENGINEERING = re.compile(
    r"\b(sales\s+engineer|solutions?\s+engineer|pre[- ]?sales|customer\s+engineer|"
    r"support\s+engineer|field\s+engineer|recruiter|technical\s+recruiter|"
    r"engineering\s+manager|manager,?\s+engineering|director\s+of\s+engineering)\b",
    re.I,
)


def is_engineering_role(title: str) -> bool:
    """Whether a title describes a job you would actually do."""
    if ALWAYS_NON_ENGINEERING.search(title):
        return False
    if NON_ENGINEERING.search(title) and not ENGINEERING_HEAD.search(title):
        return False
    return True


TRACK_PATTERNS: dict[Track, re.Pattern[str]] = {
    Track.SWE: re.compile(
        r"\b(software\s+(engineer|developer|development)|sde|swe|backend|back[- ]end|"
        r"full[- ]?stack|frontend|front[- ]end|platform\s+engineer|infrastructure\s+engineer|"
        r"systems?\s+engineer|distributed\s+systems)\b",
        re.I,
    ),
    Track.AI: re.compile(
        r"\b(ai\s+engineer|artificial\s+intelligence|genai|generative\s+ai|llm|"
        r"applied\s+ai|ai/ml|agentic)\b",
        re.I,
    ),
    Track.ML: re.compile(
        r"\b(machine\s+learning|ml\s+engineer|mle|deep\s+learning|applied\s+scientist|"
        r"research\s+engineer|computer\s+vision|nlp|natural\s+language|speech|"
        r"recommendation|perception)\b",
        re.I,
    ),
    Track.DATA: re.compile(
        r"\b(data\s+(scientist|science|engineer|engineering|analyst)|analytics\s+engineer|"
        r"quantitative\s+analyst)\b",
        re.I,
    ),
    Track.QUANT: re.compile(
        r"\b(quant(itative)?\s+(developer|researcher|research|engineer|trader|analyst|strategist)|"
        r"quant\b|algorithmic\s+trading|systematic\s+trading|low[- ]latency)\b",
        re.I,
    ),
}

# --------------------------------------------------------------------------
# Description-level signals
# --------------------------------------------------------------------------

# "5+ years", "5-7 years", "minimum of 5 years", "at least five years"
YEARS_NUMERIC = re.compile(
    r"(?:(?:minimum|at\s+least|min\.?|over|more\s+than)\s+)?(\d{1,2})\s*(?:\+|-|\s+to\s+|–)?\s*"
    r"(?:\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b[^.\n]{0,40}?"
    r"(?:experience|exp\b|industry|professional|working|building|developing)",
    re.I,
)
_WORD_YEARS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
YEARS_WORDS = re.compile(
    r"\b(" + "|".join(_WORD_YEARS) + r")\s*\+?\s*(?:years?|yrs?)\b[^.\n]{0,40}?experience",
    re.I,
)
# Phrases that mention years but are not a requirement on the candidate.
YEARS_NEGATORS = re.compile(
    r"\b(within\s+the\s+(first|next)|over\s+the\s+(past|last|next)\s+\d+\s+years|"
    r"for\s+the\s+past|founded|in\s+business|history)\b",
    re.I,
)

NO_SPONSORSHIP = re.compile(
    r"("
    r"not\s+(?:be\s+)?(?:able|in\s+a\s+position)\s+to\s+(?:provide|offer|sponsor)[^.\n]{0,60}"
    r"(?:sponsor|visa|immigration)"
    r"|(?:do(?:es)?\s+not|will\s+not|cannot|can'?t|unable\s+to)\s+(?:currently\s+)?"
    r"(?:provide|offer|support|consider)?\s*[^.\n]{0,30}sponsor"
    r"|(?:do(?:es)?|will)\s+not[^.\n]{0,80}require\s+(?:visa\s+)?sponsorship"
    r"|no\s+(?:visa\s+)?sponsorship"
    r"|without\s+(?:the\s+need\s+for\s+)?(?:current\s+or\s+future\s+)?sponsorship"
    r"|sponsorship\s+is\s+not\s+(?:available|offered|provided)"
    r"|must\s+be\s+(?:legally\s+)?authorized\s+to\s+work[^.\n]{0,80}without\s+sponsorship"
    r"|not\s+eligible\s+for\s+(?:visa\s+)?sponsorship"
    r")",
    re.I,
)

CITIZENSHIP = re.compile(
    r"\b(u\.?s\.?\s+citizen(ship)?\s+(is\s+)?(required|only)|must\s+be\s+a\s+u\.?s\.?\s+citizen|"
    r"green\s+card\s+holder\s+only|permanent\s+resident\s+only)\b",
    re.I,
)

CLEARANCE = re.compile(
    r"\b(security\s+clearance|ts/sci|top\s+secret|secret\s+clearance|"
    r"public\s+trust|polygraph)\b",
    re.I,
)

PHD_REQUIRED = re.compile(
    r"\b(ph\.?\s?d\.?|doctorate)\b[^.\n]{0,50}\b(required|must\s+have|is\s+required)\b"
    r"|\brequire[sd]?\s+a?\s*ph\.?\s?d\.?\b"
    r"|\b(currently\s+)?(pursuing|enrolled\s+in)\s+a\s+ph\.?\s?d\.?\b",
    re.I,
)

# A PhD named in the title is a hard requirement, however the body is worded.
PHD_TITLE = re.compile(r"\b(ph\.?\s?d\.?|doctoral|postdoc\w*)\b", re.I)

# Contract, temp and agency roles. These rarely sponsor a visa and are not what
# a new-grad search is for - but "contract" also appears innocently in phrases
# like "smart contract" and "contract testing", so the patterns are specific.
CONTRACT_TITLE = re.compile(
    r"\b(contractor|contract\s+(role|position|basis)|"
    r"\d+[- ]month\s+contract|fixed[- ]term|temp(orary)?\s+(role|position|assignment)|"
    r"staff\s+aug\w*|c2c\b|w2\s+contract|freelance|part[- ]time)\b",
    re.I,
)

# Terms for internship/co-op postings. The term is resolved to a date rather
# than matched as a keyword, because the question is a date question - does it
# start before you graduate - and the shapes are too varied to enumerate.
# A season, with the year taken from a short window on either side so that
# "Summer 2027", "Summer Intern 2027" and "2027 Summer" all read alike.
SEASON = re.compile(r"\b(fall|autumn|summer|spring|winter)\b", re.I)
NEARBY_YEAR = re.compile(r"\b(20[2-3]\d)\b")
YEAR_WINDOW = 40
# A year attached to an internship with no season at all - "2027 Internship".
BARE_YEAR = re.compile(r"\b(20[2-3]\d)\b")
# First month of each term. Deliberately the earliest a term could start, so a
# borderline req is kept rather than dropped.
SEASON_MONTH = {"spring": 1, "winter": 1, "summer": 5, "fall": 8, "autumn": 8}

GRAD_YEAR = re.compile(r"\b(graduat\w+|class\s+of|degree)\b[^.\n]{0,60}\b(20[2-3]\d)\b", re.I)

# Region classification. Locations are ranked, not filtered: an international
# student can work anywhere, the tiers only differ in how much sponsorship
# friction is involved.
REGION_PATTERNS: list[tuple[Region, re.Pattern[str]]] = [
    (
        Region.HOME,
        re.compile(
            r"\b(india|bengaluru|bangalore|hyderabad|pune|mumbai|new\s+delhi|delhi|gurugram|"
            r"gurgaon|noida|chennai|kolkata|ahmedabad|jaipur)\b",
            re.I,
        ),
    ),
    (
        Region.TIER2,
        # Skilled Worker (UK), Global Talent Stream (Canada), EU Blue Card - all
        # employer-sponsored but without a lottery.
        re.compile(
            r"\b(united\s+kingdom|uk\b|england|scotland|london|manchester|cambridge,?\s*uk|"
            r"edinburgh|canada|toronto|vancouver|montreal|ottawa|waterloo,?\s*on|calgary|"
            r"ireland|dublin|netherlands|amsterdam|germany|berlin|munich|france|paris|"
            r"switzerland|zurich|geneva|sweden|stockholm|denmark|copenhagen|aarhus|"
            r"norway|oslo|spain|madrid|barcelona|portugal|lisbon|poland|warsaw|krakow|"
            r"italy|milan|rome|austria|vienna|belgium|brussels|finland|helsinki|"
            r"romania|bucharest|cluj|czech\w*|prague|brno|hungary|budapest|greece|athens|"
            r"bulgaria|sofia|croatia|zagreb|estonia|tallinn|lithuania|vilnius|latvia|riga|"
            r"slovakia|bratislava|slovenia|ljubljana|luxembourg|malta|cyprus)\b",
            re.I,
        ),
    ),
    (
        Region.TIER3,
        re.compile(
            r"\b(australia|sydney|melbourne|brisbane|new\s+zealand|auckland|singapore|"
            r"japan|tokyo|hong\s+kong|korea|seoul|taiwan|taipei|israel|tel\s+aviv|"
            r"uae|dubai|abu\s+dhabi|qatar|saudi)\b",
            re.I,
        ),
    ),
]

REMOTE = re.compile(r"\bremote\b", re.I)

# A location too vague to classify on its own, so the description gets a vote.
# Anything else - "Bucharest, Romania" - is specific and settles the question,
# even when no pattern recognises the city: company boilerplate in the
# description would otherwise drag every foreign req into the US bucket.
VAGUE_LOCATION = re.compile(
    r"^\s*$|\b(remote|hybrid|multiple|various|several|any|anywhere|global|worldwide|"
    r"north\s+america|americas|emea|apac|europe|international|flexible|tbd|"
    r"office|onsite|on-site|locations?)\b",
    re.I,
)
US_HINT = re.compile(
    r"\b(united\s+states|u\.?s\.?a?\b|usa|new\s+york|nyc|san\s+francisco|seattle|austin|boston|"
    r"chicago|los\s+angeles|mountain\s+view|sunnyvale|bellevue|redmond|menlo\s+park|palo\s+alto|"
    r"cambridge,?\s*ma|washington|denver|atlanta|dallas|houston)\b",
    re.I,
)


def _first(pattern: re.Pattern[str], text: str, window: int = 160) -> str:
    """Return the sentence fragment around a match, for the audit trail."""
    m = pattern.search(text)
    if not m:
        return ""
    start = max(0, m.start() - window // 2)
    return re.sub(r"\s+", " ", text[start : m.end() + window // 2]).strip()


def _months_after(when: date, months: int) -> date:
    month = when.month + months
    return date(when.year + (month - 1) // 12, (month - 1) % 12 + 1, when.day)


def earliest_term_start(text: str, today: date | None = None) -> tuple[date | None, str]:
    """Earliest date the internship term named in `text` could begin.

    Internship postings name their term in half a dozen shapes - "Fall 2026",
    "Summer Intern 2027", "2027 Internship", "2026-2027 ... Intern", or a bare
    "Summer Internship" with no year at all. The question being asked of all of
    them is the same and it is a date question, not a keyword one: does this
    start before you graduate?

    Two deliberate leniencies, because a wrongly dropped req is worse than a
    wrongly kept one. Where a posting names several terms the earliest wins, so
    "2026-2027" is read as possibly starting in 2026. And a term is assumed to
    begin on the first day of its earliest month.

    A season with no year means the *next* one - in August 2026, an unqualified
    "Summer Internship" is summer 2027, because summer 2026 has been and gone.

    Returns the date and the phrase it came from, or `(None, "")` when the text
    names no term at all, which is common and must not be treated as a rejection.
    """
    today = today or date.today()
    best: tuple[date, str] | None = None

    def offer(when: date, phrase: str) -> None:
        nonlocal best
        if best is None or when < best[0]:
            best = (when, phrase)

    for match in SEASON.finditer(text):
        season = match.group(1).lower()
        month = SEASON_MONTH[season]
        window = text[max(0, match.start() - YEAR_WINDOW) : match.end() + YEAR_WINDOW]
        years = [int(y) for y in NEARBY_YEAR.findall(window)]
        if years:
            offer(date(min(years), month, 1), f"{match.group(0)} {min(years)}")
        else:
            # No year given. The term meant is the one in progress, or the
            # next one if it has finished - a term is assumed to run four
            # months, so in August "fall" is this year and "spring" is next.
            when = date(today.year, month, 1)
            if _months_after(when, 4) < today:
                when = date(today.year + 1, month, 1)
            offer(when, f"{match.group(0)} (no year given, so {when.year})")

    if best is None:
        # No season named. A year on its own still dates the term: a "2027
        # Internship" is in 2027 whichever month it turns out to start.
        for match in BARE_YEAR.finditer(text):
            offer(date(int(match.group(1)), 1, 1), match.group(0))

    return best if best else (None, "")


def detect_tracks(posting: JobPosting) -> list[Track]:
    """Role families a posting belongs to, or none if it is not an engineering job.

    The department is consulted for the technology tracks but never for the
    engineering test: a recruiter sitting in the Engineering department is still
    a recruiter.
    """
    if not is_engineering_role(posting.title):
        return []
    haystack = f"{posting.title} {posting.department}"
    tracks = [t for t, pat in TRACK_PATTERNS.items() if pat.search(haystack)]
    if INTERN_TITLE.search(posting.title):
        tracks.append(Track.INTERN)
    return tracks


def classify_region(posting: JobPosting, text: str = "") -> Region:
    """Which region a posting is in, from its own location field.

    The location field is authoritative: a New York req whose description
    mentions a London office is still a New York req. Only when the location is
    uselessly vague ("North America", "Remote") is the description consulted.
    """
    location = posting.location or ""
    if US_HINT.search(location):
        return Region.US
    for region, pattern in REGION_PATTERNS:
        if pattern.search(location):
            return region
    if REMOTE.search(location):
        # A bare "Remote" with no country: US is the overwhelming default, but a
        # "Remote - Canada" was already caught by the patterns above.
        return Region.US
    if not VAGUE_LOCATION.search(location):
        # Specific but unrecognised: somewhere we have no pattern for.
        return Region.OTHER
    head = text[:1500]
    for region, pattern in REGION_PATTERNS:
        if pattern.search(head):
            return region
    if US_HINT.search(head):
        return Region.US
    return Region.OTHER


def required_years(text: str) -> tuple[int | None, str]:
    """Highest years-of-experience requirement stated in the description."""
    best: int | None = None
    evidence = ""
    for match in YEARS_NUMERIC.finditer(text):
        context = text[max(0, match.start() - 80) : match.end() + 40]
        if YEARS_NEGATORS.search(context):
            continue
        value = int(match.group(1))
        if value > 15:  # "20 years in business" style noise
            continue
        if best is None or value > best:
            best, evidence = value, re.sub(r"\s+", " ", match.group(0)).strip()
    for match in YEARS_WORDS.finditer(text):
        value = _WORD_YEARS[match.group(1).lower()]
        if best is None or value > best:
            best, evidence = value, re.sub(r"\s+", " ", match.group(0)).strip()
    return best, evidence


def evaluate(
    posting: JobPosting,
    profile: Profile,
    *,
    first_seen: date | None = None,
    closed: str = "",
) -> Eligibility:
    """Apply every rule and return a verdict with its full audit trail.

    `first_seen` stands in for the posting date when the source gave none, so an
    undated posting cannot dodge the age cutoff forever. `closed` is evidence
    that the posting has left its board; the caller decides that, because it
    needs the run history rather than the posting.
    """
    reasons: list[RejectionReason] = []
    evidence: dict[str, str] = {}
    text = posting.description or ""
    title = posting.title

    if closed:
        reasons.append(RejectionReason.CLOSED)
        evidence["closed"] = closed

    tracks = detect_tracks(posting)
    wanted = set(profile.tracks)
    if not tracks or not (set(tracks) & wanted):
        reasons.append(RejectionReason.NO_TRACK)
        evidence["track"] = title

    is_intern = Track.INTERN in tracks
    is_new_grad = bool(NEW_GRAD_TITLE.search(title))

    # Removing `intern` from the tracks is not enough on its own: "Software
    # Engineer Intern" also matches `swe`, so it would still pass the track rule.
    # A title offering both ("Intern / New Grad") is a new-grad role too.
    if not profile.allow_internships and not is_new_grad:
        hit = INTERN_TITLE.search(title)
        if hit:
            reasons.append(RejectionReason.INTERNSHIP)
            evidence["internship"] = hit.group(0)

    if not profile.allow_research:
        hit = RESEARCH_TITLE.search(title)
        if hit:
            reasons.append(RejectionReason.RESEARCH)
            evidence["research"] = hit.group(0)

    # Seniority: a new-grad or intern title overrides an incidental keyword.
    if not is_intern and not is_new_grad:
        hit = SENIORITY.search(title)
        if hit and not SENIORITY_EXCEPTIONS.search(title):
            reasons.append(RejectionReason.SENIORITY)
            evidence["seniority"] = hit.group(0)

    # Years of experience.
    years, years_text = required_years(text)
    if years is not None and years > profile.max_years_experience:
        reasons.append(RejectionReason.EXPERIENCE)
        evidence["experience"] = years_text

    # Work authorisation.
    if profile.needs_sponsorship:
        if NO_SPONSORSHIP.search(text):
            reasons.append(RejectionReason.SPONSORSHIP)
            evidence["sponsorship"] = _first(NO_SPONSORSHIP, text)
        elif CITIZENSHIP.search(text):
            reasons.append(RejectionReason.SPONSORSHIP)
            evidence["citizenship"] = _first(CITIZENSHIP, text)
    if CLEARANCE.search(text):
        reasons.append(RejectionReason.CLEARANCE)
        evidence["clearance"] = _first(CLEARANCE, text)

    # Contract and temp work. An internship is a fixed term by definition, so
    # the rule must not fire on one.
    if not profile.allow_contract and not is_intern:
        hit = CONTRACT_TITLE.search(title)
        if hit:
            reasons.append(RejectionReason.CONTRACT)
            evidence["contract"] = hit.group(0)

    # Degree.
    if PHD_TITLE.search(title):
        reasons.append(RejectionReason.DEGREE)
        evidence["degree"] = title
    elif PHD_REQUIRED.search(text):
        reasons.append(RejectionReason.DEGREE)
        evidence["degree"] = _first(PHD_REQUIRED, text)

    # Internship term: only accept a term that starts before you graduate.
    # An internship is a student position, so one beginning after your last
    # semester is not a role you can take, however well it matches otherwise.
    if is_intern:
        # The title is authoritative and the description is only consulted when
        # the title names no term. Body prose is full of stray season words -
        # "spend your summer tackling hard problems" - and under the
        # earliest-term-wins rule one of those would quietly overrule a title
        # that says 2027.
        start, phrase = earliest_term_start(title)
        if start is None:
            start, phrase = earliest_term_start(text[:2000])
        if start and start > profile.graduation:
            reasons.append(RejectionReason.TERM)
            evidence["term"] = f"{phrase} starts after you graduate ({profile.graduation})"

    # Graduation window: a req naming a class year you are not in.
    for match in GRAD_YEAR.finditer(text):
        year = int(match.group(2))
        if abs(year - profile.graduation.year) > 1:
            reasons.append(RejectionReason.GRADUATION)
            evidence["graduation"] = re.sub(r"\s+", " ", match.group(0)).strip()
            break

    # Age, only if you asked for it. No exemptions: an evergreen req first
    # posted months ago is rejected too, which is the point of setting this.
    # With no posting date, the day this engine first saw it is a lower bound
    # on its age - without that, an undated posting would never age out.
    posted = posting.posted_at or first_seen
    if profile.reject_after_days and posted:
        age = (date.today() - posted).days
        if age > profile.reject_after_days:
            reasons.append(RejectionReason.STALE)
            label = "first posted" if posting.posted_at else "first seen"
            evidence["age"] = f"{label} {posted} ({age} days ago)"

    # Location becomes a ranking, not a rejection - except for regions the
    # profile has switched off entirely.
    region = classify_region(posting, text)
    if region.value not in profile.regions:
        reasons.append(RejectionReason.LOCATION)
        evidence["location"] = f"{posting.location or 'unknown'} -> region '{region.value}'"

    verdict = Verdict.REJECTED if reasons else Verdict.ELIGIBLE
    return Eligibility(
        verdict=verdict, reasons=reasons, evidence=evidence, tracks=tracks, region=region
    )
