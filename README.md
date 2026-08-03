# career-engine

A personal job-search pipeline. It pulls open roles directly from company ATS
boards, throws away everything you are not eligible for, and keeps what is left
in a local database you can query.

The design principle is that **finding jobs is code, not a prompt**. Anything
checkable - does this posting exist, is it still open, how many years does it
demand, does it refuse visa sponsorship - is decided by deterministic rules.
An LLM is only used later, for judgement work: fit analysis, tailoring advice,
and writing cover letters and outreach.

## Status

Stage 1 of 4 is implemented and working end to end with no credentials of any
kind.

| Stage | Scope | State |
| --- | --- | --- |
| 1 | Board ingestion, dedup, eligibility gate, CLI | done |
| 2 | Google Sheets rendering + daily digest | not started |
| 3 | LLM fit scoring, ATS keyword coverage, resume tailoring | not started |
| 4 | Cover letters, recruiter and referral emails | not started |

## Quick start

```bash
pip install -e ".[dev]"
ce ingest          # fetch every board in companies.yaml and apply the gate
ce list --track ml # show eligible ML roles
ce why 3f9a2b41    # explain a verdict, with the text that caused it
ce stats           # counts by track, source, and rejection reason
```

A representative run over the 37 boards in `companies.yaml`:

```
7271 postings fetched | 351 eligible | 6762 filtered out

 no_track_match        5183     seniority              4303
 experience_required   4183     location               1073
 no_sponsorship         369     clearance_required      258
 graduation_ineligible   87     wrong_term               28
 degree_mismatch         24
```

That ratio is the point. Roughly 97% of what a board returns is noise for one
specific candidate, and reading it manually is where a job search dies.

## How it works

```
companies.yaml ──> source adapters ──> dedup ──> eligibility gate ──> SQLite
                   greenhouse                     (deterministic)       │
                   lever                                                │
                   ashby                                                v
                                                                    ce list / why
```

**Sources.** One adapter per ATS. Each returns the full job description in the
same response as the listing, so no per-posting fetch is needed. Every slug in
`companies.yaml` is verified against the live API.

**Dedup.** The primary key is a hash of the *canonical* apply URL, with tracking
parameters (`utm_*`, `gh_src`, `ref`) stripped but identifiers (`gh_jid`) kept -
so the same posting reached two ways is one row. A secondary
company+title+location key collapses roles cross-posted to two boards.

**Eligibility gate.** Pure rules, no network, no model:

| Rule | Rejects |
| --- | --- |
| seniority | senior / staff / principal / lead / manager titles, unless the title also says new grad or intern |
| experience | a stated requirement above `max_years_experience`, ignoring "in business for 20 years" style noise |
| sponsorship | postings that explicitly refuse visa sponsorship, or require citizenship |
| clearance | security clearance, TS/SCI, polygraph |
| degree | PhD in the title, or required in the body |
| function | non-engineering roles that name a technology, e.g. "Recruiter, Applied AI" |
| contract | contractor, fixed-term, part-time and freelance postings (internships exempt) |
| term | internships for a term other than the one you can work |
| graduation | a class year more than a year from yours |
| location | regions switched off in your profile (see below) |
| track | titles outside your six role families |

Rejections are **stored, not discarded**, together with the exact sentence that
triggered them. Over-filtering is the failure mode you cannot see, so
`ce why <id>` can always show its reasoning, and `ce stats` shows whether one
rule is doing too much work.

**Storage.** SQLite is the source of truth. The Google Sheet (stage 2) will be a
rendered view that can be regenerated from it at any time, which is what makes
questions like "what was my callback rate by resume variant" answerable later.

## Configuration

`config.yaml` is your search profile - graduation date, maximum years of
experience, whether you need sponsorship, and which of the six tracks (`swe`,
`ai`, `ml`, `data`, `quant`, `intern`) to include.

**Location is a ranking, not a filter.** An international student can work in
more places than a US-only search suggests, so postings are classified into
regions and sorted by how much visa friction each involves:

| region | meaning |
| --- | --- |
| `us` | work immediately on OPT/STEM-OPT, no employer paperwork |
| `tier2` | UK, Canada, EU - sponsorship routine and lottery-free |
| `home` | country of citizenship, no visa needed |
| `tier3` | Australia, Singapore, Japan - slower, fewer new-grad reqs |
| `other` | everywhere else |

`ce list` shows US roles first, then tier2, and so on. Deleting a region from
`config.yaml` filters it out entirely.

`companies.yaml` is the target list. Adding a company is one line; find the slug
in the URL of any job link on their careers page.

## Known gaps

- Two Sigma, Citadel, Citadel Securities, Hudson River Trading and SIG run
  bespoke portals with no public board API. They need dedicated scrapers.
- Workday and SmartRecruiters adapters are not written yet; Workday in
  particular unlocks most large enterprises.
- The community new-grad GitHub lists are not ingested yet. They are the
  fastest-moving source that exists for this profile.

## Tests

```bash
pytest        # 91 tests, no network access required
ruff check .
```

Source adapters are tested against captured board payloads through a mock
transport, so the suite is fast and offline. The filter tests are the important
ones: each rule has both a case it must reject and a case it must not.
