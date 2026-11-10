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

All four stages are implemented. Ingestion, filtering and scoring need no
credentials at all; the Sheets sync needs a Google service account, and the
writing stage an LLM key.

| Stage | Scope | State |
| --- | --- | --- |
| 1 | Board ingestion, dedup, eligibility gate, CLI | done |
| 2 | Resume scoring, ATS keyword coverage, gap analysis | done |
| 3 | Google Sheets tracker, two-way sync, follow-ups | done |
| 4 | LLM tailoring advice, cover letters, recruiter and referral emails | done |
| 5 | Local web app: browse, generate and track in a browser | done |
| 6 | Daily unattended run on GitHub Actions, with a digest | done |

## Quick start

```bash
pip install -e ".[dev]"
ce ingest          # fetch every board in companies.yaml and apply the gate
ce list --track ml # show eligible ML roles
ce why 3f9a2b41    # explain a verdict, with the text that caused it
ce stats           # counts by track, source, and rejection reason
ce score           # rank the eligible roles against your resumes
ce show 3f9a2b41   # per-job coverage, which resume to send, what is missing
ce gaps            # which missing skill blocks the most roles
ce sync            # two-way sync with your Google Sheet
ce todo            # follow-ups that are due, and what is in flight
ce models          # model ids your LLM key can actually use
ce tailor 3f9a2b41 # how to re-cut your resume for one posting
ce write 3f9a2b41 --kind cover      # cover letter, saved as a draft
ce write 3f9a2b41 --kind recruiter  # cold email to a recruiter
ce write 3f9a2b41 --kind referral --contact Priya
ce serve           # the local web app: browse, draft, and track in a browser
ce daily           # the unattended run: ingest, enrich, score, sync, digest
ce pull            # take the database the scheduled GitHub run produced
ce prune           # discard rejected descriptions and shrink the database
```

`ce serve` pulls from Google Sheets on startup and then keeps polling every
five minutes by default, so the local app stays aligned with what you edit in
the sheet without writing anything back to it.

A representative run over the 37 boards in `companies.yaml`:

```
17843 postings fetched | 1644 eligible | 15066 filtered out

 no_track_match       10688     seniority              8248
 experience_required   7531     location               2671
 no_sponsorship         665     wrong_term              519
 clearance_required     326     degree_mismatch         316
 graduation_ineligible   96     contract_role            63
```

That ratio is the point. Roughly 90% of what these boards return is noise for
one specific candidate, and reading it manually is where a job search dies.

## How it works

```
companies.yaml ──> source adapters ──> dedup ──> eligibility gate ──> SQLite
                   greenhouse                     (deterministic)       │
                   lever                                                │
                   ashby                                                v
                   workday                                          ce list / why
                   github_list
```

**Sources.** One adapter per system. Every slug in `companies.yaml` is verified
against the live API rather than guessed.

| source | shape | notes |
| --- | --- | --- |
| `greenhouse` | one request per company | full description included |
| `lever` | one request per company | full description included |
| `ashby` | one request per company | full description included |
| `workday` | paged listing + one request per posting | slug is `tenant:wdN:site` |
| `amazon` | paged search, 100 per page | slug is a *query*; description included |
| `github_list` | one request per repo | thousands of employers, no description |
| `speedyapply` | one request per cohort file | markdown tables; reaches Google/Meta/Apple |

Four of those need explaining.

**Workday** hosts a separate tenant per employer, caps its page size at 20, and
omits the description from the listing - so a 2,000-req tenant would be 100
listing requests plus 2,000 detail requests. The listing does carry the title,
so titles are filtered *before* any description is fetched, which turns ~2,000
detail requests into a few dozen. Its rate limiting is real, and 429s are
retried with backoff.

**Amazon** runs its own search rather than a third-party board, and returns the
full description *and* the basic/preferred qualifications inline - so one page
yields 100 complete postings, no detail requests at all. The slug is a search
query rather than a company id, because that is the only lever the endpoint
offers: Amazon posts tens of thousands of warehouse and operations reqs, and
fetching all of them to discard 95% would be slow and rude. One entry per role
family instead, deduplicated on the job id.

**SpeedyApply** is a second family of community lists, and the only source here
that reaches **Google, Meta and Apple** - all three closed their public APIs,
and their career sites sit behind bot protection, so no direct adapter is
possible. Its links go to the employer's own page rather than to an aggregator.
It publishes markdown tables rather than JSON, so the table *is* the data:
rows come in two shapes (the FAANG+ and Quant sections carry a salary column,
"Other" does not) and a repeated employer is written `↳`, which is carried
down rather than read as a company called "arrow". Each repo splits into four
cohort files, named in the slug as `owner/repo@FILE.md`.

**Community lists** (SimplifyJobs, cvrve) are bot-maintained repos that watch
thousands of boards and land a new req within hours - the lowest-latency source
that exists for a new-grad search, and by far the widest reach. The cost is that
a listing has no job description, only a title and a few structured fields, so a
verdict from this source rests on less evidence than one from a board. Those
structured fields (term, degrees accepted, sponsorship) are rendered into
sentences the existing gate reads the same way it reads a real job ad, rather
than being given a second parsing path. Where the same req appears here and on a
board, dedup keeps one row.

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
| term | internships whose term *starts after you graduate* |
| graduation | a class year more than a year from yours |
| location | regions switched off in your profile (see below) |
| track | titles outside your six role families |
| age | postings older than `reject_after_days`, **off by default** (see below) |
| closed | postings no longer listed on a board that was read successfully in the last 2 days, or not confirmed by anything for 14 |
| internship | intern / co-op / apprentice titles, when `allow_internships: false` (a title that also says new grad is kept) |
| research | research / researcher / residency / fellowship titles, when `allow_research: false` |

**The internship term rule is a date comparison, not a keyword match.** An
internship is a student position, so the question is only ever "does this term
begin before I graduate?" - and a December 2026 graduate cannot take a summer
2027 internship however well it scores. Postings name their term in half a dozen
shapes ("Fall 2026", "Summer Intern 2027", "2027 Internship", "2026-2027",
or a bare "Summer Internship"), so each is resolved to an earliest start date
and compared against `profile.graduation`. Two leniencies, because a wrongly
dropped req costs more than a wrongly kept one: where several terms are named
the earliest wins, so "2026-2027" survives; and a term with no year means the
one currently running before the next one. The **title is authoritative** and
the description is consulted only when the title names no term - body prose is
full of stray season words ("spend your summer solving hard problems") and one
of those would otherwise overrule a title that says 2027.

Note that this applies to internships alone. A *full-time* "New Grad 2027" req
is exactly right for a December 2026 graduate and is not touched by it.

**Age is deliberately not a filter by default.** A board's "posted" date is when
the req was first *opened*, and employers keep evergreen pipelines open for
years: Virtu's **2027 internship** is dated 2021, Palantir's new-grad req 2009.
They are open, and the 2027 one is exactly what you want - so a naive cutoff
deletes live roles rather than stale ones. Age is already a *ranking* penalty
through `stale_after_days`, which is the safer instrument. If you would still
rather not see them, set `reject_after_days`; on the current data a 365-day
cutoff removes 184 of 1,676 roles, 180 days removes 424. There are no
exemptions, and an undated posting is aged from the day it was first seen.

Rejections are **stored, not discarded**, together with the exact sentence that
triggered them. Over-filtering is the failure mode you cannot see, so
`ce why <id>` can always show its reasoning, and `ce stats` shows whether one
rule is doing too much work.

**Storage.** SQLite is the source of truth and everything in it is disposable -
`rm career.db && ce ingest` rebuilds it - with one exception. The `applications`
table holds what no board can give back: that you applied, when, with which
resume, who replied. Ingestion never writes to it.

## The Google Sheet

`ce sync` keeps a spreadsheet you can work from on a phone in step with the
database. The sheet is split down the middle: everything left of `status` is
regenerated on every sync, and the seven columns from `status` rightwards are
yours.

The sync **pulls before it pushes** - building a new grid from a database that
has not yet seen your latest edits is exactly how a tracker loses an
application. Three rules protect that:

- a status may not move *backwards* (an accidental drag on a phone must not
  erase an interview); the rejected edit is reported, never applied silently
- a blank cell never erases a stored value
- a job you have touched stays on the sheet however far it has since fallen
  down the ranking

Columns are located by name, so reordering or inserting one in the sheet is
safe.

`sheets.limit` is how many rows to publish, best first. **0 publishes every
eligible role** - 1,679 today - which is the right setting if the sheet is
where you track everything rather than a shortlist of the top few hundred. A
sheet is created with 1,000 rows and a write past that edge is rejected rather
than growing it, so the sync now resizes the grid first; it only ever grows it,
since shrinking would delete the rows below.

Setup:

1. create a Google Cloud project, enable the Sheets and Drive APIs
2. create a service account, download a JSON key, keep it outside this repo
3. share your sheet with the service account's `client_email` as an Editor
4. point `sheets.credentials` and `sheets.spreadsheet` at them in `config.yaml`

The key is referenced by path and never committed; `.gitignore` covers the
usual filenames as a second line of defence.

`CE_SHEETS_CREDENTIALS` and `CE_SPREADSHEET` **override** `config.yaml`. That
precedence is deliberate and was learned the hard way: `config.yaml` is
committed, so the path in it is true of the laptop that wrote it, and the first
scheduled run spent ten minutes fetching every board before failing on a key
path that only existed on that laptop. Only the environment knows where the
runner put the key, so the workflow now also checks for both secrets up front
and fails in the first ten seconds if either is missing.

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

`companies.yaml` is the target list - 87 targets across AI labs, big tech,
quant, fintech, and a deliberate international tier. Adding a company is one
line; find the slug in the URL of any job link on their careers page.

Region settings can only surface what these boards hold, so international
coverage is a company-list problem rather than a filter one: `home` returns
little because few of these employers post India roles, and fixing that means
adding companies that hire there.

## The web app

`ce serve` opens `http://127.0.0.1:8000`: the ranked list with filters for
track, region, status and free text, and a page per role carrying the score,
the two kinds of skill gap, one button per artifact, and the tracker fields.

It binds localhost and has no authentication, deliberately - it serves your
resume, your notes and your application history, so it is not something to
expose. Everything it does goes through the same functions the CLI calls, so
the browser cannot take a shortcut past the verification step.

Generated drafts are stored in the database as well as written to
`artifacts/`, and revisiting a page shows the stored one rather than spending
API quota again. Regenerating is an explicit click.

## The daily run

`ce daily` is the whole pipeline in one command - ingest, enrich, re-gate,
score, sync the sheet - and it writes a digest to `artifacts/digests/`. The
digest is the point: a log saying 18,000 postings were fetched tells you
nothing, whereas *these 25 roles appeared overnight, these 3 you were pursuing
have closed, and you owe two people a reply today* is the morning's work.

Nothing in it aborts the run. A board timing out or an expired sheet
credential is recorded in the digest and the rest still happens, because a
scheduled run that throws away four good minutes of work over one bad board is
worse than useless.

**A rate-limited board is retried once, thirty seconds later.** GitHub's
runners share a much-used IP range, so Workday tenants answer 429 far more
readily there than from a laptop - the first scheduled run lost NVIDIA, Micron
and Mastercard for the day to a burst of our own making. Only 429s are retried;
a 404 is a wrong slug and will still be wrong in thirty seconds.

Two judgement calls in what it reports:

**New means new since the previous run**, not new today, so a run that gets
skipped does not create a hole. The very first run reports nothing as new,
since 1,500 rows is not a digest.

**Closed only covers roles you had marked**, and only after three days of
absence. A board that 500s for a morning would otherwise announce that its
entire company had shut down, and a digest that cries wolf stops being read.

### On GitHub Actions

`.github/workflows/daily.yml` runs it at 06:00 New York every morning, so the
ranking is fresh before you look and a sleeping laptop cannot skip it. Two
repository secrets:

| secret | what |
| --- | --- |
| `GOOGLE_SERVICE_ACCOUNT` | the whole service-account JSON, pasted |
| `SPREADSHEET_URL` | your sheet's URL |

The database is state and a runner is disposable, so it lives on an orphan
`data` branch, gzipped - **not tidiness**: raw, it had grown past GitHub's
100MB hard limit, and such a push is rejected outright. The branch is
force-pushed as a single commit, since the history of a binary that size would
grow every clone forever.

### Pruning

The obvious thing to delete is roles you have already applied to. It is the
wrong thing: they are a handful of rows, and deleting one loses the dedup key
that stops the same role being re-reported as new tomorrow.

Measuring where 109MB actually went settled it:

| | postings | description text |
| --- | ---: | ---: |
| eligible - everything you can see | 1,671 | 5MB |
| rejected - never opened again | 16,381 | **82MB** |

So `ce prune` discards the description of every *rejected* posting and runs a
`VACUUM`. Live: **113MB -> 21MB**, 5MB gzipped, with all 1,671 eligible roles
and their scores untouched. `ce daily` does it automatically at the end of a
run, after the digest and the sheet have taken what they need.

The rejected row itself stays, with its verdict and the sentence that caused
it, so `ce why` still explains the rejection and the posting is not reported as
new next week. Two consequences that needed handling:

- A blank description satisfies every rule, so a pruned row would be **promoted
  to eligible** by the next re-gate. Pruned rows are therefore skipped and keep
  their stored verdict.
- An ingest would otherwise refill the text the next morning, since most
  rejected roles are still open. It refuses to. If you loosen a filter and want
  those postings judged again, `ce prune --reset` then `ce ingest`.

`ce pull` brings that database down to your laptop. It refuses if you have
applications the runner has never seen - your application history is the one
thing in there that cannot be rebuilt, and it reaches the runner through the
sheet, so the fix is `ce sync` first.

The resumes are committed, which is what lets the runner score. That is only
acceptable while the repository is private, so the workflow's first step fails
the run if it ever finds itself on a public repo with `resumes/` present.

## The writing stage

The failure mode of a model on a resume is not bad prose, it is a confident
invention: a metric you never measured, a framework you have never opened. You
have to defend every line of this in an interview, so nothing generated is
trusted on its own. Two deterministic checks run over every output:

- **skills** - anything named that is neither in your resume nor in
  `known_skills` is flagged
- **numbers** - any figure not already in your resume is flagged, and a
  *rewritten bullet* is held to the tighter test of only reusing numbers from
  the bullet it replaces

Flagged text is shown, clearly marked, and the warning is written into the
saved file - not just the terminal - because the file is what gets copied into
an email three weeks later. Dropping it silently would hide a model that keeps
overreaching; keeping it silently would put a lie in front of a recruiter.

The deterministic analysis is handed *to* the model rather than left for it to
re-derive: it is told which required skills your resume evidences, which are
genuinely missing, and which you have declared but not written down. It is
better at rephrasing than at matching, and the code is better at matching.

**Nothing is ever sent.** Every generation is a file under `artifacts/`,
gitignored, one folder per role.

**Providers are pluggable.** `llm.provider` selects `gemini` (free tier),
`anthropic`, or `openai` - the last of which also covers Groq, OpenRouter and a
local server via `llm.base_url`. Keys come from the environment or a gitignored
`.env`, never from `config.yaml`.

## Known gaps

- Two Sigma, Citadel, Citadel Securities, Hudson River Trading and SIG run
  bespoke portals with no public board API. They need dedicated scrapers.
- No SmartRecruiters adapter yet (Canva, Wise, Freshworks, Grab).
- No Gmail integration: drafts are files, and you paste them yourself.
- Sheets sync is one-directional in one respect - deleting a row in the sheet
  does not delete the application, it reappears on the next sync.

## Tests

```bash
python -m pytest   # 287 tests, no network access required
ruff check .
```

Source adapters are tested against captured board payloads through a mock
transport, so the suite is fast and offline. The filter tests are the important
ones: each rule has both a case it must reject and a case it must not.
