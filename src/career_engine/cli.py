"""Command line interface: `ce ingest`, `ce list`, `ce why`, `ce sync`, `ce todo`."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import daily as daily_mod
from . import db, tracker, writer
from . import sheets as sheets_mod
from .config import DEFAULT_COMPANIES, DEFAULT_CONFIG, Settings
from .enrich import enrich as run_enrich
from .llm import LLMError
from .models import Track
from .pipeline import ingest as run_ingest
from .pipeline import reevaluate as run_reevaluate
from .pipeline import rescore as run_rescore
from .scoring import MIN_SIGNAL, aggregate_gaps, extract_requirements, split_missing
from .skills import FAMILY_OF, TAXONOMY

app = typer.Typer(add_completion=False, help="Personal job-search engine.")
console = Console()


def _settings(config: Path, companies: Path) -> Settings:
    return Settings.load(config, companies)


@app.command()
def ingest(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Fetch every configured board, dedup, and apply the eligibility gate."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")
    settings = _settings(config, companies)
    if not settings.companies:
        console.print(f"[red]No companies configured in {companies}[/red]")
        raise typer.Exit(1)

    console.print(f"Fetching {len(settings.companies)} boards...")
    report = run_ingest(settings)

    console.print(
        f"\n[bold]{report.fetched}[/bold] postings fetched | "
        f"[bold green]{report.new_jobs}[/bold green] new | "
        f"[bold cyan]{report.eligible}[/bold cyan] eligible | "
        f"[dim]{report.rejected} filtered out[/dim]"
    )
    if report.scored:
        console.print(f"[dim]{report.scored} scored against your resumes[/dim]")
    elif not settings.profile.resumes:
        console.print(
            "[yellow]No resumes configured - add profile.resumes to config.yaml "
            "to rank these by fit.[/yellow]"
        )
    if report.reasons:
        table = Table(title="Why postings were filtered out", show_edge=False)
        table.add_column("Reason")
        table.add_column("Count", justify="right")
        for reason, count in sorted(report.reasons.items(), key=lambda kv: -kv[1]):
            table.add_row(reason, str(count))
        console.print(table)
    if report.failures:
        console.print("\n[yellow]Boards that failed:[/yellow]")
        for name, err in report.failures:
            console.print(f"  {name}: {err}")


@app.command("list")
def list_jobs(
    track: str = typer.Option(None, "--track", help="swe|ai|ml|data|quant|intern"),
    region: str = typer.Option(None, "--region", help="us|tier2|home|tier3|other"),
    sort: str = typer.Option("score", "--sort", help="score|region"),
    min_score: int = typer.Option(0, "--min-score"),
    limit: int = typer.Option(40, "--limit"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Show eligible postings, best fit first."""
    settings = _settings(config, companies)
    selected = Track(track) if track else None
    with db.connect(settings.db_path) as conn:
        rows = db.eligible_jobs(conn, selected, order=sort)
    if region:
        rows = [r for r in rows if r["region"] == region]
    if min_score:
        rows = [r for r in rows if (r["total"] or 0) >= min_score]

    table = Table(show_lines=False)
    table.add_column("id", style="dim", no_wrap=True)
    table.add_column("fit", justify="right", no_wrap=True)
    table.add_column("cv", justify="right", no_wrap=True)
    table.add_column("use", no_wrap=True)
    table.add_column("company")
    table.add_column("title")
    table.add_column("location")
    table.add_column("region", no_wrap=True)
    table.add_column("posted", no_wrap=True)
    table.add_column("tracks", style="cyan")
    for row in rows[:limit]:
        where = row["region"]
        total = row["total"]
        table.add_row(
            row["job_id"][:8],
            _fit(total),
            _coverage(row["coverage"], row["signal"]),
            row["variant"] or "-",
            row["company"],
            row["title"][:52],
            (row["location"] or "")[:24],
            f"[green]{where}[/green]" if where == "us" else f"[yellow]{where}[/yellow]",
            row["posted_at"] or "-",
            ",".join(json.loads(row["tracks"])),
        )
    console.print(table)
    console.print(f"{len(rows)} eligible postings")


def _coverage(coverage: float | None, signal: int | None) -> str:
    """Coverage, flagged with a `?` when the posting stated too little to judge."""
    if coverage is None:
        return "-"
    thin = "?" if (signal or 0) < MIN_SIGNAL else ""
    return f"{coverage:.0%}{thin}"


def _fit(total: int | None) -> str:
    if total is None:
        return "[dim]-[/dim]"
    colour = "green" if total >= 60 else "yellow" if total >= 45 else "dim"
    return f"[{colour}]{total}[/{colour}]"


@app.command()
def score(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Re-score stored postings against your resumes, without refetching."""
    settings = _settings(config, companies)
    if not settings.profile.resumes:
        console.print("[red]No resumes configured. Add to config.yaml:[/red]")
        console.print(
            "  profile:\n    resumes:\n      ml: Resume_ML.docx\n      swe: Resume_SWE.docx"
        )
        raise typer.Exit(1)
    count, resumes = run_rescore(settings)
    if not resumes:
        missing = ", ".join(str(p) for p in settings.profile.resumes.values())
        console.print(f"[red]None of the configured resumes exist: {missing}[/red]")
        raise typer.Exit(1)

    table = Table(title="Resumes loaded", show_edge=False)
    table.add_column("variant")
    table.add_column("skills", justify="right")
    table.add_column("from employment", justify="right")
    table.add_column("placeholders", justify="right")
    for variant, resume in sorted(resumes.items()):
        employment = sum(1 for e in resume.skills.values() if e >= 4)
        holes = len(resume.placeholders)
        table.add_row(
            variant,
            str(len(resume.skills)),
            str(employment),
            f"[red]{holes}[/red]" if holes else "0",
        )
    console.print(table)
    console.print(f"{count} postings scored")
    for variant, resume in sorted(resumes.items()):
        if resume.placeholders:
            # Rich would read the brackets as its own markup and swallow them.
            holes = escape(", ".join(resume.placeholders))
            console.print(f"[yellow]{variant}: unfilled placeholders {holes}[/yellow]")


@app.command()
def enrich(
    limit: int = typer.Option(None, "--limit", help="stop after this many postings"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Fetch real descriptions for postings that arrived without one, then re-gate.

    The community lists carry no job description, which leaves those roles
    unrankable. Their links point at real ATS boards, so the text can be
    fetched from the same public endpoints the adapters already use.
    """
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")
    settings = _settings(config, companies)
    attempted, filled = run_enrich(settings, limit)
    if not attempted:
        console.print("Nothing to enrich - every eligible posting already has a description.")
        raise typer.Exit(0)
    console.print(f"{filled} of {attempted} descriptions fetched")

    report = run_reevaluate(settings)
    console.print(
        f"re-gated: [bold cyan]{report.eligible}[/bold cyan] eligible | "
        f"[dim]{report.rejected} filtered out[/dim] | {report.scored} scored"
    )


@app.command()
def show(
    job_id: str,
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Full fit breakdown for one posting: score, resume to use, keyword gaps."""
    settings = _settings(config, companies)
    with db.connect(settings.db_path) as conn:
        row = conn.execute(
            """SELECT j.*, e.region, e.tracks, s.* FROM jobs j
               LEFT JOIN eligibility e ON e.job_id = j.job_id
               LEFT JOIN scores s ON s.job_id = j.job_id
               WHERE j.job_id LIKE ?""",
            (job_id + "%",),
        ).fetchone()
    if row is None:
        console.print(f"[red]No posting matching {job_id}[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]{row['company']} - {row['title']}[/bold]")
    console.print(
        f"{row['location'] or 'n/a'} | {row['region']} | posted {row['posted_at'] or '?'}"
    )
    console.print(row["apply_url"])
    if row["total"] is None:
        console.print("[yellow]Not scored. Run `ce score`.[/yellow]")
        raise typer.Exit(0)

    console.print(
        f"\nfit [bold]{row['total']}[/bold]/100 | "
        f"keyword coverage [bold]{row['coverage']:.0%}[/bold] of {row['signal']} required | "
        f"send the [bold]{row['variant']}[/bold] resume"
    )
    if row["signal"] < MIN_SIGNAL:
        console.print(
            f"[yellow]Thin posting: only {row['signal']} requirements stated, so the "
            "coverage figure is weak evidence and the score is discounted. "
            "Open the link before trusting it.[/yellow]"
        )
    parts = json.loads(row["components"])
    console.print("[dim]" + "  ".join(f"{k} {v}" for k, v in parts.items()) + "[/dim]")

    matched = json.loads(row["matched"])
    missing = json.loads(row["missing"])
    missing_pref = json.loads(row["missing_preferred"])
    if matched:
        console.print(f"\n[green]covered ({len(matched)})[/green]: {', '.join(matched)}")
    known = settings.profile.known_skills
    on_resume, to_learn = split_missing(missing, known)
    if on_resume:
        console.print(
            f"\n[yellow]add to your resume ({len(on_resume)})[/yellow]: "
            f"{', '.join(on_resume)}"
        )
        console.print(
            "[dim]you declared these in known_skills, so the resume - not you - is "
            "what fails this posting. Cheapest fix there is.[/dim]"
        )
    if to_learn:
        console.print(
            f"[red]missing required ({len(to_learn)})[/red]: {', '.join(to_learn)}"
        )
        if not known:
            console.print(
                "[dim]known_skills is empty in config.yaml, so anything you know but "
                "never wrote down is being counted against you here.[/dim]"
            )
    if missing_pref:
        pref_have, pref_learn = split_missing(missing_pref, known)
        if pref_have:
            console.print(f"[yellow]preferred, and you have it[/yellow]: {', '.join(pref_have)}")
        if pref_learn:
            console.print(f"[dim]missing preferred: {', '.join(pref_learn)}[/dim]")

    posting = db.row_to_posting(row)
    requirements = extract_requirements(posting)
    console.print(
        f"\n[dim]{len(requirements.required)} required and "
        f"{len(requirements.preferred)} preferred skills parsed from the posting[/dim]"
    )


@app.command()
def gaps(
    track: str = typer.Option(None, "--track", help="swe|ai|ml|data|quant|intern"),
    limit: int = typer.Option(20, "--limit"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Skills your resume is missing most often, counted across eligible roles."""
    settings = _settings(config, companies)
    selected = Track(track) if track else None
    with db.connect(settings.db_path) as conn:
        wanted = {r["job_id"] for r in db.eligible_jobs(conn, selected)}
        scores = [s for s in db.all_scores(conn) if s.job_id in wanted]
    if not scores:
        console.print("[yellow]Nothing scored yet. Run `ce score`.[/yellow]")
        raise typer.Exit(0)

    known = settings.profile.known_skills
    rows = aggregate_gaps(scores, limit, known)
    table = Table(title=f"Missing across {len(scores)} eligible roles", show_edge=False)
    table.add_column("skill")
    table.add_column("family", style="dim")
    table.add_column("roles blocked", justify="right")
    table.add_column("fix")
    for skill, count, family, on_resume in rows:
        fix = (
            "[yellow]add to resume[/yellow]" if on_resume else "[red]learn / skip[/red]"
        )
        table.add_row(skill, family, str(count), fix)
    console.print(table)
    cheap = sum(count for _, count, _, flag in rows if flag)
    if cheap:
        console.print(
            f"[yellow]{cheap} role-blocks are resume wording, not real gaps.[/yellow]"
        )
    if not known:
        console.print(
            "[dim]known_skills is empty in config.yaml, so every gap above is being "
            "treated as something you cannot do. List what you actually know "
            "(`ce vocab` shows the names) and this splits into 'reword the resume' "
            "and 'go and learn it'.[/dim]"
        )


@app.command()
def vocab(
    family: str = typer.Option(None, "--family", help="language|ml|data|backend|..."),
) -> None:
    """Every skill name the engine can match, for filling in known_skills."""
    table = Table(show_edge=False)
    table.add_column("family", style="dim")
    table.add_column("skills")
    for name, members in sorted(TAXONOMY.items()):
        if family and name != family:
            continue
        table.add_row(name, ", ".join(sorted(members)))
    console.print(table)
    console.print(f"[dim]{len(FAMILY_OF)} skills. Aliases work too: k8s, golang, ML, cpp.[/dim]")


@app.command()
def why(
    job_id: str,
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Explain the eligibility verdict for one posting, with the text that caused it."""
    settings = _settings(config, companies)
    with db.connect(settings.db_path) as conn:
        row = conn.execute(
            """SELECT j.*, e.verdict, e.reasons, e.evidence, e.tracks, e.region
               FROM jobs j LEFT JOIN eligibility e ON e.job_id = j.job_id
               WHERE j.job_id LIKE ?""",
            (job_id + "%",),
        ).fetchone()
    if row is None:
        console.print(f"[red]No posting matching {job_id}[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]{row['company']} - {row['title']}[/bold]")
    console.print(f"{row['location'] or 'n/a'} | posted {row['posted_at'] or 'unknown'}")
    console.print(row["apply_url"])
    console.print(f"tracks: {', '.join(json.loads(row['tracks'] or '[]')) or 'none'}")
    console.print(f"region: {row['region'] or 'unknown'}")
    verdict = row["verdict"] or "not evaluated"
    colour = "green" if verdict == "eligible" else "red"
    console.print(f"verdict: [{colour}]{verdict}[/{colour}]")
    for reason in json.loads(row["reasons"] or "[]"):
        console.print(f"  - {reason}")
    for key, text in json.loads(row["evidence"] or "{}").items():
        console.print(f"    [dim]{key}:[/dim] {text}")


@app.command()
def stats(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Counts by track, source, and rejection reason."""
    settings = _settings(config, companies)
    with db.connect(settings.db_path) as conn:
        total = conn.execute("SELECT COUNT(*) c FROM jobs").fetchone()["c"]
        rows = conn.execute("SELECT verdict, reasons, tracks, region FROM eligibility").fetchall()
        by_source = conn.execute(
            "SELECT source, COUNT(*) c FROM jobs GROUP BY source ORDER BY c DESC"
        ).fetchall()

    tracks: dict[str, int] = {}
    reasons: dict[str, int] = {}
    regions: dict[str, int] = {}
    eligible = 0
    for row in rows:
        if row["verdict"] == "eligible":
            eligible += 1
            regions[row["region"]] = regions.get(row["region"], 0) + 1
            for t in json.loads(row["tracks"]):
                tracks[t] = tracks.get(t, 0) + 1
        for r in json.loads(row["reasons"]):
            reasons[r] = reasons.get(r, 0) + 1

    console.print(
        f"[bold]{total}[/bold] postings stored, [bold cyan]{eligible}[/bold cyan] eligible"
    )
    for title, data in (
        ("Eligible by track", tracks),
        ("Eligible by region", regions),
        ("Rejections by reason", reasons),
        ("Postings by source", {r["source"]: r["c"] for r in by_source}),
    ):
        if not data:
            continue
        table = Table(title=title, show_edge=False)
        table.add_column("key")
        table.add_column("count", justify="right")
        for key, count in sorted(data.items(), key=lambda kv: -kv[1]):
            table.add_row(key, str(count))
        console.print(table)


@app.command()
def sync(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
    limit: int = typer.Option(0, "--limit", help="Rows to publish (0 = the configured limit)"),
) -> None:
    """Two-way sync with your Google Sheet: your edits down, the ranking up."""
    settings = _settings(config, companies)
    db.init(settings.db_path)
    try:
        report = sheets_mod.sync(settings, limit=limit or settings.sheets.limit)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(
        f"[bold green]{report.pulled}[/bold green] rows read from the sheet | "
        f"[bold cyan]{report.pushed}[/bold cyan] rows written"
    )
    if report.withheld:
        # A short sheet otherwise looks like data loss rather than a setting.
        console.print(
            f"[yellow]{report.withheld} more eligible roles were not published: "
            f"sheets.limit is {limit or settings.sheets.limit}. Set it to 0 in "
            "config.yaml to publish every one.[/yellow]"
        )
    for note in report.conflicts:
        # Never silent: a rejected edit you do not know about is worse than one
        # that was applied.
        console.print(f"[yellow]kept existing value - {escape(note)}[/yellow]")


@app.command("todo")
def todo(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Follow-ups that are due, and what you have in flight."""
    settings = _settings(config, companies)
    db.init(settings.db_path)
    with db.connect(settings.db_path) as conn:
        due = sheets_mod.due_follow_ups(conn)
        counts: dict[str, int] = {}
        for record in tracker.load(conn).values():
            if record.status:
                counts[record.status] = counts.get(record.status, 0) + 1
        titles = {
            row["job_id"]: f"{row['company']} - {row['title']}"
            for row in conn.execute("SELECT job_id, company, title FROM jobs")
        }

    if counts:
        table = Table(title="In flight", show_edge=False)
        table.add_column("status")
        table.add_column("count", justify="right")
        for status in tracker.STATUSES:
            if counts.get(status):
                table.add_row(status, str(counts[status]))
        console.print(table)
    if not due:
        console.print("[dim]No follow-ups due.[/dim]")
        return
    table = Table(title="Follow up today", show_edge=False)
    table.add_column("due")
    table.add_column("job")
    table.add_column("status")
    table.add_column("contact")
    for record in sorted(due, key=lambda a: a.follow_up_on or date.max):
        table.add_row(
            record.follow_up_on.isoformat() if record.follow_up_on else "",
            titles.get(record.job_id, record.job_id),
            record.status,
            record.contact,
        )
    console.print(table)


@app.command()
def models(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Model ids your key can actually use, asked of the provider itself.

    Which models a key can see depends on the provider and on when the key was
    created, so this asks rather than assumes.
    """
    from .llm import build as build_provider

    settings = _settings(config, companies)
    provider = build_provider(settings.llm)
    try:
        available = provider.models()
    except LLMError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(1) from exc

    console.print(
        f"[bold]{provider.name}[/bold] - currently using [cyan]{provider.model}[/cyan]"
    )
    for name in available:
        marker = "[green]*[/green]" if name == provider.model else " "
        console.print(f" {marker} {name}")
    if provider.model not in available:
        console.print(
            f"\n[yellow]{provider.model} is not in that list - set llm.model in "
            "config.yaml to one that is.[/yellow]"
        )


def _writing_context(settings: Settings, job_id: str, variant: str = ""):
    """The job, the right resume, its score, and a configured provider."""
    from .llm import build as build_provider
    from .resume import load_resumes

    with db.connect(settings.db_path) as conn:
        try:
            job, score = writer.load_job(conn, job_id)
        except LookupError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
    resumes = load_resumes(settings.profile.resumes)
    if not resumes:
        console.print("[red]No resumes configured - set profile.resumes in config.yaml.[/red]")
        raise typer.Exit(1)
    # The scorer already worked out which variant covers this posting better;
    # overriding it should be deliberate, not the default.
    name = variant or (score.variant if score else "") or next(iter(resumes))
    if name not in resumes:
        console.print(f"[red]No resume variant {name!r} - have: {', '.join(resumes)}[/red]")
        raise typer.Exit(1)
    return job, resumes[name], score, build_provider(settings.llm)


def _report_check(check: writer.Check) -> None:
    if check.clean:
        console.print("[green]checked: every claim is backed by your resume[/green]")
        return
    console.print("[yellow]unverified claims - fix these before sending:[/yellow]")
    if check.unsupported_skills:
        console.print(f"  skills not in your resume: {', '.join(check.unsupported_skills)}")
    if check.unsupported_numbers:
        console.print(f"  figures not in your resume: {', '.join(check.unsupported_numbers)}")


@app.command()
def tailor(
    job_id: str = typer.Argument(..., help="Job id or a unique prefix"),
    variant: str = typer.Option("", "--variant", help="Force a resume variant"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """How to re-cut your resume for one posting, without inventing anything."""
    settings = _settings(config, companies)
    job, resume, score, provider = _writing_context(settings, job_id, variant)
    if score is None:
        console.print("[yellow]This job has not been scored - run `ce score` first.[/yellow]")
        raise typer.Exit(1)
    with db.connect(settings.db_path) as conn:
        try:
            result = writer.generate(
                conn, settings, provider, job, resume, score, "tailor"
            )
        except (LLMError, ValueError, LookupError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(1) from exc
    advice = writer.Tailoring(**result.payload)

    console.print(f"[bold]{job.company}[/bold] - {job.title}  [dim]({advice.variant} resume)[/dim]")
    console.print(f"\n{escape(advice.summary)}\n")
    if advice.emphasise:
        console.print("[bold]Lead with[/bold]")
        for item in advice.emphasise:
            console.print(f"  - {escape(item)}")
    for edit in advice.bullets:
        console.print(f"\n[dim]{escape(edit.original)}[/dim]")
        colour = "green" if edit.check.clean else "yellow"
        console.print(f"[{colour}]-> {escape(edit.rewritten)}[/{colour}]")
        if edit.reason:
            console.print(f"   [dim]{escape(edit.reason)}[/dim]")
        if not edit.check.clean:
            _report_check(edit.check)
    if advice.add_keywords:
        words = escape(", ".join(advice.add_keywords))
        console.print(f"\n[bold]Keywords to work in:[/bold] {words}")
    if advice.honest_gaps:
        console.print("\n[bold]Cannot be claimed from this resume[/bold]")
        for gap in advice.honest_gaps:
            console.print(f"  - {escape(gap)}")
    if advice.flagged:
        console.print(
            f"\n[yellow]{advice.flagged} rewritten bullet(s) added something your resume "
            "does not support - do not use those as written.[/yellow]"
        )


@app.command()
def write(
    job_id: str = typer.Argument(..., help="Job id or a unique prefix"),
    kind: str = typer.Option("cover", "--kind", help="cover | recruiter | referral"),
    contact: str = typer.Option("", "--contact", help="Name, for a referral"),
    relationship: str = typer.Option(
        "a former colleague", "--relationship", help="How you know them"
    ),
    variant: str = typer.Option("", "--variant"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Draft a cover letter, recruiter email, or referral request.

    Always a draft on disk. Nothing is ever sent.
    """
    settings = _settings(config, companies)
    job, resume, score, provider = _writing_context(settings, job_id, variant)
    # Through the same entry point the web app uses, so a draft made either way
    # is stored once and shows up in both.
    with db.connect(settings.db_path) as conn:
        try:
            result = writer.generate(
                conn, settings, provider, job, resume, score, kind, contact, relationship
            )
        except (LLMError, ValueError, LookupError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(1) from exc

    console.print(f"[bold]Subject:[/bold] {escape(result.subject)}\n")
    console.print(escape(result.body))
    console.print()
    _report_check(writer.Check(**result.payload.get("check", {})))
    console.print(f"[dim]saved to {writer.artifact_path(settings, job, kind)}[/dim]")


@app.command()
def daily(
    no_enrich: bool = typer.Option(False, "--no-enrich"),
    no_sync: bool = typer.Option(False, "--no-sync"),
    no_prune: bool = typer.Option(False, "--no-prune", help="Keep rejected descriptions"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """The unattended run: ingest, enrich, score, sync, and write a digest.

    Built for a scheduler. A failing board or an expired sheet credential is
    reported in the digest rather than losing the rest of the run.
    """
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")
    settings = _settings(config, companies)
    digest = daily_mod.run(
        settings,
        enrich=not no_enrich,
        sync=not no_sync,
        prune_after=not no_prune,
        # The run takes minutes, nearly all of it waiting on other people's
        # servers. Silence for that long reads as a hang.
        on_step=lambda step: console.print(f"[dim]{escape(step)}...[/dim]"),
    )
    path = daily_mod.save(settings, digest)
    console.print(daily_mod.render(digest))
    console.print(f"[dim]saved to {path}[/dim]")
    if digest.errors:
        # A non-zero exit is what makes a scheduled run visible as failed.
        raise typer.Exit(1)


@app.command()
def prune(
    reset: bool = typer.Option(
        False, "--reset", help="Un-prune, so the next ingest refetches descriptions"
    ),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Discard the descriptions of rejected postings and shrink the database.

    The roles you have applied to are not what fills the file: on a real run,
    82 of 87MB of description text belonged to postings the gate rejected, and
    only 5MB to roles you can see. Rejected rows keep their verdict and the
    sentence that caused it, so `ce why` still works - only the body goes.

    Use `--reset` after loosening a filter, so the next `ce ingest` fetches
    those descriptions again and re-gates them properly.
    """
    settings = _settings(config, companies)
    if reset:
        with db.connect(settings.db_path) as conn:
            count = conn.execute("UPDATE jobs SET pruned = 0 WHERE pruned = 1").rowcount
        console.print(f"{count} postings un-pruned - run `ce ingest` to refetch them.")
        return

    report = daily_mod.prune(settings)
    console.print(
        f"{report.postings} rejected postings cleared, "
        f"{report.freed / 1e6:.0f}MB of text discarded."
    )
    console.print(
        f"database {report.before / 1e6:.0f}MB -> [green]{report.after / 1e6:.0f}MB[/green]"
    )


@app.command()
def pull(
    force: bool = typer.Option(False, "--force", help="Pull even with unsynced applications"),
    branch: str = typer.Option("data", "--branch"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Take the database the scheduled GitHub run produced.

    Everything except your application history is disposable, so pulling is
    normally free - but the runner has never seen a status you set locally and
    did not sync, so that case stops and says so.
    """
    settings = _settings(config, companies)
    unsynced = daily_mod.unsynced_applications(settings)
    if unsynced and not force:
        console.print(
            f"[yellow]{len(unsynced)} application(s) exist only in your local "
            "database. Run `ce sync` first so the scheduled run can see them, "
            "or `ce pull --force` to overwrite.[/yellow]"
        )
        for line in unsynced[:10]:
            console.print(f"  {escape(line)}")
        raise typer.Exit(1)

    backup = daily_mod.pull(settings, branch)
    console.print(f"[green]pulled[/green] - previous database kept at {backup}")


@app.command()
def serve(
    port: int = typer.Option(8000, "--port"),
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Leave as localhost: there is no authentication"
    ),
    refresh_interval: int = typer.Option(
        300,
        "--refresh-interval",
        help="Seconds between automatic Google Sheets refreshes; 0 disables polling",
    ),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Open the local web app: browse ranked roles and draft per job."""
    from .web import serve as run_server

    if host not in ("127.0.0.1", "localhost"):
        # It serves your resume, your application history and your notes, with
        # no login. Exposing it is not a supported configuration.
        console.print(
            f"[yellow]Binding {host} exposes your resume and application history "
            "to your network - there is no authentication.[/yellow]"
        )
    console.print(f"[bold]http://{host}:{port}[/bold]  (ctrl-c to stop)")
    run_server(
        host=host,
        port=port,
        refresh_interval_seconds=refresh_interval,
        config_path=config,
        companies_path=companies,
    )


if __name__ == "__main__":
    app()
