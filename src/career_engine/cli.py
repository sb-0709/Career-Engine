"""Command line interface: `ce ingest`, `ce list`, `ce why`, `ce stats`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import db
from .config import DEFAULT_COMPANIES, DEFAULT_CONFIG, Settings
from .models import Track
from .pipeline import ingest as run_ingest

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
    limit: int = typer.Option(40, "--limit"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    companies: Path = typer.Option(DEFAULT_COMPANIES, "--companies"),
) -> None:
    """Show eligible postings, newest first."""
    settings = _settings(config, companies)
    selected = Track(track) if track else None
    with db.connect(settings.db_path) as conn:
        rows = db.eligible_jobs(conn, selected)
    if region:
        rows = [r for r in rows if r["region"] == region]

    table = Table(show_lines=False)
    table.add_column("id", style="dim", no_wrap=True)
    table.add_column("company")
    table.add_column("title")
    table.add_column("location")
    table.add_column("region", no_wrap=True)
    table.add_column("posted", no_wrap=True)
    table.add_column("tracks", style="cyan")
    for row in rows[:limit]:
        where = row["region"]
        table.add_row(
            row["job_id"][:8],
            row["company"],
            row["title"][:60],
            (row["location"] or "")[:28],
            f"[green]{where}[/green]" if where == "us" else f"[yellow]{where}[/yellow]",
            row["posted_at"] or "-",
            ",".join(json.loads(row["tracks"])),
        )
    console.print(table)
    console.print(f"{len(rows)} eligible postings")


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


if __name__ == "__main__":
    app()
