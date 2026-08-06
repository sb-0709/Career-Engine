"""Source adapter protocol and shared HTTP helpers."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

import httpx

from ..config import CompanyTarget
from ..models import JobPosting

log = logging.getLogger(__name__)

USER_AGENT = "career-engine/0.1 (personal job search)"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)


class BoardSource(Protocol):
    """Fetch every currently open posting for one company."""

    async def fetch(self, client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]: ...


def make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=TIMEOUT,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        follow_redirects=True,
    )


# A board that rate-limited the first pass is retried once, alone and slowly.
# On a GitHub runner - a shared, much-used IP range - Workday tenants 429 far
# more readily than from a laptop, and losing NVIDIA for the day to a burst of
# our own making is worse than waiting half a minute.
RETRY_PAUSE = 30.0


async def gather_targets(
    adapters: dict,
    targets: list[CompanyTarget],
    concurrency: int = 8,
    retry_pause: float = RETRY_PAUSE,
) -> tuple[list[JobPosting], list[tuple[CompanyTarget, str]]]:
    """Fetch many companies concurrently, retrying rate-limited boards once.

    A board that 404s or rate-limits must never abort the run, so failures are
    collected and returned alongside the postings rather than raised.
    """
    postings: list[JobPosting] = []
    failures: list[tuple[CompanyTarget, str]] = []
    sem = asyncio.Semaphore(concurrency)

    async with make_client() as client:

        async def one(target: CompanyTarget) -> None:
            adapter = adapters.get(target.source)
            if adapter is None:
                failures.append((target, f"no adapter for {target.source}"))
                return
            async with sem:
                try:
                    found = await adapter.fetch(client, target)
                except Exception as exc:  # noqa: BLE001 - one bad board must not stop the run
                    failures.append((target, f"{type(exc).__name__}: {exc}"))
                    return
            postings.extend(found)
            log.info("%s (%s): %d postings", target.name, target.source.value, len(found))

        await asyncio.gather(*(one(t) for t in targets))

        # Only 429s: a 404 is a wrong slug and retrying it just wastes a minute.
        limited = [(t, why) for t, why in failures if "429" in why]
        if limited:
            log.info("%d board(s) rate-limited; retrying in %.0fs", len(limited), retry_pause)
            await asyncio.sleep(retry_pause)
            for target, why in limited:
                try:
                    found = await adapters[target.source].fetch(client, target)
                except Exception as exc:  # noqa: BLE001
                    failures[failures.index((target, why))] = (
                        target,
                        f"{type(exc).__name__}: {exc}",
                    )
                    continue
                failures.remove((target, why))
                postings.extend(found)
                log.info("%s (retry): %d postings", target.name, len(found))

    return postings, failures
