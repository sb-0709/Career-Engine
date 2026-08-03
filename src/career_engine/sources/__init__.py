"""Source adapters, keyed by the `Source` they implement."""

from ..models import Source
from .ashby import AshbySource
from .github_list import GithubListSource
from .greenhouse import GreenhouseSource
from .lever import LeverSource
from .workday import WorkdaySource

ADAPTERS = {
    Source.GREENHOUSE: GreenhouseSource(),
    Source.LEVER: LeverSource(),
    Source.ASHBY: AshbySource(),
    Source.WORKDAY: WorkdaySource(),
    Source.GITHUB_LIST: GithubListSource(),
}

__all__ = [
    "ADAPTERS",
    "AshbySource",
    "GithubListSource",
    "GreenhouseSource",
    "LeverSource",
    "WorkdaySource",
]
