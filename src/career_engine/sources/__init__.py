"""Source adapters, keyed by the `Source` they implement."""

from ..models import Source
from .amazon import AmazonSource
from .ashby import AshbySource
from .github_list import GithubListSource
from .greenhouse import GreenhouseSource
from .lever import LeverSource
from .speedyapply import SpeedyApplySource
from .workday import WorkdaySource

ADAPTERS = {
    Source.GREENHOUSE: GreenhouseSource(),
    Source.LEVER: LeverSource(),
    Source.ASHBY: AshbySource(),
    Source.WORKDAY: WorkdaySource(),
    Source.AMAZON: AmazonSource(),
    Source.GITHUB_LIST: GithubListSource(),
    Source.SPEEDYAPPLY: SpeedyApplySource(),
}

__all__ = [
    "ADAPTERS",
    "AmazonSource",
    "AshbySource",
    "GithubListSource",
    "GreenhouseSource",
    "LeverSource",
    "SpeedyApplySource",
    "WorkdaySource",
]
