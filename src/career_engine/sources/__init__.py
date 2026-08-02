"""Source adapters, keyed by the `Source` they implement."""

from ..models import Source
from .ashby import AshbySource
from .greenhouse import GreenhouseSource
from .lever import LeverSource

ADAPTERS = {
    Source.GREENHOUSE: GreenhouseSource(),
    Source.LEVER: LeverSource(),
    Source.ASHBY: AshbySource(),
}

__all__ = ["ADAPTERS", "AshbySource", "GreenhouseSource", "LeverSource"]
