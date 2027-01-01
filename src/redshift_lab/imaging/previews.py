from collections.abc import Callable
from typing import Any, NamedTuple

from redshift_lab.jobs import Job


class Area(NamedTuple):
    x: int
    y: int
    width: int
    height: int


class Previews[Settings, Measured]:
    def __init__(self, measure: Callable[[Any, Job], Measured], removed: Callable[..., Any], **options: Any) -> None:
        self._measure = measure

    def measured(self, entry: Any, job: Job) -> Measured:
        return self._measure(entry, job)
