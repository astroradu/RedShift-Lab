from collections.abc import Callable
from functools import cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import NamedTuple

import numpy as np
import structlog

from redshift_lab.gpu.device import Card

log = structlog.get_logger(__name__)

_STACKS = (5.0, 150.0)
_BLURS = (1.0, 30.0)
_GROUPS = 1024
_THREADS = 64 * _GROUPS
_CALCULATIONS = _THREADS * 1024 * 8 * 4 * 2
_BYTES = 256 * 1024**2
_TRIES = 0.12


class Speed(NamedTuple):
    compute: float
    memory: float

    @property
    def stacks(self) -> bool:
        return self._reaches(*_STACKS)

    @property
    def blurs(self) -> bool:
        return self._reaches(*_BLURS)

    def _reaches(self, compute: float, memory: float) -> bool:
        return self.compute >= compute and self.memory >= memory


_lock = Lock()


def speed_of(card: Card) -> Speed:
    with _lock:
        return _measured(card)


@cache
def _measured(card: Card) -> Speed:
    return measure(card)


def measure(card: Card) -> Speed:
    shaders = card.shaders(Path(__file__).with_name("speed.wgsl"))
    found, data = card.buffer(4 * _THREADS), card.buffer(_BYTES)

    def run(name: str, *buffers: int) -> None:
        shaders.run(name, {n: (found, data)[n] for n in buffers}, (_GROUPS, 1, 1))

    def best(work: Callable[[], None], times: int) -> float:
        shortest, end = np.inf, perf_counter() + _TRIES
        while perf_counter() < end:
            start = perf_counter()
            for _ in range(times):
                work()
            card.read(found, np.float32, 1)
            shortest = min(shortest, (perf_counter() - start) / times)
        return shortest

    run("fill", 1)
    speed = Speed(
        _CALCULATIONS / best(lambda: run("compute", 0), 8) / 1e12,
        _BYTES / best(lambda: run("memory", 0, 1), 4) / 1e9,
    )
    log.info("gpu.speed", name=card.name, compute=round(speed.compute, 1), memory=round(speed.memory))
    return speed
