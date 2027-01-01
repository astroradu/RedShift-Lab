from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from time import perf_counter

_AT_ONCE = 3


class Job:
    def __init__(
        self,
        on_log: Callable[[str], None] | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> None:
        self._on_log, self._on_progress = on_log, on_progress
        self._cancelled = Event()
        self._stop: Callable[[], None] | None = None
        self._part = self._whole = (0.0, 1.0)
        self.seconds: dict[str, float] = {}

    def log(self, text: str) -> None:
        if self._on_log:
            self._on_log(text)

    def progress(self, fraction: float) -> None:
        if self._on_progress:
            start, end = self._part
            self._on_progress(start + fraction * (end - start))

    def part(self, start: float, end: float) -> None:
        first, last = self._whole
        self._part = first + start * (last - first), first + end * (last - first)

    @contextmanager
    def within(self, start: float, end: float) -> Iterator[None]:
        whole = self._whole
        self.part(start, end)
        self._whole = self._part
        try:
            yield
        finally:
            self._whole = whole

    @contextmanager
    def timed(self, step: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[step] = self.seconds.get(step, 0) + perf_counter() - start

    def on_cancel(self, stop: Callable[[], None]) -> None:
        self._stop = stop
        if self.cancelled:
            stop()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise RuntimeError("Cancelled")

    def cancel(self) -> None:
        self._cancelled.set()
        if self._stop:
            self._stop()

    def each[I, T](self, work: Callable[[I], T], items: Sequence[I]) -> Iterator[tuple[I, T]]:
        def one(item: I) -> T:
            self.check()
            return work(item)

        with ThreadPoolExecutor(_AT_ONCE) as pool:
            yield from zip(items, pool.map(one, items), strict=True)
