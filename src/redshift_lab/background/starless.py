from concurrent.futures import Future, ThreadPoolExecutor, wait
from threading import Lock
from typing import NamedTuple
from weakref import ReferenceType, ref

import numpy as np

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.rcastro.run import measure, remover
from redshift_lab.rcastro.settings import Sxt

_LOOK = 0.1


class _Shared(Job):
    waiting: Job | None = None

    def log(self, text: str) -> None:
        if self.waiting:
            self.waiting.log(text)

    def progress(self, fraction: float) -> None:
        if self.waiting:
            self.waiting.progress(fraction)


class _Run(NamedTuple):
    image: ReferenceType[Image]
    job: _Shared
    found: Future[Image]


_lock = Lock()
_pool = ThreadPoolExecutor(1, thread_name_prefix="starless")
_last: _Run | None = None


def starless(image: Image, job: Job, ends: bool) -> Image:
    global _last
    with _lock:
        run = _last
        if not run or run.image() is not image or run.job.cancelled or (run.found.done() and run.found.exception()):
            if run:
                run.job.cancel()
            shared = _Shared()
            run = _last = _Run(ref(image), shared, _pool.submit(_made, image, shared))
        elif run.found.done():
            job.log("The stars were removed already, for the preview")
        run.job.waiting = job
    if ends:
        job.on_cancel(run.job.cancel)
    while not wait([run.found], _LOOK).done:
        job.check()
    job.check()
    return run.found.result()


def _made(image: Image, job: Job) -> Image:
    job.check()
    job.log("Removing the stars with StarXTerminator")
    settings = Sxt(stars=False, unscreen=False)
    return image.with_pixels(image.levels[0] - remover("sxt")(image, measure(image, Job()), settings, job))


def forget() -> None:
    global _last
    with _lock:
        if _last:
            _last.job.cancel()
        _last = None


def screened(gone: Pixels, image: Image, without: Image) -> None:
    pixels, dark = image.levels[0], without.levels[0]

    def work(y0: int, y1: int) -> None:
        share = (1 - pixels[:, y0:y1]) / np.maximum(1 - dark[:, y0:y1], 1e-3)
        gone[:, y0:y1] *= np.clip(share, 0, 1)

    for_rows(gone.shape[1], work)
