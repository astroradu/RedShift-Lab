from redshift_lab.background.run import Measured as Sky
from redshift_lab.background.run import extracted
from redshift_lab.background.settings import Background
from redshift_lab.denoise import ai
from redshift_lab.denoise.run import Measured as Noise
from redshift_lab.graxpert.settings import GxBackground, GxDenoise
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job


def noise(image: Image, _measured: Noise, _settings: GxDenoise, job: Job, area: Area | None = None) -> Pixels:
    return ai.removed(image, job, area)


def gradient(image: Image, measured: Sky, settings: GxBackground, job: Job) -> Pixels:
    same = Background(
        model="ai", method=settings.method, size=None, across=None, protection=0, smoothness=settings.smoothness, added=(), removed=()
    )
    out, _ = extracted(image, measured, same, job, True)
    job.progress(1)
    return out
