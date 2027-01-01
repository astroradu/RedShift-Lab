import numpy as np

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.stars.model import Colours, Numbers, painted_hues, recoloured
from redshift_lab.stars.settings import Repair

_VARIES = 0.35


def removed(image: Image, stars: Colours, settings: Repair, job: Job, area: Area | None = None) -> Pixels:
    job.log("Giving each star its colour")
    pixels = image.levels[0]
    hue, share = painted_hues(stars, hues_of(stars), np.ones(len(stars.places)))
    job.check()
    weight = np.float32(settings.amount) * stars.covered * share
    out = pixels - recoloured(pixels, stars.behind, hue, weight, stars.gains)
    x, y, w, h = area or (0, 0, *pixels.shape[:0:-1])
    return out[:, y : y + h, x : x + w]


def hues_of(stars: Colours) -> Numbers:
    logs = np.log(np.maximum(stars.fluxes, 1e-12) / stars.gains)
    logs -= logs.mean(1, keepdims=True)
    trust = _VARIES**2 / (_VARIES**2 + np.minimum(stars.error, 1e3) ** 2)
    hues = np.exp(np.clip(logs, -3, 3) * trust[:, None])
    out: Numbers = hues / hues.mean(1, keepdims=True)
    return out
