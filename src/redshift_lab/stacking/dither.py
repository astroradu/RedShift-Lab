import numpy as np
from pydantic import BaseModel

from redshift_lab.registration.files import Area
from redshift_lab.registration.transform import Transform
from redshift_lab.stacking.drizzle import Scale

LEAST: dict[Scale, int] = {1: 10, 2: 15}
ALIKE = 0.5

_PLACES = 9


class Sampling(BaseModel):
    lights: int
    few: list[Scale]
    undithered: list[int]


def sampling_of(transforms: list[Transform], area: Area) -> Sampling:
    count = len(transforms)
    few: list[Scale] = [scale for scale, least in LEAST.items() if count < least]
    if count < 3:
        return Sampling(lights=count, few=few, undithered=[])
    middles = (np.arange(_PLACES) + 0.5) / _PLACES
    x, y = np.meshgrid(area.x + area.width * middles, area.y + area.height * middles)
    places = np.floor(np.stack([x.ravel(), y.ravel()], 1)) + 0.5
    turns = np.array([t(places) for t in transforms])
    agree = np.abs(np.exp(2j * np.pi * turns).mean(axis=0)).max(axis=1)
    alike = (agree > ALIKE).reshape(3, _PLACES // 3, 3, _PLACES // 3).mean(axis=(1, 3))
    return Sampling(lights=count, few=few, undithered=np.flatnonzero(alike > 0.5).tolist())
