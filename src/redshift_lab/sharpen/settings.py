from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

DECONVOLVE, DECONVOLVE_VERSION = "deconvolve", "1.0"
MOTION_VERSION = "1.0"
WAVELETS, WAVELETS_VERSION = "wavelets", "1.0"
LAYERS = 6

type Share = Annotated[float, Field(ge=0, le=1)]
type Gain = Annotated[float, Field(ge=-1, le=3)]


class Deconvolve(BaseModel):
    model_config = ConfigDict(frozen=True)

    nebula: Annotated[float, Field(ge=0, le=3)]
    stars: Annotated[float, Field(ge=0, le=2)]
    caution: Share
    mode: Literal["classic", "motion"] = "classic"
    trails: Share = 1.0
    structure: Share = 1.0
    reference: str | None = None


class Wavelets(BaseModel):
    model_config = ConfigDict(frozen=True)

    gains: Annotated[tuple[Gain, ...], Field(min_length=LAYERS, max_length=LAYERS)]
    aware: bool
    caution: Share
