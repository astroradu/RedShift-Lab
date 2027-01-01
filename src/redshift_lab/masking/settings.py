from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from redshift_lab.adjust.settings import Ghs, Histogram, Levels

type Unit = Annotated[float, Field(ge=0, le=1)]

MOST_LAYERS = 6


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Range(_Settings):
    lower: Unit
    upper: Unit
    linked: bool = False
    fuzziness: Unit
    smoothness: float = Field(ge=0, le=100)
    screening: bool

    @model_validator(mode="after")
    def _ordered(self) -> "Range":
        if self.lower > self.upper:
            raise ValueError("The lower limit must not be above the upper one")
        return self


class Stretch(_Settings):
    how: Literal["histogram", "ghs"]
    histogram: Histogram
    ghs: Ghs


class Lightness(_Settings):
    layers: int = Field(ge=0, le=MOST_LAYERS)
    levels: Levels


class Stars(_Settings):
    sensitivity: Unit
    size: float = Field(ge=0.25, le=4)
    softness: Unit


class Colour(_Settings):
    hue: float = Field(ge=0, lt=360)
    width: float = Field(ge=5, le=180)
    softness: Unit
    strength: float = Field(ge=0.01, le=1)
    levels: Levels


class Recipe(_Settings):
    mode: Literal["range", "stretch", "lightness", "stars", "colour"]
    source: Literal["brightness", "r", "g", "b"]
    inverted: bool
    range: Range
    stretch: Stretch
    lightness: Lightness
    stars: Stars
    colour: Colour
