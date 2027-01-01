from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from redshift_lab.combine.fit import Method

type Gain = Annotated[float, Field(ge=0, le=3)]
type Percent = Annotated[float, Field(ge=-100, le=100)]


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Inputs(_Settings):
    r: str
    g: str
    b: str
    l: str | None


class Weights(_Settings):
    r: Gain
    g: Gain
    b: Gain
    l: Annotated[float, Field(ge=0, le=1)]


class Look(_Settings):
    lightness: Percent
    saturation: Percent


class Recipe(_Settings):
    images: Inputs
    fit: Method | None
    reference: Literal["r", "g", "b"]
    controls: Literal["weights", "look"]
    weights: Weights
    look: Look


class Extraction(_Settings):
    mode: Literal["rgb", "dual"]
    channels: Annotated[list[Literal["r", "g", "b"]], Field(min_length=1, max_length=3)]
    lines: Literal["HO", "SO"]


class StackRecipe(_Settings):
    images: list[str]
    files: list[Path]
    weights: Literal["equal", "optimal"]
    rejection: bool
    gpu: bool = False

    @model_validator(mode="after")
    def _several(self) -> Self:
        if len(self.images) + len(self.files) < 2:
            raise ValueError("Needs at least 2 images")
        return self


type BlendMode = Literal[
    "normal", "dissolve",
    "darken", "multiply", "color_burn", "linear_burn", "darker_color",
    "lighten", "screen", "color_dodge", "linear_dodge", "lighter_color",
    "overlay", "soft_light", "hard_light", "vivid_light", "linear_light", "pin_light", "hard_mix",
    "difference", "exclusion", "subtract", "divide",
    "hue", "saturation", "color", "luminosity",
]


class BlendRecipe(_Settings):
    base: str
    top: str
    mode: BlendMode
    opacity: Annotated[float, Field(ge=0, le=1)]
    brightness: Gain


class WeightedRecipe(_Settings):
    base: str
    top: str
    share: Annotated[float, Field(ge=0, le=1)]


class NamedImage(_Settings):
    name: str
    image: str | None


class NamedNumber(_Settings):
    name: str
    value: float


class MathRecipe(_Settings):
    images: Annotated[list[NamedImage], Field(max_length=50)]
    numbers: Annotated[list[NamedNumber], Field(max_length=50)]
    formulas: list[str]

    @field_validator("formulas")
    @classmethod
    def _one_or_three(cls, value: list[str]) -> list[str]:
        if len(value) not in (1, 3):
            raise ValueError("Needs 1 or 3 formulas")
        return value


class Line(_Settings):
    image: str
    channel: Literal["r", "g", "b"]


type Boost = Annotated[float, Field(ge=0.1, le=3)]
type Curve = Annotated[float, Field(ge=0.55, le=2)]


class NarrowbandRecipe(_Settings):
    ha: Line | None
    oiii: Line | None
    sii: Line | None
    formulas: Annotated[list[str], Field(min_length=3, max_length=3)]
    blend: Annotated[float, Field(ge=0, le=1)]
    stretch: bool
    normalize: bool
    oiii_boost: Boost
    sii_boost: Boost
    shadow: Annotated[float, Field(ge=0, le=1)]
    degreen: Annotated[float, Field(ge=0, le=1)]
    lightness: Literal["off", "preserve", "ha", "oiii", "sii"]
    highlights: Curve
    brightness: Curve


class Problem(BaseModel):
    part: Literal["images", "numbers", "formulas"]
    index: int
    text: str
    start: int = 0
    end: int = 0
