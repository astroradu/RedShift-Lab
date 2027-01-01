from itertools import pairwise
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

MAX_POINTS = 16
HUE_TOP = 2.0

type Unit = Annotated[float, Field(ge=0, le=1)]
type Percent = Annotated[float, Field(ge=-100, le=100)]
type Points = Annotated[list[tuple[Unit, Unit]], Field(min_length=2, max_length=MAX_POINTS)]
type HueHeight = Annotated[float, Field(ge=0, le=HUE_TOP)]
type HuePoints = Annotated[
    list[tuple[Unit, HueHeight]], Field(min_length=2, max_length=MAX_POINTS)
]


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


_STRAIGHT: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 1.0)]


class Curves(_Settings):
    rgb: Points
    r: Points
    g: Points
    b: Points
    brightness: Points
    saturation: Points
    cie_a: Points = _STRAIGHT
    cie_b: Points = _STRAIGHT
    cie_c: Points = _STRAIGHT

    @model_validator(mode="after")
    def _ordered(self) -> "Curves":
        for points in (
            self.rgb, self.r, self.g, self.b, self.brightness, self.saturation, self.cie_a, self.cie_b, self.cie_c,
        ):
            if any(b[0] <= a[0] for a, b in pairwise(points)):
                raise ValueError("The points of a curve must go from left to right")
        return self


class Levels(_Settings):
    shadows: Unit
    midtones: float = Field(gt=0, lt=1)
    highlights: Unit

    @model_validator(mode="after")
    def _ordered(self) -> "Levels":
        if self.shadows >= self.highlights:
            raise ValueError("Shadows must be below highlights")
        return self


class Histogram(_Settings):
    channels: tuple[Levels, Levels, Levels]


class GhsCurve(_Settings):
    stretch: float = Field(ge=0, le=20)
    local: float = Field(ge=-5, le=15)
    symmetry: Unit
    protect_low: Unit
    protect_high: Unit
    black: float = Field(ge=0, lt=1)
    white: Unit

    @model_validator(mode="after")
    def _ordered(self) -> "GhsCurve":
        if not self.protect_low <= self.symmetry <= self.protect_high:
            raise ValueError("The focus point must be between the protected ends")
        if self.black >= self.white:
            raise ValueError("The black point must be below the white point")
        return self


class Ghs(_Settings):
    mode: Literal["hyperbolic", "linear"]
    channels: tuple[GhsCurve, GhsCurve, GhsCurve]
    colour: Unit

    @model_validator(mode="before")
    @classmethod
    def _from_one_curve(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "stretch" not in data:
            return data
        curve = {name: value for name, value in data.items() if name != "colour"}
        same = [{**curve, "white": 1.0}] * 3
        return {"mode": "hyperbolic", "channels": same, "colour": data.get("colour")}


FLAT: list[tuple[float, float]] = [(0.0, 0.5), (1.0, 0.5)]


class Light(_Settings):
    exposure: float = Field(ge=-5, le=5)
    contrast: Percent
    highlights: Percent
    shadows: Percent
    whites: Percent
    blacks: Percent
    temp: Percent
    tint: Percent
    vibrance: Percent
    saturation: Percent
    hues: HuePoints = FLAT
    light_on: bool
    color_on: bool

    @model_validator(mode="after")
    def _around(self) -> "Light":
        if any(b[0] <= a[0] for a, b in pairwise(self.hues)):
            raise ValueError("The points of a curve must go from left to right")
        (first, start), (last, end) = self.hues[0], self.hues[-1]
        if (first, last) != (0, 1) or start != end:
            raise ValueError("The hue curve must go all around and end where it starts")
        return self


class GreenMagenta(_Settings):
    target: Literal["green", "magenta"] = "green"
    method: Literal["average", "maximum", "maximum_mask", "additive_mask"]
    amount: Unit
    keep_lightness: bool

    @model_validator(mode="after")
    def _masks_are_for_green(self) -> "GreenMagenta":
        if self.target == "magenta" and self.method not in ("average", "maximum"):
            raise ValueError("Magenta has no mask methods")
        return self


class Colorize(_Settings):
    stretch: float = Field(ge=0.01, le=0.99)
    boost: Unit
    highlights: Unit
    brightness: Unit
    red: Unit
    green: Unit
    blue: Unit


class SelectiveColor(_Settings):
    hue: float = Field(ge=0, lt=360)
    width: float = Field(ge=5, le=180)
    softness: Unit
    shift: float = Field(ge=-180, le=180)
    saturation: Percent
    lightness: Percent


class CurvesStep(BaseModel):
    type: Literal["curves"]
    settings: Curves


class HistogramStep(BaseModel):
    type: Literal["histogram"]
    settings: Histogram


class GhsStep(BaseModel):
    type: Literal["ghs"]
    settings: Ghs


class LightStep(BaseModel):
    type: Literal["light"]
    settings: Light


class GreenMagentaStep(BaseModel):
    type: Literal["greenmagenta"]
    settings: GreenMagenta


class ColorizeStep(BaseModel):
    type: Literal["colorize"]
    settings: Colorize
    look: Levels | None = None


class SelectiveStep(BaseModel):
    type: Literal["selective"]
    settings: SelectiveColor


Step = CurvesStep | HistogramStep | GhsStep | LightStep | GreenMagentaStep | ColorizeStep | SelectiveStep
type Adjustment = Annotated[Step, Field(discriminator="type")]
ADJUSTMENTS = frozenset(("curves", "histogram", "ghs", "light", "greenmagenta", "colorize", "selective"))
_adapter: TypeAdapter[Step] = TypeAdapter(Adjustment)
validate = _adapter.validate_python
