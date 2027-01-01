from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

STAR_COLOUR = "starcolour"
VERSION = "1.0"

type Share = Annotated[float, Field(ge=0, le=1)]
type Wavelength = Annotated[float, Field(ge=400, le=800)]


class Line(BaseModel):
    model_config = ConfigDict(frozen=True)

    centre: Wavelength
    width: Annotated[float, Field(ge=1, le=50)]


class StarColour(BaseModel):
    model_config = ConfigDict(frozen=True)

    filters: Literal["broadband", "narrowband"]
    camera: Literal["mono", "colour"]
    bands: tuple[tuple[Wavelength, Wavelength], ...] = Field(min_length=3, max_length=3)
    lines: tuple[Line, ...] = Field(min_length=3, max_length=3)
    preset: Annotated[str, Field(max_length=40)] | None = None
    white: Literal["spiral", "sun"]
    neutral: bool
    green: Share
    tint: Share
    every: bool

    @model_validator(mode="after")
    def _rising(self) -> Self:
        if any(low >= high for low, high in self.bands):
            raise ValueError("A filter must end at a longer wavelength than it starts at")
        return self
