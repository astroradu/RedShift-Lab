from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from redshift_lab.starcolour.settings import Line, StarColour, Wavelength

ENHANCE = "enhance"
VERSION = "1.1"

_UNUSED = Line(centre=656.3, width=5)


class Enhance(BaseModel):
    model_config = ConfigDict(frozen=True)

    calibrate: bool
    camera: Literal["mono", "colour"]
    bands: tuple[tuple[Wavelength, Wavelength], ...] = Field(min_length=3, max_length=3)
    preset: Annotated[str, Field(max_length=40)] | None = None
    stretch: Annotated[float, Field(ge=-1, le=1)]

    @property
    def colours(self) -> StarColour:
        return StarColour(
            filters="broadband", camera=self.camera, bands=self.bands, lines=(_UNUSED,) * 3,
            white="spiral", neutral=True, green=0, tint=1, every=False,
        )
