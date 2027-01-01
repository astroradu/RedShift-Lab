from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

CONVOLVE = "convolve"
VERSION = "1.1"


class Convolution(BaseModel):
    model_config = ConfigDict(frozen=True)

    deviation: Annotated[float, Field(ge=0.1, le=100)]
    shape: Annotated[float, Field(ge=0.25, le=6)]
    aspect: Annotated[float, Field(ge=0.1, le=1)]
    rotation: Annotated[float, Field(ge=0, le=180)]
