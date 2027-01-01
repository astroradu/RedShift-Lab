from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

ROTATIONAL = "rotational"
VERSION = "1.0"


class Rotational(BaseModel):
    model_config = ConfigDict(frozen=True)

    x: Annotated[float, Field(ge=0)]
    y: Annotated[float, Field(ge=0)]
    rotation: Annotated[float, Field(ge=0, le=180)]
    radial: Annotated[float, Field(ge=0, le=100)]
    amount: Annotated[float, Field(ge=0, le=1)]
