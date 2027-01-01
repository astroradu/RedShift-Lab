from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

GXDENOISE, GXBACKGROUND = "gxdenoise", "gxbackground"

type Share = Annotated[float, Field(ge=0, le=1)]


class GxDenoise(BaseModel):
    model_config = ConfigDict(frozen=True)

    amount: Share


class GxBackground(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: Literal["subtract", "divide"]
    smoothness: Share
