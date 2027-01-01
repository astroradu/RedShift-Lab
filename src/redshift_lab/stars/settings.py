from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

REPAIR, FINISH = "repair", "finish"
VERSION = "1.0"

type Share = Annotated[float, Field(ge=0, le=1)]


class Repair(BaseModel):
    model_config = ConfigDict(frozen=True)

    amount: Share


class Finish(BaseModel):
    model_config = ConfigDict(frozen=True)

    stretch: Share
    reduction: Share
    cap: Annotated[float, Field(ge=0.5, le=1)]
    glow: Share
    radius: Annotated[float, Field(ge=1, le=20)]
    colour: Annotated[float, Field(ge=0, le=2)]
