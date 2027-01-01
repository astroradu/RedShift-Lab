from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

EQUALIZE = "equalize"
VERSION = "1.0"


class Equalize(BaseModel):
    model_config = ConfigDict(frozen=True)

    radius: Annotated[int, Field(ge=16, le=512)]
    limit: Annotated[float, Field(ge=1, le=64)]
    bins: Literal[256, 1024, 4096] = 256
    circular: bool = True
    amount: Annotated[float, Field(ge=0, le=1)]
