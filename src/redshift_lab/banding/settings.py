from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

BANDING = "banding"
VERSION = "2.0"


class Banding(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    direction: Literal["rows", "columns", "both"]
    amount: Annotated[float, Field(ge=0, le=1)]
    protect: bool
    streaks: bool = False
