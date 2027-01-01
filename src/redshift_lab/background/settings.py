from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

VERSION = "1.2"
BACKGROUND = "background"

type Offset = Annotated[float, Field(ge=-1, le=1)]
type Protection = Annotated[float, Field(ge=-1, le=2)]
type Place = tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]]
type Places = Annotated[tuple[Place, ...], Field(max_length=2000)]


class Background(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: Literal["default", "ai"] = "default"
    method: Literal["subtract", "divide"]
    size: Annotated[int, Field(ge=8, le=256)] | None
    across: Annotated[int, Field(ge=6, le=80)] | None
    protection: Protection
    smoothness: Offset
    coverage: Annotated[float, Field(ge=0.1, le=1)] = 1.0
    placement: Literal["grid", "free"] = "grid"
    filter: Literal["default", "improved", "aggressive"] = "default"
    starless: bool = False
    added: Places
    removed: Places
