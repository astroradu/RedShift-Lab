from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

GLOW, DARK, COMPRESS = "glow", "dark", "compress"
VERSION = "1.0"
GLOW_VERSION = "2.0"

type Share = Annotated[float, Field(ge=0, le=1)]


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)


class Glow(_Settings):
    size: Annotated[int, Field(ge=2, le=200)]
    amount: Share
    sky: Share
    stars: bool


class Dark(_Settings):
    size: Annotated[int, Field(ge=4, le=256)]
    amount: Share
    sky: Share


class Compress(_Settings):
    size: Annotated[int, Field(ge=8, le=256)]
    compression: Share
    detail: Share
    stars: bool
