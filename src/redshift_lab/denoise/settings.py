from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

VERSION = "1.0"
CLEAN_VERSION = "1.0"
DENOISE = "denoise"

type Share = Annotated[float, Field(ge=0, le=1)]


class Denoise(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: Literal["clean", "default", "ai"] = "default"
    amount: Share
    detail: Share
    protect_stars: bool
    gpu: bool = Field(default=False, exclude=True)
