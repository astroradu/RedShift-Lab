from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

type Share = Annotated[float, Field(ge=0, le=1)]
type Offset = Annotated[float, Field(ge=-1, le=1)]


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Tone(_Settings):
    compression: Share
    detail: Share
    faint: Offset
    background: Annotated[float, Field(ge=0, le=0.4)]
    brightness: Offset
    saturation: Annotated[float, Field(ge=0, le=2)]


class HdrRecipe(_Settings):
    images: Annotated[list[str], Field(min_length=1, max_length=12)]
    tone: Tone | None

    @field_validator("images")
    @classmethod
    def _once(cls, value: list[str]) -> list[str]:
        if len(set(value)) < len(value):
            raise ValueError("Each exposure can only be used once")
        return value
