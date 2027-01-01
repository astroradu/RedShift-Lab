from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MosaicRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: Annotated[list[str], Field(min_length=2, max_length=64)]
    reference: str | None
    level: bool
    trim: Annotated[int, Field(ge=0, le=500)]

    @field_validator("images")
    @classmethod
    def _once(cls, value: list[str]) -> list[str]:
        if len(set(value)) < len(value):
            raise ValueError("Each panel can only be used once")
        return value
