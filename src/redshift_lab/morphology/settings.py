from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MORPHOLOGY = "morphology"
VERSION = "1.0"


class Morphology(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: Literal["erosion", "dilation"]
    shape: Literal["round", "square", "star"]
    size: Annotated[int, Field(ge=3, le=31)]
    iterations: Annotated[int, Field(ge=1, le=10)]
    amount: Annotated[float, Field(ge=0, le=1)]

    @field_validator("size")
    @classmethod
    def _odd(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("The size must be odd")
        return value
