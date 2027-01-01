from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from redshift_lab.combine.settings import Line


class ContinuumRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    narrow: Line
    broad: Line
    broad_2: Line | None
    strength: Annotated[float, Field(ge=0, le=2)]
    match_stars: bool
    clean: Annotated[float, Field(ge=0, le=1)]

    @model_validator(mode="after")
    def _apart(self) -> Self:
        used = [(i.image, i.channel) for i in (self.narrow, self.broad, self.broad_2) if i]
        if len(set(used)) < len(used):
            raise ValueError("Choose another image for each filter")
        return self
