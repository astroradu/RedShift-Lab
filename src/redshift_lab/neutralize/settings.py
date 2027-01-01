from pydantic import BaseModel, ConfigDict

NEUTRALIZE = "neutralize"
VERSION = "1.0"


class Neutralize(BaseModel):
    model_config = ConfigDict(frozen=True)
