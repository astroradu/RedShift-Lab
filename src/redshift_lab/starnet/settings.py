from pydantic import BaseModel, ConfigDict

STARNET = "starnet"


class Starnet(BaseModel):
    model_config = ConfigDict(frozen=True)

    stars: bool
    unscreen: bool
    upsample: bool
