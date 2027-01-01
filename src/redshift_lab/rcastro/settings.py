from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

type Product = Literal["nxt", "bxt", "sxt"]
PRODUCTS: tuple[Product, ...] = ("nxt", "bxt", "sxt")

type Share = Annotated[float, Field(ge=0, le=1)]


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    def flags(self, colour: bool) -> list[str]:
        raise NotImplementedError


class Nxt(_Settings):
    by_colour: bool
    by_size: bool
    all: Share
    light: Share
    colour: Share
    fine: Share
    coarse: Share
    fine_light: Share
    coarse_light: Share
    fine_colour: Share
    coarse_colour: Share
    scale: Annotated[float, Field(ge=1, le=100)]
    iterations: Annotated[int, Field(ge=1, le=5)]

    def flags(self, colour: bool) -> list[str]:
        match self.by_colour and colour, self.by_size:
            case False, False:
                used = {"--dn": self.all}
            case True, False:
                used = {"--di": self.light, "--dc": self.colour}
            case False, True:
                used = {"--dhf": self.fine, "--dlf": self.coarse}
            case _:
                used = {
                    "--dihf": self.fine_light,
                    "--dilf": self.coarse_light,
                    "--dchf": self.fine_colour,
                    "--dclf": self.coarse_colour,
                }
        out = [text for flag, share in used.items() for text in (flag, f"{share:.2f}")]
        if self.by_size:
            out += ["--fs", f"{self.scale:.1f}"]
        return [*out, "--it", str(self.iterations)]


class Bxt(_Settings):
    correct_only: bool
    stars: Annotated[float, Field(ge=0, le=0.7)]
    halos: Annotated[float, Field(ge=-0.5, le=0.5)]
    nebula: Share
    diameter: (
        Annotated[float, Field(ge=0, le=8)] | None
    )

    def flags(self, colour: bool) -> list[str]:
        if self.correct_only:
            return ["--correct-only"]
        blur = [] if self.diameter is None else ["--no-ansp", "--nsd", f"{self.diameter:.1f}"]
        return [
            "--ss",
            f"{self.stars:.2f}",
            "--ash",
            f"{self.halos:.2f}",
            "--sn",
            f"{self.nebula:.2f}",
            *blur,
        ]


class Sxt(_Settings):
    stars: bool
    unscreen: (
        bool
    )

    def flags(self, colour: bool) -> list[str]:
        return []
