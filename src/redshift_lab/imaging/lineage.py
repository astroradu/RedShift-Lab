from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple


class Made(NamedTuple):
    origin: dict[str, Any]
    family: Mapping[str, dict[str, Any]]


def made(process: str, sources: Sequence[Any], recipe: dict[str, Any], **more: Any) -> Made:
    return Made({"process": process, "sources": [s.name for s in sources], "recipe": recipe, **more}, {})
