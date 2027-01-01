import re
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple

import structlog
from platformdirs import user_data_dir

log = structlog.get_logger(__name__)

AT_ONCE = 4
_CARDS: dict[str, dict[str, str]] = {
    "CoreMLExecutionProvider": {"ModelFormat": "MLProgram"},
    "DmlExecutionProvider": {},
}
running = Lock()


class Model(NamedTuple):
    path: Path
    version: str


def find(folder: str, name: str, oldest: int) -> Model:
    found = [
        (tuple(int(n) for n in path.parent.name.split(".")), path)
        for path in Path(user_data_dir("GraXpert"), folder).glob("*/model.onnx")
        if re.fullmatch(r"\d+\.\d+\.\d+", path.parent.name)
    ]
    found = [each for each in found if each[0][0] >= oldest]
    if not found:
        raise ValueError(
            f"The AI model isn't on this computer. Install GraXpert from graxpert.com and run its {name} once, "
            "which downloads the model. Then change a setting here."
        )
    path = max(found)[1]
    return Model(path, path.parent.name)


@lru_cache(maxsize=2)
def session(path: Path, card: bool) -> Any:
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    options.add_free_dimension_override_by_name("batch_size", AT_ONCE)
    cpu = "CPUExecutionProvider"
    cards = [each for each in _CARDS.items() if each[0] in onnxruntime.get_available_providers()]
    if card and cards:
        options.enable_mem_pattern = False
        try:
            return onnxruntime.InferenceSession(path, options, providers=[*cards, cpu])
        except Exception as err:
            log.warning("graxpert.no_card", error=str(err))
    return onnxruntime.InferenceSession(path, options, providers=[cpu])
