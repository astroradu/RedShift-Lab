import json
from typing import Any

_NOW = {"scnr": "greenmagenta", "spcc": "starcolour"}
_IN_NARROWBAND = ("scnr", "degreen")
_KINDS = ("type", "kind", "icon")


def read_saved(text: bytes) -> Any:
    if not any(f'"{former}"'.encode() in text for former in _NOW):
        return json.loads(text)
    return json.loads(text, object_hook=_renamed)


def _renamed(found: dict[str, Any]) -> dict[str, Any]:
    former, now = _IN_NARROWBAND
    if former in found:
        found = {now if k == former else k: v for k, v in found.items()}
    for key in _KINDS:
        value = found.get(key)
        if isinstance(value, str):
            found[key] = _NOW.get(value, value)
    return found
