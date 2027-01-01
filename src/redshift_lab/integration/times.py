import json
from contextlib import suppress
from pathlib import Path

from redshift_lab.jobs import Job

_NAME = ".times.json"


def times_in(folder: Path) -> dict[str, float]:
    try:
        return {str(k): float(v) for k, v in json.loads((folder / _NAME).read_text()).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def save_times(folder: Path, seconds: dict[str, float]) -> None:
    (folder / _NAME).write_text(json.dumps({**times_in(folder), **seconds}))


def keep_times(folder: Path, job: Job) -> None:
    with suppress(OSError):
        save_times(folder, job.seconds)
