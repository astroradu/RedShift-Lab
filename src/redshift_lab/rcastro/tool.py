import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import structlog
from platformdirs import user_data_dir

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.programs import FLAGS, follow, through_fits
from redshift_lab.jobs import Job
from redshift_lab.rcastro.settings import Product

log = structlog.get_logger(__name__)

NAMES: dict[Product, str] = {
    "nxt": "NoiseXTerminator",
    "bxt": "BlurXTerminator",
    "sxt": "StarXTerminator",
}
_PLACES = (
    "/usr/local/bin/rc-astro",
    "/Applications/RC-Astro/CLI/rc-astro",
    r"C:\Program Files\RC-Astro\CLI\rc-astro.exe",
)
_UNLICENSED = 77
_LOADING = 0.1


def find() -> str:
    for place in (shutil.which("rc-astro"), *_PLACES):
        if place and Path(place).is_file():
            return place
    raise ValueError(
        "RC-Astro's command line tool isn't installed. Get it from your account on rc-astro.com, "
        "then run “rc-astro license” in a terminal."
    )


def find_model(product: Product) -> None:
    find()
    if sys.platform not in ("darwin", "win32"):
        return
    folder = Path(user_data_dir("RC-Astro", appauthor=False, roaming=True))
    if not any(folder.glob(f"{NAMES[product]}.*")):
        raise ValueError(f"The AI model of {NAMES[product]} isn't on this computer")


def version_of(product: Product) -> str:
    done = subprocess.run(
        [find(), "--json"], capture_output=True, timeout=30, check=False, creationflags=FLAGS
    )
    try:
        about = next(p for p in json.loads(done.stdout)["products"] if p["key"] == product)
        return f"{about['mlVersions'][0]:g}"
    except (ValueError, LookupError, StopIteration) as err:
        raise ValueError(
            f"RC-Astro's tool didn't say which version of {NAMES[product]} it has"
        ) from err


def process(product: Product, pixels: Pixels, flags: list[str], job: Job) -> Pixels:
    tool = find()

    def run(source: str, result: str) -> None:
        command = [tool, product, source, "-o", result, "--json", *flags]
        code, problem = follow(command, job, lambda event: _follow(event, job))
        if code:
            log.warning("rcastro.failed", product=product, code=code, problem=problem)
            if code == _UNLICENSED:
                raise ValueError(
                    f"{NAMES[product]} isn't activated on this computer. Run “rc-astro license” in a terminal."
                )
            raise ValueError(f"{NAMES[product]} failed: {problem or 'it gave no reason'}")

    return through_fits(pixels, NAMES[product], job, run)


def _follow(event: dict[str, Any], job: Job) -> str | None:
    match event:
        case {"event": "progress", "done": done}:
            job.progress(_LOADING + (1 - _LOADING) * float(done) / 100)
        case {"event": "status", "phase": "initializing"}:
            job.log("Loading the AI model")
        case {"event": "info", "topic": "modelDownload", "status": "downloading"}:
            job.log("Downloading the AI model, only this time")
        case {"event": "info", "topic": "device", "device": device}:
            job.log(f"Working on the {str(device).upper()}")
        case {"event": "warning", "message": message}:
            job.log(str(message))
        case {"event": "error", "message": message}:
            return str(message)
    return None
