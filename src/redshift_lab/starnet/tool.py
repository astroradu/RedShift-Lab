import json
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any

import structlog

from redshift_lab.core.paths import app_data_dir
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.programs import FLAGS, follow, through_fits
from redshift_lab.jobs import Job

log = structlog.get_logger(__name__)

NAME = "StarNet"
SITE = "https://starnetastro.com/cli-tools/starnet/"
_PROGRAM = "starnet2"
_PLACES = (
    "/usr/local/bin/starnet2",
    "/opt/homebrew/bin/starnet2",
    "/Applications/StarNet2/starnet2",
    r"C:\Program Files\StarNet2\starnet2.exe",
    r"C:\Program Files\starnet2\bin\starnet2.exe",
)
_WEIGHTS = "StarNet2_weights.onnx"


def find() -> Path:
    for place in (shutil.which(_PROGRAM), *_PLACES):
        if place and Path(place).is_file():
            program = Path(place).resolve()
            homes = (program.parent, program.parent / "lib", program.parent.parent / "lib" / _PROGRAM)
            if any((home / _WEIGHTS).is_file() for home in homes):
                return program
    raise ValueError("StarNet's command line tool isn't installed. It is free, from starnetastro.com.")


def license_text() -> str:
    program = find()
    for folder in (program.parent, program.parent.parent / "share" / "doc" / _PROGRAM):
        path = folder / "LICENSE.txt"
        if path.is_file():
            return path.read_text("utf-8", "replace")
    return ""


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def is_accepted(text: str) -> bool:
    try:
        return bool(json.loads(_answer().read_text("utf-8"))["license"] == digest(text))
    except (OSError, ValueError, LookupError, TypeError):
        return False


def accept(text: str) -> None:
    _answer().write_text(json.dumps({"license": digest(text)}), "utf-8")


def _answer() -> Path:
    return app_data_dir() / "starnet.json"


def version() -> str:
    done = subprocess.run(
        [str(find()), "--machine-info"], capture_output=True, timeout=30, check=False, creationflags=FLAGS
    )
    try:
        return str(json.loads(done.stdout)["version"])
    except (ValueError, LookupError) as err:
        raise ValueError("StarNet didn't say which version it is") from err


def process(pixels: Pixels, upsample: bool, job: Job) -> Pixels:
    program = find()
    if not is_accepted(license_text()):
        raise ValueError("Read and accept StarNet's license in its window first.")

    def run(source: str, result: str) -> None:
        command = [str(program), "-i", source, "-o", result, "--machine-progress", "--quiet"]
        code, problem = follow([*command, "--upsample"] if upsample else command, job, lambda e: _heard(e, job))
        if code or not Path(result).is_file():
            log.warning("starnet.failed", code=code, problem=problem)
            raise ValueError(f"StarNet failed: {problem or 'it gave no reason'}")

    return through_fits(pixels, NAME, job, run)


def _heard(event: dict[str, Any], job: Job) -> str | None:
    match event:
        case {"event": "error"}:
            return str(event.get("message") or event.get("detail") or "") or None
        case {"event": "progress", "percent": percent}:
            job.progress(float(percent) / 100)
        case {"severity": "warning", "message": message}:
            job.log(str(message))
    return None
