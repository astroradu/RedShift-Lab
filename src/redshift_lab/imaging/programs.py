import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from redshift_lab.imaging.image import Pixels
from redshift_lab.jobs import Job

if sys.platform == "win32":
    FLAGS = subprocess.CREATE_NO_WINDOW
else:
    FLAGS = 0


def through_fits(pixels: Pixels, name: str, job: Job, run: Callable[[str, str], None]) -> Pixels:
    from astropy.io import fits

    with TemporaryDirectory(prefix="redshift-") as folder:
        source, result = Path(folder, "in.fits"), Path(folder, "out.fits")
        hdu = fits.PrimaryHDU(pixels[0] if len(pixels) == 1 else pixels)
        hdu.header["ROWORDER"] = "TOP-DOWN"
        hdu.writeto(source)
        job.check()
        run(str(source), str(result))
        with fits.open(result, memmap=False) as file:
            out = np.asarray(file[0].data, np.float32)
    out = out.reshape(-1, *out.shape[-2:])
    if out.shape != pixels.shape:
        raise ValueError(f"{name} gave back an image of another size")
    return out


def follow(command: list[str], job: Job, heard: Callable[[dict[str, Any]], str | None]) -> tuple[int, str]:
    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=FLAGS,
    ) as running:
        job.on_cancel(running.kill)
        problem = ""
        for line in running.stdout or ():
            try:
                event = json.loads(line)
            except ValueError:
                problem = line.strip() or problem
                continue
            problem = heard(event) or problem
    job.check()
    return running.returncode, problem
