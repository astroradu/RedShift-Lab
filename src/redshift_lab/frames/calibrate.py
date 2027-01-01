from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from redshift_lab.frames.files import check_output
from redshift_lab.imaging.image import Pixels
from redshift_lab.integration.calibrate import (
    Result,
    calibrate_with,
    names_in,
    read_project,
    reason_of,
)
from redshift_lab.integration.calibrate import Sources as CalibrationSources
from redshift_lab.integration.detect import Frame, detect
from redshift_lab.integration.masters import (
    combine,
    master_flat,
    reads,
    subtract_black,
    to_range,
)
from redshift_lab.integration.names import Kind
from redshift_lab.integration.output import save_master
from redshift_lab.integration.plan import Node, group_of
from redshift_lab.jobs import Job

type MasterKind = Literal["bias", "dark", "flat"]
type Offset = Literal["bias", "dark_flat"]


def make_master(files: Sequence[Path], kind: MasterKind, folder: Path, job: Job) -> Path:
    check_output(folder)
    job.part(0, 0.1)
    frames = _frames(files, kind, job, must_open=True)
    node = _node(kind, frames).model_copy(update={"master": False, "name": None})
    if kind == "flat" and _uncalibrated(frames):
        node.own_black = True
        job.log("The black level in the camera raw files is subtracted")
    job.log(f"Combining {node.count} frames")
    job.part(0.1, 0.95)
    done = 0

    def frame(i: int) -> Pixels:
        nonlocal done
        path = Path(node.paths[i])
        try:
            raw = read_project(path).raw
            pixels = to_range(raw)
            if node.own_black:
                subtract_black(pixels, raw)
        except Exception as err:
            raise ValueError(f"{path.name}: {reason_of(err)}") from err
        done += 1
        job.progress(done / reads(node.count))
        return pixels

    if kind == "flat":
        pixels = master_flat(node.count, frame, None, job.check, frames[0].pattern)
    else:
        pixels = combine(node.count, frame, job.check)
    job.check()
    dates = [f.taken for f in frames if f.taken]
    saved = save_master(folder, node, pixels, dates, frames[0].binning, names_in(folder, frames))
    assert saved
    job.part(0.95, 1)
    job.progress(1)
    job.log(f"Saved {saved.name}")
    return saved


def calibrate_files(
    lights: Sequence[Path], darks: Sequence[Path], flats: Sequence[Path], offsets: Sequence[Path],
    offset: Offset, folder: Path, job: Job,
) -> Result:
    if not darks and not flats:
        raise ValueError("Needs darks or flats")
    check_output(folder)
    with job.within(0, 0.1):
        shots = _frames(lights, "light", job, must_open=False)
        chosen: list[tuple[Kind, Sequence[Path]]] = [("dark", darks), ("flat", flats), (offset, offsets)]
        by_kind = {
            kind: _frames(files, kind, job, must_open=True)
            for kind, files in chosen
            if files
        }
    nodes = {kind: _node(kind, frames) for kind, frames in by_kind.items()}
    light, flat = _node("light", shots), nodes.get("flat")
    dark = nodes.get("dark") or nodes.get("bias")
    of_flat = nodes.get(offset) if flat else None
    if flat and of_flat and (flat.master or all(f.calibrated for f in by_kind["flat"])):
        job.log("The flat has lost its offset already")
        of_flat = None
    if flat and not of_flat and not flat.master:
        flat.own_black = _uncalibrated(by_kind["flat"])
    if not dark:
        light.own_black = _uncalibrated(shots)
        if not light.own_black and not all(f.calibrated for f in shots):
            job.log("Without darks or bias, the camera's offset stays in the lights")
    frames = [*shots, *(f for used in by_kind.values() for f in used)]
    with job.within(0.1, 1):
        return calibrate_with(light, CalibrationSources(dark, flat, of_flat), frames, folder, job)


def _frames(files: Sequence[Path], kind: Kind, job: Job, must_open: bool) -> list[Frame]:
    frames = []
    for path, frame in job.each(detect, files):
        if frame.error and must_open:
            raise ValueError(f"{path.name}: {frame.error}")
        frames.append(frame.model_copy(update={"kind": kind}))
    return frames


def _node(kind: Kind, frames: list[Frame]) -> Node:
    whole = len(frames) == 1 and frames[0].master
    first = frames[0].model_copy(update={"master": whole})
    return group_of(kind, kind, [first, *frames[1:]], None, split=False).node


def _uncalibrated(frames: list[Frame]) -> bool:
    return all(f.black and not f.calibrated and not f.master for f in frames)
