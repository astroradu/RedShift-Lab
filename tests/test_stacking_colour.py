import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lights import LIGHT, SIZE, SKY, TINTS, colours, moved_by, save

from redshift_lab.imaging.mosaic import is_from_colour_camera
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import read_redshift
from redshift_lab.integration.results import calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.registration.files import set_used
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.registration.quality import measure_lights
from redshift_lab.registration.register import register
from redshift_lab.registration.stars import stars_of
from redshift_lab.stacking import combine as combining
from redshift_lab.stacking import planes as module
from redshift_lab.stacking import run
from redshift_lab.stacking.run import Choice, samplings_in, stack_lights

OSC = Choice(filter=None)
RAY = (102, 204)
TRAIL = 330


def place_of(i: int) -> Any:
    return moved_by(180 * (i > 3) + 0.2 * i, 2 * i, -i)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("colour")
    for i in range(6):
        pixels = colours(place_of(i), seed=i, noise=2.5e-4)
        if i == 2:
            pixels[:, TRAIL : TRAIL + 2] += 0.02 * TINTS[:, None, None]
            pixels[0][RAY] += 0.5
        name = f"2024-08-0{i + 1}_23-00-00"
        save(folder, name, pixels, "RGGB", dark=["d.fits"], flat=["f.fits"])
    register(folder, Job())
    assert measure_lights(folder, Job()) == 6
    return folder


@pytest.fixture
def folder(prepared: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(prepared, tmp_path / "lights"))


def names(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir()}


def light_at(plane: Any, x: float, y: float) -> float:
    rows, columns = np.mgrid[: SIZE[0], : SIZE[1]] + 0.5
    r = np.hypot(columns - x, rows - y)
    return float((plane[r < 6] - np.median(plane[(r > 8) & (r < 12)])).sum())


def test_one_file_with_the_colours_of_the_sky(folder: Path) -> None:
    before = {p: p.read_bytes() for p in folder.iterdir()}
    (made,) = stack_lights(folder, [OSC], Job())
    assert names(folder) - {p.name for p in before} == {Path(made.stack.path).name}
    assert all(p.read_bytes() == content for p, content in before.items())
    raw = read_redshift(Path(made.stack.path)).raw
    assert (raw.planes.shape, made.stack.colour) == ((3, *SIZE), True)
    assert "BAYERPAT" not in {name for name, _, _ in raw.headers}
    assert is_from_colour_camera(raw)
    assert sum(i.weight for i in made.stack.lights) == pytest.approx(1)
    assert made.stack.noise
    assert made.stack.noise < 0.6 * np.mean([i.noise for i in made.stack.lights])

    inner = raw.planes[:, 20:-20, 20:-20]
    np.testing.assert_allclose(np.median(inner, axis=(1, 2)), 0.001 * TINTS, atol=5e-5)
    registration = calibrated_in(folder)[0].registration
    assert registration and registration.reference
    sky = place_of(int(Path(registration.reference).name[9]) - 1)
    away = np.hypot(*(sky[:, None] - sky[None]).transpose(2, 0, 1)) + 99 * np.eye(len(sky))
    edge = np.minimum(sky, [SIZE[1], SIZE[0]] - sky).min(axis=1)
    good = (edge > 30) & (away.min(axis=1) > 20)
    bright = [i for i in np.argsort(-LIGHT) if good[i]][:15]
    light = np.array([[light_at(p, *sky[i]) for i in bright] for p in raw.planes])
    np.testing.assert_allclose(np.median(light / light[1], axis=1), TINTS, rtol=0.01)
    found = [stars_of(Raw(p[None], (0.0, 1.0))).places for p in raw.planes]
    for places in (found[0], found[2]):
        mine, theirs = nearest_pairs(found[1], places, 0.8)
        assert len(mine) > 100
        assert np.abs(np.median(places[theirs] - found[1][mine], axis=0)).max() < 0.05


def test_what_only_one_light_shows_is_left_out(folder: Path) -> None:
    lights = calibrated_in(folder)
    transform = lights[2].registration.transform if lights[2].registration else None
    assert transform
    (made,) = stack_lights(folder, [OSC], Job())
    planes = read_redshift(Path(made.stack.path)).raw.planes
    y, x = np.mgrid[: SIZE[0], : SIZE[1]] + 0.5
    places = transform(np.stack([x.ravel(), y.ravel()], 1)).reshape(*SIZE, 2)
    inside = (places > 12).all(axis=2) & (places < [SIZE[1] - 12, SIZE[0] - 12]).all(axis=2)
    line = (np.abs(places[..., 1] - TRAIL - 1) < 1) & inside
    for plane, tint in zip(planes, TINTS, strict=True):
        assert abs(np.median(plane[line]) - np.median(plane)) < 0.02 * tint * 0.02
    ray = np.hypot(places[..., 0] - RAY[1] - 0.5, places[..., 1] - RAY[0] - 0.5) < 1.2
    assert planes[0][ray].max() < 0.02
    assert made.high[ray].max() >= 1


def test_colours_share_weights_and_the_light_that_sets_the_level(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def watched(*args: Any, **more: Any) -> Any:
        seen.append((combining.combine(*args, **more), args[0]))
        return seen[-1][0]

    monkeypatch.setattr(run, "combine", watched)
    (made,) = stack_lights(folder, [OSC], Job())
    assert len(seen) == 3
    best = int(np.argmax([i.weight for i in made.stack.lights]))
    for result, lights in seen:
        assert result.weights == seen[0][0].weights
        assert (result.sky, result.signal) == (lights[best].sky, lights[best].signal)


@pytest.mark.parametrize("count", [1, 2])
def test_few_lights(folder: Path, count: int) -> None:
    paths = sorted(str(p) for p in folder.iterdir())
    set_used(folder, set(paths[:count]))
    (made,) = stack_lights(folder, [OSC], Job())
    assert len(made.stack.lights) == count
    assert read_redshift(Path(made.stack.path)).raw.planes.shape == (3, *SIZE)


def test_no_space(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = names(folder)
    usage = shutil.disk_usage(folder)._replace(free=1000)
    monkeypatch.setattr(module.shutil, "disk_usage", lambda _: usage)
    monkeypatch.setattr(module, "installed", lambda: 1000)
    with pytest.raises(ValueError, match="Not enough space in the working folder"):
        stack_lights(folder, [OSC], Job())
    assert names(folder) == before


def test_cancelling_in_the_second_colour_leaves_nothing(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before, job, count = names(folder), Job(), 0

    def stopped(*args: Any, **more: Any) -> Any:
        nonlocal count
        count += 1
        if count == 2:
            job.cancel()
        return combining.combine(*args, **more)

    monkeypatch.setattr(run, "combine", stopped)
    with pytest.raises(RuntimeError, match="Cancelled"):
        stack_lights(folder, [OSC], job)
    assert (count, names(folder)) == (2, before)


def test_no_drizzle_yet(folder: Path) -> None:
    assert samplings_in(folder) == []
    with pytest.raises(ValueError, match="Drizzle isn't available"):
        stack_lights(folder, [Choice(filter=None, drizzle=[1])], Job())


def test_mono_lights_do_not_mix(folder: Path) -> None:
    save(folder, "mono", colours(SKY, 9)[1], filter=None)
    register(folder, Job())
    measure_lights(folder, Job())
    with pytest.raises(ValueError, match="Mono lights can't be mixed"):
        stack_lights(folder, [OSC], Job())
