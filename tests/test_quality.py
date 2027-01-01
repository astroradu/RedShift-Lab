from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lights import SIZE, SKY, colours, moved_by, picture, save

from redshift_lab.imaging.image import Image
from redshift_lab.imaging.mosaic import interpolate, spread_of
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import update_metadata
from redshift_lab.integration.results import calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.measure.psf import measure_psf
from redshift_lab.measure.scan import (
    find_peaks,
    find_stars,
    measure_noise,
    noise_to_detect,
    scan,
)
from redshift_lab.registration.common import backwards, common_area
from redshift_lab.registration.files import Area, Quality, Registration
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.registration.quality import is_current, measure_lights
from redshift_lab.registration.register import register
from redshift_lab.registration.stars import noise_of_grey, stars_of
from redshift_lab.registration.transform import Transform, fit, identity
from redshift_lab.stacking import kernels
from redshift_lab.stacking.combine import STEP, grid_of
from redshift_lab.stacking.light import open_light

W, H = 4000, 3000
RGGB = ("BAYERPAT", "RGGB", "")
CORNERS = np.array([[0, 0], [W, 0], [0, H], [W, H]], float)


def turned(degrees: float, dx: float = 0, dy: float = 0, size: Any = (W, H)) -> Transform:
    a, middle = np.radians(degrees), np.array(size) / 2
    corners = CORNERS * np.array(size) / (W, H)
    to = (corners - middle) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return fit(corners, to + middle + (dx, dy), np.ones(4), 0, *size)


def shared(*transforms: Transform) -> Area:
    area = common_area([(t, W, H) for t in transforms], W, H)
    assert area
    x, y = np.meshgrid(
        np.linspace(area.x, area.x + area.width, 50), np.linspace(area.y, area.y + area.height, 50)
    )
    for transform in transforms:
        places = transform(np.stack([x.ravel(), y.ravel()], 1))
        assert ((places >= 0) & (places <= [W, H])).all()
    return area


def test_shifted_lights_share_nearly_all() -> None:
    area = shared(identity(W, H), turned(0, 200, -100))
    assert area.width >= W - 200 - 48
    assert area.height >= H - 100 - 48


def test_a_light_turned_by_90_degrees_leaves_a_square() -> None:
    area = shared(identity(W, H), turned(90))
    assert abs(area.width - area.height) <= 32
    assert area.width >= H - 64


def test_a_light_turned_by_45_degrees() -> None:
    area = shared(identity(W, H), turned(45))
    assert area.width * area.height > 0.3 * W * H


def test_lights_that_share_nothing() -> None:
    assert common_area([(identity(W, H), W, H), (turned(0, 5000), W, H)], W, H) is None


def test_backwards_undoes_a_bent_transform() -> None:
    random = np.random.default_rng(1)
    points = random.uniform(0, 1, (2000, 2)) * [W, H]
    away = (points - [W / 2, H / 2]) / 2500
    bent = turned(3, 40, 30)(points) + 5 * away * (away**2).sum(1, keepdims=True)
    transform = fit(points, bent, np.ones(len(points)), 3, W, H)
    assert np.abs(backwards(transform, W, H)(transform(points)) - points).max() < 0.02


FRAME = (SIZE[1], SIZE[0])


def put(
    folder: Path, name: str, pixels: Any, dx: float = 0, filter_: str = "H", degrees: float = 0
) -> None:
    path = save(folder, name, pixels, filter=filter_)
    entry = Registration(reference="/a.fits", size=FRAME, transform=turned(degrees, dx, 0, FRAME))
    update_metadata(path, path, registration=entry.model_dump())


def numbers(folder: Path) -> dict[str, Quality]:
    lights = {i.frame.name.split("_")[0]: i.quality for i in calibrated_in(folder)}
    return {name: quality for name, quality in lights.items() if quality}


def test_numbers_come_from_the_shared_area_only(tmp_path: Path) -> None:
    plain = picture(SKY, 1)
    crowd = plain.copy()
    crowd[:, :80] += picture(np.roll(SKY, 7, axis=0) * [0.1, 1] + [5, 0], 3)[:, :80]
    found = []
    for pixels in (plain, crowd):
        put(tmp_path, "a", pixels)
        put(tmp_path, "b", picture(moved_by(0, -100, 0), 2), dx=-100)
        assert measure_lights(tmp_path, Job()) == 2
        found.append(numbers(tmp_path)["a"])
    assert found[0].area.x >= 100
    assert found[0].stars == found[1].stars
    assert found[0].fwhm == pytest.approx(found[1].fwhm, rel=1e-3)
    assert found[0].noise == pytest.approx(found[1].noise, rel=1e-3)


def test_a_shifted_copy_measures_the_same(tmp_path: Path) -> None:
    put(tmp_path, "a", picture(SKY, 1))
    put(tmp_path, "b", picture(moved_by(0, 60, 0), 2), dx=60)
    assert measure_lights(tmp_path, Job()) == 2
    a, b = numbers(tmp_path).values()
    assert a.stars and a.fwhm and a.noise and a.signal
    assert b.stars == pytest.approx(a.stars, rel=0.02)
    assert b.fwhm == pytest.approx(a.fwhm, rel=0.01)
    assert b.noise == pytest.approx(a.noise, rel=0.02)
    assert b.signal == pytest.approx(a.signal, rel=0.01)
    whole = picture(SKY, 1) + np.float32(0.01)
    noise, layers = measure_noise(whole)
    stars = find_stars(whole, find_peaks(layers, noise))
    assert a.fwhm == pytest.approx(np.median(np.sqrt(stars[:, 2] * stars[:, 3])), rel=0.01)
    assert a.noise == pytest.approx(5e-4, rel=0.03)


@pytest.mark.parametrize("degrees", [90, 180])
def test_the_same_stars_are_compared_in_a_turned_light(tmp_path: Path, degrees: float) -> None:
    put(tmp_path, "a", picture(SKY, 1))
    put(tmp_path, "b", picture(moved_by(degrees, 0, 0), 2), degrees=degrees)
    assert measure_lights(tmp_path, Job()) == 2
    a, b = numbers(tmp_path).values()
    assert a.signal and b.signal
    assert b.signal / a.signal == pytest.approx(1, abs=0.01)
    assert b.stars == pytest.approx(a.stars, rel=0.03)


def test_signal_is_the_brightness_of_the_same_stars_in_the_same_filter(tmp_path: Path) -> None:
    clear, dim = picture(SKY, 1), picture(SKY, 2, stars=False)
    dim += 0.5 * (picture(SKY, 3) - picture(SKY, 3, stars=False))
    put(tmp_path, "h1", clear)
    put(tmp_path, "h2", dim)
    put(tmp_path, "o1", dim, filter_="O")
    assert measure_lights(tmp_path, Job()) == 3
    found = numbers(tmp_path)
    h1, h2, o1 = (found[n].signal for n in ("h1", "h2", "o1"))
    assert h1 and h2
    assert h2 / h1 == pytest.approx(0.5, abs=0.01)
    assert 1 in (h1, h2)
    assert o1 == 1


def test_a_light_that_cannot_be_measured_keeps_its_reason(tmp_path: Path) -> None:
    put(tmp_path, "a", picture(SKY, 1))
    put(tmp_path, "b", picture(SKY, 2))
    put(tmp_path, "cloud", picture(SKY, 3, stars=False))
    assert measure_lights(tmp_path, Job()) == 2
    found = numbers(tmp_path)
    assert found["a"].fwhm and found["b"].fwhm
    assert (found["cloud"].problem or "").startswith("Too few stars")
    assert found["cloud"].signal is None
    assert is_current(calibrated_in(tmp_path))


def test_too_small_an_area_names_the_light(tmp_path: Path) -> None:
    put(tmp_path, "a", picture(SKY, 1))
    put(tmp_path, "b", picture(SKY, 2))
    put(tmp_path, "far", picture(SKY, 3), dx=625)
    with pytest.raises(ValueError, match="far_cal") as err:
        measure_lights(tmp_path, Job())
    assert "a_cal" not in str(err.value)
    assert not numbers(tmp_path)


def test_numbers_are_current_only_together(tmp_path: Path) -> None:
    put(tmp_path, "a", picture(SKY, 1))
    put(tmp_path, "b", picture(SKY, 2))
    assert not is_current(calibrated_in(tmp_path))
    measure_lights(tmp_path, Job())
    assert is_current(calibrated_in(tmp_path))
    old = numbers(tmp_path)["a"]
    other = old.model_copy(update={"area": Area(x=0, y=0, width=99, height=99)})
    update_metadata(
        tmp_path / "a_cal.redshift", tmp_path / "a_cal.redshift", quality=other.model_dump()
    )
    assert not is_current(calibrated_in(tmp_path))
    register(tmp_path, Job())
    assert not numbers(tmp_path)


def test_colours_of_a_colour_camera(tmp_path: Path) -> None:
    noise = 6e-4
    save(tmp_path, "a", colours(SKY, 1, noise), "RGGB")
    save(tmp_path, "b", colours(moved_by(180, 3.3, 2.6), 2, noise) * np.float32(0.5), "GBRG")
    register(tmp_path, Job())
    assert measure_lights(tmp_path, Job()) == 2
    lights = calibrated_in(tmp_path)
    for light, factor in zip(lights, (1, 0.5), strict=True):
        assert light.quality and light.quality.colours
        for one in light.quality.colours:
            assert one.noise == pytest.approx(noise * factor, rel=0.05)
    signal = [i.quality.of(c).signal for i in lights for c in range(3) if i.quality]
    ratios = np.divide(signal[3:], signal[:3])
    np.testing.assert_allclose(ratios, 0.5, rtol=0.02)

    size = Area(x=0, y=0, width=SIZE[1], height=SIZE[0])
    stars = []
    for light in lights:
        assert light.registration and light.registration.transform
        for c in range(3):
            plane = open_light(Path(light.frame.path), False, colour=c)
            moved, factor_ = np.empty((2, *SIZE), np.float32)
            grid = grid_of(light.registration.transform, size)
            kernels.resample(plane, grid, STEP, 0, 1, np.inf, moved, factor_, 0, SIZE[0])
            stars.append(stars_of(Raw(np.nan_to_num(moved, nan=0.001)[None], (0.0, 1.0))).places)
    for places in stars[1:]:
        mine, theirs = nearest_pairs(stars[0], places, 0.8)
        assert len(mine) > 50
        assert np.abs(np.median(places[theirs] - stars[0][mine], axis=0)).max() < 0.05


@pytest.mark.parametrize("colour", [None, 0, 1])
def test_noise_of_filled_pixels_is_not_taken_for_stars(colour: int | None) -> None:
    noise = 5 + np.random.default_rng(4).normal(0, 0.01, (800, 800)).astype(np.float32)

    def peaks(image: Any, level: float | None = None) -> int:
        found, layers = measure_noise(np.ascontiguousarray(image))
        return len(find_peaks(layers, level or found))

    usual = peaks(noise)
    if colour is None:
        grey = (noise[:-1, :-1] + noise[1:, :-1] + noise[:-1, 1:] + noise[1:, 1:]) / 4
        found = peaks(grey, noise_of_grey(grey, 0.5, 0))
    else:
        found = peaks(interpolate(noise, "RGGB", colour), noise_to_detect(0.01, *spread_of(colour)))
    assert found <= 3 * usual + 20


def test_the_workboard_finds_the_stars_of_a_mosaic_and_not_its_noise() -> None:
    size = 900
    places = np.random.default_rng(3).uniform(20, size - 20, (60, 2))
    y, x = np.mgrid[:size, :size] + 0.5
    clean = sum(0.05 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 1.4**2)) for a, b in places)
    noise = np.random.default_rng(4).normal(0, 1e-3, (size, size))
    raw = Raw((0.02 + clean + noise)[None].astype(np.float32), (0.0, 1.0), headers=(RGGB,))
    image = Image(raw)
    found = np.array([(s.x, s.y) for s in measure_psf(image, Job())])
    near = np.hypot(*(found[:, None] - places[None]).transpose(2, 0, 1)).min(axis=1)
    assert (near < 1).sum() > 50
    assert (near > 1).sum() <= 3
    scanned = scan(image, Job())
    assert scanned.stars == len(found)
    alone = Image(raw._replace(planes=(0.02 + noise)[None].astype(np.float32))).grey()
    assert scanned.noise == pytest.approx(float(alone.std()), rel=0.05)


def test_colour_lights_registered_by_an_older_version_have_to_be_registered_again(
    tmp_path: Path,
) -> None:
    for i in range(3):
        save(tmp_path, str(i), colours(moved_by(180 * (i == 2), i, 0), i), "RGGB")
    register(tmp_path, Job())
    measure_lights(tmp_path, Job())
    assert is_current(calibrated_in(tmp_path))
    for light in calibrated_in(tmp_path):
        assert light.registration
        old = light.registration.model_dump(exclude={"centred"})
        update_metadata(Path(light.frame.path), Path(light.frame.path), registration=old)
    assert not is_current(calibrated_in(tmp_path))
    with pytest.raises(ValueError, match="Register them again"):
        measure_lights(tmp_path, Job())
