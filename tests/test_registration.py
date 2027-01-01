from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lights import LIGHT, SIZE, SKY, moved_by, picture, save
from numpy.typing import NDArray

from redshift_lab.imaging.redshift import read_redshift, write_redshift
from redshift_lab.integration.results import calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.registration import kernels, overview
from redshift_lab.registration.align import Stars, align
from redshift_lab.registration.files import Area, set_frame, set_used
from redshift_lab.registration.match import find_similarity
from redshift_lab.registration.overview import make_overview, whole_area
from redshift_lab.registration.register import register
from redshift_lab.registration.transform import fit

type Points = NDArray[np.float64]

WIDTH, HEIGHT = 4000, 3000
MIDDLE = np.array([WIDTH, HEIGHT]) / 2


def turned(points: Points, degrees: float, shift: Any = (0, 0), scale: float = 1) -> Points:
    a = np.radians(degrees)
    matrix = scale * np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return (points - MIDDLE) @ matrix + MIDDLE + shift


def bent(points: Points, strength: float) -> Points:
    away = (points - MIDDLE) / np.hypot(*MIDDLE)
    return points + strength * away * (away**2).sum(axis=1, keepdims=True)


def straight(points: Points, strength: float) -> Points:
    found = points
    for _ in range(50):
        found = found - (bent(found, strength) - points)
    return found


def view(sky: Points, noise: float, random: Any) -> Stars:
    seen = sky[((sky > 0) & (sky < [WIDTH, HEIGHT])).all(axis=1)]
    return Stars(
        seen + noise * random.standard_normal(seen.shape),
        np.full(len(seen), max(noise, 1e-3)),
        fwhm=2.5,
        eccentricity=0.4,
        total=len(seen),
        width=WIDTH,
        height=HEIGHT,
    )


@pytest.mark.parametrize(
    ("degrees", "shift", "strength"),
    [(0, (3, -2), 0), (2.8, (40, 30), 3), (180, (25, -60), 3), (91, (0, 0), 1), (4, (90, 9), 25)],
)
def test_aligns_every_part_of_the_frame(degrees: float, shift: Any, strength: float) -> None:
    random = np.random.default_rng(2)
    sky = random.uniform(-500, 4500, (4000, 2))

    def second(points: Points) -> Points:
        return bent(turned(points, degrees, shift), strength)

    fit = align(view(bent(sky, strength), 0.02, random), view(second(sky), 0.02, random))
    probe = np.stack(np.meshgrid(np.linspace(1, 3999, 41), np.linspace(1, 2999, 31)), -1)
    probe = probe.reshape(-1, 2)
    truth = second(straight(probe, strength))
    inside = ((truth > 0) & (truth < [WIDTH, HEIGHT])).all(axis=1)
    off = np.hypot(*(fit.transform(probe) - truth)[inside].T)
    assert off.max() < 0.03
    assert fit.error == pytest.approx(0.02 * 2**0.5, rel=0.3)


def test_matches_when_half_of_the_stars_differ() -> None:
    random = np.random.default_rng(3)
    shared = random.uniform(0, 3000, (60, 2))
    a = np.concatenate([shared, random.uniform(0, 3000, (60, 2))])
    b = np.concatenate([turned(shared, 33, (50, 70), 1.5), random.uniform(0, 4000, (60, 2))])
    found = find_similarity(random.permutation(a), random.permutation(b))
    assert found is not None
    assert np.abs(found(shared) - turned(shared, 33, (50, 70), 1.5)).max() < 1


def test_unrelated_and_mirrored_stars_do_not_match() -> None:
    random = np.random.default_rng(4)
    a, b = random.uniform(0, 3000, (2, 500, 2))
    assert find_similarity(a, b) is None
    assert find_similarity(a, a * [-1, 1] + [3000, 0]) is None


def test_few_stars_get_a_simple_model() -> None:
    random = np.random.default_rng(5)
    sky = random.uniform(0, 3000, (12, 2))
    fit = align(view(sky, 0.05, random), view(turned(sky, 5), 0.05, random))
    corner = np.array([[0.0, 3000.0], [4000.0, 0.0]])
    assert np.abs(fit.transform(corner) - turned(corner, 5)).max() < 0.3


def test_a_part_that_is_off_is_not_accepted() -> None:
    random = np.random.default_rng(6)
    sky = random.uniform(0, 4000, (4000, 2))
    light = view(sky, 0.01, random)
    corner = (light.places < 900).all(axis=1)
    light.places[corner] += 0.6
    with pytest.raises(ValueError, match="px off"):
        align(view(sky, 0.01, random), light)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    save(tmp_path, "a", picture(SKY, 1))
    save(tmp_path, "b", picture(moved_by(3, 21.3, -8.6), 2))
    save(tmp_path, "c", picture(moved_by(180, 4.5, 7.25), 3))
    save(tmp_path, "cloud", picture(SKY, 4, stars=False))
    return tmp_path


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_registered_files(folder: Path) -> None:
    before = read_redshift(folder / "b_cal.redshift")
    result = register(folder, Job())
    assert result.registered == 3
    assert [f.name for f in result.failed] == ["cloud_cal.redshift"]
    assert names(folder) == [
        "a_reg.redshift",
        "b_reg.redshift",
        "c_reg.redshift",
        "cloud_cal.redshift",
    ]
    after = read_redshift(folder / "b_reg.redshift")
    assert (after.raw.planes == before.raw.planes).all()
    assert after.calibration == before.calibration

    lights = {i.frame.name[0:2]: i for i in calibrated_in(folder)}
    a, b, c, cloud = (lights[n].registration for n in ("a_", "b_", "c_", "cl"))
    assert a and b and c and cloud
    assert a.transform and b.transform and c.transform
    assert a.reference == b.reference == c.reference
    inner = ((SKY > 120) & (SKY < 400)).all(axis=1)
    skies = {"a": SKY, "b": moved_by(3, 21.3, -8.6), "c": moved_by(180, 4.5, 7.25)}
    origin = Path(a.reference).stem
    for name, entry in (("a", a), ("b", b), ("c", c)):
        assert entry.transform
        off = entry.transform(skies[origin][inner]) - skies[name][inner]
        assert np.abs(off).max() < 0.05
    assert (cloud.problem or "").startswith("Too few stars")
    assert cloud.transform is None


def test_registering_again(folder: Path) -> None:
    register(folder, Job())
    used = {str(folder / f"{name}_reg.redshift") for name in "ac"}
    before = {name: (folder / f"{name}_reg.redshift").stat().st_mtime_ns for name in "abc"}
    set_used(folder, used)
    after = {name: (folder / f"{name}_reg.redshift").stat().st_mtime_ns for name in "abc"}
    assert [name for name in "abc" if after[name] != before[name]] == ["b"]
    set_frame(folder, Area(x=-10, y=5, width=600, height=400))
    entry = read_redshift(folder / "c_reg.redshift")
    write_redshift(
        folder / "c_reg.redshift",
        entry._replace(raw=entry.raw._replace(planes=picture(SKY, 5, stars=False)[None])),
    )
    save(folder, "cloud", picture(moved_by(1, 2, 3), 6))
    assert register(folder, Job()).registered == 3
    assert names(folder) == [
        "a_reg.redshift",
        "b_reg.redshift",
        "c_cal.redshift",
        "cloud_reg.redshift",
    ]
    lights = {i.frame.name: i.registration for i in calibrated_in(folder)}
    b = lights["b_reg.redshift"]
    assert b and not b.enabled


def test_framing_is_kept_in_every_registered_file(folder: Path) -> None:
    register(folder, Job())
    area = Area(x=-10, y=5, width=600, height=400)
    set_frame(folder, area)
    entries = [i.registration for i in calibrated_in(folder)]
    assert [e and e.frame for e in entries] == [area, area, area, None]
    read_redshift(folder / "a_reg.redshift")


def test_another_file_with_the_name_is_left_alone(folder: Path) -> None:
    (folder / "a_reg.redshift").write_bytes(b"mine")
    register(folder, Job())
    assert (folder / "a_reg.redshift").read_bytes() == b"mine"
    assert (folder / "a_reg_2.redshift").exists()


def test_colour_camera_frames(tmp_path: Path) -> None:
    pattern = np.ones(SIZE, np.float32)
    pattern[::2, ::2], pattern[1::2, 1::2] = 0.4, 0.6
    save(tmp_path, "a", (picture(SKY, 1) + 0.02) * pattern)
    save(tmp_path, "b", (picture(moved_by(3, 21.3, -8.6), 2) + 0.02) * pattern)
    assert register(tmp_path, Job()).registered == 2


def test_nothing_to_align(tmp_path: Path) -> None:
    save(tmp_path, "a", picture(SKY, 1))
    with pytest.raises(ValueError, match="two"):
        register(tmp_path, Job())


def test_overview_names_a_damaged_light(folder: Path) -> None:
    register(folder, Job())
    path = Path(calibrated_in(folder)[1].frame.path)
    data = bytearray(path.read_bytes())
    middle = len(data) // 2
    data[middle : middle + 2000] = bytes(2000)
    path.write_bytes(data)
    with pytest.raises(ValueError, match=path.name):
        make_overview(folder)


def test_overview_overlaps_the_lights(folder: Path) -> None:
    register(folder, Job())
    whole = make_overview(folder)
    pixels = whole.raw.planes[0]
    height, width = pixels.shape
    assert width > SIZE[1] and height > SIZE[0]
    assert whole.x < 0 or whole.y < 0
    assert whole_area(folder) == Area(x=whole.x, y=whole.y, width=width, height=height)
    reference = next(
        i for i in calibrated_in(folder) if i.registration and i.registration.reference == i.source
    )
    sky = {"a": SKY, "b": moved_by(3, 21.3, -8.6), "c": moved_by(180, 4.5, 7.25)}[
        reference.frame.name[0]
    ]
    inside = ((sky > 60) & (sky < [SIZE[1] - 60, SIZE[0] - 60])).all(axis=1)
    alone = [i for i in np.flatnonzero(inside) if np.sort(np.hypot(*(sky - sky[i]).T))[1] > 20]
    star = max(alone, key=lambda i: LIGHT[i])
    x, y = sky[star] - (whole.x, whole.y)
    box = pixels[int(y) - 5 : int(y) + 6, int(x) - 5 : int(x) + 6]
    box = np.maximum(box - np.median(pixels), 0)
    rows, columns = np.mgrid[: box.shape[0], : box.shape[1]] + 0.5
    assert (box * columns).sum() / box.sum() + int(x) - 5 == pytest.approx(x, abs=0.08)
    assert (box * rows).sum() / box.sum() + int(y) - 5 == pytest.approx(y, abs=0.08)
    a_third = np.median(pixels) / 3
    assert ((pixels > 0.5 * a_third) & (pixels < 1.5 * a_third)).mean() > 0.01
    assert (pixels == 0).any()
    set_used(folder, set())
    with pytest.raises(ValueError, match="No"):
        make_overview(folder)


def test_overview_from_a_few_lights(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    register(folder, Job())
    full = make_overview(folder)
    monkeypatch.setattr(overview, "_ENOUGH", 1)
    monkeypatch.setattr(overview, "_MOST", 2)
    read: list[str] = []

    def note(path: Path) -> Any:
        read.append(path.name)
        return read_redshift(path)

    monkeypatch.setattr(overview, "read_redshift", note)
    few = make_overview(folder)
    assert len(read) == 2
    assert few[1:] == full[1:]
    a, b = few.raw.planes[0], full.raw.planes[0]
    assert ((a == 0) == (b == 0)).mean() > 0.9999
    lights = [i for i in calibrated_in(folder) if i.registration and i.registration.transform]
    area = Area(x=full.x, y=full.y, width=b.shape[1], height=b.shape[0])
    count = overview._count(lights, [0.0] * 3, area)
    for covering in (1, 2, 3):
        there = count == covering
        assert there.mean() > 0.001
        assert np.median(a[there]) == pytest.approx(np.median(b[there]), rel=0.1)


def test_picked_lights_cover_everything_first() -> None:
    covered = np.zeros((60, 10, 60), np.bool_)
    covered[:, :, :20] = True
    covered[50:, :, :20] = False
    for i in range(50, 60):
        covered[i, :, 20 + 4 * (i - 50) : 24 + 4 * (i - 50)] = True
    picked = overview._pick(covered, 7)
    assert picked[0] == 7
    assert set(picked[1:11]) == set(range(50, 60))
    assert len(picked) == len(set(picked)) == 20
    assert len(overview._pick(np.eye(30, dtype=np.bool_)[:, None], 0)) == 30
    assert len(overview._pick(np.eye(90, dtype=np.bool_)[:, None], 0)) == 40
    covered[1:] = False
    assert overview._pick(covered, 0) == [0]


@pytest.mark.parametrize("degrees", [0, 2.8, 91, 180])
def test_lights_are_counted_where_they_are_added(degrees: float) -> None:
    width, height, step = 700, 500, 16
    x, y = np.meshgrid(np.linspace(0, width, 30), np.linspace(0, height, 30))
    places = np.stack([x.ravel(), y.ravel()], 1)
    a = np.radians(degrees)
    matrix = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    middle = np.array([width, height]) / 2
    away = (places - middle) / 400
    moved = (places + 9 * away * (away**2).sum(axis=1, keepdims=True) - middle) @ matrix
    transform = fit(places, moved + middle + (31.3, -17.8), np.ones(len(places)), 3, width, height)
    corner = (-103, -211)
    added, counted = np.zeros((2, 905, 907), np.float32)
    across = corner[0] + step * np.arange(907 // step + 2.0)
    down = corner[1] + step * np.arange(905 // step + 2.0)
    corners = np.stack(np.meshgrid(across, down), axis=-1)
    grid = transform(corners.reshape(-1, 2)).reshape(corners.shape) - 0.5
    light = np.ones((height, width), np.float32)
    kernels.add_resampled(light, grid, step, 1.0, 0.0, added, 0, 905)
    factors = np.array([transform.x, transform.y]).T.copy()
    kernels.add_covered(
        factors, transform.order, transform.middle, transform.unit, corner, step,
        width, height, 0.5, counted, 0, -(-905 // step),
    )
    assert 0.2 < counted.mean() < 0.8
    assert (np.round(added) != counted).sum() <= 2
