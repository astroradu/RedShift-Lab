import numpy as np
import pytest

from redshift_lab.registration.files import Area
from redshift_lab.registration.transform import Transform, fit
from redshift_lab.stacking import dither
from redshift_lab.stacking.dither import sampling_of

WIDTH, HEIGHT = 4144, 2822
AREA = Area(x=0, y=0, width=WIDTH, height=HEIGHT)


def light(x: float = 0, y: float = 0, degrees: float = 0) -> Transform:
    corners = np.array([[0, 0], [WIDTH, 0], [0, HEIGHT], [WIDTH, HEIGHT]], float)
    middle, angle = np.array([WIDTH, HEIGHT]) / 2, np.deg2rad(degrees)
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    moved = (corners - middle) @ turn + middle + (x, y)
    return fit(corners, moved, np.ones(4), 0, WIDTH, HEIGHT)


def undithered(lights: list[Transform]) -> list[int]:
    return sampling_of(lights, AREA).undithered


def test_no_shift_and_whole_shifts_are_undithered() -> None:
    random = np.random.default_rng(1)
    assert undithered([light()] * 20) == list(range(9))
    assert undithered([light(*random.integers(-30, 30, 2)) for _ in range(20)]) == list(range(9))


def test_random_shifts_are_dithered() -> None:
    for seed in range(50):
        random = np.random.default_rng(seed)
        assert undithered([light(*random.uniform(-8, 8, 2)) for _ in range(40)]) == []


def test_shifts_of_a_small_part_of_a_pixel_are_undithered() -> None:
    random = np.random.default_rng(3)
    lights = [light(*random.uniform(-0.2, 0.2, 2)) for _ in range(20)]
    assert undithered(lights) == list(range(9))


def test_two_places_half_a_pixel_apart_are_dithered() -> None:
    assert undithered([light()] * 10 + [light(0.5, 0.5)] * 10) == []


def test_a_shift_along_one_axis_only_is_undithered() -> None:
    random = np.random.default_rng(2)
    lights = [light(random.uniform(-8, 8), random.integers(-8, 8)) for _ in range(20)]
    assert undithered(lights) == list(range(9))


def test_a_turn_around_the_middle_leaves_only_the_middle() -> None:
    assert undithered([light(degrees=d) for d in np.linspace(-0.1, 0.1, 20)]) == [4]


def test_a_flip_alone_does_not_depend_on_where_it_is_looked_at() -> None:
    random = np.random.default_rng(4)
    for _ in range(100):
        shift = random.uniform(-8, 8, 2)
        found = undithered([light()] * 10 + [light(*shift, degrees=180)] * 10)
        assert found in ([], list(range(9)))


def test_the_parts_are_those_of_the_framing() -> None:
    turned = [light(degrees=d) for d in np.linspace(-0.05, 0.05, 20)]
    corner = Area(x=WIDTH // 2, y=HEIGHT // 2, width=900, height=900)
    assert sampling_of(turned, corner).undithered[0] == 0


@pytest.mark.parametrize(("count", "few"), [(9, [1, 2]), (12, [2]), (15, [])])
def test_few_lights(count: int, few: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dither, "LEAST", {1: 10, 2: 15})
    found = sampling_of([light()] * count, AREA)
    assert (found.lights, found.few) == (count, few)


def test_two_lights_are_only_few() -> None:
    assert undithered([light()] * 2) == []
