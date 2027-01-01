import numpy as np
import pytest

from redshift_lab.imaging.image import Image
from redshift_lab.imaging.readers import Raw
from redshift_lab.jobs import Job
from redshift_lab.measure.psf import Star, like_stars, measure_psf

NOISE = 0.0005
SKY = 0.02
MAJOR, MINOR, ANGLE, EXPONENT = 4.0, 3.0, 30.0, 2.5


def profile(size: int, x: float, y: float, amplitude: float) -> np.ndarray:
    v, u = np.mgrid[:size, :size]
    dx, dy = u + 0.5 - x, -(v + 0.5 - y)
    t = np.radians(ANGLE)
    along, across = dx * np.cos(t) + dy * np.sin(t), dy * np.cos(t) - dx * np.sin(t)
    unit = 2 * (2 ** (1 / EXPONENT) - 1) ** 0.5
    r = (along * unit / MAJOR) ** 2 + (across * unit / MINOR) ** 2
    return amplitude * (1 + r) ** -EXPONENT


def field(extra: list[tuple[float, float, float]]) -> np.ndarray:
    rng = np.random.default_rng(2)
    size = 480
    image = rng.normal(SKY, NOISE, (size, size))
    for y in range(40, size, 80):
        for x in range(40, size, 80):
            image += profile(size, x + rng.random(), y + rng.random(), rng.uniform(0.1, 0.6))
    for star in extra:
        image += profile(size, *star)
    return np.clip(image, 0, 1).astype(np.float32)


def measure(pixels: np.ndarray) -> list[Star]:
    return measure_psf(Image(Raw(pixels[None], (0.0, 1.0))), Job())


def nearest(stars: list[Star], x: float, y: float) -> Star:
    return min(stars, key=lambda s: (s.x - x) ** 2 + (s.y - y) ** 2)


def flux(amplitude: float) -> float:
    unit = 2 * (2 ** (1 / EXPONENT) - 1) ** 0.5
    return np.pi * amplitude * MAJOR * MINOR / unit**2 / (EXPONENT - 1)


def test_profile_is_recovered() -> None:
    stars = measure(field([(80.3, 80.6, 0.4)]))
    assert len(stars) == 37
    star = nearest(stars, 80.3, 80.6)
    assert (star.x, star.y) == pytest.approx((80.3, 80.6), abs=0.02)
    assert (star.major, star.minor) == pytest.approx((MAJOR, MINOR), rel=0.02)
    assert star.angle == pytest.approx(ANGLE, abs=1)
    assert star.exponent == pytest.approx(EXPONENT, rel=0.05)
    assert not star.shared_exponent
    assert star.amplitude == pytest.approx(0.4, rel=0.02)
    assert star.background == pytest.approx(SKY, abs=0.001)
    assert star.residual == pytest.approx(NOISE, rel=0.2)
    assert star.magnitude == pytest.approx(-2.5 * np.log10(flux(0.4)), abs=0.04)
    assert not any(s.saturated for s in stars)
    assert [s.magnitude for s in stars] == sorted(s.magnitude for s in stars)


def test_a_sky_at_zero_gives_the_same_profiles() -> None:
    pixels = field([])
    before, after = measure(pixels), measure(pixels - np.float32(SKY))
    assert len(after) == len(before)
    for a, b in zip(after, before, strict=True):
        assert a.background == pytest.approx(b.background - SKY, abs=1e-5)
        assert a.major == pytest.approx(b.major, rel=1e-3)


def test_faint_star_gets_no_exponent_of_its_own() -> None:
    star = nearest(measure(field([(80.3, 80.6, 0.006)])), 80.3, 80.6)
    assert (star.x, star.y) == pytest.approx((80.3, 80.6), abs=0.3)
    assert star.shared_exponent
    assert star.exponent == pytest.approx(EXPONENT, rel=0.05)
    assert (star.major * star.minor) ** 0.5 == pytest.approx((MAJOR * MINOR) ** 0.5, rel=0.2)


@pytest.mark.parametrize("uneven", [0.0, 0.1])
def test_saturated_star_is_restored(uneven: float) -> None:
    pixels = field([(80.3, 80.6, 4.0)])
    top = pixels == 1
    pixels[top] -= uneven * np.random.default_rng(3).random(int(top.sum())).astype(np.float32)
    stars = measure(pixels)
    star = nearest(stars, 80.3, 80.6)
    assert star.saturated
    assert sum(s.saturated for s in stars) == 1
    assert star.amplitude == pytest.approx(4, rel=0.1)
    assert (star.major, star.minor) == pytest.approx((MAJOR, MINOR), rel=0.05)
    assert stars[0] == star


def test_close_neighbour_does_not_distort_a_star() -> None:
    stars = measure(field([(80.3, 80.6, 0.2), (90.3, 80.2, 0.3)]))
    for x, y, amplitude in ((80.3, 80.6, 0.2), (90.3, 80.2, 0.3)):
        star = nearest(stars, x, y)
        assert (star.x, star.y) == pytest.approx((x, y), abs=0.1)
        assert (star.major, star.minor) == pytest.approx((MAJOR, MINOR), rel=0.08)
        assert star.amplitude == pytest.approx(amplitude, rel=0.05)


def test_image_without_stars_is_refused() -> None:
    pixels = np.random.default_rng(2).normal(SKY, NOISE, (200, 200)).astype(np.float32)
    with pytest.raises(ValueError, match="No stars"):
        measure(pixels)


def test_what_is_too_large_or_too_long_for_a_star_is_left_out() -> None:
    rows = np.zeros((104, 12))
    rng = np.random.default_rng(1)
    rows[:, 3], rows[:, 4], rows[:, 5] = 0.1, 4 + rng.normal(0, 0.2, 104), 3.6
    rows[50, 3] = 0.6
    rows[100, 4:6] = 40, 38
    rows[101, 4:6] = 12, 2
    rows[102, 3:6] = 0.5, 9, 8.5
    rows[103, 4:6], rows[103, 11] = (11, 10), 1
    assert np.flatnonzero(~like_stars(rows)).tolist() == [100, 101]
    rows[:, 5] *= 0.4
    assert np.flatnonzero(~like_stars(rows)).tolist() == [100, 101]
