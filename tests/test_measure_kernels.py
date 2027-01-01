import numpy as np
import pytest

from redshift_lab.measure import kernels


@pytest.mark.parametrize("height", [17, 40, 301])
@pytest.mark.parametrize("strip", [1, 7, 64, 400])
def test_layers_are_the_same_in_any_strips(height: int, strip: int) -> None:
    random = np.random.default_rng(2)
    grey = random.normal(1, 0.05, (height, 90)).astype(np.float32)
    grey[random.random(grey.shape) < 0.01] = 0

    missing = grey <= 0
    steps = [np.where(missing, np.float32(1), grey)]
    for j in range(3):
        steps.append(np.empty_like(grey))
        kernels.smooth(steps[j], steps[j + 1], 1 << j, 0, height)
    expected = [steps[1], steps[3], np.where(missing, np.float32(np.nan), grey - steps[1])]

    found = [np.full_like(grey, -1) for _ in range(3)]
    for y in range(0, height, strip):
        kernels.split_layers(grey, 1.0, *found, y, min(y + strip, height))
    for a, b in zip(found, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_surroundings_leave_out_the_pixel_itself_and_missing_ones() -> None:
    detail = np.arange(1, 50, dtype=np.float32).reshape(7, 7)
    detail[2, 2] = np.nan
    found = np.empty((3, 3, 2), np.float32)
    kernels.with_surroundings(detail, 3, found, 0, 3)
    around = detail[1:6, 1:6].copy()
    around[2, 2] = np.nan
    assert found[1, 1].tolist() == [25, pytest.approx(np.nanmean(around**2))]
    corner = np.array([2, 3, 8, 9, 10, 15, 16], np.float32)
    assert found[0, 0].tolist() == [1, pytest.approx(np.mean(corner**2))]


def test_a_hot_pixel_beside_a_bright_star_is_no_star() -> None:
    y, x = np.mgrid[:27, :27]
    pixels = np.random.default_rng(7688).normal(0.02, 0.0003, (27, 27))
    pixels += 0.02 * (1 + ((x - 25) ** 2 + (y - 19) ** 2) / 14) ** -2.5
    pixels[13, 13] += 0.006
    found = np.ones((1, kernels.STAR_FIELDS))
    kernels.fit_stars(pixels.astype(np.float32), np.array([[13, 13]], np.int32), 13, 5.8, found, 0, 1)
    assert not found.any()


def test_logarithm_and_exponential_are_exact() -> None:
    random = np.random.default_rng(1)
    shares = np.concatenate([10 ** random.uniform(-12, 0, 5000), [1.0, 0.5, 0.5**0.5]])
    log = np.empty_like(shares)
    kernels._log(shares, log, log.view(np.int64))
    np.testing.assert_allclose(log, np.log(shares), rtol=1e-14)

    powers = -np.concatenate([10 ** random.uniform(-12, 1.6, 5000), [0.0, 300.0, 690.0]])
    exp = np.empty_like(powers)
    kernels._exp(powers, exp, exp.view(np.int64))
    np.testing.assert_allclose(exp, np.exp(powers), rtol=1e-13)


def test_only_the_first_of_close_places_is_kept() -> None:
    places = np.array([[10.0, 10.0], [10.5, 10.0], [11.2, 10.0], [0.0, 0.0], [10.0, 11.0]])
    keep = np.empty(5, bool)
    kernels.first_of_each(places, 1.0, keep)
    assert keep.tolist() == [True, False, True, True, True]
