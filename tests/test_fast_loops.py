import numpy as np
import pytest

from redshift_lab.denoise.kernels import median_grid
from redshift_lab.integration import kernels
from redshift_lab.integration.defects import is_mosaic
from redshift_lab.measure.scan import gaps
from redshift_lab.stacking.kernels import _along, along_lines, follow
from redshift_lab.stacking.trails import _LINES

RANDOM = np.random.default_rng(4)


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("digits", [1, 7])
def test_median_of_the_neighbours(step: int, digits: int) -> None:
    pixels = RANDOM.normal(size=(30, 41)).round(digits).astype(np.float32)
    padded, out = np.pad(pixels, step, mode="reflect"), np.empty_like(pixels)
    kernels.median_of_8(padded, step, out, 0, 30)
    shifts = [(y, x) for y in (0, step, 2 * step) for x in (0, step, 2 * step) if (y, x) != (step, step)]
    around = [padded[y : y + 30, x : x + 41] for y, x in shifts]
    np.testing.assert_array_equal(out, np.median(around, axis=0))


@pytest.mark.parametrize("size", [(5, 5), (6, 90), (70, 80), (4, 9)])
def test_gaps_are_whole_blocks(size: tuple[int, int]) -> None:
    zero = RANDOM.random(size) < 0.8
    zero[: size[0] // 2] = True
    expected = np.zeros(size, bool)
    for y in range(size[0] - 4):
        for x in range(size[1] - 4):
            if zero[y : y + 5, x : x + 5].all():
                expected[y : y + 5, x : x + 5] = True
    np.testing.assert_array_equal(gaps(zero), expected)


@pytest.mark.parametrize(("step", "reach"), [(4, 10), (1, 1), (3, 4)])
def test_median_grid(step: int, reach: int) -> None:
    pixels = RANDOM.normal(size=(50, 60)).astype(np.float32)
    pixels[20:, 30:] += 100
    pixels[:9, :9] = 0
    out = np.empty((-(-50 // step) + 1, -(-60 // step) + 1), np.float32)
    median_grid(pixels, step, reach, out, 0, len(out))
    for gy, gx in np.ndindex(out.shape):
        y, x = min(gy * step, 49), min(gx * step, 59)
        around = np.sort(pixels[max(y - reach, 0) : y + reach + 1, max(x - reach, 0) : x + reach + 1], None)
        assert out[gy, gx] == around[len(around) // 2]


def test_mosaics_near_the_limit() -> None:
    for more in np.linspace(0, 0.04, 40):
        pixels = RANDOM.normal(0.1, 0.004, (1, 121, 150)).astype(np.float32)
        pixels[:, ::2, ::2] *= np.float32(1 + more)
        levels = [float(np.median(pixels[0, y::2, x::2])) for y in (0, 1) for x in (0, 1)]
        assert is_mosaic(pixels) == (max(levels) - min(levels) > 0.02 * max(levels))


def test_a_line_is_as_strong_when_it_is_followed() -> None:
    pixels = RANDOM.normal(size=(60, 90)).astype(np.float32)
    strength, which = np.empty_like(pixels), np.empty(pixels.shape, np.int16)
    for direction in (0, 7, 18, 30):
        line = _LINES[direction]
        along_lines(pixels, line[None], strength, which, 0, 60)
        alone = [[max(_along(pixels, line, y, x), 0) for x in range(90)] for y in range(60)]
        np.testing.assert_array_equal(strength, np.array(alone, np.float32))
        out = np.zeros(pixels.shape, np.uint8)
        follow(pixels, line, np.array([[30, 40]]), 0.5, out)
        assert out.sum() > 1 and (strength[out == 1] > 0.5).sum() >= out.sum() - 1
