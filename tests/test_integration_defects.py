from typing import Any

import numpy as np

from redshift_lab.imaging.readers import Raw
from redshift_lab.integration.defects import (
    find_cold,
    find_hot,
    is_mosaic,
    repair,
    spacing,
)
from redshift_lab.integration.defects import noise as deviation

type Pixels = np.ndarray[Any, np.dtype[np.float32]]


def noise(level: float, deviation: float, seed: int = 1) -> Pixels:
    random = np.random.default_rng(seed)
    return (level + deviation * random.standard_normal((1, 200, 220))).astype(np.float32)


def test_hot_needs_both_limits() -> None:
    dark, light = noise(0.03, 0.0001), noise(0.05, 0.001, 2)
    dark[0, 20, 30] += 0.02
    dark[0, 0, 0] += 0.02
    dark[0, 40, 50] += 0.002
    assert np.argwhere(find_hot(dark, deviation(light, 1), 1)).tolist() == [[0, 0, 0], [0, 20, 30]]


def test_a_star_is_not_hot() -> None:
    dark, light = noise(0.03, 0.0001), noise(0.05, 0.001, 2)
    light[0, 20, 30] = 1
    assert not find_hot(dark, deviation(light, 1), 1).any()


def test_cold() -> None:
    flat = noise(1, 0.005)
    flat[0, 20, 30], flat[0, 40, 50] = 0.7, 0.9
    assert np.argwhere(find_cold(flat, 1)).tolist() == [[0, 20, 30]]


def test_smooth_vignetting_is_not_cold() -> None:
    flat = np.broadcast_to(np.linspace(1, 0.5, 220, dtype=np.float32), (1, 200, 220)).copy()
    assert not find_cold(flat, 1).any()


def test_repair() -> None:
    pixels = noise(0.1, 0.01)
    before = pixels.copy()
    bad = np.zeros(pixels.shape, bool)
    bad[0, 20, 30] = bad[0, 0, 0] = bad[0, 99:102, 99:102] = True
    pixels[bad] = 5
    repair(pixels, bad, 1)
    np.testing.assert_array_equal(pixels[~bad], before[~bad])
    ring = before[0, 19:22, 29:32].ravel()
    assert pixels[0, 20, 30] == np.float32(np.median(np.delete(ring, 4)))
    assert pixels[0, 0, 0] == np.float32(np.median(before[0, :2, :2].ravel()[1:]))
    around = before[0, 98:103, 98:103][~bad[0, 98:103, 98:103]]
    assert pixels[0, 100, 100] == np.float32(np.median(around))
    assert pixels.max() < 1


def test_nothing_good_nearby() -> None:
    pixels, bad = noise(0.1, 0.01), np.zeros((1, 200, 220), bool)
    bad[0, 50:57, 50:57] = True
    pixels[bad] = 5
    repair(pixels, bad, 1)
    assert pixels[0, 53, 53] == 5
    assert pixels[0, 50, 50] < 1


def test_colour_camera() -> None:
    levels = np.array([[0.1, 0.2], [0.3, 0.4]], np.float32)
    pixels = np.tile(levels, (100, 110))[None].copy()
    assert not find_cold(pixels, 2).any()
    bad = np.zeros(pixels.shape, bool)
    for y, x in ((20, 30), (21, 30), (0, 1), (199, 219)):
        bad[0, y, x] = True
    expected = pixels.copy()
    pixels[bad] = 5
    repair(pixels, bad, 2)
    np.testing.assert_array_equal(pixels, expected)


def test_mosaic_is_seen_in_the_pixels() -> None:
    assert not is_mosaic(noise(0.4, 0.005))
    assert is_mosaic(noise(0.4, 0.005) * np.tile([[0.9, 1], [1, 0.95]], (100, 110)))
    assert not is_mosaic(np.repeat(noise(0.4, 0.005), 3, axis=0))


def test_spacing() -> None:
    mono, colour = np.zeros((1, 4, 4), np.uint16), np.zeros((3, 4, 4), np.uint16)
    pattern = (("BAYERPAT", "RGGB", ""),)
    assert spacing(Raw(mono, None)) == 1
    assert spacing(Raw(mono, None, headers=pattern)) == 2
    assert spacing(Raw(colour, None, headers=pattern)) == 1
