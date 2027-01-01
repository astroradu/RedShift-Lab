from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

from redshift_lab.imaging.export import export
from redshift_lab.imaging.mosaic import Pattern, cells, interpolate, pattern_of
from redshift_lab.imaging.readers import Raw, read_image
from redshift_lab.imaging.store import ImageStore

PATTERNS: list[Pattern] = ["RGGB", "BGGR", "GRBG", "GBRG"]
COLOURS = np.array([0.2, 0.5, 0.3], np.float32)


def mosaic_of(colours: Any, pattern: Pattern) -> Any:
    out = np.empty(colours.shape[1:], np.float32)
    for c in range(3):
        for y, x in cells(pattern, c):
            out[y::2, x::2] = colours[c, y::2, x::2]
    return out


def flat(height: int, width: int) -> Any:
    return np.broadcast_to(COLOURS[:, None, None], (3, height, width))


def halves(height: int, width: int) -> Any:
    out = flat(height, width).copy()
    out[:, : height // 2] = COLOURS[::-1, None, None]
    return out


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("size", [(64, 64), (63, 65)])
def test_a_flat_colour_is_exact(pattern: Pattern, size: tuple[int, int]) -> None:
    image = flat(*size)
    np.testing.assert_allclose(interpolate(mosaic_of(image, pattern), pattern), image, atol=1e-6)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_colours_stay_in_place(pattern: Pattern) -> None:
    y, x = np.mgrid[:64, :64] + 0.5
    star = np.exp(-((x - 31.3) ** 2 + (y - 30.8) ** 2) / (2 * (3.2 / 2.3548) ** 2))
    true = star * np.array([0.5, 1, 0.8])[:, None, None]
    for found, wanted in zip(interpolate(mosaic_of(true, pattern), pattern), true, strict=True):
        assert found.sum() == pytest.approx(wanted.sum(), rel=0.01)
        place = (found * x).sum() / found.sum(), (found * y).sum() / found.sum()
        assert place == pytest.approx((31.3, 30.8), abs=0.05)


def test_one_colour_is_the_same() -> None:
    mosaic = np.random.default_rng(1).random((40, 50), np.float32)
    whole = interpolate(mosaic, "GRBG")
    for c in range(3):
        np.testing.assert_array_equal(interpolate(mosaic, "GRBG", c), whole[c])


@pytest.mark.parametrize("value", [-0.01, 1.2])
def test_nothing_is_clipped(value: float) -> None:
    out = interpolate(np.full((8, 8), value, np.float32), "RGGB")
    np.testing.assert_allclose(out, value, rtol=1e-5)


@pytest.mark.parametrize("height", [64, 63])
def test_rows_from_the_bottom(tmp_path: Path, height: int) -> None:
    scene = halves(height, 80)
    stored = mosaic_of(scene[:, ::-1], "RGGB")
    header = fits.Header([("BAYERPAT", "RGGB"), ("ROWORDER", "BOTTOM-UP")])
    fits.PrimaryHDU(stored, header).writeto(tmp_path / "a.fits")

    def check(raw: Raw) -> None:
        pattern = pattern_of(raw)
        assert pattern
        found = interpolate(raw.planes[0], pattern)
        away = np.abs(np.arange(height) - height // 2) > 3
        np.testing.assert_allclose(found[:, away], scene[:, away], atol=1e-6)

    check(read_image(tmp_path / "a.fits"))
    store = ImageStore()
    export(tmp_path / "b.fits", store.open(tmp_path / "a.fits"), False)
    check(read_image(tmp_path / "b.fits"))


def test_offsets() -> None:
    def found(*headers: Any, planes: int = 1) -> Pattern | None:
        return pattern_of(Raw(np.zeros((planes, 8, 8)), None, headers=headers))

    pattern = ("BAYERPAT", " rggb ", "")
    assert found(pattern) == "RGGB"
    assert found(pattern, ("XBAYROFF", 1, "")) == "GRBG"
    assert found(pattern, ("YBAYROFF", 1, "")) == "GBRG"
    assert found(pattern, planes=3) is None
    assert found(("BAYERPAT", "RGBG", "")) is None
    assert found() is None
