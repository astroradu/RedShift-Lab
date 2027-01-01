from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from redshift_lab.astrometry import names
from redshift_lab.astrometry.names import NameList, SolvedStars, name_stars
from redshift_lab.imaging.readers import read_image


@pytest.fixture
def sky(monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    listed = NameList(
        np.array([(50.0, 50.0), (100.0, 100.0), (150.0, 150.0), (20.0, 180.0)]) / 3600,
        np.array([5.0, 6.0, 7.0, 8.0]),
        ["Matched", "Seen", "Nothing there", "Wrong brightness"],
    )
    monkeypatch.setattr(names, "name_list", lambda: listed)
    pixels = np.random.default_rng(1).normal(0.1, 0.001, (200, 200)).astype(np.float32)
    pixels[103:106, 95:98] = 0.9
    return pixels


def test_names_go_to_real_star_positions(sky: np.ndarray) -> None:
    solved = SolvedStars(
        np.array([(53.0, 48.0), (51.0, 50.0), (20.0, 180.0)]), np.array([5.4, 12.0, 13.0])
    )
    found = name_stars(
        sky, solved, (0.028, 0.028), 1.0, 1.0, lambda ra, dec: (ra * 3600, dec * 3600)
    )
    assert [s.name for s in found] == ["Matched", "Seen"]
    assert (found[0].x, found[0].y) == (53.0, 48.0)
    assert (found[1].x, found[1].y) == pytest.approx((96, 104), abs=0.01)


def test_blank_area_gets_no_name(sky: np.ndarray) -> None:
    none = SolvedStars(np.empty((0, 2)), np.empty(0))
    found = name_stars(
        np.zeros_like(sky), none, (0.028, 0.028), 1.0, 1.0, lambda ra, dec: (ra * 3600, dec * 3600)
    )
    assert found == []


@pytest.mark.parametrize(
    ("date", "year"),
    [("2025-08-24T19:39:19.740", 2025.6463), ("2000-01-01T12:00:00Z", 2000.0), ("junk", None)],
)
def test_fits_date(tmp_path: Path, date: str, year: float | None) -> None:
    hdu = fits.PrimaryHDU(np.zeros((8, 8), np.uint16))
    hdu.header["DATE-OBS"] = date
    hdu.writeto(tmp_path / "a.fits")
    read = read_image(tmp_path / "a.fits").year
    assert read == (None if year is None else pytest.approx(year, abs=1e-3))
