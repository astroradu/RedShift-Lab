from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import Project, write_redshift
from redshift_lab.integration.calibrate import calibrate
from redshift_lab.integration.detect import detect
from redshift_lab.integration.results import calibrated_in
from redshift_lab.jobs import Job


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    random = np.random.default_rng(1)
    for name, kind, level in (("light", "LIGHT", 900), ("dark", "DARK", 300)):
        header = fits.Header({"IMAGETYP": kind, "EXPTIME": 600, "DATE-LOC": "2025-08-25T01:00:00"})
        pixels = (level + 5 * random.standard_normal((30, 40))).astype(np.uint16)
        fits.PrimaryHDU(pixels, header).writeto(tmp_path / f"{name}.fits")
    frames = [detect(tmp_path / n) for n in ("light.fits", "dark.fits")]
    frames[0].filter = "O"
    out = tmp_path / "out"
    out.mkdir()
    assert calibrate(frames, True, [], out, Job()).saved == 1
    return out


def test_lists_what_was_done(folder: Path) -> None:
    (light,) = calibrated_in(folder)
    assert light.frame.name == "light_cal.redshift"
    assert (light.frame.filter, light.frame.exposure, light.frame.error) == ("O", 600, None)
    assert light.source == str(folder.parent / "light.fits")
    assert light.source_exists
    assert (light.dark, light.bias, light.flat) == ([str(folder.parent / "dark.fits")], None, None)
    assert (light.hot, light.cold) == (0, 0)


def test_original_that_is_gone(folder: Path) -> None:
    (folder.parent / "light.fits").unlink()
    (light,) = calibrated_in(folder)
    assert not light.source_exists


def test_only_calibrated_files_of_this_folder(folder: Path) -> None:
    raw = Raw(np.zeros((1, 30, 40), np.float32), (0.0, 1.0))
    write_redshift(folder / "other.redshift", Project(raw))
    (folder / "inside").mkdir()
    (folder / "light_cal.redshift").rename(folder / "inside" / "light_cal.redshift")
    (folder / ".light_cal.redshift").write_bytes(b"")
    (folder / "notes.txt").touch()
    assert calibrated_in(folder) == []


def test_damaged_file_is_listed_with_the_reason(folder: Path) -> None:
    path = folder / "light_cal.redshift"
    path.write_bytes(path.read_bytes()[:5000])
    (folder / "worse.redshift").write_bytes(b"nothing")
    cut, worse = calibrated_in(folder)
    assert cut.frame.error and "cut short" in cut.frame.error
    assert worse.frame.error
    assert worse.source is None


def test_calibrated_light_without_a_type(folder: Path) -> None:
    path = folder / "light_cal.redshift"
    raw = Raw(np.zeros((1, 30, 40), np.float32), (0.0, 1.0))
    write_redshift(path, Project(raw, calibration={"source": "/a.fits"}))
    assert detect(path.rename(folder / "x.redshift")).kind == "light"
