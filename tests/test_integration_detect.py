from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import imagecodecs
import numpy as np
import pytest
import tifffile
from astropy.io import fits

from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import Project, read_redshift, write_redshift
from redshift_lab.imaging.summary import summarise
from redshift_lab.integration.detect import detect
from redshift_lab.integration.pixels import guess_kind

DATA = np.zeros((30, 40), np.uint16)
HISTORY = "D:/x/a_-12.00c_g125_8.00s_0000.fits&quot; D:/x/a_-12.00c_g125_8.00s_0001.fits"


def write_fits(path: Path, **headers: Any) -> Path:
    path.parent.mkdir(exist_ok=True)
    header = fits.Header([(k.replace("_", "-"), v) for k, v in headers.items()])
    fits.PrimaryHDU(DATA, header).writeto(path)
    return path


def write_xisf(path: Path, headers: dict[str, str], properties: str = "") -> Path:
    keywords = "".join(f'<FITSKeyword name="{k}" value="{v}"/>' for k, v in headers.items())
    xml = (
        '<xisf xmlns="http://example.com/xisf"><Image geometry="40:30:1" sampleFormat="UInt16" '
        f'location="attachment:2048:{DATA.nbytes}">{keywords}{properties}</Image></xisf>'
    ).encode()
    head = b"XISF0100" + len(xml).to_bytes(4, "little") + bytes(4) + xml
    path.write_bytes(head.ljust(2048, b"\0") + DATA.tobytes())
    return path


def test_header_beats_name(tmp_path: Path) -> None:
    f = detect(
        write_fits(
            tmp_path / "flat_O_5s_-1c_g1_bin4.fits",
            **{"IMAGETYP": "Dark Frame", "FILTER": "Ha", "EXPTIME": 300, "SET_TEMP": -10},
            **{"CCD_TEMP": -9.8, "GAIN": 100, "XBINNING": 1},
        )
    )
    assert (f.kind, f.kind_source, f.filter, f.filter_source) == ("dark", "header", "H", "header")
    assert (f.exposure, f.temperature, f.gain, f.binning) == (300, -10, 100, 1)
    assert (f.width, f.height, f.channels, f.error) == (40, 30, 1, None)


def test_name_then_folder_fill_the_gaps(tmp_path: Path) -> None:
    (tmp_path / "Flats").mkdir()
    tifffile.imwrite(tmp_path / "Flats" / "x_OIII_2s.tif", DATA)
    f = detect(tmp_path / "Flats" / "x_OIII_2s.tif")
    assert (f.kind, f.kind_source, f.filter, f.filter_source) == ("flat", "folder", "O", "name")
    assert f.exposure == 2


def test_master_takes_settings_from_its_sources(tmp_path: Path) -> None:
    gain = '<Property id="Instrument:Camera:Gain" type="Float64" value="0.946"/>'
    history = f'<Property id="History" type="String">{HISTORY}</Property>'
    f = detect(write_xisf(tmp_path / "a.xisf", {"IMAGETYP": "'Master Dark'"}, gain + history))
    assert (f.kind, f.master, f.temperature, f.gain) == ("dark", True, -12, 125)


def test_sources_are_ignored_on_a_single_frame(tmp_path: Path) -> None:
    headers = {"IMAGETYP": "'LIGHT'", "SET-TEMP": "-5"}
    f = detect(write_xisf(tmp_path / "a.xisf", headers, f"<Property>{HISTORY}</Property>"))
    assert (f.master, f.temperature, f.gain) == (False, -5, None)


@pytest.mark.parametrize(
    "name", ["bad.xisf", "bad.fits", "bad.tif", "bad.png", "bad.gif", "bad.redshift"]
)
def test_unreadable_file_keeps_its_reason(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"nonsense")
    f = detect(tmp_path / name)
    assert (f.kind, f.width) == ("unknown", 0)
    assert f.error


def test_cut_off_files_are_unreadable(tmp_path: Path) -> None:
    fits.PrimaryHDU(np.zeros((300, 400), np.uint16)).writeto(tmp_path / "light.fits")
    write_xisf(tmp_path / "light.xisf", {})
    write_redshift(tmp_path / "light.redshift", Project(Raw(DATA[None], (0, 1))))
    tifffile.imwrite(tmp_path / "light.tif", DATA)
    for path in list(tmp_path.iterdir()):
        assert detect(path).error is None
        path.write_bytes(
            path.read_bytes()[:-3000] if path.suffix == ".fits" else path.read_bytes()[:-100]
        )
        assert "cut short" in (detect(path).error or "")


def test_summary_of_every_format(tmp_path: Path) -> None:
    colour = np.zeros((30, 40, 3), np.uint16)
    hdus = fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(DATA, fits.Header({"GAIN": 7}))])
    hdus[0].header["OBJECT"] = "M31"
    hdus.writeto(tmp_path / "a.fz")
    tifffile.imwrite(tmp_path / "a.tif", colour, photometric="rgb")
    (tmp_path / "a.png").write_bytes(imagecodecs.png_encode(colour))
    crop = {"type": "crop", "x": 1, "y": 1, "width": 5, "height": 5}
    raw = Raw(DATA[None], (0, 1), headers=(("GAIN", 7, ""),))
    write_redshift(tmp_path / "a.redshift", Project(raw, (crop,)))

    sizes = {p.suffix: summarise(p)[:3] for p in tmp_path.iterdir()}
    mono, rgb = (40, 30, 1), (40, 30, 3)
    assert sizes == {".fz": mono, ".tif": rgb, ".png": rgb, ".redshift": mono}
    assert summarise(tmp_path / "a.redshift").headers == (("GAIN", 7, ""),)
    assert {("GAIN", 7), ("OBJECT", "M31")} <= {h[:2] for h in summarise(tmp_path / "a.fz").headers}


def synthetic(kind: str) -> Raw:
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:600, 0:800]
    if kind == "light":
        data = rng.normal(2000, 40, x.shape)
        for cx, cy in zip(rng.uniform(10, 790, 60), rng.uniform(10, 590, 60), strict=True):
            data += 4000 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 8)
    elif kind == "flat":
        data = 25000 * (1 - 0.1 * ((x - 400) ** 2 + (y - 300) ** 2) / 250000)
        data += rng.normal(0, 160, x.shape)
    else:
        data = rng.normal(1920, 15, x.shape)
        data[rng.integers(0, 600, 200), rng.integers(0, 800, 200)] = 60000
    return Raw(data.astype(np.uint16)[None], (0, 65535))


@pytest.mark.parametrize("kind", ["light", "flat", "dark"])
def test_guess_from_pixels(kind: str) -> None:
    assert guess_kind(synthetic(kind)) == kind


def test_pixels_are_the_last_resort(tmp_path: Path) -> None:
    tifffile.imwrite(tmp_path / "x.tif", synthetic("flat").planes[0])
    f = detect(tmp_path / "x.tif")
    assert (f.kind, f.kind_source) == ("flat", "pixels")


def test_a_long_exposure_is_not_a_bias(tmp_path: Path) -> None:
    f = detect(write_fits(tmp_path / "M31_offset_50_0001.fits", EXPTIME=300))
    assert (f.kind, f.kind_source) == ("dark", "pixels")


@pytest.mark.parametrize(
    ("folder", "source"),
    [("Dark Shark Nebula", "pixels"), ("biases", "folder"), ("Darks", "folder")],
)
def test_folder_type(tmp_path: Path, folder: str, source: str) -> None:
    assert detect(write_fits(tmp_path / folder / "x_0001.fits")).kind_source == source


UTC_1 = "2025-08-25T01:00:00"
LOCAL = "2025-08-25T04:18:18.365"


@pytest.mark.parametrize(
    ("name", "headers", "expected"),
    [
        (
            "a_2025-01-01_01-01-01",
            {"DATE_LOC": LOCAL, "DATE_OBS": UTC_1},
            datetime(2025, 8, 25, 4, 18, 18, 365000),
        ),
        (
            "a_2025-08-25_04-18-18",
            {"DATE_LOC": " ", "DATE_OBS": UTC_1},
            datetime(2025, 8, 25, 4, 18, 18),
        ),
        ("a", {"DATE_OBS": UTC_1, "SITELONG": 30.0}, datetime(2025, 8, 25, 3)),
        ("a", {"DATE_OBS": UTC_1 + "Z", "SITELONG": 30.0}, datetime(2025, 8, 25, 3)),
        ("a", {"DATE_OBS": "2025-08-25", "SITELONG": 30.0}, datetime(2025, 8, 25, 20)),
        ("a", {"DATE_OBS": "nonsense"}, None),
        ("a", {"DATE_LOC": "2025-08-25"}, datetime(2025, 8, 25, 20)),
        ("a_2025-08-25", {"DATE_LOC": "0001-01-01T00:00:00"}, datetime(2025, 8, 25, 20)),
        ("a", {"DATE_OBS": "0001-01-01T00:00:00"}, None),
        ("a", {"DATE_OBS": "9999-12-31T23:59:59"}, None),
        (
            "a",
            {"DATE_OBS": UTC_1},
            datetime(2025, 8, 25, 1, tzinfo=UTC).astimezone().replace(tzinfo=None),
        ),
    ],
)
def test_taken(
    tmp_path: Path, name: str, headers: dict[str, Any], expected: datetime | None
) -> None:
    f = detect(write_fits(tmp_path / f"{name}.fits", IMAGETYP="LIGHT", **headers))
    assert (f.error, f.taken) == (None, expected)


def test_master_taken_from_its_sources(tmp_path: Path) -> None:
    sources = "D:/x/H_2025-07-29_12-53-23_0001.fits&quot; D:/x/H_2025-07-29_12-53-14_0000.fits"
    headers = {"IMAGETYP": "'Master Flat'", "DATE-OBS": "'2025-07-29T09:53:14'"}
    f = detect(write_xisf(tmp_path / "a.xisf", headers, f"<Property>{sources}</Property>"))
    assert f.taken == datetime(2025, 7, 29, 12, 53, 14)


def test_calibrated_file_is_recognised(tmp_path: Path) -> None:
    raw = Raw(DATA[None], (0, 1), headers=(("IMAGETYP", "LIGHT", ""),))
    entry = {"source": "/a.fits"}
    write_redshift(tmp_path / "a_cal.redshift", Project(raw, calibration=entry))
    write_redshift(tmp_path / "a.redshift", Project(raw))
    assert detect(tmp_path / "a_cal.redshift").calibrated
    assert not detect(tmp_path / "a.redshift").calibrated
    assert read_redshift(tmp_path / "a_cal.redshift").calibration == entry
