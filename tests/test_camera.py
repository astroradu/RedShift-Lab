from collections import namedtuple
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import rawpy

from redshift_lab.imaging.mosaic import pattern_of
from redshift_lab.imaging.readers import read_image
from redshift_lab.imaging.summary import summarise

SAMPLE = Path(__file__).parents[2] / "sample/osc/lights/IMG_7005.CR2"
Sizes = namedtuple("Sizes", "width height top_margin left_margin flip")


class Camera:
    def __init__(self, **changes: Any) -> None:
        self.white_level = 16224
        self.raw_pattern = np.array([[0, 1], [3, 2]], np.uint8)
        self.color_desc = b"RGBG"
        self.black_level_per_channel = [1018, 1019, 1029, 1026]
        self.sizes = Sizes(6, 4, 18, 30, 5)
        self.raw_image_visible = np.arange(24, dtype=np.uint16).reshape(4, 6) + 1000
        self.other = SimpleNamespace(
            shutter_speed=30.0, iso_speed=1600.0, timestamp=datetime(2022, 3, 2, 21, 46, 30)
        )
        self.__dict__.update(changes)

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *_: object) -> None:
        pass


def use(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **changes: Any) -> Path:
    monkeypatch.setattr(rawpy, "imread", lambda _: Camera(**changes))
    path = tmp_path / "a.CR2"
    path.write_bytes(b"raw")
    return path


def test_values_fill_16_bits_and_nothing_is_turned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = use(monkeypatch, tmp_path)
    raw = read_image(path)
    np.testing.assert_array_equal(raw.planes[0], 4 * (np.arange(24).reshape(4, 6) + 1000))
    assert (raw.planes.dtype, raw.limits, pattern_of(raw)) == (np.uint16, (0, 65535), "RGGB")
    values = {name: value for name, value, _ in raw.headers}
    assert [values[f"BLACK{i}"] for i in range(1, 5)] == [4072, 4076, 4104, 4116]
    assert (values["EXPTIME"], values["GAIN"]) == (30, 1600)
    assert values["DATE-LOC"] == "2022-03-02T21:46:30"
    found = summarise(path)
    assert (found.width, found.height, found.channels, found.headers) == (6, 4, 1, raw.headers)


def test_an_odd_border_moves_the_pattern(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = use(monkeypatch, tmp_path, sizes=Sizes(6, 4, 18, 31, 0))
    assert pattern_of(read_image(path)) == "GRBG"


def test_other_patterns_are_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for pattern in (np.zeros((6, 6), np.uint8), None):
        path = use(monkeypatch, tmp_path, raw_pattern=pattern)
        with pytest.raises(ValueError, match="colour pattern isn't supported"):
            read_image(path)


def test_a_damaged_file_has_a_reason(tmp_path: Path) -> None:
    path = tmp_path / "a.cr2"
    path.write_bytes(b"not a raw file" * 100)
    with pytest.raises(ValueError, match=r"isn't supported|damaged"):
        summarise(path)


@pytest.mark.skipif(not SAMPLE.exists(), reason="the sample isn't there")
def test_a_real_file(tmp_path: Path) -> None:
    raw = read_image(SAMPLE)
    values = {name: value for name, value, _ in raw.headers}
    assert (raw.planes.shape, pattern_of(raw)) == ((1, 2602, 3908), "RGGB")
    assert (values["EXPTIME"], values["GAIN"]) == (30, 1600)
    assert values["DATE-LOC"] == "2022-03-02T21:46:30"
    assert all(4 * 1015 < values[f"BLACK{i}"] < 4 * 1035 for i in range(1, 5))
    cut = tmp_path / "cut.CR2"
    cut.write_bytes(SAMPLE.read_bytes()[:8_000_000])
    with pytest.raises(ValueError, match="damaged or cut short"):
        read_image(cut)
