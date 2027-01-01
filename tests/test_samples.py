import json
import struct
import zlib
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import (
    Project,
    load_samples,
    read_redshift,
    read_redshift_header,
    write_redshift,
)
from redshift_lab.imaging.samples import pack_samples, unpack_samples

RANDOM = np.random.default_rng(3)
NOISE = 1e-3
STEP = NOISE / 16


def sky(level: float = 0.02, shape: tuple[int, int, int] = (2, 300, 401)) -> np.ndarray:
    return (level + NOISE * RANDOM.normal(size=shape)).astype(np.float32)


def rounded(planes: np.ndarray) -> np.ndarray:
    packed = pack_samples(planes, STEP)
    out = np.empty_like(planes)
    unpack_samples(memoryview(packed.data), packed.about, out)
    return out


def test_rounding_is_right_to_half_a_step() -> None:
    planes = sky()
    planes[0, 5, 5], planes[1, 7, 7] = 1, -0.3
    assert np.abs(rounded(planes) - planes).max() < 0.501 * STEP
    assert len(pack_samples(planes, STEP).data) < planes.nbytes / 4


def test_medians_dont_jump_from_step_to_step() -> None:
    for level in (0, 0.3 * STEP, 0.5 * STEP):
        planes = sky(level, (1, 600, 800))
        assert abs(np.median(rounded(planes)) - np.median(planes)) < 0.03 * STEP


def test_missing_pixels_stay_missing_and_others_dont_become_so() -> None:
    planes = sky(0)
    planes[0, :50, :60] = 0
    np.testing.assert_array_equal(rounded(planes) == 0, planes == 0)


@pytest.mark.parametrize("odd", [np.nan, np.inf, 1e30])
def test_what_cant_be_rounded_is_kept_exactly(odd: float) -> None:
    planes = sky()
    planes[1, 2, 3] = odd
    np.testing.assert_array_equal(rounded(planes), planes)


def test_room_is_used(tmp_path: Path) -> None:
    planes = sky()
    write_redshift(tmp_path / "a.redshift", Project(Raw(planes, (0.0, 1.0))))
    room = np.empty_like(planes)
    assert load_samples(tmp_path / "a.redshift", room=room) is room
    np.testing.assert_array_equal(room, planes)


def test_files_of_older_versions_open(tmp_path: Path) -> None:
    planes = sky(shape=(1, 30, 40))
    image: dict[str, Any] = {"width": 40, "height": 30, "channels": 1, "dtype": "<f4", "limits": [0, 1], "linear": True, "year": None}
    mask = np.arange(1200, dtype="<u2")
    part = zlib.compress(mask.view(np.uint8).reshape(-1, 2).T.tobytes(), 1)
    data = len(part).to_bytes(4, "little") + part
    key = sha256(data).hexdigest()
    metadata = {"headers": [], "solution": None, "measurement": None, "psf": [{"x": 1.0}], "mask": {"key": key, "inverted": False, "on": True}}
    masks = [{"key": key, "width": 40, "height": 30, "length": len(data)}]
    header = json.dumps({"image": image, "instructions": [], "metadata": metadata, "masks": masks}).encode()
    start = (struct.pack("<8sII", b"REDSHIFT", 2, len(header)) + header).ljust(4096, b"\0")
    path = tmp_path / "old.redshift"
    path.write_bytes(start + planes.tobytes() + sha256(planes.tobytes()).digest() + data)

    for _ in range(2):
        found = read_redshift(path)
        np.testing.assert_array_equal(found.raw.planes, planes)
        np.testing.assert_array_equal(load_samples(path), planes)
        assert found.psf == [{"x": 1.0}]
        np.testing.assert_allclose(found.masks[key].weights().ravel(), mask / 65535, atol=1e-6)
        write_redshift(path, found)
    assert "packed" in read_redshift_header(path)[0]["image"]
