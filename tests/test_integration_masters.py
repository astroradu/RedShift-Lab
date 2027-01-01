from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from redshift_lab.imaging.image import to_unit
from redshift_lab.imaging.readers import Raw
from redshift_lab.integration.masters import combine, master_flat, to_range

type Pixels = np.ndarray[Any, np.dtype[np.float32]]

SHAPE = (1, 120, 150)


def go_on() -> None:
    pass


def noise(count: int, level: float = 0.1) -> list[Pixels]:
    random = np.random.default_rng(1)
    return [
        (level + 0.001 * random.standard_normal(SHAPE)).astype(np.float32) for _ in range(count)
    ]


def combined(frames: list[Pixels]) -> Pixels:
    return combine(len(frames), frames.__getitem__, go_on)


def test_unclipped() -> None:
    raw = Raw(np.array([[[-0.1, 0.5, 1.5]]], np.float32), (0, 1))
    assert to_unit(raw).tolist() == [[[0, 0.5, 1]]]
    np.testing.assert_allclose(to_unit(raw, clip=False), raw.planes)


@pytest.mark.parametrize(
    ("dtype", "limits", "zero"),
    [
        (np.int16, (-32768.0, 32767.0), 32768),
        (np.uint16, (0.0, 65535.0), 0),
        (np.int16, (0.0, 32767.0), 0),
        (np.int32, (0.0, 2.0**31 - 1), 0),
        (np.uint32, (0.0, 2.0**32 - 1), 0),
        (np.float32, None, 0),
        (np.float32, (0.0, 65535.0), 0),
    ],
)
@pytest.mark.parametrize("peak", [3000, 30000, 130000])
def test_camera_units_have_one_scale(
    dtype: Any, limits: tuple[float, float] | None, zero: int, peak: int
) -> None:
    if np.dtype(dtype).itemsize == 2:
        peak = min(peak, 32000)
    raw = Raw((np.array([[[2000, peak]]], np.int64) - zero).astype(dtype), limits)
    np.testing.assert_allclose(to_range(raw)[0, 0], [2000 / 65535, peak / 65535], rtol=1e-6)


def test_scaled_files_keep_their_range() -> None:
    full = Raw(np.array([[[2**31, 2**32 - 1]]], np.uint32), (0.0, 2.0**32 - 1))
    np.testing.assert_allclose(to_range(full)[0, 0], [0.5, 1], rtol=1e-6)
    unit = Raw(np.array([[[-0.01, 0.5, 1.3]]], np.float32), None)
    np.testing.assert_allclose(to_range(unit), unit.planes)


def test_combine_small_sets() -> None:
    a, b, c, d = noise(4)
    np.testing.assert_array_equal(combined([a]), a)
    np.testing.assert_allclose(combined([a, b]), (a + b) / 2, atol=1e-7)
    np.testing.assert_allclose(combined([a, b, c]), np.median([a, b, c], axis=0), atol=1e-7)
    np.testing.assert_allclose(combined([a, b, c, d]), np.median([a, b, c, d], axis=0), atol=1e-7)


@pytest.mark.parametrize("count", [5, 10, 30])
def test_outlier_is_left_out(count: int) -> None:
    frames = noise(count)
    frames[3][0, 50, 60] = 0.9
    assert abs(combined(frames)[0, 50, 60] - 0.1) < 0.002


@pytest.mark.parametrize("count", [5, 10, 30])
def test_clean_noise_is_kept(count: int) -> None:
    frames = noise(count)
    result = combined(frames)
    assert result.std() < 1.1 * np.mean(frames, axis=0).std()
    assert abs(result.mean() - 0.1) < 1e-5


def test_identical_frames() -> None:
    frame = noise(1)[0]
    np.testing.assert_allclose(combined([frame] * 8), frame, rtol=1e-6)


def test_flat_from_changing_light() -> None:
    y, x = np.mgrid[-1:1:120j, -1:1:150j]
    vignetting = (1 - 0.3 * (x**2 + y**2) / 2)[None].astype(np.float32)
    offset = np.full(SHAPE, 0.03, np.float32)
    frames = [vignetting * level + offset for level in np.linspace(0.2, 0.5, 8, dtype=np.float32)]
    flat = master_flat(8, frames.__getitem__, offset, go_on)
    np.testing.assert_allclose(flat, vignetting / vignetting.mean(), atol=1e-4)


def test_ready_flat_and_dead_pixel() -> None:
    ready = np.full(SHAPE, 0.4, np.float32)
    ready[0, 5, 5] = 0
    flat = master_flat(1, lambda _: ready, None, go_on)
    assert flat[0, 5, 5] == np.float32(0.1)
    assert abs(flat[0, 6, 6] - 1) < 1e-3


def test_flat_darker_than_its_offset() -> None:
    dark, offset = np.full(SHAPE, 0.01, np.float32), np.full(SHAPE, 0.03, np.float32)
    with pytest.raises(ValueError, match="darker"):
        master_flat(1, lambda _: dark, offset, go_on)


def test_frames_of_another_size() -> None:
    frames = [*noise(5), np.zeros((1, 10, 10), np.float32)]
    with pytest.raises(ValueError, match="size"):
        combined(frames)


def test_cancel_stops_combining() -> None:
    frames, read, asked = noise(8), [], []

    def check() -> None:
        asked.append(1)
        if len(asked) == 3:
            raise RuntimeError("cancelled")

    def frame(i: int) -> Pixels:
        read.append(i)
        return frames[i]

    combine_frames: Callable[..., Pixels] = combine
    with pytest.raises(RuntimeError, match="cancelled"):
        combine_frames(8, frame, check)
    assert read == [0, 1]
