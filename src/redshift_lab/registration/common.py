import numpy as np
from numpy.typing import NDArray

from redshift_lab.registration.files import Area
from redshift_lab.registration.transform import Points, Transform, fit

STEP = 16
_MARGIN = 8
_GRID = 40


def common_area(lights: list[tuple[Transform, int, int]], width: int, height: int) -> Area | None:
    covered = np.logical_and.reduce([coverage(*light, width, height) for light in lights])
    x, y, columns, rows = _largest(covered)
    if columns < 2 or rows < 2:
        return None
    return Area(x=x * STEP, y=y * STEP, width=(columns - 1) * STEP, height=(rows - 1) * STEP)


def coverage(
    transform: Transform, light_width: int, light_height: int, width: int, height: int
) -> NDArray[np.bool_]:
    x, y = np.meshgrid(np.arange(0.0, width + 1, STEP), np.arange(0.0, height + 1, STEP))
    places = transform(np.stack([x.ravel(), y.ravel()], 1))
    far = np.array([light_width, light_height]) - _MARGIN
    inside: NDArray[np.bool_] = ((places >= _MARGIN) & (places <= far)).all(axis=1)
    return inside.reshape(x.shape)


def backwards(transform: Transform, width: int, height: int) -> Transform:
    x, y = np.meshgrid(np.linspace(0, width, _GRID), np.linspace(0, height, _GRID))
    places: Points = np.stack([x.ravel(), y.ravel()], 1)
    order = max(transform.order, 3)
    return fit(transform(places), places, np.ones(len(places)), order, width, height)


def _largest(covered: NDArray[np.bool_]) -> tuple[int, int, int, int]:
    best, found = 0, (0, 0, 0, 0)
    columns = covered.shape[1]
    heights = [0] * (columns + 1)
    for y, row in enumerate(covered.tolist()):
        open_: list[tuple[int, int]] = []
        for x in range(columns + 1):
            heights[x] = heights[x] + 1 if x < columns and row[x] else 0
            start = x
            while open_ and open_[-1][1] >= heights[x]:
                start, high = open_.pop()
                if high * (x - start) > best:
                    best, found = high * (x - start), (start, y - high + 1, x - start, high)
            open_.append((start, heights[x]))
    return found
