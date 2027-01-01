from typing import Any

from redshift_lab.measure.kernels import kernel


@kernel
def median_of_8(padded: Any, step: int, out: Any, y0: int, y1: int) -> None:
    two = 2 * step
    for y in range(y0, y1):
        for x in range(out.shape[1]):
            a, b, c = padded[y, x], padded[y, x + step], padded[y, x + two]
            d, e = padded[y + step, x], padded[y + step, x + two]
            f, g, h = padded[y + two, x], padded[y + two, x + step], padded[y + two, x + two]
            a, b, c, d = min(a, b), max(a, b), min(c, d), max(c, d)
            a, c, b, d = min(a, c), max(a, c), min(b, d), max(b, d)
            b, c = min(b, c), max(b, c)
            e, f, g, h = min(e, f), max(e, f), min(g, h), max(g, h)
            e, g, f, h = min(e, g), max(e, g), min(f, h), max(f, h)
            f, g = min(f, g), max(f, g)
            low = max(max(min(a, h), min(b, g)), max(min(c, f), min(d, e)))
            high = min(min(max(a, h), max(b, g)), min(max(c, f), max(d, e)))
            out[y, x] = (low + high) / 2


@kernel
def ranks(plane: Any, top: int, left: int, low: float, high: float) -> tuple[int, int, int]:
    below, inside, count = 0, 0, 0
    for y in range(top, plane.shape[0], 2):
        row = plane[y, left::2]
        for x in range(row.size):
            below += row[x] < low
            inside += row[x] <= high
        count += row.size
    return below, inside, count
