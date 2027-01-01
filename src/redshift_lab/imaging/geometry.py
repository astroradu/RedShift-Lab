from typing import Any, NamedTuple

import numpy as np

from redshift_lab.imaging.image import Image, Pixels, halve
from redshift_lab.imaging.parallel import for_rows

_MOST_VALUES = 2**30


class _Move(NamedTuple):
    matrix: tuple[float, float, float, float]
    inverse: str


GEOMETRY = {
    "rotate_180": _Move((-1, 0, 0, -1), "rotate_180"),
    "rotate_cw": _Move((0, -1, 1, 0), "rotate_ccw"),
    "rotate_ccw": _Move((0, 1, -1, 0), "rotate_cw"),
    "mirror_horizontal": _Move((-1, 0, 0, 1), "mirror_horizontal"),
    "mirror_vertical": _Move((1, 0, 0, -1), "mirror_vertical"),
    "upsample": _Move((2, 0, 0, 2), "downsample"),
    "downsample": _Move((0.5, 0, 0, 0.5), "upsample"),
}
SCALE = "scale"
MOVES = (*GEOMETRY, SCALE)


def matrix_of(step: dict[str, Any], size: tuple[int, int]) -> tuple[float, float, float, float]:
    if step["type"] == SCALE:
        return step["width"] / size[0], 0, 0, step["height"] / size[1]
    return GEOMETRY[step["type"]].matrix


def reverse(step: dict[str, Any], size: tuple[int, int]) -> dict[str, Any] | None:
    if step["type"] == SCALE:
        return {"type": SCALE, "width": size[0], "height": size[1]}
    move = GEOMETRY.get(step["type"])
    return {"type": move.inverse} if move else None


def inverse(matrix: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    a, b, c, d = matrix
    size = a * d - b * c
    return d / size, -b / size, -c / size, a / size


def check_size(values: int) -> None:
    if values > _MOST_VALUES:
        raise ValueError("The image would get too large")


def change(image: Image, kind: str) -> Image:
    pixels = image.levels[0]
    if kind == "upsample":
        return image.with_pixels(_doubled(pixels))
    if kind == "downsample":
        _, height, width = pixels.shape
        if min(height, width) < 2:
            raise ValueError("The image is too small to downsample")
        return image.with_pixels(halve(pixels[:, : height // 2 * 2, : width // 2 * 2]))
    match kind:
        case "rotate_180":
            view = pixels[:, ::-1, ::-1]
        case "rotate_cw":
            view = pixels[:, ::-1].swapaxes(1, 2)
        case "rotate_ccw":
            view = pixels[:, :, ::-1].swapaxes(1, 2)
        case "mirror_horizontal":
            view = pixels[:, :, ::-1]
        case _:
            view = pixels[:, ::-1]
    out: Pixels = np.empty(view.shape, np.float32)

    def copy(y0: int, y1: int) -> None:
        out[:, y0:y1] = view[:, y0:y1]

    for_rows(out.shape[1], copy)
    return image.with_pixels(out)


def _doubled(pixels: Pixels) -> Pixels:
    channels, height, width = pixels.shape
    check_size(pixels.size * 4)
    out: Pixels = np.empty((channels, 2 * height, 2 * width), np.float32)

    def work(y0: int, y1: int) -> None:
        wide = pixels[:, y0:y1].repeat(2, axis=2)
        out[:, 2 * y0 : 2 * y1 : 2] = wide
        out[:, 2 * y0 + 1 : 2 * y1 : 2] = wide

    for_rows(height, work)
    return out


def move_solution(
    solution: dict[str, Any], matrix: tuple[float, float, float, float], size: tuple[int, int]
) -> dict[str, Any]:
    wcs = solution["wcs"]
    a, b, c, d = matrix
    left = -min(a * size[0], 0) - min(b * size[1], 0)
    top = -min(c * size[0], 0) - min(d * size[1], 0)

    def place(x: float, y: float) -> tuple[float, float]:
        return a * x + b * y + left, c * x + d * y + top

    def points(name: str) -> list[dict[str, Any]]:
        moved = ((p, place(p["x"], p["y"])) for p in solution[name])
        return [{**p, "x": x, "y": y} for p, (x, y) in moved]

    e, f, g, h = inverse(matrix)
    m11, m12, m21, m22 = wcs["matrix"]
    turned = bool(b)

    def terms(name: str, factor: float) -> list[tuple[int, int, float]]:
        if turned:
            return [(j, i, factor * v * f**i * g**j) for i, j, v in wcs[name]]
        return [(i, j, factor * v * e**i * h**j) for i, j, v in wcs[name]]

    return {
        **solution,
        "stars": points("stars"),
        "objects": points("objects"),
        "wcs": {
            **wcs,
            "reference": place(*wcs["reference"]),
            "matrix": (m11 * e + m12 * g, m11 * f + m12 * h, m21 * e + m22 * g, m21 * f + m22 * h),
            "a": terms("b", b) if turned else terms("a", a),
            "b": terms("a", c) if turned else terms("b", d),
        },
    }
