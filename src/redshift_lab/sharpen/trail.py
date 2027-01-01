from typing import NamedTuple

import numpy as np

from redshift_lab.denoise.transforms import quick
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.sharpen import kernels
from redshift_lab.sharpen.shape import Rows, unit

LEAST = 8
_LONGEST = 40
_SHOWN = 80
_LOCAL = 40
_TRIED = 30
_PER_NODE = 40
_NODES = (3, 4)
_ROOM = 7
_ROUNDS = 90
_SETTLED = 10
_UNSURE = 2.0
_WIDTHS = (0.5, 0.58, 0.67, 0.77, 0.88, 1.0)
_EXPONENTS = (2.5, 4.5)
_AS_GOOD = 1.1
_FAINTEST = 0.01
_PHASES = 8
_WINGS = 5.0


class Star(NamedTuple):
    width: float
    exponent: float

    def at(self, dx: Rows, dy: Rows) -> Rows:
        scale = (self.width / unit(self.exponent)) ** 2
        high = (self.exponent - 1) / np.pi / scale
        return np.asarray(high * (1 + (dx * dx + dy * dy) / scale) ** -self.exponent)


class Trail(NamedTuple):
    paths: Pixels
    star: Star
    goal: Star
    size: tuple[int, int]

    @property
    def middle(self) -> Pixels:
        nodes, shares = self.nodes_at(np.array([[self.size[1] / 2, self.size[0] / 2]]))
        flat = self.paths.reshape(-1, *self.paths.shape[2:])
        out: Pixels = np.tensordot(shares[0], flat[nodes[0]], axes=1).astype(np.float32)
        return out

    def nodes_at(self, places: Rows) -> tuple[Rows, Rows]:
        down, across = self.paths.shape[:2]
        v = np.clip(places[:, 1] / self.size[0] * down - 0.5, 0, down - 1)
        u = np.clip(places[:, 0] / self.size[1] * across - 0.5, 0, across - 1)
        j, i = np.minimum(v.astype(int), max(down - 2, 0)), np.minimum(u.astype(int), max(across - 2, 0))
        b, a = v - j, u - i
        j1, i1 = np.minimum(j + 1, down - 1), np.minimum(i + 1, across - 1)
        nodes = np.stack([j * across + i, j * across + i1, j1 * across + i, j1 * across + i1], 1)
        return nodes, np.stack([(1 - b) * (1 - a), (1 - b) * a, b * (1 - a), b * a], 1)

    def tables(self) -> Pixels:
        flat = self.paths.reshape(-1, *self.paths.shape[2:])
        return np.stack([_table(self.star, path) for path in flat])

    def goal_table(self) -> Pixels:
        return _table(self.goal, np.ones((1, 1), np.float32))[None]


class Course(NamedTuple):
    length: float
    angle: float


def course_of(path: Pixels) -> Course:
    reach = len(path) // 2
    down, across = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    total = float(path.sum())
    x, y = across - (path * across).sum() / total, down - (path * down).sum() / total
    xx, xy, yy = (float((path * v).sum()) / total for v in (x * x, x * y, y * y))
    spread = float(np.hypot((xx - yy) / 2, xy))
    angle = np.degrees(0.5 * np.arctan2(-2 * xy, xx - yy)) % 180
    return Course((12 * 2 * spread) ** 0.5, float(angle))


def trail_of(
    plane: Pixels, behind: Pixels, usable: Pixels, stars: Rows, noise: float, look: tuple[float, float], job: Job
) -> Trail:
    height, width = plane.shape
    above = plane - behind
    reach = int(np.clip(np.ceil(0.75 * look[0]) + 2, 4, _LONGEST))
    clear = _clear(above, usable, stars, noise, reach + _ROOM + reach + 1)
    if len(clear) < LEAST:
        raise ValueError("There are too few clear stars to know how the image is trailed")
    shown = clear[:_SHOWN]
    star = Star(look[1], 3.0)
    while True:
        fits: list[_Fit] = []
        for w in _WIDTHS:
            start = fits[-1].path if fits else None
            fits.append(_path(above, usable, stars, shown[:_TRIED], Star(look[1] * w, 3.0), noise, reach, job, start))
        best = min(f.misfit for f in fits)
        n = max(i for i, f in enumerate(fits) if f.misfit <= _AS_GOOD * best)
        path, star = fits[n].path, Star(look[1] * _WIDTHS[n], 3.0)
        if _at_rim(path) < 0.02 or reach == _LONGEST:
            break
        reach = min(int(1.5 * reach) + 1, _LONGEST)
        clear = _clear(above, usable, stars, noise, 2 * reach + _ROOM + 1)
        if len(clear) < LEAST:
            raise ValueError("The stars are trailed too far to be measured")
        shown = clear[:_SHOWN]
    found = fits[n]
    for exponent in _EXPONENTS:
        other = _path(above, usable, stars, shown[:_TRIED], Star(star.width, exponent), noise, reach, job, path)
        if other.misfit < 0.97 * found.misfit:
            found, star = other, Star(star.width, exponent)
    path = _cleaned(_path(above, usable, stars, shown, star, noise, reach, job, found.path).path)
    across = min(max(int((len(clear) / _PER_NODE * width / height) ** 0.5), 1), _NODES[1])
    down = min(max(len(clear) // _PER_NODE // across, 1), _NODES[0])
    paths = np.empty((down, across, *path.shape), np.float32)
    for j in range(down):
        for i in range(across):
            if down * across == 1:
                paths[j, i] = path
                continue
            away = np.hypot((clear[:, 0] / width * across - i - 0.5), (clear[:, 1] / height * down - j - 0.5))
            near = clear[away < 0.9][:_LOCAL]
            if len(near) < LEAST:
                paths[j, i] = path
                continue
            own = _cleaned(_path(above, usable, stars, near, star, noise, reach, job, path).path)
            sure = len(near) / (len(near) + LEAST)
            paths[j, i] = sure * own + (1 - sure) * path
    return Trail(paths, star, Star(_thickness(path, star), star.exponent), (height, width))


def painted(stars: Rows, nodes: Rows, shares: Rows, tables: Pixels, shape: tuple[int, ...]) -> Pixels:
    out: Pixels = np.zeros(shape, np.float32)
    for_rows(shape[0], lambda y0, y1: kernels.paint_shapes(out, stars, nodes, shares, tables, y0, y1), 32)
    return out


def lights(above: Pixels, weight: Pixels, stars: Rows, trail: Trail, tables: Pixels, job: Job) -> tuple[Rows, Rows]:
    nodes, shares = trail.nodes_at(stars)
    count = len(stars)

    def meet(plane: Pixels, square: bool = False) -> Rows:
        out = np.empty(count)
        for_rows(
            count, lambda n0, n1: kernels.meet_shapes(plane, weight, stars, nodes, shares, tables, square, out, n0, n1), 32
        )
        return out

    own = meet(above, True)
    use = own > 1e-3 * np.median(own)
    scale = np.where(use, 1 / np.sqrt(np.maximum(own, 1e-30)), 0)
    found, left = np.zeros(count), scale * meet(above)
    way, size = left.copy(), float(left @ left)
    first = size
    for _ in range(25):
        job.check()
        if size <= 1e-6 * first:
            break
        now = np.column_stack([stars[:, :2], way * scale])
        ahead = scale * meet(painted(now, nodes, shares, tables, above.shape)) + 0.02 * way
        step = size / float(way @ ahead)
        found += step * way
        left -= step * ahead
        before, size = size, float(left @ left)
        way = left + size / before * way
    return np.maximum(found * scale, 0), scale


class _Fit(NamedTuple):
    path: Pixels
    misfit: float


def _clear(above: Pixels, usable: Pixels, stars: Rows, noise: float, edge: int) -> Rows:
    height, width = above.shape
    x, y = stars[:, 0], stars[:, 1]
    inside = stars[(x > edge) & (y > edge) & (x < width - edge) & (y < height - edge)]
    inside = inside[np.argsort(-inside[:, 2])]
    out = []
    for star in inside[: 40 * _LOCAL]:
        i, j = int(star[0]), int(star[1])
        near = np.s_[j - 4 : j + 5, i - 4 : i + 5]
        if usable[near].all() and above[near].mean() > 2 * noise:
            out.append(star)
    return np.array(out).reshape(-1, 3)


def _path(
    above: Pixels, usable: Pixels, stars: Rows, shown: Rows, star: Star, noise: float, reach: int, job: Job,
    start: Pixels | None = None,
) -> _Fit:
    job.check()
    side = reach + _ROOM
    wide = side + reach
    size = quick(2 * wide + 1)
    count = len(shown)
    seen, sharp, weight = (np.zeros((count, n, n), np.float32) for n in (2 * side + 1, size, 2 * side + 1))
    grid = np.arange(-wide, wide + 1) + 0.5

    def cut(n0: int, n1: int) -> None:
        for n in range(n0, n1):
            x, y, light = shown[n]
            i, j = int(x), int(y)
            part = np.s_[j - side : j + side + 1, i - side : i + side + 1]
            near = stars[(np.abs(stars[:, 0] - x) < wide + 4) & (np.abs(stars[:, 1] - y) < wide + 4)]
            dx, dy = i + grid - near[:, :1], j + grid - near[:, 1:2]
            sharp[n, : 2 * wide + 1, : 2 * wide + 1] = np.einsum("s,sji->ji", near[:, 2] / light, star.at(dx[:, None, :], dy[:, :, None]))
            seen[n] = above[part]
            value = float(np.maximum(above[part], 0).sum())
            off = noise**2 + (0.02 * np.maximum(above[part], 0)) ** 2 + (1e-4 * value) ** 2
            seen[n] /= value
            weight[n] = usable[part] * value**2 / off

    for_rows(count, cut, 4)
    weight /= weight.mean()
    waves = np.empty((count, size, size // 2 + 1), np.complex64)

    def turn(n0: int, n1: int) -> None:
        waves[n0:n1] = np.fft.rfft2(sharp[n0:n1])

    for_rows(count, turn, 4)
    inner = np.s_[:, reach : reach + 2 * side + 1, reach : reach + 2 * side + 1]

    def smeared(path: Pixels) -> Pixels:
        square: Pixels = np.zeros((size, size), np.float32)
        square[: 2 * reach + 1, : 2 * reach + 1] = path
        by = np.fft.rfft2(np.roll(square, (-reach, -reach), (0, 1)))
        out: Pixels = np.empty_like(seen)

        def work(n0: int, n1: int) -> None:
            out[n0:n1] = np.fft.irfft2(waves[n0:n1] * by, (size, size))[inner]

        for_rows(count, work, 4)
        return out

    def back(off: Pixels) -> Pixels:
        def work(n0: int, n1: int) -> Pixels:
            square = np.zeros((n1 - n0, size, size), np.float32)
            square[inner] = off[n0:n1]
            found: Pixels = np.fft.irfft2((np.fft.rfft2(square) * waves[n0:n1].conj()).sum(0), (size, size))
            return found

        total = np.roll(sum(for_rows(count, work, 4)), (reach, reach), (0, 1))
        out: Pixels = total[: 2 * reach + 1, : 2 * reach + 1].astype(np.float32)
        return out

    steep: Pixels = np.ones((2 * reach + 1,) * 2, np.float32)
    largest = 1.0
    for _ in range(10):
        steep = back(weight * smeared(steep / np.linalg.norm(steep)))
        largest = 1.1 * float(np.linalg.norm(steep))
    trust, path = weight, np.zeros_like(steep) if start is None else start.copy()
    ahead, pace = path, 1.0
    off: Pixels = seen
    gain: Pixels = np.ones(count, np.float32)
    rounds = _ROUNDS if start is None else _ROUNDS // 2
    for turn_ in range(rounds):
        model = smeared(ahead)
        sums = np.maximum(trust.sum((1, 2)), 1e-9)
        flat, level = ((trust * v).sum((1, 2)) / sums for v in (model, seen))
        if turn_ >= _SETTLED:
            varied = model - flat[:, None, None]
            own = (trust * varied * seen).sum((1, 2)) / np.maximum((trust * varied * varied).sum((1, 2)), 1e-12)
            gain = np.clip(own / max(float(np.median(own)), 1e-9), 1 / _UNSURE, _UNSURE).astype(np.float32)
        off = gain[:, None, None] * model - seen - np.asarray(gain * flat - level, np.float32)[:, None, None]
        if turn_ in (rounds // 3, 2 * rounds // 3):
            away = np.abs(off) * np.sqrt(weight)
            trust = weight / (1 + (away / (4 * 1.4826 * float(np.median(away)) + 1e-12)) ** 2)
        new = np.maximum(ahead - back(gain[:, None, None] * trust * off) / np.float32(largest), 0)
        faster = (1 + (1 + 4 * pace * pace) ** 0.5) / 2
        ahead, path, pace = new + np.float32((pace - 1) / faster) * (new - path), new, faster
    total = float(path.sum())
    if total <= 0:
        raise ValueError("The stars don't show how the image is trailed")
    away = np.minimum(np.abs(off) * np.sqrt(weight), 5 * 1.4826 * float(np.median(np.abs(off) * np.sqrt(weight))))
    return _Fit(path / np.float32(total), float((away**2).mean()))


def _at_rim(path: Pixels) -> float:
    return float(path.sum() - path[1:-1, 1:-1].sum())


def _cleaned(path: Pixels) -> Pixels:
    out: Pixels = np.where(path < _FAINTEST * path.max(), np.float32(0), path)
    return out / out.sum()


def _table(star: Star, path: Pixels) -> Pixels:
    reach = len(path) // 2 + int(np.ceil(_WINGS * star.width))
    wide = reach + len(path) // 2
    grid = np.arange(-wide, wide + 1) + 0.5
    size = 2 * wide + 1
    square = np.zeros((size, size))
    square[: len(path), : len(path)] = path
    r = len(path) // 2
    by = np.fft.rfft2(np.roll(square, (-r, -r), (0, 1)))
    away = np.hypot(*np.mgrid[-reach : reach + 1, -reach : reach + 1]) / reach
    soft = np.clip((1 - away) / 0.2, 0, 1)
    out: Pixels = np.empty((_PHASES + 1, _PHASES + 1, 2 * reach + 1, 2 * reach + 1), np.float32)
    for p in range(_PHASES + 1):
        for q in range(_PHASES + 1):
            sharp = star.at((grid - q / _PHASES)[None], (grid - p / _PHASES)[:, None])
            whole = np.fft.irfft2(np.fft.rfft2(sharp) * by, (size, size)) if len(path) > 1 else sharp
            out[p, q] = whole[wide - reach : wide + reach + 1, wide - reach : wide + reach + 1] * soft
            out[p, q] /= out[p, q].sum()
    return out


def _thickness(path: Pixels, star: Star) -> float:
    angle = np.radians(course_of(path).angle)
    reach = len(path) // 2
    down, across = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    steps = np.arange(0, 4 * star.width, 0.05)
    sides = []
    for way in (1, -1):
        x, y = way * steps * np.sin(angle), way * steps * np.cos(angle)
        light = np.tensordot(star.at(x[:, None, None] - across, y[:, None, None] - down), path, axes=((1, 2), (0, 1)))
        below = np.flatnonzero(light < light[0] / 2)
        sides.append(steps[below[0]] if len(below) else steps[-1])
    seen = (max(sum(sides) ** 2 - 2.355**2 / 6, 0)) ** 0.5
    return float(np.clip(seen, star.width, 2 * star.width))
