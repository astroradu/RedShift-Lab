from typing import Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.adjust.settings import (
    HUE_TOP,
    Colorize,
    Curves,
    Ghs,
    GhsCurve,
    GreenMagenta,
    Histogram,
    Levels,
    Light,
    SelectiveColor,
)
from redshift_lab.imaging.image import Pixels

type Points = list[tuple[float, float]]

_TINY = np.float32(1e-6)
_GREY = np.float32(1e-4)
_COLOURFUL = (2.0, 10.0)
_GAMMA = 2.2
_KNEE = 0.6
_LUMINANCE = np.array([0.2126, 0.7152, 0.0722], np.float32)
_DARK, _DARK_SLOPE = np.float32(0.008856), np.float32(9.033)
_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], _LUMINANCE, [0.0193339, 0.1191920, 0.9503041]])
_XYZ = (_XYZ / _XYZ.sum(axis=1, keepdims=True)).astype(np.float32)
_RGB = np.linalg.inv(_XYZ.astype(np.float64)).astype(np.float32)
AB_SPAN = 256.0
C_SPAN = 136.0
_SHARES = 0.05, 0.95
_ENDS = 0.15


def slopes(points: Points) -> NDArray[Any]:
    x, y = np.array(points, np.float64).T
    width = np.diff(x)
    rise = np.diff(y) / width
    if len(rise) == 1:
        return np.array([rise[0], rise[0]])
    out = np.zeros(len(x))
    for i in range(1, len(x) - 1):
        before, after = rise[i - 1], rise[i]
        if before * after > 0:
            w1, w2 = 2 * width[i] + width[i - 1], width[i] + 2 * width[i - 1]
            out[i] = (w1 + w2) / (w1 / before + w2 / after)
    out[0] = _end_slope(width[0], width[1], rise[0], rise[1])
    out[-1] = _end_slope(width[-1], width[-2], rise[-1], rise[-2])
    return out


def _end_slope(near: float, far: float, first: float, second: float) -> float:
    slope = ((2 * near + far) * first - near * second) / (near + far)
    if slope * first <= 0:
        return 0.0
    return 3 * first if first * second <= 0 and abs(slope) > 3 * abs(first) else slope


def curve(
    v: Pixels, points: Points, steepness: NDArray[Any] | None = None, top: float = 1
) -> Pixels:
    x, y = np.array(points, np.float32).T
    m = (slopes(points) if steepness is None else steepness).astype(np.float32)
    v = np.clip(v, x[0], x[-1])
    i = np.clip(np.searchsorted(x, v, "right") - 1, 0, len(x) - 2)
    width = (x[1:] - x[:-1])[i]
    t = (v - x[i]) / width
    s = 1 - t
    out: Pixels = s * s * ((1 + 2 * t) * y[i] + t * width * m[i]) + t * t * (
        (3 - 2 * t) * y[i + 1] - s * width * m[i + 1]
    )
    return np.clip(out, 0, top)


def is_straight(points: Points) -> bool:
    return points[0][0] == 0 and points[-1][0] == 1 and all(x == y for x, y in points)


def levels(v: Pixels, s: Levels) -> Pixels:
    x = np.clip((v - np.float32(s.shadows)) / np.float32(s.highlights - s.shadows), 0, 1)
    m = np.float32(s.midtones)
    out: Pixels = (m - 1) * x / ((2 * m - 1) * x - m)
    return out


def hyperbolic(v: Pixels, s: GhsCurve) -> Pixels:
    black = np.float32(s.black)
    v = np.clip(v, black, 1)
    if s.stretch == 0:
        straight: Pixels = (v - black) / (1 - black)
        return straight
    d, b = np.expm1(s.stretch), s.local
    low, high = _stretched(np.array([s.black, 1.0]), s, d, b)
    out: Pixels = (_stretched(v, s, np.float32(d), b) - np.float32(low)) / np.float32(high - low)
    return np.clip(out, 0, 1)


def linear(v: Pixels, s: GhsCurve) -> Pixels:
    out: Pixels = (v - np.float32(s.black)) / np.float32(s.white - s.black)
    return np.clip(out, 0, 1)


def _stretched(v: Any, s: GhsCurve, d: Any, b: float) -> Any:
    away = v - s.symmetry
    limit = np.where(away < 0, s.symmetry - s.protect_low, s.protect_high - s.symmetry)
    limit = limit.astype(v.dtype)
    size = np.abs(away)
    inside = np.minimum(size, limit)
    out = _base(inside, d, b) + (size - inside) * _base_slope(limit, d, b)
    return np.copysign(out, away)


def _base(x: Any, d: Any, b: float) -> Any:
    if abs(b) < 1e-3:
        return -np.expm1(-d * x)
    if abs(b + 1) < 1e-3:
        return np.log1p(d * x)
    if b < 0:
        return -np.expm1(np.log1p(-b * d * x) * ((b + 1) / b)) / (d * (b + 1))
    return -np.expm1(np.log1p(b * d * x) * (-1 / b))


def _base_slope(x: Any, d: Any, b: float) -> Any:
    if abs(b) < 1e-3:
        return d * np.exp(-d * x)
    if abs(b + 1) < 1e-3:
        return d / (1 + d * x)
    if b < 0:
        return np.exp(np.log1p(-b * d * x) / b)
    return d * np.exp(np.log1p(b * d * x) * (-(1 + b) / b))


def _smoothstep(low: float, high: float, v: Pixels) -> Pixels:
    t: Pixels = np.clip((v - np.float32(low)) / np.float32(high - low), 0, 1)
    out: Pixels = t * t * (3 - 2 * t)
    return out


def expose(v: Pixels, gain: Any) -> Pixels:
    gain = np.asarray(gain, np.float32)
    knee = np.float32(_KNEE) / np.maximum(gain, 1)
    a = np.maximum(gain, 1) * (1 - knee) / np.float32(1 - _KNEE)
    u = np.maximum(v - knee, 0) / (1 - knee)
    bent = np.float32(_KNEE) + np.float32(1 - _KNEE) * (a * u / (1 + (a - 1) * u))
    out: Pixels = np.where((gain > 1) & (v > knee), bent, v * gain)
    return out


def tone(v: Any, base: Any, s: Light) -> Pixels:
    gain = 2 ** (s.exposure / _GAMMA)
    v, base = expose(v, gain), expose(base, gain)
    if s.shadows:
        dark = 1 - _smoothstep(0, 0.6, base)
        v = expose(v, np.exp2(np.float32(s.shadows / 100) * dark))
    if s.highlights:
        bright = _smoothstep(0.4, 1, base)
        factor = np.exp2(np.float32(-abs(s.highlights) / 100) * bright)
        v = v * factor if s.highlights < 0 else 1 - (1 - v) * factor
    v = np.clip(v + np.float32(_ENDS * s.whites / 100) * v**6, 0, 1)
    v = np.clip(v + np.float32(_ENDS * s.blacks / 100) * (1 - v) ** 6, 0, 1)
    v = v + np.float32(0.9 * s.contrast / 100) * v * (1 - v) * (2 * v - 1)
    out: Pixels = np.clip(v, 0, 1)
    return out


def keep_colour(c: Pixels, each: Pixels, z: Pixels, to: Pixels, zero: Any = 0) -> Pixels:
    whole = c * np.where(z > _TINY, (to - zero) / np.maximum(z, _TINY), 0) + zero
    room = np.where(whole > 1, (1 - each) / np.maximum(whole - each, _TINY), 1)
    share = np.clip(room.min(axis=0), 0, 1)
    share = np.where(z > _TINY, share, 0)
    out: Pixels = np.clip(each + share * (whole - each), 0, 1)
    return out


def _saturate(c: Pixels, factor: Pixels) -> Pixels:
    z = c.mean(axis=0)
    top, bottom = c.max(axis=0), c.min(axis=0)
    most = np.minimum((1 - z) / np.maximum(top - z, _TINY), z / np.maximum(z - bottom, _TINY))
    out: Pixels = np.clip(z + (c - z) * np.minimum(factor, np.maximum(most, 1)), 0, 1)
    return out


def _saturation(c: Pixels) -> Pixels:
    top = c.max(axis=0)
    out: Pixels = (top - c.min(axis=0)) / np.maximum(top, _TINY)
    return out


def curves(c: Pixels, s: Curves) -> Pixels:
    if not is_straight(s.rgb):
        c = curve(c, s.rgb)
    colour = len(c) == 3
    if colour and not all(map(is_straight, (s.r, s.g, s.b))):
        c = np.stack([curve(v, p) for v, p in zip(c, (s.r, s.g, s.b), strict=True)])
    if not is_straight(s.brightness):
        each = curve(c, s.brightness)
        if colour:
            z = c.mean(axis=0)
            zero = curve(np.zeros(1, np.float32), s.brightness)[0]
            c = keep_colour(c, each, z, curve(z, s.brightness), zero)
        else:
            c = each
    if colour and not is_straight(s.saturation):
        now = _saturation(c)
        factor = np.where(now > _TINY, curve(now, s.saturation) / np.maximum(now, _TINY), 1)
        c = _saturate(c, factor)
    if colour and not all(map(is_straight, (s.cie_a, s.cie_b, s.cie_c))):
        c = _lab_curves(c, s)
    return c


def lab(c: Pixels) -> tuple[Pixels, Pixels, Pixels]:
    light = np.tensordot(_XYZ, c ** np.float32(_GAMMA), 1)
    x, y, z = np.where(light > _DARK, np.cbrt(light), light * np.float32(7.787) + np.float32(16 / 116))
    return y, 500 * (x - y), 200 * (y - z)


def _lab_curves(c: Pixels, s: Curves) -> Pixels:
    root, a, b = lab(c)
    if not is_straight(s.cie_a):
        a = (curve(a / np.float32(AB_SPAN) + np.float32(0.5), s.cie_a) - np.float32(0.5)) * np.float32(AB_SPAN)
    if not is_straight(s.cie_b):
        b = (curve(b / np.float32(AB_SPAN) + np.float32(0.5), s.cie_b) - np.float32(0.5)) * np.float32(AB_SPAN)
    if not is_straight(s.cie_c):
        now: Pixels = (np.hypot(a, b) / np.float32(C_SPAN)).astype(np.float32, copy=False)
        factor = np.where(now > _GREY, curve(now, s.cie_c) / np.maximum(now, _GREY), 1)
        a, b = a * factor, b * factor
    return _from_lab(root, a, b)


def _from_lab(root: Pixels, a: Pixels, b: Pixels) -> Pixels:
    roots = np.stack([root + a / 500, root, root - b / 200])
    cubes = np.where(roots > np.cbrt(_DARK), roots**3, (roots - np.float32(16 / 116)) / np.float32(7.787))
    light, grey = np.tensordot(_RGB, cubes, 1), cubes[1]
    away = light - grey
    room = np.where(away > 0, 1 - grey, grey) / np.maximum(np.abs(away), _TINY * _TINY)
    out: Pixels = np.clip(grey + away * np.minimum(room.min(axis=0), 1), 0, 1) ** np.float32(1 / _GAMMA)
    return out


def hue_place(c: Pixels) -> Pixels:
    r, g, b = c
    top = c.max(axis=0)
    spread = np.maximum(top - c.min(axis=0), _TINY)
    sixths = np.where(
        top == g, (b - r) / spread, np.where(top == b, 2 + (r - g) / spread, 4 + (g - b) / spread)
    )
    out: Pixels = np.mod(sixths / 6, 1).astype(np.float32)
    return out


def hue_slopes(points: Points) -> NDArray[Any]:
    before, after = points[-2], points[1]
    return slopes([(before[0] - 1, before[1]), *points, (after[0] + 1, after[1])])[1:-1]


def boost(place: Pixels, points: Points) -> Pixels:
    t = 2 * curve(place, points, hue_slopes(points), HUE_TOP) - 1
    out: Pixels = 1 + t + 2 * np.maximum(t, 0) ** 2
    return out


def selective(c: Pixels, points: Points) -> Pixels:
    return _saturate(c, boost(hue_place(c), points))


def histogram(c: Pixels, s: Histogram) -> Pixels:
    return np.stack([levels(v, one) for v, one in zip(c, s.channels, strict=False)])


def ghs(c: Pixels, s: Ghs) -> Pixels:
    change = linear if s.mode == "linear" else hyperbolic
    each = np.stack([change(v, one) for v, one in zip(c, s.channels, strict=False)])
    first = s.channels[0]
    alike = all(one.model_copy(update={"white": first.white}) == first for one in s.channels)
    if len(c) == 1 or not s.colour or s.mode == "linear" or not alike:
        return each
    above = np.maximum(c - np.float32(first.black), 0)
    z = above.mean(axis=0)
    whole = keep_colour(above, each, z, hyperbolic(z + np.float32(first.black), first))
    return each + np.float32(s.colour) * (whole - each)


def balance(s: Light) -> tuple[float, float, float]:
    r, b = 2 ** (s.temp / 100), 2 ** (-s.temp / 100)
    g = 2 ** (-s.tint / 100)
    mean = (r + g + b) / 3
    return r / mean, g / mean, b / mean


def light(c: Pixels, base: Pixels, s: Light) -> Pixels:
    colour = len(c) == 3
    if colour and s.color_on and (s.temp or s.tint):
        c = np.stack([expose(v, gain) for v, gain in zip(c, balance(s), strict=True)])
    if s.light_on:
        each = tone(c, base, s)
        if colour:
            z = c.mean(axis=0)
            zero = tone(np.zeros_like(z), base, s)
            c = keep_colour(c, each, z, tone(z, base, s), zero)
        else:
            c = each
    if colour and s.color_on and (s.vibrance or s.saturation):
        gentle = 1 + np.float32(s.vibrance / 100) * (1 - _saturation(c))
        c = _saturate(c, np.float32(1 + s.saturation / 100) * gentle)
    if colour and s.color_on and any(y != 0.5 for _, y in s.hues):
        c = selective(c, s.hues)
    return c


def green_magenta(c: Pixels, s: GreenMagenta) -> Pixels:
    if len(c) == 1:
        return c
    r, g, b = c
    a = np.float32(s.amount)
    match s.method:
        case "average" if s.target == "magenta":
            green = g + a * (np.maximum(g, (r + b) / 2) - g)
        case "maximum" if s.target == "magenta":
            green = g + a * (np.maximum(g, np.minimum(r, b)) - g)
        case "average":
            green = g + a * (np.minimum(g, (r + b) / 2) - g)
        case "maximum":
            green = g + a * (np.minimum(g, np.maximum(r, b)) - g)
        case "maximum_mask":
            green = g * (1 - a * (1 - np.maximum(r, b)))
        case "additive_mask":
            green = g * (1 - a * (1 - np.minimum(r + b, 1)))
    out: Pixels = np.stack([r, green, b])
    return as_light(out, c) if s.keep_lightness else out


def selective_color(c: Pixels, s: SelectiveColor) -> Pixels:
    if len(c) == 1 or not (s.shift or s.saturation or s.lightness):
        return c
    away = np.abs(np.mod(hue_place(c) * 360 + np.float32(120 - s.hue + 180), 360) - 180)
    fade = max(s.width * s.softness, 1e-3)
    near = _smoothstep(0, 1, (np.float32(s.width / 2 * (1 + s.softness)) - away) / np.float32(fade))
    root, a, b = lab(c)
    near = near * _smoothstep(*_COLOURFUL, np.hypot(a, b))
    light = np.float32(1.16) * root - np.float32(0.16)
    lighter = np.float32(s.lightness / 100) * near * (1 - light)
    factor = (1 + np.float32(s.saturation / 100) * near) * (1 + lighter)
    turn = np.float32(np.radians(s.shift)) * near
    cos, sin = np.cos(turn) * factor, np.sin(turn) * factor
    done = _from_lab(root + light * lighter / np.float32(1.16), a * cos - b * sin, a * sin + b * cos)
    out: Pixels = np.where(near > 0, done, c)
    return out


def colorize(grey: Pixels, s: Colorize) -> Pixels:
    grey = _midtones(grey, 1 - s.stretch)
    grey += np.float32(s.boost) * (grey * grey * (3 - 2 * grey) - grey)
    grey -= np.float32(s.highlights) * grey * grey * (1 - grey)
    each = np.stack([_midtones(grey, 1 - min(max(v, _SHARES[0]), _SHARES[1])) for v in (s.red, s.green, s.blue)])
    out: Pixels = np.clip(as_light(each, np.stack([grey] * 3)), 0, 1) * np.float32(s.brightness)
    return out


def _midtones(v: Pixels, middle: float) -> Pixels:
    return levels(v, Levels(shadows=0, midtones=middle, highlights=1))


def as_light(c: Pixels, before: Pixels) -> Pixels:
    is_now, was = (np.tensordot(_LUMINANCE, v ** np.float32(_GAMMA), 1) for v in (c, before))
    factor = (was / np.maximum(is_now, np.float32(1e-20))) ** np.float32(1 / _GAMMA)
    out: Pixels = c * np.minimum(factor, 1 / np.maximum(c.max(axis=0), _TINY))
    return out


def lightness(c: Pixels) -> Pixels:
    light = np.tensordot(_LUMINANCE, c ** np.float32(_GAMMA), 1)
    out: Pixels = np.where(light > _DARK, np.float32(1.16) * np.cbrt(light) - np.float32(0.16), light * _DARK_SLOPE)
    return np.clip(out, 0, 1, out=out)


def grey_of(light: Pixels) -> Pixels:
    luminance = np.where(
        light > _DARK * _DARK_SLOPE, ((light + np.float32(0.16)) / np.float32(1.16)) ** 3, light / _DARK_SLOPE
    )
    out: Pixels = np.stack([luminance ** np.float32(1 / _GAMMA)] * 3)
    return out
