from typing import Any

import numpy as np
import pytest

from redshift_lab.imaging.image import Image
from redshift_lab.imaging.readers import Raw
from redshift_lab.masking.make import blur, in_range, make, source_of
from redshift_lab.masking.settings import Range, Recipe

LEVELS = {"shadows": 0.0, "midtones": 0.5, "highlights": 1.0}
RANGE = {
    "lower": 0.0, "upper": 1.0, "linked": False,
    "fuzziness": 0.0, "smoothness": 0.0, "screening": False,
}
CURVE = {
    "stretch": 0.0, "local": 0.0, "symmetry": 0.0,
    "protect_low": 0.0, "protect_high": 1.0, "black": 0.0, "white": 1.0,
}
GHS = {"mode": "hyperbolic", "channels": [CURVE] * 3, "colour": 0.0}


def recipe(mode: str, source: str = "brightness", **changes: Any) -> Recipe:
    parts: dict[str, Any] = {
        "range": RANGE,
        "stretch": {"how": "histogram", "histogram": {"channels": [LEVELS] * 3}, "ghs": GHS},
        "lightness": {"layers": 1, "levels": LEVELS},
        "stars": {"sensitivity": 0.5, "size": 1.0, "softness": 0.5},
        "colour": {"hue": 0.0, "width": 60.0, "softness": 0.5, "strength": 0.15, "levels": LEVELS},
    }
    parts[mode] = {**parts[mode], **changes}
    return Recipe.model_validate({"mode": mode, "source": source, "inverted": False, **parts})


def image_of(planes: Any, linear: bool = False) -> Image:
    return Image(Raw(np.asarray(planes, np.float32), (0.0, 1.0), linear))


def ranged(**changes: Any) -> Range:
    return Range.model_validate({**RANGE, **changes})


def test_a_range_is_whole_at_first_and_includes_its_limits() -> None:
    v = np.linspace(0, 1, 101, dtype=np.float32)[None]
    assert in_range(v, ranged()).min() == 1
    inside = in_range(v, ranged(lower=0.25, upper=0.5))[0]
    assert (inside[24], inside[25], inside[50], inside[51]) == (0, 1, 1, 0)
    np.testing.assert_array_equal(in_range(v, ranged(screening=True)), v)


def test_fuzzy_edges_fade_outside_the_range_only() -> None:
    v = np.linspace(0, 1, 1001, dtype=np.float32)[None]
    m = in_range(v, ranged(lower=0.4, upper=0.6, fuzziness=0.5))[0]
    assert m[400:601].min() == 1
    assert (m[:200].max(), m[801:].max()) == (0, 0)
    assert np.all(np.diff(m[200:400]) >= 0) and np.all(np.diff(m[600:801]) <= 0)
    assert m[300] == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize("sigma", [0.8, 3, 9, 40])
def test_the_blur_has_the_width_it_says(sigma: float) -> None:
    edge = np.zeros((400, 600), np.float32)
    edge[:, 300:] = 1
    out = blur(edge, sigma)
    assert out.shape == edge.shape
    x = np.arange(600) + 0.5 - 300
    slope = np.diff(out[200])
    at = x[:-1] + 0.5
    assert slope.sum() == pytest.approx(1, abs=0.01)
    assert np.sqrt((slope * at**2).sum()) == pytest.approx(sigma, rel=0.06)
    np.testing.assert_allclose(blur(edge.T, sigma), out.T, atol=1e-4)
    assert blur(np.ones((50, 70), np.float32), sigma) == pytest.approx(1)


def test_the_source_is_one_channel_or_their_average() -> None:
    planes = np.random.default_rng(1).random((3, 40, 50), np.float32)
    np.testing.assert_allclose(
        source_of(image_of(planes), recipe("range")), planes.mean(axis=0), atol=1e-6
    )
    np.testing.assert_array_equal(source_of(image_of(planes), recipe("range", "g")), planes[1])
    np.testing.assert_array_equal(source_of(image_of(planes[:1]), recipe("range", "b")), planes[0])


def test_a_linear_image_is_read_as_it_is_shown_except_to_stretch_it() -> None:
    planes = np.random.default_rng(1).normal(0.01, 0.001, (1, 200, 200))
    image = image_of(planes, linear=True)
    assert image.linear
    assert np.median(source_of(image, recipe("range"))) == pytest.approx(0.2, abs=0.01)
    assert np.median(source_of(image, recipe("stretch"))) == pytest.approx(0.01, abs=0.001)


def test_lightness_leaves_noise_out_and_keeps_large_shapes() -> None:
    y, x = np.mgrid[:200, :200]
    shape = 0.3 + 0.4 * np.exp(-((x - 100) ** 2 + (y - 100) ** 2) / 2 / 40**2)
    noisy = image_of([shape + np.random.default_rng(2).normal(0, 0.03, shape.shape)])
    errors = [np.std(make(noisy, recipe("lightness", layers=n)) - shape) for n in range(4)]
    assert errors[0] > 2 * errors[1] > 4 * errors[2] > errors[3]
    dark = make(noisy, recipe("lightness", levels={**LEVELS, "shadows": 0.69, "highlights": 0.7}))
    assert dark[:20].max() == 0 and dark[95:105, 95:105].mean() > 0.4
    assert make(image_of([shape[:5, :5]]), recipe("lightness", layers=6)).shape == (5, 5)


def _hued(degrees: Any, strength: float = 0.4) -> Any:
    turn = (np.asarray(degrees)[:, None] / 60 + np.array([0, 4, 2])) % 6
    part = np.clip(np.abs(turn - 3) - 1, 0, 1)
    return (0.3 + strength * part).T[:, None]


def test_a_colour_mask_selects_its_hue_and_fades_beside_it() -> None:
    image = image_of(_hued([0, 14, 346, 30, 330, 46, 180]))
    red = make(image, recipe("colour"))[0]
    np.testing.assert_allclose(red[:3], 1, atol=1e-5)
    np.testing.assert_allclose(red[3:5], 0.5, atol=1e-4)
    np.testing.assert_allclose(red[5:], 0, atol=1e-5)
    cyan = make(image, recipe("colour", hue=180.0, softness=0.0))[0]
    np.testing.assert_allclose(cyan, [0, 0, 0, 0, 0, 0, 1], atol=1e-5)


def test_grey_and_pale_colours_stay_out_of_a_colour_mask() -> None:
    grey, pale, strong = (make(image_of(_hued([0], s)), recipe("colour"))[0, 0] for s in (0, 0.02, 0.2))
    assert grey == 0 and pale < 0.06 and strong == 1
    assert make(image_of(np.full((1, 4, 5), 0.5)), recipe("colour")).max() == 0


def test_the_levels_of_a_colour_mask_shape_it() -> None:
    image = image_of(_hued([30]))
    brighter = make(image, recipe("colour", levels={**LEVELS, "midtones": 0.2}))
    np.testing.assert_allclose(brighter, 0.8, atol=1e-3)
    np.testing.assert_allclose(source_of(image, recipe("colour")), 0.5, atol=1e-4)
