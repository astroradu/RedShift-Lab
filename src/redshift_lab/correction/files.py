from __future__ import annotations

import hashlib
import zlib
from base64 import b64decode, b64encode
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from redshift_lab.correction import kernels
from redshift_lab.correction.clean import Clean
from redshift_lab.correction.kernels import BOX
from redshift_lab.correction.surface import Surface
from redshift_lab.imaging.parts import inflate

if TYPE_CHECKING:
    from redshift_lab.integration.results import CalibratedLight
    from redshift_lab.registration.transform import Transform

VERSION = "2.0"
OUT_OF_DATE = (
    "The lights in use, or how the app corrects them, have changed. Apply the corrections again."
)

COPIES = "deconvolved"

_STEPS = 100_000

type Numbers = NDArray[np.float64]


class Deconvolved(BaseModel):
    file: str
    source: str
    registered: str | None
    trail: float | None
    fwhm: float
    eccentricity: float | None
    sharper: float

    def path(self, light: str) -> Path:
        return Path(light).parent / COPIES / self.file


class Correction(BaseModel):
    version: str
    id: str
    gradient: bool
    normalize: bool
    reference: str | None = None
    by_hand: bool
    lights: int
    size: tuple[int, int]
    level: float
    scale: Surface
    background: Surface
    shared: Surface
    sensor: str | None
    gradient_range: float
    scale_range: float
    donuts: float
    notes: list[str]
    enhanced: str | None = (
        None
    )
    clean: Clean | None = None
    colours: list[Correction] = []
    deconvolve: bool = False
    deconvolved: Deconvolved | None = None

    def of(self, colour: int | None) -> Correction:
        return self.colours[colour] if self.colours and colour is not None else self


class Applied(NamedTuple):
    own: Correction
    frame: tuple[int, int]
    base: Correction | None
    base_transform: Transform | None
    clean: Clean | None = None
    base_signal: float = 1.0
    colour: int | None = None

    def at(
        self, on_light: NDArray[Any], on_reference: NDArray[Any]
    ) -> tuple[Numbers, Numbers, Numbers]:
        own, shared = self.own, self.own.shared.at(on_reference, *self.frame)
        scale = np.exp(own.scale.at(_inside(on_light, own.size), *own.size))
        behind = scale * (own.background.at(_inside(on_light, own.size), *own.size) + shared)
        dust = 1 + unpack(own.sensor, own.size, on_light) if own.sensor else np.ones_like(scale)
        if not self.base or not self.base_transform:
            return 1 / dust, behind, dust
        base = self.base
        places = self.base_transform(on_reference.reshape(-1, 2)).reshape(on_reference.shape)
        places = _inside(places, base.size)
        usual = np.exp(base.scale.at(places, *base.size))
        divided = scale / usual
        offset = behind / divided
        if self.clean or not own.gradient:
            offset -= usual * (base.background.at(places, *base.size) + shared) - base.level
        if self.clean:
            offset += self.clean.at(places, base.size, self.colour) / self.base_signal
        return 1 / (divided * dust), offset, divided * dust


def pack(sensor: NDArray[np.float32]) -> str:
    steps = np.round(sensor * _STEPS).astype("<i2")
    return b64encode(zlib.compress(steps.tobytes(), 9)).decode()


def unpack(text: str, size: tuple[int, int], places: NDArray[Any]) -> Numbers:
    columns, rows = size[0] // BOX, size[1] // BOX
    steps = np.frombuffer(inflate(b64decode(text), 2 * rows * columns), "<i2").reshape(rows, columns)
    ends = BOX * (np.array([columns, rows]) - 0.5) - 0.01
    rows_of = np.clip(places, BOX / 2, ends).reshape(-1, 1, 2)
    out = np.empty(rows_of.shape[:2], np.float32)
    kernels.warp((steps / _STEPS).astype(np.float32), rows_of, BOX, out, 0, len(out))
    return out.reshape(places.shape[:-1]).astype(np.float64)


def usable(light: CalibratedLight) -> bool:
    registration, quality = light.registration, light.quality
    return bool(
        registration
        and registration.transform
        and registration.enabled
        and quality
        and not quality.problem
        and quality.signal
    )


def id_of(lights: list[CalibratedLight]) -> str:
    parts = sorted(
        f"{i.source or i.frame.path}|{i.registration.applied}|{i.quality.signal}"
        for i in lights
        if i.registration and i.quality
    )
    return hashlib.sha256("\n".join([VERSION, *parts]).encode()).hexdigest()[:16]


def corrections_of(used: list[CalibratedLight], colour: int | None = None) -> list[Applied | None]:
    if not any(i.correction for i in used):
        return [None] * len(used)
    now = id_of(used)
    if any(i.correction is None or i.correction.id != now for i in used):
        raise ValueError(OUT_OF_DATE)
    out: list[Applied | None] = []
    for light in used:
        own, registration = light.correction, light.registration
        assert own and registration and registration.size
        base = next((i for i in used if own.normalize and i.source == own.reference), None)
        transform = base.registration.transform if base and base.registration else None
        reference = base.correction.of(colour) if base and base.correction else None
        applied = Applied(own.of(colour), registration.size, reference, transform)
        if base and base.correction and base.correction.clean and base.quality:
            signal = base.quality.of(colour).signal
            assert signal
            applied = applied._replace(
                clean=base.correction.clean, base_signal=signal, colour=colour
            )
        out.append(applied)
    return out


def _inside(places: NDArray[Any], size: tuple[int, int]) -> NDArray[Any]:
    out: NDArray[Any] = np.clip(places, 0, np.array(size, np.float64))
    return out
