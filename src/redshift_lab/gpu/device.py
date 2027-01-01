from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray

log = structlog.get_logger(__name__)

_BUFFERS = "max-storage-buffers-per-shader-stage"
_LEAST_BUFFERS = 10
_SHARED = "max-compute-workgroup-storage-size"
_LEAST_SHARED = 32 * 1024
_LEAST_BUFFER = 256 * 1024**2


class GpuError(Exception):
    pass


class Card:
    def __init__(self, adapter: Any) -> None:
        limits = {
            name: adapter.limits[name]
            for name in ("max-buffer-size", "max-storage-buffer-binding-size", _BUFFERS, _SHARED)
        }
        self._device = adapter.request_device_sync(required_limits=limits)
        self.name = str(adapter.info["device"])
        self.shares_enough = bool(limits[_SHARED] >= _LEAST_SHARED)
        self.largest = int(min(limits["max-buffer-size"], limits["max-storage-buffer-binding-size"]))

    def buffer(self, size: int) -> Any:
        import wgpu

        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        return self._device.create_buffer(size=max(-(-size // 4) * 4, 16), usage=usage)

    def filled(self, values: NDArray[Any]) -> Any:
        buffer = self.buffer(values.nbytes)
        self.write(buffer, values)
        return buffer

    def write(self, buffer: Any, values: NDArray[Any]) -> None:
        if values.nbytes:
            self._device.queue.write_buffer(buffer, 0, np.ascontiguousarray(values))

    def read(self, buffer: Any, kind: type[np.generic], size: int) -> NDArray[Any]:
        whole = -(-size * np.dtype(kind).itemsize // 4) * 4
        return np.frombuffer(self._device.queue.read_buffer(buffer, 0, whole), kind)[:size]

    def finish(self) -> None:
        self._device.queue.on_submitted_work_done_sync()

    def shaders(self, path: Path) -> "Shaders":
        return Shaders(self._device, path.read_text(encoding="utf-8"))


class Shaders:
    def __init__(self, device: Any, code: str) -> None:
        self._device = device
        self._module = device.create_shader_module(code=code)
        self._made: dict[str, Any] = {}

    def run(self, name: str, buffers: Mapping[int, Any], groups: Sequence[int]) -> None:
        pipeline = self._made.get(name)
        if pipeline is None:
            pipeline = self._made[name] = self._device.create_compute_pipeline(
                layout="auto", compute={"module": self._module, "entry_point": name}
            )
        bound = self._device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": n, "resource": {"buffer": b}} for n, b in buffers.items()],
        )
        encoder = self._device.create_command_encoder()
        work = encoder.begin_compute_pass()
        work.set_pipeline(pipeline)
        work.set_bind_group(0, bound)
        work.dispatch_workgroups(*groups)
        work.end()
        self._device.queue.submit([encoder.finish()])


_lock = Lock()


def find_card() -> Card | None:
    with _lock:
        return _find()


def forget_card() -> None:
    with _lock:
        _find.cache_clear()


@cache
def _find() -> Card | None:
    try:
        import wgpu

        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        info, limits = adapter.info, adapter.limits
        if info["adapter_type"] == "CPU" or info["backend_type"] in ("OpenGL", "OpenGLES"):
            return None
        if limits["max-storage-buffer-binding-size"] < _LEAST_BUFFER or limits[_BUFFERS] < _LEAST_BUFFERS:
            return None
        card = Card(adapter)
    except Exception as err:
        log.info("gpu.none", reason=str(err))
        return None
    log.info("gpu.found", name=card.name, backend=info["backend_type"])
    return card
