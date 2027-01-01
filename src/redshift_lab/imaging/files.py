import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4


def check_folder(folder: Path) -> None:
    probe = folder / f".{uuid4().hex}.partial"
    with probe.open("xb"):
        pass
    probe.unlink()


@contextmanager
def replacing(path: Path) -> Iterator[BinaryIO]:
    partial = path.with_name(f".{path.name}.{uuid4().hex[:8]}.partial")
    try:
        with partial.open("wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
