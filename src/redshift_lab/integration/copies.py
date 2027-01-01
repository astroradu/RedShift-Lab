from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from redshift_lab.integration.detect import Frame

_files = ThreadPoolExecutor(8, thread_name_prefix="copies")
_GUESSED = ("pixels", "none")


def copies_of(frames: list[Frame]) -> frozenset[str]:
    alike: defaultdict[tuple[object, ...], list[Frame]] = defaultdict(list)
    for frame in frames:
        if not frame.error and frame.file_size and frame.taken:
            alike[frame.file_size, frame.taken, frame.exposure].append(frame)
    suspects = [f for group in alike.values() if len(group) > 1 for f in group]
    same: defaultdict[str, list[Frame]] = defaultdict(list)
    for frame, digest in zip(suspects, _files.map(_digest, suspects), strict=True):
        if digest:
            same[digest].append(frame)
    out: set[str] = set()
    for group in same.values():
        first = min(group, key=lambda f: (f.kind_source in _GUESSED, f.path))
        out.update(f.path for f in group if f.path != first.path)
    return frozenset(out)


def _digest(frame: Frame) -> str | None:
    path = Path(frame.path)
    try:
        return _digest_of(path, path.stat().st_size, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(4096)
def _digest_of(path: Path, size: int, changed: int) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()
