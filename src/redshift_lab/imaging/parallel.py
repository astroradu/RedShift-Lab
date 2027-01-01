import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

WORKERS = os.cpu_count() or 4
_MIN_ROWS = 64
_pool = ThreadPoolExecutor(WORKERS, thread_name_prefix="pixels")


def for_rows[T](rows: int, work: Callable[[int, int], T], least: int = _MIN_ROWS) -> list[T]:
    step = max(least, -(-rows // (WORKERS * 4)))
    futures = [_pool.submit(work, y, min(y + step, rows)) for y in range(0, rows, step)]
    return [f.result() for f in futures]
