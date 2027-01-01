from datetime import datetime
from pathlib import Path
from typing import Any

from redshift_lab.integration.copies import copies_of
from redshift_lab.integration.detect import Frame


def frame(folder: Path, name: str, content: bytes, **changes: Any) -> Frame:
    path = folder / name
    path.write_bytes(content)
    usual = {"kind": "dark", "exposure": 30, "taken": datetime(2022, 3, 3), "kind_source": "folder"}
    return Frame(**{"path": str(path), "name": name, "file_size": len(content), **usual, **changes})


def test_the_one_with_a_known_type_stays(tmp_path: Path) -> None:
    guessed = frame(tmp_path, "a", b"same", kind_source="pixels")
    frames = [guessed, frame(tmp_path, "b", b"same"), frame(tmp_path, "c", b"else")]
    assert copies_of(frames) == {guessed.path}


def test_a_changed_file_is_read_again(tmp_path: Path) -> None:
    frames = [frame(tmp_path, "a", b"same"), frame(tmp_path, "b", b"same")]
    assert copies_of(frames) == {frames[1].path}
    Path(frames[1].path).write_bytes(b"now other")
    assert copies_of(frames) == frozenset()


def test_a_file_that_is_gone_is_no_copy(tmp_path: Path) -> None:
    frames = [frame(tmp_path, "a", b"same"), frame(tmp_path, "b", b"same")]
    Path(frames[0].path).unlink()
    assert copies_of(frames) == frozenset()
