from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from simshift.files import atomic_path, read_json, write_json


def test_write_json_round_trip_with_numpy_values(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "out.json"
    write_json(path, {"a": np.float32(0.5), "b": np.arange(3), "c": [1, 2], "d": np.int64(4)})
    assert read_json(path) == {"a": 0.5, "b": [0, 1, 2], "c": [1, 2], "d": 4}


def test_write_json_rejects_unknown_types_and_leaves_nothing(tmp_path: Path) -> None:
    path = tmp_path / "out.json"
    with pytest.raises(TypeError):
        write_json(path, {"x": object()})
    assert list(tmp_path.iterdir()) == []


def test_failed_write_keeps_the_previous_file(tmp_path: Path) -> None:
    path = tmp_path / "out.json"
    write_json(path, {"v": 1})
    with pytest.raises(RuntimeError), atomic_path(path) as tmp:
        tmp.write_text("partial")
        raise RuntimeError("interrupted")
    assert read_json(path) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_atomic_path_replaces_the_file_on_success(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    with atomic_path(path) as tmp:
        tmp.write_bytes(b"abc")
        assert not path.exists()
    assert path.read_bytes() == b"abc"
    assert [p.name for p in tmp_path.iterdir()] == ["blob.bin"]
