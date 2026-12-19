"""A gallery file that loads when it should not is worse than no file at all."""

from pathlib import Path

import numpy as np
import pytest

from reid.gallery import Gallery
from reid.store import load_gallery, save_gallery


def _gallery() -> Gallery:
    gallery = Gallery(4)
    gallery.add(
        np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]),
        np.array([10, 11, 12]),
        np.array([0, 1, 2]),
    )
    return gallery


def test_a_gallery_survives_a_round_trip(tmp_path: Path):
    path = tmp_path / "gallery.npz"
    save_gallery(_gallery(), path)
    loaded = load_gallery(path)
    assert len(loaded) == 3
    assert loaded.identities.tolist() == [10, 11, 12]
    assert loaded.cameras.tolist() == [0, 1, 2]
    original = _gallery().search(np.array([1.0, 0, 0, 0]), k=3)
    reloaded = loaded.search(np.array([1.0, 0, 0, 0]), k=3)
    assert [hit.identity for hit in original] == [hit.identity for hit in reloaded]


def test_a_file_from_another_dimension_is_refused_with_both_numbers(tmp_path: Path):
    path = tmp_path / "gallery.npz"
    save_gallery(_gallery(), path)
    with pytest.raises(ValueError) as error:
        load_gallery(path, expected_dimension=512)
    assert "4" in str(error.value) and "512" in str(error.value)


def test_a_missing_file_says_so(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_gallery(tmp_path / "nope.npz")


def test_a_file_that_is_not_a_gallery_is_refused(tmp_path: Path):
    path = tmp_path / "other.npz"
    np.savez_compressed(path, something=np.array([1, 2, 3]))
    with pytest.raises(ValueError, match="not a gallery file"):
        load_gallery(path)


def test_a_future_format_version_is_refused(tmp_path: Path):
    path = tmp_path / "gallery.npz"
    save_gallery(_gallery(), path)
    with np.load(path) as data:
        payload = {key: data[key] for key in data.files}
    payload["version"] = np.array(99)
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match="format version"):
        load_gallery(path)
