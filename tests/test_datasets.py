"""The loader's rules are the ground truth, so they are tested rather than assumed."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reid.datasets import load_market1501, read_image


def _write(directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 8, 3), 128, dtype=np.uint8)).save(directory / name)


def test_the_filename_carries_identity_and_camera(tmp_path: Path):
    _write(tmp_path / "query", "0002_c3s1_000451_03.jpg")
    items = load_market1501(tmp_path, "query")
    assert [(item.identity, item.camera) for item in items] == [(2, 3)]


def test_junk_identities_and_the_distractor_set_are_dropped(tmp_path: Path):
    for name in ("0000_c1s1_000001_01.jpg", "-1_c2s1_000002_01.jpg", "1501_c3s1_000003_01.jpg"):
        _write(tmp_path / "bounding_box_test", name)
    _write(tmp_path / "bounding_box_test", "0007_c1s1_000004_01.jpg")
    items = load_market1501(tmp_path, "bounding_box_test")
    assert [item.identity for item in items] == [7]


def test_a_file_that_breaks_the_convention_is_an_error_not_a_skip(tmp_path: Path):
    _write(tmp_path / "query", "0002_c3s1_000451_03.jpg")
    _write(tmp_path / "query", "not-a-market-file.jpg")
    with pytest.raises(ValueError, match="convention"):
        load_market1501(tmp_path, "query")


def test_a_missing_split_says_which_splits_exist(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="bounding_box_train"):
        load_market1501(tmp_path, "queries")


def test_a_split_with_only_junk_is_an_error(tmp_path: Path):
    _write(tmp_path / "query", "0000_c1s1_000001_01.jpg")
    with pytest.raises(ValueError, match="no usable items"):
        load_market1501(tmp_path, "query")


def test_an_image_reads_back_as_floats_in_range(tmp_path: Path):
    _write(tmp_path / "query", "0002_c3s1_000451_03.jpg")
    patch = read_image(tmp_path / "query" / "0002_c3s1_000451_03.jpg", size=(32, 16))
    assert patch.shape == (32, 16, 3)
    assert 0.0 <= float(patch.min()) and float(patch.max()) <= 1.0
