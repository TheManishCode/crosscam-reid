"""The end-to-end path is tested on a tiny on-disk dataset, because that is the shape a real run has."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reid.datasets import load_market1501
from reid.embed import AppearanceDescriptor
from reid.evaluate import evaluate_splits


def _person(directory: Path, name: str, colour: tuple[int, int, int]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((32, 16, 3), colour, dtype=np.uint8)).save(directory / name)


def _dataset(tmp_path: Path) -> Path:
    # Two identities, each seen by two cameras; the gallery holds one view per camera.
    _person(tmp_path / "query", "0001_c1s1_000001_01.jpg", (200, 30, 30))
    _person(tmp_path / "query", "0002_c1s1_000002_01.jpg", (30, 30, 200))
    _person(tmp_path / "bounding_box_test", "0001_c2s1_000003_01.jpg", (205, 35, 30))
    _person(tmp_path / "bounding_box_test", "0002_c2s1_000004_01.jpg", (35, 30, 205))
    return tmp_path


def test_two_distinct_people_are_retrieved_correctly(tmp_path: Path):
    root = _dataset(tmp_path)
    result = evaluate_splits(
        load_market1501(root, "query"),
        load_market1501(root, "bounding_box_test"),
        AppearanceDescriptor(),
        size=(32, 16),
    )
    assert result.queries == 2
    assert result.map == pytest.approx(1.0)
    assert result.rank(1) == pytest.approx(1.0)


def test_a_gallery_that_cannot_answer_is_an_error_not_a_zero(tmp_path: Path):
    # The gallery holds one person, in the same camera the query set saw them from, so every query is either unmatched
    # or junk. There is no score to report and reporting zero would read as a system that failed rather than a split
    # that cannot answer.
    root = _dataset(tmp_path)
    _person(tmp_path / "unusable", "0002_c1s1_000005_01.jpg", (35, 30, 205))
    query = load_market1501(root, "query")
    gallery = load_market1501(root, "unusable")
    with pytest.raises(ValueError, match="no query had a gallery match"):
        evaluate_splits(query, gallery, AppearanceDescriptor(), size=(32, 16))
