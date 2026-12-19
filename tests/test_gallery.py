"""A blocked index must rank exactly like a plain one; everything else here follows from that."""

import numpy as np
import pytest

from reid.gallery import Gallery


def _gallery(block: int = 4096) -> Gallery:
    rng = np.random.default_rng(0)
    features = rng.uniform(size=(200, 16))
    gallery = Gallery(16, block=block)
    gallery.add(features, np.arange(200) % 20, np.arange(200) % 4)
    return gallery


def test_an_empty_gallery_returns_nothing():
    assert Gallery(8).search(np.zeros(8)) == []


def test_search_returns_the_closest_items_first():
    gallery = Gallery(2)
    gallery.add(np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]), np.array([1, 2, 3]), np.array([0, 0, 0]))
    hits = gallery.search(np.array([1.0, 0.0]), k=2)
    assert [hit.identity for hit in hits] == [1, 3]
    assert hits[0].score >= hits[1].score


def test_blocking_does_not_change_the_ranking():
    query = np.random.default_rng(9).uniform(size=16)
    plain = [hit.identity for hit in _gallery(block=4096).search(query, k=25)]
    blocked = [hit.identity for hit in _gallery(block=7).search(query, k=25)]
    assert plain == blocked


def test_the_junk_rule_drops_only_that_identity_in_that_camera():
    gallery = Gallery(2)
    gallery.add(
        np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        np.array([5, 5, 6]),
        np.array([0, 1, 0]),
    )
    hits = gallery.search(np.array([1.0, 0.0]), k=3, exclude_identity=5, exclude_camera=0)
    assert [hit.identity for hit in hits] == [5, 6]
    assert [hit.camera for hit in hits] == [1, 0]


def test_k_larger_than_the_gallery_returns_everything():
    gallery = Gallery(2)
    gallery.add(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([1, 2]), np.array([0, 0]))
    assert len(gallery.search(np.array([1.0, 0.0]), k=50)) == 2


def test_the_gallery_refuses_features_of_the_wrong_width():
    gallery = Gallery(4)
    with pytest.raises(ValueError):
        gallery.add(np.zeros((2, 3)), np.array([1, 2]), np.array([0, 0]))
