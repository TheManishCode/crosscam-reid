"""The descriptor has one job - the same person closer than a different person - and it is tested on that."""

import numpy as np
import pytest

from reid.embed import AppearanceDescriptor, Embedder, l2_normalise
from reid.synthetic import generate_scene


def test_the_descriptor_reports_the_dimension_it_produces():
    descriptor = AppearanceDescriptor(grid=(2, 2), bins=8)
    features = descriptor.embed(np.random.default_rng(0).uniform(size=(3, 16, 8, 3)))
    assert features.shape == (3, descriptor.dimension)
    assert descriptor.dimension == 2 * 2 * 3 * 8


def test_every_embedding_is_a_unit_vector():
    descriptor = AppearanceDescriptor()
    features = descriptor.embed(np.random.default_rng(1).uniform(size=(5, 32, 32, 3)))
    assert np.allclose(np.linalg.norm(features, axis=1), 1.0)


def test_an_all_black_patch_does_not_produce_nan():
    descriptor = AppearanceDescriptor()
    features = descriptor.embed(np.zeros((1, 16, 16, 3)))
    assert np.isfinite(features).all()


def test_a_person_matches_themselves_across_cameras_better_than_a_stranger():
    scene = generate_scene(identities=6, cameras=4, sightings=3, seed=11)
    descriptor = AppearanceDescriptor()
    patches = np.stack([d.patch for d in scene.detections])
    features = descriptor.embed(patches)
    by_identity = scene.by_identity()

    same: list[float] = []
    different: list[float] = []
    for identity, items in by_identity.items():
        indices = [i for i, d in enumerate(scene.detections) if d.identity == identity]
        same.append(float(features[indices[0]] @ features[indices[1]]))
        for other, other_items in by_identity.items():
            if other == identity:
                continue
            other_index = [i for i, d in enumerate(scene.detections) if d.identity == other][0]
            different.append(float(features[indices[0]] @ features[other_index]))

    assert np.mean(same) > np.mean(different)


def test_the_descriptor_refuses_a_patch_smaller_than_its_grid():
    descriptor = AppearanceDescriptor(grid=(4, 4))
    with pytest.raises(ValueError):
        descriptor.embed(np.zeros((1, 2, 2, 3)))


def test_l2_normalise_leaves_a_zero_row_alone():
    out = l2_normalise(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert np.array_equal(out[0], np.array([0.0, 0.0]))
    assert np.allclose(out[1], np.array([0.6, 0.8]))


def test_the_descriptor_satisfies_the_embedder_protocol():
    assert isinstance(AppearanceDescriptor(), Embedder)
