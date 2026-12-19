"""The generator is the fixture the rest of the suite trusts, so its own properties are tested."""

import numpy as np
import pytest

from reid.synthetic import generate_scene


def test_the_same_seed_builds_the_same_scene():
    a = generate_scene(seed=7)
    b = generate_scene(seed=7)
    assert [d.identity for d in a.detections] == [d.identity for d in b.detections]
    assert [d.start for d in a.detections] == [d.start for d in b.detections]
    assert np.array_equal(a.detections[0].patch, b.detections[0].patch)


def test_a_different_seed_builds_a_different_scene():
    a = generate_scene(seed=1)
    b = generate_scene(seed=2)
    assert not np.array_equal(a.detections[0].patch, b.detections[0].patch)


def test_every_identity_is_seen_by_the_requested_number_of_cameras():
    scene = generate_scene(identities=5, cameras=4, sightings=3, seed=3)
    grouped = scene.by_identity()
    assert len(grouped) == 5
    for items in grouped.values():
        assert len(items) == 3
        assert len({d.camera for d in items}) == 3


def test_the_same_person_is_never_in_two_places_closer_than_the_travel_time():
    scene = generate_scene(identities=6, cameras=4, sightings=3, travel_seconds=45.0, seed=4)
    for items in scene.by_identity().values():
        for earlier, later in zip(items, items[1:], strict=False):
            assert later.start - earlier.end >= 45.0


def test_a_person_looks_different_through_different_cameras():
    scene = generate_scene(identities=3, cameras=4, sightings=3, seed=5)
    for items in scene.by_identity().values():
        first, second = items[0].patch, items[1].patch
        assert not np.array_equal(first, second)


def test_the_scene_refuses_an_impossible_request():
    with pytest.raises(ValueError):
        generate_scene(identities=1)
    with pytest.raises(ValueError):
        generate_scene(sightings=5, cameras=3)
