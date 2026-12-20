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


def test_a_blurrier_camera_discriminates_people_less_well():
    """The generator can model a camera that resolves less detail, and the effect has to be real.

    Without this the scene assumes every camera is equally good at telling people apart, which is the assumption that
    makes a single similarity threshold look safer than it is.
    """
    from reid.embed import AppearanceDescriptor

    def separation(blur: tuple[float, ...] | None) -> float:
        scene = generate_scene(identities=16, cameras=4, sightings=3, seed=3, blur=blur)
        features = AppearanceDescriptor().embed(np.stack([d.patch for d in scene.detections]))
        identities = np.array([d.identity for d in scene.detections])
        same, different = [], []
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                score = float(features[i] @ features[j])
                (same if identities[i] == identities[j] else different).append(score)
        return float(np.mean(same) - np.mean(different))

    sharp = separation(None)
    blurred = separation((0.9, 0.9, 0.9, 0.9))
    assert sharp > blurred


def test_a_blur_weight_outside_the_range_is_refused():
    with pytest.raises(ValueError):
        generate_scene(blur=(1.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        generate_scene(blur=(0.0, 0.0))


def test_an_occluded_patch_differs_from_the_clean_one():
    clean = generate_scene(identities=4, cameras=4, sightings=3, seed=9)
    occluded = generate_scene(identities=4, cameras=4, sightings=3, seed=9, occlusion=1.0)
    # Occlusion draws from the same generator, so the walk itself shifts; what has to hold is that every sighting is
    # changed and that the scene stays the same shape.
    assert len(clean.detections) == len(occluded.detections)
    assert all(not np.array_equal(a.patch, b.patch) for a, b in zip(clean.detections, occluded.detections, strict=True))


def test_a_scene_without_occlusion_or_crop_draws_no_extra_randomness():
    plain = generate_scene(identities=4, cameras=4, sightings=3, seed=9)
    explicit = generate_scene(identities=4, cameras=4, sightings=3, seed=9, occlusion=0.0, crop=0.0)
    assert [d.start for d in plain.detections] == [d.start for d in explicit.detections]


def test_a_cropped_patch_keeps_its_shape():
    scene = generate_scene(identities=4, cameras=4, sightings=3, seed=9, crop=1.0, size=32)
    assert all(d.patch.shape == (32, 32, 3) for d in scene.detections)


def test_heavy_occlusion_makes_retrieval_harder():
    from reid.embed import AppearanceDescriptor
    from reid.metrics import evaluate

    def quality(occlusion: float) -> float:
        scene = generate_scene(identities=16, cameras=4, sightings=3, seed=7, occlusion=occlusion)
        features = AppearanceDescriptor().embed(np.stack([d.patch for d in scene.detections]))
        identities = np.array([d.identity for d in scene.detections])
        cameras = np.array([d.camera for d in scene.detections])
        return evaluate(features, identities, cameras, features, identities, cameras).map

    assert quality(0.0) > quality(0.8)


def test_an_impossible_occlusion_share_is_refused():
    for value in (-0.1, 1.5):
        with pytest.raises(ValueError):
            generate_scene(occlusion=value)
        with pytest.raises(ValueError):
            generate_scene(crop=value)
