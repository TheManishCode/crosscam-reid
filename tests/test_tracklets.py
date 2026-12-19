"""Association is scored on the synthetic scene, and the veto is tested against a deliberate impossible match."""

import numpy as np

from reid.embed import AppearanceDescriptor
from reid.synthetic import Detection, generate_scene
from reid.tracklets import Tracklet, associate, build_tracklets, purity


def test_a_camera_with_no_detections_has_no_tracklets():
    assert build_tracklets([], AppearanceDescriptor()) == []


def test_one_camera_never_links_to_itself():
    scene = generate_scene(identities=2, cameras=2, sightings=2, seed=1)
    tracklets = build_tracklets([d for d in scene.detections if d.camera == 0], AppearanceDescriptor())
    assert associate(tracklets, scene.travel_seconds) == [[i] for i in range(len(tracklets))]


def test_the_veto_beats_a_perfect_appearance_match():
    # Two tracklets with identical embeddings, in different cameras, whose clocks cannot allow travel between them.
    embedding = np.array([1.0, 0.0])
    first = Tracklet(camera=0, start=0.0, end=10.0, embedding=embedding)
    second = Tracklet(camera=1, start=5.0, end=15.0, embedding=embedding)
    travel = np.array([[0.0, 60.0], [60.0, 0.0]])
    assert associate([first, second], travel, threshold=0.5) == [[0], [1]]


def test_the_same_pair_links_once_the_clocks_allow_it():
    embedding = np.array([1.0, 0.0])
    first = Tracklet(camera=0, start=0.0, end=10.0, embedding=embedding)
    second = Tracklet(camera=1, start=80.0, end=90.0, embedding=embedding)
    travel = np.array([[0.0, 60.0], [60.0, 0.0]])
    assert associate([first, second], travel, threshold=0.5) == [[0, 1]]


def test_association_on_the_synthetic_scene_recovers_most_people():
    scene = generate_scene(identities=20, cameras=4, sightings=3, seed=21)
    descriptor = AppearanceDescriptor()
    identity_of: list[int] = []
    tracklets = []
    for camera in range(4):
        per_camera = [d for d in scene.detections if d.camera == camera]
        built = build_tracklets(per_camera, descriptor, max_gap=1.0, appearance_threshold=0.999)
        for tracklet in built:
            tracklets.append(tracklet)
            identity_of.append(per_camera[tracklet.members[0]].identity)

    groups = associate(tracklets, scene.travel_seconds, threshold=0.85)
    assert purity(groups, identity_of) > 0.8
    # Grouping everything with everything would be perfect purity and useless: the number of groups has to stay sane.
    assert len(groups) > len(tracklets) * 0.4
