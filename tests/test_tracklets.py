"""Association is scored on the synthetic scene, and the veto is tested against a deliberate impossible match."""

import numpy as np

from reid.embed import AppearanceDescriptor
from reid.synthetic import generate_scene
from reid.tracklets import Tracklet, _time_allows, associate, build_tracklets, purity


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


def test_the_veto_removes_wrong_candidates_without_losing_a_true_one():
    """The claim the veto makes, measured rather than asserted: same candidates, one rule between them.

    A deliberately weak descriptor is used here so that appearance alone produces plenty of wrong pairs - with the
    default one the scene is easy enough that nothing is ever wrong, which would prove nothing about the veto.
    """
    from reid.embed import AppearanceDescriptor

    scene = generate_scene(identities=20, cameras=4, sightings=3, seed=7)
    descriptor = AppearanceDescriptor(grid=(1, 1))
    tracklets = []
    identity_of: list[int] = []
    for camera in range(4):
        per_camera = [d for d in scene.detections if d.camera == camera]
        for tracklet in build_tracklets(per_camera, descriptor, max_gap=1.0, appearance_threshold=0.999):
            tracklets.append(tracklet)
            identity_of.append(per_camera[tracklet.members[0]].identity)

    def links(use_veto: bool) -> tuple[int, int]:
        good = wrong = 0
        for i in range(len(tracklets)):
            for j in range(i + 1, len(tracklets)):
                if tracklets[i].camera == tracklets[j].camera:
                    continue
                if float(tracklets[i].embedding @ tracklets[j].embedding) < 0.7:
                    continue
                if use_veto and not _time_allows(tracklets[i], tracklets[j], scene.travel_seconds):
                    continue
                if identity_of[i] == identity_of[j]:
                    good += 1
                else:
                    wrong += 1
        return good, wrong

    good_with, wrong_with = links(True)
    good_without, wrong_without = links(False)
    assert good_with == good_without, "the veto must not discard a pair that is really the same person"
    assert wrong_with < wrong_without, "the veto must discard pairs the clocks forbid"
