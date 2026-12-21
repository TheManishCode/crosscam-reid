"""Turning per-camera sightings into people, which is the part that makes re-identification cross-camera.

A single camera's tracker produces tracklets: runs of detections it believes are one person. Re-identification then has
to decide which tracklet in camera B is which tracklet in camera A, and appearance alone is not enough - two people in
dark coats exist, and a person cannot cross a city in ten seconds.

So the decision uses both. Appearance gives a score; physics gives a veto. A pair is only a candidate when the clocks
allow travel between the two cameras, and the veto is applied before the ranking, so a perfect appearance match that is
impossible in time is never considered at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from reid.embed import Embedder, l2_normalise

FloatArray = NDArray[np.float64]

if TYPE_CHECKING:
    from reid.synthetic import Detection

__all__ = ["Tracklet", "associate", "build_tracklets", "purity"]


@dataclass
class Tracklet:
    """A run of detections a camera believes is one person, with one embedding for the run."""

    camera: int
    start: float
    end: float
    embedding: FloatArray
    members: list[int] = field(default_factory=list)


def build_tracklets(
    detections: list[Detection],
    embedder: Embedder,
    *,
    max_gap: float = 5.0,
    appearance_threshold: float = 0.90,
) -> list[Tracklet]:
    """Group one camera's detections into tracklets.

    Two detections join when they are close in time and look alike. The time gap is the camera's own frame rate
    problem; the appearance check is what stops two people who pass each other from being merged into one tracklet.
    """
    if not detections:
        return []
    patches = np.stack([detection.patch for detection in detections])
    features = embedder.embed(patches)
    order = np.argsort([detection.start for detection in detections], kind="stable")

    tracklets: list[Tracklet] = []
    current: list[int] = []
    for position in order:
        index = int(position)
        detection = detections[index]
        if not current:
            current = [index]
            continue
        previous = detections[current[-1]]
        if previous.camera != detection.camera:
            raise ValueError("build_tracklets takes one camera at a time")
        similar = float(features[index] @ features[current[-1]])
        if detection.start - previous.end <= max_gap and similar >= appearance_threshold:
            current.append(index)
            continue
        tracklets.append(_finish(current, detections, features))
        current = [index]
    if current:
        tracklets.append(_finish(current, detections, features))
    return tracklets


def _finish(members: list[int], detections: list[Detection], features: FloatArray) -> Tracklet:
    chosen = features[members]
    embedding = l2_normalise(chosen.mean(axis=0, keepdims=True))[0]
    first, last = detections[members[0]], detections[members[-1]]
    return Tracklet(
        camera=int(first.camera),
        start=float(min(d.start for d in (first, last))),
        end=float(max(d.end for d in (first, last))),
        embedding=embedding,
        members=members,
    )


def _time_allows(a: Tracklet, b: Tracklet, travel: FloatArray) -> bool:
    """Whether the clocks permit the same person to be in both tracklets."""
    if a.camera == b.camera:
        return False
    gap = float(max(travel[a.camera, b.camera], travel[b.camera, a.camera]))
    if a.end <= b.start:
        return bool(b.start - a.end >= gap)
    if b.end <= a.start:
        return bool(a.start - b.end >= gap)
    return False


def associate(
    tracklets: list[Tracklet],
    travel: FloatArray,
    *,
    threshold: float = 0.85,
    use_time_veto: bool = True,
) -> list[list[int]]:
    """Group tracklet indices into people, using appearance to score and time to veto.

    Candidates are scored by cosine similarity, impossible pairs are removed before ranking, and the remaining pairs are
    taken greedily from the best down. Greedy rather than optimal on purpose: the assignment problem over a day of
    footage is large, and a greedy pass with a veto is what a live system can afford.

    ``use_time_veto=False`` exists so the constraint can be measured rather than asserted: the tests and
    docs/EVALUATION.md compare the two on the same candidates.
    """
    if not tracklets:
        return []
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(tracklets)):
        for j in range(i + 1, len(tracklets)):
            if use_time_veto and not _time_allows(tracklets[i], tracklets[j], travel):
                continue
            if not use_time_veto and tracklets[i].camera == tracklets[j].camera:
                continue
            score = float(tracklets[i].embedding @ tracklets[j].embedding)
            if score >= threshold:
                candidates.append((score, i, j))
    candidates.sort(reverse=True)

    group_of = list(range(len(tracklets)))
    groups: dict[int, list[int]] = {i: [i] for i in range(len(tracklets))}
    cameras_in: dict[int, set[int]] = {i: {tracklets[i].camera} for i in range(len(tracklets))}
    for _, i, j in candidates:
        left, right = group_of[i], group_of[j]
        if left == right:
            continue
        if cameras_in[left] & cameras_in[right]:
            continue  # one person cannot be in the same camera twice at once
        keep, drop = (left, right) if left < right else (right, left)
        groups[keep].extend(groups[drop])
        cameras_in[keep] |= cameras_in[drop]
        for member in groups[drop]:
            group_of[member] = keep
        del groups[drop]
        del cameras_in[drop]
    return [sorted(members) for members in groups.values()]


def purity(groups: list[list[int]], identity_of: list[int]) -> float:
    """The share of grouped tracklets that sit in a group of their own identity.

    Purity alone can be gamed by putting every tracklet in its own group, so it is always reported with the number of
    groups: the useful number is purity at a given grouping, not purity on its own.
    """
    if not groups:
        return 0.0
    correct = 0
    total = 0
    for group in groups:
        identities = [identity_of[index] for index in group]
        total += len(identities)
        most_common = max(set(identities), key=identities.count)
        correct += identities.count(most_common)
    return correct / total
