"""A deterministic multi-camera scene, so the pipeline can be tested exactly.

Real re-identification datasets are the only honest source of accuracy numbers, and they are not something a test suite
can download. What a test suite can do is fix the world: a known set of people, each with a known appearance and a known
walk, seen by cameras whose fields of view overlap in time. Then every stage - association, retrieval, scoring - has a
right answer that can be written down in advance.

The scene models the two things that make cross-camera work hard, and nothing else:

* Appearance drifts between cameras. Illumination, white balance and viewpoint change the pixels, so a descriptor that
  simply memorises a person will not match them across cameras.
* Time constrains who can be where. A person cannot appear in two cameras at once, and travel between two cameras takes
  a minimum time. This is what a tracker uses to reject a wrong-looking match and what a purely appearance-based system
  throws away.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = ["Camera", "Detection", "Scene", "generate_scene"]


@dataclass(frozen=True)
class Camera:
    """A camera with a fixed colour response and a travel time to every other camera."""

    id: int
    gain: tuple[float, float, float]
    bias: tuple[float, float, float]


@dataclass(frozen=True)
class Detection:
    """One person seen by one camera at one time, as a cropped patch."""

    camera: int
    identity: int
    start: float
    duration: float
    patch: FloatArray

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass(frozen=True)
class Scene:
    """A generated scene and the ground truth needed to score it."""

    cameras: tuple[Camera, ...]
    detections: tuple[Detection, ...]
    travel_seconds: FloatArray

    def by_identity(self) -> dict[int, list[Detection]]:
        grouped: dict[int, list[Detection]] = {}
        for detection in self.detections:
            grouped.setdefault(detection.identity, []).append(detection)
        return {identity: sorted(items, key=lambda d: d.start) for identity, items in grouped.items()}


def _appearance(identity: int, rng: np.random.Generator, size: int) -> FloatArray:
    """A person's own colours: a torso block over legs, with a little texture."""
    patch = np.zeros((size, size, 3), dtype=float)
    torso = rng.uniform(0.15, 0.95, size=3)
    legs = rng.uniform(0.10, 0.85, size=3)
    split = size // 2
    patch[:split] = torso
    patch[split:] = legs
    patch += rng.normal(0.0, 0.03, patch.shape)
    return np.clip(patch, 0.0, 1.0)


def _blur(patch: FloatArray, weight: float) -> FloatArray:
    """A cheap box blur: a camera that resolves less detail discriminates people less well.

    Real cameras differ in more than colour - resolution, focus, distance - and that is what makes a single similarity
    threshold behave differently per camera. A blur with a weight of zero is the identity.
    """
    if not 0.0 <= weight < 1.0:
        raise ValueError("blur weight must be in [0, 1)")
    padded = np.pad(patch, ((1, 1), (1, 1), (0, 0)), mode="edge")
    smoothed = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0
    return (1.0 - weight) * patch + weight * smoothed


def generate_scene(
    *,
    identities: int = 24,
    cameras: int = 4,
    sightings: int = 3,
    size: int = 32,
    window: float = 600.0,
    travel_seconds: float = 45.0,
    noise: float = 0.06,
    blur: tuple[float, ...] | None = None,
    seed: int = 0,
) -> Scene:
    """Build a scene where each identity appears in several cameras at non-overlapping times.

    Every identity is seen by ``sightings`` distinct cameras inside ``window`` seconds, spaced by at least the travel
    time between those cameras. That is what makes the ground truth consistent with physics: the same person cannot be
    in two places closer together than the travel time allows.
    """
    if identities < 2 or cameras < 2 or sightings < 2:
        raise ValueError("a scene needs at least two identities, two cameras and two sightings each")
    if sightings > cameras:
        raise ValueError("an identity cannot be seen by more cameras than exist")
    rng = np.random.default_rng(seed)
    camera_models = tuple(
        Camera(
            id=index,
            gain=tuple(rng.uniform(0.82, 1.18, 3).tolist()),
            bias=tuple(rng.uniform(-0.05, 0.05, 3).tolist()),
        )
        for index in range(cameras)
    )
    if blur is not None and len(blur) != cameras:
        raise ValueError("blur needs one weight per camera")
    travel = np.full((cameras, cameras), travel_seconds, dtype=float)
    np.fill_diagonal(travel, 0.0)

    detections: list[Detection] = []
    for identity in range(identities):
        base = _appearance(identity, rng, size)
        chosen = rng.choice(cameras, size=sightings, replace=False)
        clock = rng.uniform(0.0, window / (sightings + 1))
        for camera_index in chosen:
            camera = camera_models[int(camera_index)]
            gain = np.array(camera.gain)
            bias = np.array(camera.bias)
            jitter = rng.normal(0.0, noise, base.shape)
            patch = np.clip(base * gain + bias + jitter, 0.0, 1.0)
            if blur is not None and blur[int(camera_index)] > 0:
                patch = _blur(patch, float(blur[int(camera_index)]))
            duration = float(rng.uniform(8.0, 25.0))
            detections.append(
                Detection(
                    camera=int(camera_index),
                    identity=identity,
                    start=float(clock),
                    duration=duration,
                    patch=patch,
                )
            )
            clock += duration + travel_seconds + float(rng.uniform(0.0, 30.0))
    return Scene(cameras=camera_models, detections=tuple(detections), travel_seconds=travel)
