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
    """A person's own look: colours, a pattern, and a shape, spread over the whole body.

    Identity has to be carried everywhere for a clip to cost something. Two flat blocks do not do that: clipping half of
    such a person leaves the other half intact and just as identifying, which is why an earlier version of this
    generator produced the absurd result that cropping improved retrieval. Real identity lives in texture, in a pattern
    that repeats across the body, and in proportions - all of which survive a camera change and none of which survive
    losing half the picture intact.
    """
    patch: FloatArray = np.zeros((size, size, 3), dtype=float)
    torso = rng.uniform(0.15, 0.95, size=3)
    legs = rng.uniform(0.10, 0.85, size=3)
    accent = rng.uniform(0.05, 0.95, size=3)
    split = size // 2
    patch[:split] = torso
    patch[split:] = legs

    # A horizontal pattern that crosses the whole body: the same stripes over torso and legs, so a clip keeps some of it
    # but not all of it.
    stripes = int(rng.integers(0, 4))
    if stripes:
        width = max(1, size // (stripes * 2 + 1))
        for index in range(stripes):
            top = int((index + 1) * size / (stripes + 1))
            patch[top : min(size, top + width)] = accent

    # A vertical band, like a strap or a bag, at a position that belongs to the person.
    band_width = max(1, int(size * rng.uniform(0.08, 0.18)))
    band_left = int(rng.integers(0, max(1, size - band_width)))
    patch[:, band_left : band_left + band_width] = 0.5 * patch[:, band_left : band_left + band_width] + 0.5 * accent

    # Low-frequency texture: a coarse pattern smoothed over the patch, so it is visible at any resolution.
    coarse = rng.uniform(-1.0, 1.0, (max(2, size // 8), max(2, size // 8), 3))
    rows = np.minimum((np.arange(size) * coarse.shape[0] // size), coarse.shape[0] - 1)
    columns = np.minimum((np.arange(size) * coarse.shape[1] // size), coarse.shape[1] - 1)
    texture: FloatArray = coarse[rows][:, columns]
    patch = patch + 0.08 * texture

    # Proportions: a wider or narrower body, which is what a person's silhouette actually differs by.
    shoulder = int(size * rng.uniform(0.05, 0.2))
    if shoulder:
        patch[:split, :shoulder] = 0.6 * patch[:split, :shoulder] + 0.4 * torso
        patch[:split, size - shoulder :] = 0.6 * patch[:split, size - shoulder :] + 0.4 * torso

    patch = patch + rng.normal(0.0, 0.03, patch.shape)
    clipped: FloatArray = np.clip(patch, 0.0, 1.0)
    return clipped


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


def _crop(patch: FloatArray, share: float, *, from_top: bool) -> FloatArray:
    """Cut a share of the height from one end, as a detector does when the person is at the frame edge.

    From the top or the bottom, never the middle: a detector that clips a person clips their head or their legs, and the
    two halves of a person carry different evidence. The remainder is stretched back to the original height, because
    that is what a fixed-size crop pipeline does - it resamples rather than pads.
    """
    if not 0.0 <= share < 1.0:
        raise ValueError("crop share must be in [0, 1)")
    height = patch.shape[0]
    keep = max(1, int(round(height * (1.0 - share))))
    kept: FloatArray = patch[:keep] if from_top else patch[height - keep :]
    rows = np.minimum((np.arange(height) * keep // height), keep - 1)
    stretched: FloatArray = kept[rows]
    return stretched


def _occlude(patch: FloatArray, rng: np.random.Generator, share: float) -> FloatArray:
    """Cover a share of the patch with something that is not the person: a passer-by, a pillar, a bag.

    The occluder is another person's colours rather than noise, because that is the case that hurts: a descriptor can
    ignore grey, but not a stranger's jacket.
    """
    if not 0.0 <= share < 1.0:
        raise ValueError("occlusion share must be in [0, 1)")
    height, width = patch.shape[0], patch.shape[1]
    block_height = max(1, int(round(height * share)))
    block_width = max(1, int(round(width * rng.uniform(0.4, 0.9))))
    top = int(rng.integers(0, max(1, height - block_height + 1)))
    left = int(rng.integers(0, max(1, width - block_width + 1)))
    occluder = rng.uniform(0.05, 0.95, 3)
    occluded: FloatArray = patch.copy()
    occluded[top : top + block_height, left : left + block_width] = occluder
    return occluded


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
    occlusion: float = 0.0,
    crop: float = 0.0,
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
    if not 0.0 <= occlusion <= 1.0:
        raise ValueError("occlusion is the share of sightings affected, in [0, 1]")
    if not 0.0 <= crop <= 1.0:
        raise ValueError("crop is the share of sightings affected, in [0, 1]")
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
            if crop > 0 and rng.random() < crop:
                patch = _crop(patch, float(rng.uniform(0.15, 0.35)), from_top=bool(rng.random() < 0.5))
            if occlusion > 0 and rng.random() < occlusion:
                patch = _occlude(patch, rng, float(rng.uniform(0.15, 0.4)))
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
