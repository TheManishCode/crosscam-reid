"""One command that measures the whole path and prints what it measured.

A repository that claims a system works has to be able to produce the number on demand, from a clean checkout, with no
dataset download and no GPU. This runs the synthetic scene through the embedder, the gallery and the association, and
prints retrieval quality, association quality and search latency.

The numbers are a measurement of this code on synthetic data. They are not a claim about accuracy on real footage, and
the output says so, because a number without its conditions is how a benchmark becomes a lie.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from reid.embed import AppearanceDescriptor
from reid.gallery import Gallery
from reid.metrics import evaluate
from reid.synthetic import generate_scene
from reid.tracklets import associate, build_tracklets, purity

__all__ = ["run"]


def run(
    *,
    identities: int,
    cameras: int,
    sightings: int,
    seed: int,
    ranks: int,
    occlusion: float = 0.0,
    crop: float = 0.0,
) -> dict[str, float]:
    scene = generate_scene(
        identities=identities,
        cameras=cameras,
        sightings=sightings,
        seed=seed,
        occlusion=occlusion,
        crop=crop,
    )
    descriptor = AppearanceDescriptor()
    patches = np.stack([detection.patch for detection in scene.detections])
    features = descriptor.embed(patches)
    identities_array = np.array([detection.identity for detection in scene.detections])
    cameras_array = np.array([detection.camera for detection in scene.detections])

    # Retrieval: every sighting queries the gallery, and the junk rule removes its own camera appearance.
    result = evaluate(features, identities_array, cameras_array, features, identities_array, cameras_array, ranks=ranks)

    # Association: per-camera tracklets, then the cross-camera pass with the time veto.
    tracklets = []
    identity_of: list[int] = []
    for camera in range(cameras):
        per_camera = [d for d in scene.detections if d.camera == camera]
        for tracklet in build_tracklets(per_camera, descriptor, max_gap=1.0, appearance_threshold=0.999):
            tracklets.append(tracklet)
            identity_of.append(per_camera[tracklet.members[0]].identity)
    groups = associate(tracklets, scene.travel_seconds, threshold=0.85)

    # Latency of one query against the whole gallery, which is what a serving path pays per request.
    gallery = Gallery(descriptor.dimension)
    gallery.add(features, identities_array, cameras_array)
    query = features[0]
    started = time.perf_counter()
    for _ in range(100):
        gallery.search(query, k=10)
    elapsed_ms = (time.perf_counter() - started) * 1000 / 100

    return {
        "identities": float(identities),
        "sightings": float(len(scene.detections)),
        "map": result.map,
        "rank1": result.rank(1),
        "rank5": result.rank(min(5, ranks)),
        "association_purity": purity(groups, identity_of),
        "groups": float(len(groups)),
        "tracklets": float(len(tracklets)),
        "search_ms": elapsed_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval and association on the synthetic scene.")
    parser.add_argument("--identities", type=int, default=40)
    parser.add_argument("--cameras", type=int, default=4)
    parser.add_argument("--sightings", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ranks", type=int, default=10)
    parser.add_argument("--occlusion", type=float, default=0.0, help="share of sightings with part of the body covered")
    parser.add_argument("--crop", type=float, default=0.0, help="share of sightings clipped at the frame edge")
    args = parser.parse_args()
    numbers = run(
        identities=args.identities,
        cameras=args.cameras,
        sightings=args.sightings,
        seed=args.seed,
        ranks=args.ranks,
        occlusion=args.occlusion,
        crop=args.crop,
    )
    print(f"synthetic scene, seed {args.seed}, occlusion {args.occlusion}, crop {args.crop}")
    for key, value in numbers.items():
        print(f"  {key:<20} {value:.4f}")
    print("\nThese numbers measure this code on generated data. They are not accuracy on real footage.")


if __name__ == "__main__":
    main()
