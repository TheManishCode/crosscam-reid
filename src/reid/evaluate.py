"""The loop that turns a directory of crops into a number.

Everything else in this repository is a part; this is the path that runs them in order - read the query and gallery
splits, embed both, score with the protocol in docs/EVALUATION.md, print the result with its conditions. It is also the
path a real benchmark runs, which is the point: the same code that reports the synthetic number reports Market-1501.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from reid.datasets import Item, load_market1501, read_image
from reid.embed import AppearanceDescriptor, Embedder
from reid.metrics import Evaluation, evaluate

__all__ = ["evaluate_splits", "main"]


def _embed(items: list[Item], embedder: Embedder, size: tuple[int, int]) -> NDArray[np.float64]:
    if not items:
        raise ValueError("nothing to embed")
    patches = np.stack([read_image(item.path, size) for item in items])
    return embedder.embed(patches)


def evaluate_splits(
    query: list[Item],
    gallery: list[Item],
    embedder: Embedder,
    *,
    size: tuple[int, int] = (128, 64),
    ranks: int = 10,
) -> Evaluation:
    """Score one query split against one gallery split."""
    query_features = _embed(query, embedder, size)
    gallery_features = _embed(gallery, embedder, size)
    return evaluate(
        query_features,
        np.array([item.identity for item in query]),
        np.array([item.camera for item in query]),
        gallery_features,
        np.array([item.identity for item in gallery]),
        np.array([item.camera for item in gallery]),
        ranks=ranks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a Market-1501 layout directory with the protocol in docs/.")
    parser.add_argument("--root", type=Path, required=True, help="directory holding query/ and bounding_box_test/")
    parser.add_argument("--query", default="query")
    parser.add_argument("--gallery", default="bounding_box_test")
    parser.add_argument("--ranks", type=int, default=10)
    args = parser.parse_args()

    query = load_market1501(args.root, args.query)
    gallery = load_market1501(args.root, args.gallery)
    result = evaluate_splits(query, gallery, AppearanceDescriptor(), ranks=args.ranks)

    print(f"queries {result.queries}  gallery {result.gallery}  scored {result.valid_queries}")
    print(f"mAP      {result.map:.4f}")
    for k in (1, 5, 10):
        if k <= args.ranks:
            print(f"rank-{k:<3} {result.rank(k):.4f}")


if __name__ == "__main__":
    main()
