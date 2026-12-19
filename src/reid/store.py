"""Keeping a gallery across restarts, without letting a stale file answer questions.

A gallery built from a day of footage takes minutes to embed and cannot be rebuilt on every deploy, so it is written to
disk. The danger is the quiet one: a file written by a previous version, loaded by this one, answering searches with
embeddings of a different width or a different model. Nothing errors; the results are just wrong.

So the format carries a version and the dimension, and loading refuses a mismatch with a message that says what the file
holds and what the process expects. Refusing to load is a deploy that stops; loading a mismatched gallery is a deploy
that serves nonsense.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from reid.gallery import Gallery

__all__ = ["FORMAT_VERSION", "load_gallery", "save_gallery"]

FORMAT_VERSION = 1


def save_gallery(gallery: Gallery, path: Path) -> None:
    """Write the gallery to one compressed file, with the metadata needed to refuse a mismatch later."""
    matrix = gallery._matrix_or_build()
    np.savez_compressed(
        path,
        version=np.array(FORMAT_VERSION),
        dimension=np.array(gallery.dimension),
        features=matrix,
        identities=gallery.identities,
        cameras=gallery.cameras,
    )


def load_gallery(path: Path, *, expected_dimension: int | None = None) -> Gallery:
    """Read a gallery back, refusing a file this process cannot honestly serve."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    with np.load(path) as data:
        missing = {"version", "dimension", "features", "identities", "cameras"} - set(data.files)
        if missing:
            raise ValueError(f"{path} is not a gallery file: missing {sorted(missing)}")
        version = int(data["version"])
        if version != FORMAT_VERSION:
            raise ValueError(f"{path} was written by format version {version}; this build reads {FORMAT_VERSION}")
        dimension = int(data["dimension"])
        if expected_dimension is not None and dimension != expected_dimension:
            raise ValueError(
                f"{path} holds {dimension}-dimensional embeddings; this process serves {expected_dimension}. "
                "Re-embed the gallery with the model this process is configured for."
            )
        features: NDArray[np.float64] = np.asarray(data["features"], dtype=float)
        identities: NDArray[np.int64] = np.asarray(data["identities"], dtype=int)
        cameras: NDArray[np.int64] = np.asarray(data["cameras"], dtype=int)

    if features.shape != (len(identities), dimension):
        raise ValueError(f"{path} is corrupt: {features.shape} features against {len(identities)} identities")
    gallery = Gallery(dimension)
    gallery.add(features, identities, cameras)
    return gallery
