"""A gallery that answers in bounded time.

Retrieval is a matrix product, and the only question that matters is how much memory it takes. Holding the whole gallery
in one float64 matrix and multiplying it against a query is fast until the gallery is a city's worth of people; blocking
the same multiplication keeps peak memory flat while producing exactly the same ranking. That equality is a test, not an
assumption: a blocked index that ranks differently from a plain one is a bug that only shows up under load.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reid.embed import l2_normalise

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

__all__ = ["Gallery", "SearchHit"]


@dataclass(frozen=True)
class SearchHit:
    """One gallery item and how close it is to the query."""

    index: int
    identity: int
    camera: int
    score: float


class Gallery:
    """Unit-length embeddings, searched by cosine similarity in blocks."""

    def __init__(self, dimension: int, *, block: int = 4096) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        if block < 1:
            raise ValueError("block must be positive")
        self.dimension = dimension
        self.block = block
        self._features: list[FloatArray] = []
        self._ids: list[int] = []
        self._cams: list[int] = []
        self._matrix: FloatArray | None = None

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, features: FloatArray, identities: IntArray, cameras: IntArray) -> None:
        if features.ndim != 2 or features.shape[1] != self.dimension:
            raise ValueError(f"features must be shaped (n, {self.dimension})")
        if not (len(features) == len(identities) == len(cameras)):
            raise ValueError("features, identities and cameras must line up")
        if len(features) == 0:
            return
        self._features.append(l2_normalise(np.asarray(features, dtype=float)))
        self._ids.extend(int(value) for value in identities)
        self._cams.extend(int(value) for value in cameras)
        self._matrix = None

    @property
    def identities(self) -> IntArray:
        return np.asarray(self._ids, dtype=int)

    @property
    def cameras(self) -> IntArray:
        return np.asarray(self._cams, dtype=int)

    def _matrix_or_build(self) -> FloatArray:
        if self._matrix is None:
            self._matrix = np.concatenate(self._features, axis=0) if self._features else np.zeros((0, self.dimension))
        return self._matrix

    def search(
        self,
        query: FloatArray,
        *,
        k: int = 10,
        exclude_identity: int | None = None,
        exclude_camera: int | None = None,
    ) -> list[SearchHit]:
        """The k closest gallery items to one query, optionally dropping one identity seen by one camera.

        The exclusion is the evaluation protocol's junk rule, expressed where the ranking happens rather than as a
        post-filter: filtering after a top-k would return fewer than k results whenever junk was ranked highly.
        """
        if query.shape != (self.dimension,):
            raise ValueError(f"query must be shaped ({self.dimension},)")
        matrix = self._matrix_or_build()
        if len(self._ids) == 0:
            return []
        keep = np.ones(len(self._ids), dtype=bool)
        if exclude_identity is not None and exclude_camera is not None:
            keep = ~((self.identities == exclude_identity) & (self.cameras == exclude_camera))
        if not keep.any():
            return []

        normalised = l2_normalise(query.reshape(1, -1))[0]
        scores: FloatArray = np.empty(len(self._ids), dtype=float)
        for start in range(0, len(self._ids), self.block):
            stop = min(start + self.block, len(self._ids))
            scores[start:stop] = matrix[start:stop] @ normalised
        scores = np.asarray(np.where(keep, scores, -np.inf), dtype=float)

        take = min(k, int(keep.sum()))
        # A stable sort keeps equal scores in insertion order, so the ranking does not depend on the block size.
        order = np.argsort(-scores, kind="stable")[:take]
        return [
            SearchHit(index=int(i), identity=self._ids[int(i)], camera=self._cams[int(i)], score=float(scores[int(i)]))
            for i in order
        ]
