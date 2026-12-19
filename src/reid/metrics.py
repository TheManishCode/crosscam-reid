"""Retrieval metrics for re-identification, computed the way the benchmark defines them.

The two numbers every re-ID paper reports are mean average precision and the cumulative matching curve. Both are easy to
get subtly wrong, and a wrong implementation is worse than none: it flatters the system and it is invisible. The rules
this module implements are the standard single-gallery ones:

* A gallery item that shares the query's identity *and* its camera is not a match and not a miss - it is dropped before
  ranking, because the same camera cannot be the thing re-identification is being asked to do.
* A gallery item that is the query itself (same identity, same camera, same index) is dropped the same way.
* Average precision is the mean of the precision at each rank where a true match appears, divided by the number of true
  matches available for that query - not by the number of hits found, which is the common mistake that rewards a system
  for missing hard matches.
* The cumulative matching curve at rank k is the share of queries with a true match in the first k positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = ["Evaluation", "average_precision", "cmc_curve", "evaluate"]


@dataclass(frozen=True)
class Evaluation:
    """The numbers a run reports, with the sizes they were computed over."""

    map: float
    cmc: tuple[float, ...]
    queries: int
    gallery: int
    valid_queries: int

    def rank(self, k: int) -> float:
        """The cumulative matching score at rank ``k`` (1-based)."""
        if k < 1:
            raise ValueError("rank is 1-based")
        return self.cmc[k - 1] if k <= len(self.cmc) else 1.0


def average_precision(matches: list[bool], positives: int) -> float:
    """Average precision for one ranked list.

    ``matches`` is the ranked gallery, ``True`` where the item shares the query's identity. ``positives`` is how many
    true matches exist for this query after the junk rule, which can exceed the number of ``True`` entries when the
    gallery was truncated - the denominator stays the number that exists, so truncation cannot inflate the score.
    """
    if positives <= 0:
        raise ValueError("a query with no gallery positives has no average precision")
    if positives < sum(matches):
        raise ValueError("more hits than positives: the caller's junk rule and this list disagree")
    hits = 0
    total = 0.0
    for rank, hit in enumerate(matches, start=1):
        if hit:
            hits += 1
            total += hits / rank
    return total / positives


def cmc_curve(first_hit_ranks: list[int | None], ranks: int) -> tuple[float, ...]:
    """The cumulative matching curve: the share of queries whose first true match is at or before each rank."""
    if not first_hit_ranks:
        raise ValueError("no queries")
    total = len(first_hit_ranks)
    return tuple(
        sum(1 for rank in first_hit_ranks if rank is not None and rank <= k) / total for k in range(1, ranks + 1)
    )


def evaluate(
    query_features: FloatArray,
    query_ids: FloatArray,
    query_cams: FloatArray,
    gallery_features: FloatArray,
    gallery_ids: FloatArray,
    gallery_cams: FloatArray,
    *,
    ranks: int = 10,
) -> Evaluation:
    """Score a query set against a gallery under the single-gallery protocol."""
    if query_features.ndim != 2 or gallery_features.ndim != 2:
        raise ValueError("features must be 2-D (items x dimensions)")
    if query_features.shape[1] != gallery_features.shape[1]:
        raise ValueError("query and gallery features must have the same dimension")
    if not (len(query_ids) == len(query_cams) == len(query_features)):
        raise ValueError("query ids, cameras and features must line up")
    if not (len(gallery_ids) == len(gallery_cams) == len(gallery_features)):
        raise ValueError("gallery ids, cameras and features must line up")

    aps: list[float] = []
    first_hits: list[int | None] = []
    for i in range(len(query_features)):
        # Cosine similarity: the features are expected to be normalised by the embedder, and this keeps the ranking
        # stable when they are not exactly unit length.
        q = query_features[i]
        denominator = np.linalg.norm(q) * np.linalg.norm(gallery_features, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = np.where(denominator > 0, gallery_features @ q / denominator, -np.inf)

        keep = ~((gallery_ids == query_ids[i]) & (gallery_cams == query_cams[i]))
        kept_ids = gallery_ids[keep]
        order = np.argsort(-similarity[keep], kind="stable")
        ranked_ids = kept_ids[order]
        matches = (ranked_ids == query_ids[i]).tolist()
        positives = int(((gallery_ids == query_ids[i]) & keep).sum())
        if positives == 0:
            continue
        aps.append(average_precision(matches, positives))
        first = next((rank for rank, hit in enumerate(matches, start=1) if hit), None)
        first_hits.append(first)

    if not aps:
        raise ValueError("no query had a gallery match under the junk rule")
    return Evaluation(
        map=float(np.mean(aps)),
        cmc=cmc_curve(first_hits, ranks),
        queries=len(query_features),
        gallery=len(gallery_features),
        valid_queries=len(aps),
    )
