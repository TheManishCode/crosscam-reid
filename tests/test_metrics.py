"""The metric tests are hand-computed on purpose: a re-implementation checked against itself proves nothing."""

import numpy as np
import pytest

from reid.metrics import average_precision, cmc_curve, evaluate


def test_average_precision_of_a_perfect_ranking():
    assert average_precision([True, False, False], 1) == 1.0


def test_average_precision_counts_the_positions_that_matched():
    # hits at rank 2 and rank 4: (1/2 + 2/4) / 2
    assert average_precision([False, True, False, True], 2) == pytest.approx(0.5)


def test_average_precision_divides_by_the_positives_that_exist_not_the_hits_found():
    # one hit at rank 1, but three matches exist in the gallery: (1/1) / 3
    assert average_precision([True, False, False], 3) == pytest.approx(1 / 3)


def test_average_precision_refuses_a_query_with_no_positives():
    with pytest.raises(ValueError):
        average_precision([False, False], 0)


def test_average_precision_refuses_more_hits_than_positives():
    with pytest.raises(ValueError):
        average_precision([True, True], 1)


def test_cmc_counts_queries_whose_first_hit_is_within_the_rank():
    assert cmc_curve([1, 2, None, 4], 4) == pytest.approx((0.25, 0.5, 0.5, 0.75))


def _features(*rows: tuple[float, float]) -> np.ndarray:
    return np.array(rows, dtype=float)


def test_evaluate_drops_the_same_identity_in_the_same_camera():
    # The gallery holds the query's own camera appearance first. It is not a match and must not be a miss either: with
    # it in the ranking the first true match would sit at rank 2 and rank-1 would be zero.
    query = _features((1.0, 0.0))
    gallery = _features((1.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    result = evaluate(
        query,
        np.array([7]),
        np.array([0]),
        gallery,
        np.array([7, 7, 9]),
        np.array([0, 1, 1]),
    )
    assert result.map == pytest.approx(1.0)
    assert result.rank(1) == pytest.approx(1.0)
    assert result.valid_queries == 1


def test_evaluate_awards_a_lower_score_when_the_match_is_ranked_below_a_distractor():
    query = _features((1.0, 0.0))
    # The distractor is the query's exact appearance, so the true match cannot rank first: the score has to fall.
    gallery = _features((1.0, 0.0), (0.9, 0.1), (0.0, 1.0))
    result = evaluate(
        query,
        np.array([7]),
        np.array([0]),
        gallery,
        np.array([9, 7, 8]),
        np.array([1, 1, 1]),
    )
    assert result.map == pytest.approx(0.5)
    assert result.rank(1) == pytest.approx(0.0)
    assert result.rank(2) == pytest.approx(1.0)


def test_evaluate_skips_a_query_with_no_cross_camera_match():
    query = _features((1.0, 0.0))
    gallery = _features((1.0, 0.0))
    with pytest.raises(ValueError):
        evaluate(query, np.array([7]), np.array([0]), gallery, np.array([7]), np.array([0]))
