"""The benchmark is the number the README quotes, so it is tested like anything else."""

from reid.benchmark import run


def test_the_benchmark_produces_numbers_that_are_better_than_chance():
    numbers = run(identities=20, cameras=4, sightings=3, seed=2, ranks=10)
    assert 0.0 <= numbers["map"] <= 1.0
    assert numbers["rank1"] > 0.5
    assert numbers["association_purity"] > 0.8
    assert numbers["groups"] < numbers["tracklets"]
    assert numbers["search_ms"] < 100.0


def test_the_same_seed_produces_the_same_measurement():
    first = run(identities=12, cameras=3, sightings=2, seed=5, ranks=5)
    second = run(identities=12, cameras=3, sightings=2, seed=5, ranks=5)
    assert first["map"] == second["map"]
    assert first["association_purity"] == second["association_purity"]
