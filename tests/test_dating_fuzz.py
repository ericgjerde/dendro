"""Strange but possible input: the engine refuses it clearly or gives a consistent result."""

import json

import numpy as np
import pytest

from dendro.dating import NetworkModel, Timber, date_building, date_series
from dendro.dating.alignment import RING_COUNT
from dendro.dating.report import building_to_dict, to_dict
from dendro.dating.single import CONFIDENT, LIKELY, ORIENTATIONS
from tests.dating_world import PLACE, World


@pytest.fixture(scope="module")
def world():
    return World(seed=11)


@pytest.fixture(autouse=True)
def _same_numbers_for_every_test(world):
    world.restart()


@pytest.fixture(scope="module")
def model(world):
    return NetworkModel(world.bank)


def strange_widths(world, rng) -> np.ndarray:
    """A tree or pure noise with some of the damage that real files show."""
    rings = int(rng.integers(5, 260))
    if rng.random() < 0.6:
        widths = world.tree(int(rng.integers(1700, 2000)), rings)
    else:
        widths = np.exp(rng.normal(size=rings) * rng.uniform(0.01, 2.0))
    widths = np.array(widths, dtype=float)
    place = int(rng.integers(rings))
    damage = rng.integers(8)
    if damage == 0:
        widths[place : place + 6] = 0.0
    elif damage == 1:
        widths[place : place + 15] = np.nan
    elif damage == 2:
        widths[place] *= 10_000.0
    elif damage == 3:
        widths[place:] = widths[place]
    elif damage == 4:
        widths = np.delete(widths, slice(place, place + 4))
    elif damage == 5:
        widths = np.round(widths, 1)
    elif damage == 6:
        widths[place] = rng.choice([-1.0, np.inf, 1e-300, 1e300])
    return widths * 10.0 ** rng.integers(-3, 4)


def check(result) -> None:
    posterior = result.posterior
    assert np.isfinite(posterior).all() and (posterior >= 0).all()
    assert posterior.sum() + result.undatable_probability <= 1 + 1e-6
    assert 0 <= result.probability <= result.placement_probability + 1e-9 <= 1 + 2e-9
    assert (result.status == "recommended") == (result.probability >= CONFIDENT)
    assert (result.status == "undated") == (result.placement_probability < LIKELY)
    if result.outer_ring_year is not None:
        assert result.search[0] <= result.outer_ring_year <= result.search[1]
        assert len(result.ring_years) == result.rings
        assert result.ring_years[-1] == result.outer_ring_year and (np.diff(result.ring_years) >= 0).all()
        assert all(1 <= zone.from_ring <= zone.to_ring <= result.rings for zone in result.rings_to_check)


@pytest.mark.parametrize("seed", range(40))
def test_one_series(world, model, seed):
    rng = np.random.default_rng(seed)
    widths = strange_widths(world, rng)
    first, last = sorted(int(year) for year in rng.integers(1400, 2026, size=2))
    options = {
        "species": rng.choice(["TSCA", "oak", "conifer", "beech", ""]) or None,
        "location": PLACE if rng.random() < 0.7 else None,
        "year_range": (first, last) if rng.random() < 0.5 else None,
        "ring_count": str(rng.choice(list(RING_COUNT))),
        "orientation": str(rng.choice(ORIENTATIONS)),
        "gaps": {len(widths) // 2: (0, 12)} if rng.random() < 0.2 else None,
    }
    before = widths.copy()
    try:
        result = date_series(widths, model=model, **options)
    except ValueError as problem:
        assert str(problem).endswith(".")
        return
    finally:
        np.testing.assert_array_equal(widths, before)
    check(result)
    json.dumps(to_dict(result), allow_nan=False)


@pytest.mark.parametrize("seed", range(6))
def test_one_building(world, model, seed):
    rng = np.random.default_rng(100 + seed)
    timbers = [
        Timber(f"T{number}", strange_widths(world, rng), str(rng.choice(["TSCA", "QUAL", "conifer"])))
        for number in range(int(rng.integers(1, 6)))
    ]
    try:
        building = date_building(timbers, location=PLACE, model=model)
    except ValueError as problem:
        assert "None of the timbers" in str(problem)
        return
    assert [result.name for result in building.timbers] == [timber.name for timber in timbers]
    for result in building.timbers:
        check(result)
    json.dumps(building_to_dict(building), allow_nan=False)
