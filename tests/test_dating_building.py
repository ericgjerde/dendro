"""Timbers of one building support each other, and a stray one does no harm."""

import json

import numpy as np
import pytest

from dendro.dating import NetworkModel, Timber, building, date_building
from dendro.dating.report import building_to_dict
from tests.dating_world import PLACE, World


@pytest.fixture(scope="module")
def world():
    return World(seed=3)


@pytest.fixture(scope="module")
def model(world):
    return NetworkModel(world.bank)


def timber(world, name, last_year, rings, **options):
    settings = {"species": "TSCA", "ring_count": "verified", **options}
    return Timber(name, world.tree(last_year, rings), **settings)


@pytest.fixture(scope="module")
def house(world, model):
    timbers = [
        timber(world, "sill", 1786, 130),
        timber(world, "plate", 1788, 70),
        timber(world, "joist", 1787, 55),
        timber(world, "stray", 1786, 60),
    ]
    noise = np.exp(0.3 * np.random.default_rng(8).normal(size=60))
    timbers[3] = Timber("stray", noise, "TSCA", "verified")
    return date_building(timbers, location=PLACE, model=model)


def test_timbers_get_their_years(house):
    years = {item.name: item.outer_ring_year for item in house.timbers if item.status == "recommended"}
    assert years == {"sill": 1786, "plate": 1788, "joist": 1787}


def test_a_stray_timber_stays_undated(house):
    stray = house.timbers[3]
    assert stray.status in ("undated", "candidate")
    assert stray.supported_by == []


def test_short_timbers_gain_from_the_others(house):
    joist = house.timbers[2]
    assert joist.probability > joist.alone[1]
    assert "sill" in joist.supported_by


def test_relative_dates(house):
    offsets = {
        (match.first, match.second): match.offset for match in house.matches if match.probability > 0.99
    }
    assert offsets
    ends = {"sill": 1786, "plate": 1788, "joist": 1787}
    for (first, second), offset in offsets.items():
        assert offset == ends[second] - ends[first]


def test_an_unusable_timber_does_not_block_the_others(world, model):
    result = date_building(
        [
            timber(world, "beam", 1786, 130),
            Timber("chip", np.ones(12), "TSCA"),
            Timber("flat", np.ones(60), "TSCA"),
        ],
        location=PLACE,
        model=model,
    )
    assert result.timbers[0].outer_ring_year == 1786
    assert [item.status for item in result.timbers[1:]] == ["undated", "undated"]
    assert "At least 20" in result.timbers[1].warnings[0]
    record = json.loads(json.dumps(building_to_dict(result), allow_nan=False))
    assert record["timbers"][1]["warnings"] == result.timbers[1].warnings


def test_timbers_that_may_come_from_one_tree_are_named(world, model):
    rng = np.random.default_rng(4)
    tree = world.tree(1788, 110)
    timbers = [
        Timber("joist a", tree[-90:] * np.exp(0.08 * rng.normal(size=90)), "TSCA", "verified"),
        Timber("joist b", tree[:-3] * np.exp(0.08 * rng.normal(size=107)), "TSCA", "verified"),
        timber(world, "sill", 1786, 120),
    ]
    notes = date_building(timbers, location=PLACE, model=model).warnings
    assert len(notes) == 1
    assert "joist a" in notes[0] and "joist b" in notes[0] and "one tree" in notes[0]


def test_order_does_not_matter(world, model):
    timbers = [timber(world, "a", 1786, 90), timber(world, "b", 1780, 60), timber(world, "c", 1783, 60)]
    first = date_building(timbers, location=PLACE, model=model)
    second = date_building(timbers[::-1], location=PLACE, model=model)
    for one, other in zip(first.timbers, second.timbers[::-1], strict=True):
        assert one.name == other.name
        assert one.probability == pytest.approx(other.probability, abs=1e-6)


def test_matching_timbers_without_references_get_no_calendar_date(world):
    """Two boards from one tree match each other. Without references that must not make a date."""
    unrelated = np.random.default_rng(11).normal(size=(2, 200))
    shared = unrelated[0]
    boards = [
        Timber(name, np.exp(0.3 * (0.9 * shared[part] + 0.4 * noise[part])), "TSCA", "verified")
        for name, part, noise in (
            ("one", slice(0, 120), unrelated[1]),
            ("two", slice(30, 150), unrelated[1][::-1]),
        )
    ]
    result = date_building(boards, location=PLACE, model=NetworkModel(world.bank))
    assert all(item.status in ("undated", "candidate") for item in result.timbers)
    assert result.matches[0].offset in (30, -30)
    assert result.matches[0].probability > 0.99


def test_a_group_from_an_unknown_region_gets_relative_dates_only(world, monkeypatch):
    """Its timbers support each other, so each chance match with the references looks strong."""
    elsewhere = World(seed=21)
    ends = {"a": 1786, "b": 1788, "c": 1779, "d": 1786}
    group = [
        Timber(name, elsewhere.tree(year, 90, response=0.9), "TSCA", "verified")
        for name, year in ends.items()
    ]
    model = NetworkModel(world.bank)
    result = date_building(group, location=PLACE, model=model)
    assert [item.status for item in result.timbers] == ["undated"] * 4
    assert len(result.matches) == 6
    for match in result.matches:
        assert match.offset == ends[match.second] - ends[match.first]
        assert match.probability > 0.99
    # Without the prior for such groups, the best chance match gets more weight.
    monkeypatch.setattr(building, "PRIOR_FOREIGN", 1e-12)
    forced = date_building(group, location=PLACE, model=model)
    assert max(item.placement_probability for item in forced.timbers) > 2 * max(
        item.placement_probability for item in result.timbers
    )


@pytest.mark.parametrize("seed", range(4, 10))
def test_together_is_never_much_worse_than_alone(seed):
    """Placements that invent missing rings at the bark must not outweigh the right one."""
    world = World(seed=seed)
    timbers = [
        timber(world, name, year, rings)
        for name, year, rings in (("a", 1786, 130), ("b", 1788, 90), ("c", 1787, 60))
    ]
    result = date_building(timbers, location=PLACE, model=NetworkModel(world.bank))
    for item in result.timbers:
        if item.alone[1] > 0.9:
            assert item.outer_ring_year == item.alone[0]
            assert item.probability > item.alone[1] - 0.02


def test_years_outside_the_search_are_named(world, model):
    result = date_building(
        [timber(world, "a", 1786, 130)], location=PLACE, model=model, year_range=(1800, 1900)
    )
    assert result.timbers[0].status == "undated"
    assert result.timbers[0].outside[0] == 1786


@pytest.mark.parametrize(
    ("timbers", "location", "message"),
    [
        ([], PLACE, "at least one timber"),
        ([Timber("a", np.ones(5))], PLACE, "None of the timbers"),
        ([Timber("a", np.ones(50)), Timber("a", np.ones(50))], PLACE, "own name"),
        ([Timber("a", np.ones(50))], None, "location"),
        ([Timber("a", np.ones(50), ring_count="sure")], PLACE, "ring_count"),
    ],
)
def test_rejects_unusable_input(model, timbers, location, message):
    with pytest.raises(ValueError, match=message):
        date_building(timbers, location=location, model=model)
