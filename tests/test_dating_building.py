"""Timbers of one building support each other, and a stray one does no harm."""

import json
from dataclasses import replace

import numpy as np
import pytest

from dendro.dating import NetworkModel, Timber, building, date_building, date_series
from dendro.dating.report import building_to_dict, to_dict
from tests.dating_world import PLACE, World


@pytest.fixture(scope="module")
def world():
    return World(seed=3)


@pytest.fixture(autouse=True)
def _same_numbers_for_every_test(world):
    world.restart()


@pytest.fixture(scope="module")
def model(world):
    return NetworkModel(world.bank)


def timber(world, name, last_year, rings, **options):
    settings = {"species": "TSCA", "ring_count": "verified", **options}
    return Timber(name, world.tree(last_year, rings), **settings)


@pytest.fixture(scope="module")
def house(world, model):
    world.restart()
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
    assert record["timbers"][1]["next_step"] == "Use a longer sample."


def test_a_short_timber_gets_no_advice_that_was_followed_already(world, model):
    """The timbers are together already."""
    beam, chip = timber(world, "beam", 1786, 130), Timber("chip", World(seed=8).tree(1700, 30), "TSCA")
    alone = to_dict(date_series(chip.widths, species="TSCA", location=PLACE, model=model))
    joint = building_to_dict(date_building([beam, chip], location=PLACE, model=model))["timbers"][1]
    assert alone["status"] == joint["status"] == "undated"
    assert alone["next_step"].endswith("or date it together with other timbers from the same building.")
    assert joint["next_step"] == "Use a longer sample, or add more timbers from the same building."


def test_rings_without_width_at_the_bark(world, model):
    padded, unmeasured = timber(world, "beam", 1786, 130), timber(world, "post", 1788, 130)
    padded = replace(padded, widths=np.r_[padded.widths, 0.0, 0.0])
    unmeasured = replace(unmeasured, widths=np.r_[unmeasured.widths, np.nan])
    result = date_building([padded, unmeasured], location=PLACE, model=model)
    assert [item.outer_ring_year for item in result.timbers] == [1786, 1789]
    assert "width of 0" in result.timbers[0].warnings[0]
    assert "It grew in 1788" in result.timbers[1].warnings[0]


def boards(signal, seed, noise=0.08):
    """Two boards of one tree. The second one lacks the last three rings."""
    rng = np.random.default_rng(seed)
    return [
        Timber("board a", signal[-90:] * np.exp(noise * rng.normal(size=90)), "TSCA", "verified"),
        Timber("board b", signal[:-3] * np.exp(noise * rng.normal(size=len(signal) - 3)), "TSCA", "verified"),
    ]


def test_timbers_of_one_tree_count_once(world, model):
    house = [*boards(world.tree(1788, 110), 4), timber(world, "sill", 1786, 120)]
    result = date_building(house, location=PLACE, model=model)
    assert result.warnings == ["board a and board b probably come from one tree. They count as one witness."]
    assert [item.outer_ring_year for item in result.timbers] == [1788, 1785, 1786]
    assert [item.status for item in result.timbers] == ["recommended"] * 3
    # The other half of a log is no independent support.
    assert result.timbers[0].supported_by == ["sill"]
    assert sorted(result.timbers[2].supported_by) == ["board a", "board b"]
    offsets = {(match.first, match.second): match for match in result.matches}
    assert offsets["board a", "board b"].offset == -3
    assert offsets["board a", "board b"].one_tree > 0.9 > 0.5 > offsets["board a", "sill"].one_tree
    # Each result describes its own rings.
    for item in result.timbers:
        assert item.ring_years[-1] == item.outer_ring_year
        assert len(item.ring_years) == item.rings


@pytest.mark.parametrize("ring", [40, 80])
def test_boards_of_one_tree_with_different_counts(world, model, ring):
    """The longer board leads. The other one gets its place from it, whatever its own count says."""
    second, first = boards(world.tree(1788, 110), 4)
    lost = Timber(second.name, np.delete(second.widths, ring), "TSCA", "verified")
    result = date_building([lost, first, timber(world, "sill", 1786, 120)], location=PLACE, model=model)
    assert result.warnings == [
        "board a and board b probably come from one tree. They count as one witness.",
        "The ring counts of board b and board a do not clearly agree. Look for a missed or a false ring.",
    ]
    assert [item.outer_ring_year for item in result.timbers] == [1788, 1785, 1786]
    assert result.timbers[0].status in ("recommended", "placed")
    assert [item.status for item in result.timbers[1:]] == ["recommended"] * 2


@pytest.mark.parametrize("order", [1, -1])
def test_two_timbers_with_gaps_keep_their_distance(model, order):
    """ "north" lost four rings in a crack and "south" two. Somebody counted them on the wood beside it."""
    rng = np.random.default_rng(7)
    site = rng.normal(size=150)

    def grow(start, stop, lost):
        noise = np.sqrt(1 - 0.85**2) * rng.normal(size=stop - start)
        rings = np.exp(0.3 * (0.85 * site[start:stop] + noise))
        return np.delete(rings, np.arange(lost.start - start, lost.stop - start))

    north = Timber("north", grow(0, 140, range(40, 44)), "TSCA", "verified", gaps={40: (4, 4)})
    south = Timber("south", grow(20, 150, range(100, 102)), "TSCA", "verified", gaps={80: (2, 2)})
    result = date_building([north, south][::order], location=PLACE, model=model)
    (match,) = result.matches
    assert match.offset == 10 * order and match.probability > 0.98


def test_foreign_boards_in_a_good_house_get_no_date():
    """They match each other, and the search first finds each of them at a different chance place."""
    world = World(seed=115)
    house = [Timber(f"good{i}", world.tree(1788 - i, 110), "TSCA", "verified") for i in range(3)]
    rng = np.random.default_rng(15)
    tree = rng.normal(size=80)
    for name, share in (("near", 0.9), ("far", 0.75)):
        noise = np.sqrt(1 - share**2) * rng.normal(size=(2, 80))
        pair = [
            Timber(f"{name}{i}", np.exp(0.3 * (share * tree + noise[i])), "TSCA", "verified") for i in (0, 1)
        ]
        result = date_building([*house, *pair], location=PLACE, model=NetworkModel(world.bank))
        assert [item.outer_ring_year for item in result.timbers[:3]] == [1788, 1787, 1786]
        assert [item.status for item in result.timbers[:3]] == ["recommended"] * 3
        assert all(item.status in ("undated", "candidate") for item in result.timbers[3:])
        assert result.matches[0].probability > 0.9


def test_a_search_window_does_not_date_foreign_boards():
    """The window excludes most chance matches, but it is no evidence for the remaining ones."""
    rng = np.random.default_rng(17)
    tree = rng.normal(size=90)
    pair = [
        Timber(n, np.exp(0.3 * (0.9 * tree + 0.4 * rng.normal(size=90))), "TSCA", "verified") for n in "ab"
    ]
    result = date_building(
        pair, location=PLACE, model=NetworkModel(World(seed=3).bank), year_range=(1650, 1850)
    )
    assert all(item.status in ("undated", "candidate") for item in result.timbers)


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
        Timber(name, elsewhere.tree(year, 90, response=0.8), "TSCA", "verified")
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
