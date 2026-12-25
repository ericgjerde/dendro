"""Cases that the building engine got wrong until a review found them, one test for each.

The first line of each docstring states what went wrong. The numbers are those of that time.
"""

import numpy as np
import pytest

from dendro.dating import NetworkModel, Timber, date_building
from dendro.dating import building as engine
from dendro.dating.alignment import RING_COUNT, logsumexp
from dendro.dating.bank import FIRST_YEAR
from dendro.dating.series import standardize_widths
from tests.dating_world import PLACE, World


def date(world, timbers):
    result = date_building(timbers, location=PLACE, model=NetworkModel(world.bank))
    return result, {item.name: item for item in result.timbers}


def two_boards(seed, rings, ring_count="reviewed"):
    """A world, two measurements of one tree that ends in 1788, and a sill from another tree."""
    world, rng = World(seed=seed), np.random.default_rng(seed)
    tree = world.tree(1788, rings)
    sill = Timber("sill", world.tree(1786, 120), "TSCA", ring_count)
    first, second = (tree * np.exp(0.08 * rng.normal(size=rings)) for _ in range(2))
    return world, first, second, sill, rng


def foreign_trees(seed, years, *spans):
    """Trees of one site that no reference describes. Each span gives the first and the last ring."""
    rng = np.random.default_rng(seed)
    site = rng.normal(size=years)
    return [np.exp(0.3 * (0.8 * site[a:z] + 0.6 * rng.normal(size=z - a))) for a, z in spans]


def test_a_short_board_and_its_copy_count_once():
    """Two boards of one tree with fewer than 50 shared rings count as two witnesses.

    The copy proves nothing new. Yet the board alone is a candidate for 1624 (0.78), and with its
    copy it is recommended for 1624 (0.99). It ends in 1735.
    """
    world = World(seed=3)
    for number in range(1, 26):
        board = world.tree(1700 + 7 * (number % 20), 48)
    _, alone = date(world, [Timber("board", board, "TSCA", "verified")])
    result, both = date(world, [Timber(name, board, "TSCA", "verified") for name in ("board", "copy")])
    assert result.matches[0].one_tree > 0.9
    assert both["board"].status == alone["board"].status
    assert result.warnings == ["board and copy probably come from one tree. They count as one witness."]


def test_a_copy_does_not_take_the_date_of_a_short_board():
    """The same rule also costs right dates: a copy of a short board makes it undated."""
    world = World(seed=3)
    changed = []
    for number in range(1, 13):
        year = 1700 + 7 * number
        board = world.tree(year, 48)
        _, alone = date(world, [Timber("board", board, "TSCA", "verified")])
        _, both = date(world, [Timber(name, board, "TSCA", "verified") for name in ("board", "copy")])
        if alone["board"].status != both["board"].status:
            changed.append((year, alone["board"].status, both["board"].status))
    assert not changed


@pytest.mark.parametrize("error", ["missing", "doubled"])
def test_a_longer_board_does_not_move_the_year_of_a_shorter_one(error):
    """A counting error of the longer board, after the end of the shorter one, moves the shorter one.

    The inner board is counted rightly and gets 1738 alone (0.997). With the other board of its
    tree it is recommended for 1739 or 1737 (0.997).
    """
    world, outer, inner, sill, _ = two_boards(6, 160)
    place = 160 - 35
    outer = np.delete(outer, place) if error == "missing" else np.insert(outer, place, outer[place] / 2)
    inner = Timber("inner", inner[:-50], "TSCA")
    _, alone = date(world, [inner])
    assert (alone["inner"].status, alone["inner"].outer_ring_year) == ("recommended", 1738)
    _, found = date(world, [Timber("outer", outer, "TSCA"), inner, sill])
    assert found["inner"].outer_ring_year == 1738


@pytest.mark.parametrize("seed", [1, 6])
def test_the_order_of_two_boards_of_one_tree_does_not_matter(seed):
    """The status of the shorter board depends on the order of the list."""
    world, long, short, sill, _ = two_boards(seed, 160)
    boards = [Timber("long", long, "TSCA"), Timber("short", short[:-30], "TSCA")]
    _, one = date(world, [*boards, sill])
    _, other = date(world, [*boards[::-1], sill])
    assert one["short"].status == other["short"].status
    assert one["short"].probability == pytest.approx(other["short"].probability, abs=0.005)


def test_an_unchecked_count_does_not_become_verified():
    """One verified board makes the count of the average verified, also for rings that it does not show.

    The outer board has an unchecked count and lacks one of its last rings. The verified board
    ends 20 rings earlier, so it cannot confirm them.
    """
    world, outer, inner, sill, rng = two_boards(2, 150)
    outer = Timber("outer", np.delete(outer, 150 - int(rng.integers(2, 16))), "TSCA", "automatic")
    _, alone = date(world, [outer, sill])
    _, found = date(world, [outer, Timber("inner", inner[:-20], "TSCA", "verified"), sill])
    assert alone["outer"].status != "recommended"
    assert found["outer"].status != "recommended" or found["outer"].outer_ring_year == 1788


@pytest.mark.parametrize("seed", [17, 155])
def test_two_boards_of_one_tree_get_their_dates_together(seed):
    """The rings of "a" are laid out differently as soon as "b" is taken away, and that moves "b" alone.

    The two match each other at the right distance with 0.99. In the first repair of the engine, "b"
    was recommended for 1619 (0.99) with seed 155, while "a" had no date. "b" ends in 1722.
    """
    rng, world = np.random.default_rng(seed), World(seed=seed, sites=3)
    year = 1720 + int(rng.integers(0, 60))
    tree = world.tree(year, 80, response=0.6)
    a, b = (tree * np.exp((0.16 + 0.02 * (seed % 5)) * rng.normal(size=80)) for _ in range(2))
    c = world.tree(year + 2, 60, response=0.5)
    result, found = date(world, [Timber("a", a, "TSCA"), Timber("b", b[:-4], "TSCA"), Timber("c", c, "TSCA")])
    match = next(match for match in result.matches if (match.first, match.second) == ("a", "b"))
    assert match.offset == -4 and match.probability > 0.98 and match.one_tree < engine.SURELY_ONE_TREE
    assert found["a"].probability == pytest.approx(found["b"].probability, abs=0.02)
    assert found["a"].outer_ring_year == found["b"].outer_ring_year + 4


def test_a_weak_link_in_a_group_does_not_become_certain():
    """A group states all distances of its best arrangement as certain, also that of a weak link.

    The four counts are right, and "t3" ends 13 years after "t2". Compared directly, the wrong
    distance of -23 years has a chance of 0.86. The group states it with 0.995.
    """
    rng = np.random.default_rng(30)
    site = rng.normal(size=120)
    timbers, ends = [], {}
    for name in ("t0", "t1", "t2", "t3"):
        end, rings = 120 - int(rng.integers(0, 31)), int(rng.integers(50, 81))
        signal = 0.6 * site[end - rings : end] + 0.8 * rng.normal(size=rings)
        timbers.append(Timber(name, np.exp(0.3 * signal), "TSCA", "verified"))
        ends[name] = end
    result, _ = date(World(seed=1), timbers)
    sure = [match for match in result.matches if match.probability >= 0.99]
    assert all(match.offset == ends[match.second] - ends[match.first] for match in sure)


@pytest.mark.parametrize("seed", [31, 43])
def test_relative_dates_allow_for_errors_in_rings_that_one_timber_shows(seed):
    """A relative date ignores counting errors in the rings that only one timber has.

    "late" lacks one of its last 30 rings, and "early" does not show them. If the later timber
    comes second, the direct comparison allows for that and gives 0.96. The result states 0.997.
    """
    late, early = foreign_trees(seed, 130, (0, 130), (0, 100))
    result, _ = date(
        World(seed=1), [Timber("late", np.delete(late, 115), "TSCA"), Timber("early", early, "TSCA")]
    )
    match = result.matches[0]
    assert match.offset == -30 or match.probability < 0.99


@pytest.mark.parametrize("gapped_first", [True, False])
def test_a_gap_counts_in_every_comparison(gapped_first):
    """Lost rings of a timber are ignored when it is compared with another one."""
    rng = np.random.default_rng(100)
    site = rng.normal(size=300)

    def grow(start, stop):
        noise = np.sqrt(1 - 0.85**2) * rng.normal(size=stop - start)
        return np.exp(0.3 * (0.85 * site[start:stop] + noise))

    whole = Timber("whole", grow(5, 95), "TSCA", "verified")
    parts = np.concatenate([grow(0, 100), grow(112, 140)])
    gapped = Timber("gapped", parts, "TSCA", "verified", gaps={100: (0, 20)})
    pair = [gapped, whole] if gapped_first else [whole, gapped]
    result, _ = date(World(seed=3), pair)
    for match in result.matches:
        years = match.offset if match.first == "gapped" else -match.offset
        assert years == -45 or match.probability < 0.95


@pytest.mark.parametrize("count", [2, 6])
def test_no_year_weighs_as_much_as_all_years_together(count):
    """The weight of "no year" is taken at the edge of the search, where it is too large.

    The document gives both sides 50 %. References that say nothing leave it at that. This error
    is on the careful side.
    """
    trees = foreign_trees(1, 110, *((0, 110 - 3 * number) for number in range(count)))
    items = [
        engine._Prepared(standardize_widths(tree), {}, RING_COUNT["verified"], np.array([0]), np.array([1.0]))
        for tree in trees
    ]
    allowed = np.zeros(750, dtype=bool)
    allowed[1400 - FIRST_YEAR : 2026 - FIRST_YEAR] = True
    placements = engine._Placements(items, np.eye(1), np.zeros((1, 750)), np.ones((1, 1, 750)), allowed)
    members = placements.matching_groups()[-1]
    assert len(members) == count
    lasts, searched = [last for _, last in members], np.flatnonzero(allowed)
    shifts = np.arange(searched[0] - min(lasts), searched[-1] - max(lasts) + 1)
    dates = placements._arrangement(members, (), shifts)
    visited = {(): 1e9}  # so that only the best date is visited
    group = placements._move(members, (), visited)
    total = float(logsumexp(dates))
    no_year = np.log(np.exp(group.rest) - (np.exp(total) - np.exp(dates.max())))
    assert no_year - total == pytest.approx(0.0, abs=0.3)
