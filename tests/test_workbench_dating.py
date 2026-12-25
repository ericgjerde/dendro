"""From the measured paths of a sample to a date: the common series, the adapter and the words of a result."""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pytest

from dendro.dating.alignment import RING_COUNT
from dendro.dating.single import WOOD_GROUPS
from dendro.workbench import dating
from dendro.workbench.compare import combine
from dendro.workbench.dating import WOOD_TYPES, DatingEngine, DatingRequest, page_words, wood_name
from dendro.workbench.errors import NoReferences, WorkbenchError
from dendro.workbench.meaning import common_edge_meaning
from dendro.workbench.results import (
    confirmed_years,
    in_words,
    mark_needed,
    stored_dating,
    view_dating,
    year_text,
)
from dendro.workbench.summary import describe_combination, describe_sample

from .dating_world import PLACE, World
from .workbench_samples import path_with, pattern, positions_of, session_with
from .workbench_scan import ROOT

YEARS = (1650, 1900)
STORED = ("at", "used", "left_out", "older_rings", "newer_rings", "settings", "together", "result")


@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> DatingEngine:
    file = tmp_path_factory.mktemp("bank") / "test.npz"
    World(seed=1).bank.save(file)
    return DatingEngine(file)


@pytest.fixture(scope="module")
def tree() -> np.ndarray:
    """The rings of one timber. The last one grew in 1787."""
    return World(seed=1).tree(1787, 130)


def measured(widths: np.ndarray, seed: int) -> np.ndarray:
    """The same rings on another path, where each width differs by about 6 %."""
    return np.round(0.9 * widths * np.random.default_rng(seed).normal(1, 0.06, len(widths)), 3)


def missing_mark(widths: np.ndarray, ring: int) -> np.ndarray:
    """One mark was forgotten, so ``ring`` and the next one became one wide ring."""
    return np.concatenate([widths[: ring - 1], [widths[ring - 1] + widths[ring]], widths[ring + 1 :]])


def sample(*rows, **values) -> dict:
    """A sample of hemlock with one path for each row of widths. The paths are called A, B, C and so on."""
    paths = [
        row if isinstance(row, dict) else path_with(positions_of(row), path_id="abcdef"[index])
        for index, row in enumerate(rows)
    ]
    return session_with(*paths, **{"wood": "TSCA", **values})


def date(engine: DatingEngine, session: dict, *, without=(), years=YEARS, species="TSCA", **values) -> dict:
    """Date a sample as the server does and return its view."""
    rings = combine(session, without)
    request = DatingRequest(
        session["sample"]["name"], rings, species, values.get("ring_count") or rings.ring_count, False
    )
    result = engine.date(request, PLACE, years)
    stored = stored_dating(
        request, result, place=PLACE, years=years, by_hand="ring_count" in values, without=without
    )
    return view_dating(session, json.loads(json.dumps(stored, allow_nan=False)))


# --------------------------------------------------------------------------
# The common series of all paths


def test_all_matching_paths_give_one_series_in_the_ring_count_of_the_longest(tree):
    rings = combine(sample(measured(tree[10:125], 1), measured(tree[:100], 2), measured(tree[60:], 3)))

    assert [(item.series.key, item.role, item.offset) for item in rings.members] == [
        ("a", "reference", 0),
        ("b", "agree", -25),
        ("c", "agree", 5),
    ]
    assert (len(rings.widths), rings.older_rings, rings.newer_rings) == (130, 10, 5)
    # Path A does not reach the oldest ten rings and the newest five.
    assert rings.place(1, 5) == {"series": "b", "from_ring": 1, "to_ring": 5}
    assert rings.place(11, 30) == {"series": "a", "from_ring": 1, "to_ring": 20}
    assert rings.place(126, 130) == {"series": "c", "from_ring": 66, "to_ring": 70}
    assert rings.words(1, 5) == "Rings 1 to 5 of path B"
    assert combine(sample(measured(tree, 1))).words(1, 5) == "Rings 1 to 5"


def test_every_path_that_does_not_take_part_has_a_reason(tree):
    split = positions_of(measured(tree[-60:], 4))
    session = sample(
        measured(tree, 1),
        pattern(120, seed=5),
        measured(tree[:12], 2),
        measured(tree, 3),
        {**path_with(split, path_id="e"), "gaps": [{"start_px": split[25] + 1, "end_px": split[25] + 2, "rings": None}]},
        np.full(40, 1.0),
    )
    rings = combine(session, without=["d"])
    roles = {item.series.key: item.role for item in rings.members}
    assert [item.series.key for item in rings.used] == ["a", "e-1", "e-2"]
    assert [roles[key] for key in "abcdf"] == ["reference", "unmatched", "short", "off", "flat"]
    notes = {item["key"]: item["note"] for item in describe_combination(session, rings)["series"]}
    assert notes["b"] == "Does not fit path A, so it is not used"
    assert "fewer than 20" in notes["c"] and "same width" in notes["f"]

    # The two sides of an unknown gap share no ring, so the longer side is dated alone.
    alone = combine(session, without=["a", "b", "c", "d", "f"])
    assert [(item.series.key, item.role) for item in alone.members if item.role != "off"] == [
        ("e-1", "gap"),
        ("e-2", "reference"),
    ]


def test_a_sample_without_enough_rings_says_so():
    assert describe_sample(session_with())["combined"] is None
    few = describe_sample(sample(pattern(14)))["combined"]
    assert few["problem"] == "Dating needs at least 20 measured rings. The longest path has 14."
    # A switched-off path does not count.
    session = sample(pattern(50), pattern(12, seed=2))
    assert describe_combination(session, combine(session, ["a"]))["problem"].endswith("has 12.")
    assert "same width" in describe_sample(sample(np.full(40, 1.0)))["combined"]["problem"]
    assert describe_sample(sample(pattern(50)))["combined"]["problem"] == ""


def test_the_ring_count_is_confirmed_only_when_two_reviewed_paths_agree(tree):
    first, second = positions_of(measured(tree, 1)), positions_of(measured(tree, 2))
    other = positions_of(measured(missing_mark(tree, 60), 3))

    def count(*paths, without=()):
        return combine(session_with(*paths), without).ring_count

    unseen = path_with(second, path_id="b", reviewed=False)
    assert count(path_with(first, reviewed=False)) == "automatic"
    # An error in the last rings moves the date, so they need their own answer.
    assert count(path_with(first, last_rings_checked=False)) == "automatic"
    assert count(path_with(first)) == "reviewed"
    assert count(path_with(first), path_with(second, path_id="b")) == "verified"
    assert count(path_with(first), path_with(other, path_id="b")) == "reviewed"
    # One path that nobody checked makes the common count uncertain. Without it, the count is good again.
    assert count(path_with(first), unseen) == "automatic"
    assert count(path_with(first), unseen, without=["b"]) == "reviewed"
    # A path that does not match takes no part.
    assert count(path_with(first), path_with(positions_of(pattern(100, 9)), path_id="b", reviewed=False)) == "reviewed"


def test_two_paths_on_one_place_do_not_confirm_the_ring_count(tree):
    """A ring that did not grow on one side of the trunk is absent on both, and both give the same wrong count."""
    rows = [positions_of(measured(tree, seed)) for seed in (1, 2, 3)]
    inner = positions_of(measured(tree[:-4], 3))

    def confirmed(*others):
        paths = [path_with(marks, path_id="bcd"[index], row=row) for index, (marks, row) in enumerate(others)]
        session = session_with(path_with(rows[0], row=100), *paths)
        found = describe_combination(session, combine(session))
        # The comparison itself stays as it is.
        assert {item["role"] for item in found["series"]} == {"reference", "agree"}
        assert bool(found["ring_count_note"]) == (found["ring_count"] == "reviewed")
        return found["ring_count"], found["ring_count_note"]

    count, note = confirmed((rows[1], 180))
    assert count == "reviewed" and note.startswith("Paths A and B show the same rings, but they end only 8 mm apart. A ")
    assert confirmed((rows[1], 299))[0] == "reviewed" and confirmed((rows[1], 301))[0] == "verified"
    # Two of three paths are enough, but both must show the last ring.
    assert confirmed((rows[1], 180), (rows[2], 600))[0] == "verified"
    count, note = confirmed((rows[1], 180), (inner, 600))
    assert count == "reviewed" and "Paths A and B" in note
    count, note = confirmed((rows[1], 180), (rows[2], 60))
    assert count == "reviewed" and "Paths A, B and C" in note and "end only 12 mm apart" in note and "absent on all" in note


def test_the_distance_counts_at_the_last_ring_and_not_at_the_ends_of_the_lines(tree):
    """Both paths start at the pith. The lines go on into the bark and end far from each other."""
    marks = positions_of(measured(tree, 1)), positions_of(measured(tree, 2))
    last = max(row[-1] for row in marks)
    fork = [[[0, 100], [last, 100], [last + 1, 900]], [[0, 100], [last + 1, 101]]]
    paths = [path_with(row, path_id="ab"[index], points=fork[index]) for index, row in enumerate(marks)]
    assert combine(session_with(*paths)).ring_count == "reviewed"


# --------------------------------------------------------------------------
# The comparison of the paths


def test_comparison_names_both_places_of_a_forgotten_mark(tree):
    session = sample(measured(tree, 1), measured(missing_mark(tree, 60), 2))
    description = describe_sample(session)
    (pair,) = description["comparisons"]

    assert (pair["status"], pair["open"], pair["offset"]) == ("differ", True, 0)
    (place,) = pair["differences"]
    assert (place["longer"], place["shorter"]) == ("a", "b")
    assert place["longer_rings"][0] <= 60 <= place["longer_rings"][1]
    assert place["shorter_rings"][0] <= 60 <= place["shorter_rings"][1]
    assert pair["text"].startswith("Path A has one ring more than Path B")
    assert pair["text"] in [point["text"] for point in description["open_points"]]
    # The table for the chart compares fixed shifts, so it shows both sides of the forgotten mark.
    shifts = {row["offset"]: row["correlation"] for row in pair["shifts"]}
    assert sorted(shifts, key=shifts.get)[-2:] in ([0, -1], [-1, 0])


@pytest.mark.parametrize(
    ("edge", "is_open"),
    [
        ({"outer_edge": "bark"}, True),
        ({"outer_edge": "unknown"}, True),
        ({"outer_edge": "none"}, False),
        ({"outer_edge": "bark", "unmeasured_outer_rings": 2}, True),
        ({"outer_edge": "bark", "unmeasured_outer_rings": 3}, False),
        ({"outer_edge": "bark", "unmeasured_outer_rings": None}, False),
    ],
)
def test_an_earlier_end_is_open_until_the_outer_edge_explains_it(tree, edge, is_open):
    """A ring that is missing near the bark leaves no other trace, and it moves the date."""
    session = sample(measured(tree, 1), path_with(positions_of(measured(tree[:-3], 2)), path_id="b", edge=edge))
    (pair,) = describe_sample(session)["comparisons"]
    assert (pair["status"], pair["offset"], pair["open"]) == ("agree", -3, is_open)
    assert "Path B ends 3 rings before Path A" in pair["text"]


BEHIND = "Path {} reaches the outer edge too, but it ends {} before path {}. Check the outermost rings of both paths."


@pytest.mark.parametrize(
    ("first", "second", "headline", "note"),
    [
        # Path B shows the beginning of one more ring, so the tree still lived in the next spring.
        (("bark", 130, "yes", 0, 0), ("bark", 130, "no", 0, 0), "Cut during the growing season of 1788", BEHIND.format("A", "one ring", "B")),
        # On path B, four more rings were counted in crushed wood. The bark of path A lies on an older ring.
        (("bark", 130, "yes", 0, 0), ("none", 130, "yes", 0, 4), "Not cut before 1791", BEHIND.format("A", "4 rings", "B")),
        # The ring of 1787 is absent under the bark of path B, and the user recorded it.
        (("none", 130, "yes", 0, 0), ("bark", 129, "yes", 1, 0), "Cut between autumn 1787 and spring 1788", None),
        (("none", 130, "yes", 0, 0), ("bark", 127, "yes", 0, 0), "Not cut before 1787", BEHIND.format("B", "3 rings", "A")),
        (("none", 130, "yes", 0, 0), ("bark", 127, "no", 0, 0), "Not cut before 1787", BEHIND.format("B", "2 rings", "A")),
        (("bark", 130, "yes", 0, 0), ("none", 125, "yes", 0, 0), "Cut between autumn 1787 and spring 1788", None),
        # Nobody could count the rings outside the last mark of path B. That is a contradiction only at the last ring.
        (("bark", 130, "yes", 0, 0), ("none", 125, "yes", 0, None), "Cut between autumn 1787 and spring 1788", None),
        (("bark", 130, "yes", 0, 0), ("none", 130, "yes", 0, None), "Not cut before 1787", BEHIND.format("A", "one ring", "B")),
    ],
)
def test_the_path_that_shows_the_latest_ring_decides(tree, first, second, headline, note):
    """``rings`` of the tree are complete on a path. The last one of the tree grew in 1787."""

    def path(path_id, edge, rings, complete, absent, unmeasured):
        marks = [{"position_px": value} for value in positions_of(measured(tree[:rings], ord(path_id)))]
        if complete == "no":
            marks.append({"position_px": marks[-1]["position_px"] + 3})
        marks[-1]["absent"] = absent
        edge = {"outer_edge": edge, "last_ring_complete": complete, "unmeasured_outer_rings": unmeasured}
        return path_with(marks, path_id=path_id, edge=edge)

    session = session_with(path("a", *first), path("b", *second))
    ends = [(item.series, item.offset) for item in combine(session).used]
    meaning = common_edge_meaning(session, ends, 1787, "recommended")
    assert len(ends) == 2 and meaning["headline"] == headline
    assert [text for text in meaning["reasons"] if "reaches the outer edge" in text] == ([note] if note else [])


@pytest.mark.parametrize(
    ("first", "second", "headline", "disagree"),
    [
        ("yes", "yes", "Cut between autumn 1787 and spring 1788", False),
        # What was recorded on one path is enough, whichever comes first.
        ("yes", "unknown", "Cut between autumn 1787 and spring 1788", False),
        ("unknown", "yes", "Cut between autumn 1787 and spring 1788", False),
        ("unknown", "no", "Cut during the growing season of 1787", False),
        ("no", "unknown", "Cut during the growing season of 1787", False),
        ("yes", "no", "Cut in 1787 or in the winter after it", True),
        ("no", "yes", "Cut in 1787 or in the winter after it", True),
    ],
)
def test_two_paths_with_the_same_last_ring_must_agree_whether_it_is_complete(tree, first, second, headline, disagree):
    session = session_with(
        *(
            path_with(positions_of(measured(tree, seed)), path_id=name, edge={"outer_edge": "bark", "last_ring_complete": says})
            for seed, name, says in ((1, "a", first), (2, "b", second))
        )
    )
    ends = [(item.series, item.offset) for item in combine(session).used]
    # The common ring is the last ring of the longer series. An unfinished ring is not part of a series.
    year = 1787 - max(end for _, end in ends) - ("yes" not in (first, second) and "unknown" not in (first, second))
    meaning = common_edge_meaning(session, ends, year, "recommended")
    assert (meaning["headline"], meaning["year"], meaning["kind"]) == (headline, 1787, "cutting_date")
    complete, growing = ("A", "B") if first == "yes" else ("B", "A")
    note = f"On path {complete} the last ring is recorded as complete, and on path {growing} as not complete. Look at this ring on both paths."
    assert (note in meaning["reasons"]) == disagree
    assert not [text for text in meaning["reasons"] if "reaches the outer edge too" in text]


def test_a_path_whose_last_ring_is_clear_goes_before_one_with_unmarked_wood(tree):
    edge = {"outer_edge": "bark", "last_ring_complete": "yes"}
    rows = [positions_of(measured(tree, seed)) for seed in (1, 2)]
    open_end = path_with(rows[0], edge=edge, end=rows[0][-1] + 30)
    for paths, headline in (
        ([open_end], "Not cut before 1787"),
        ([open_end, path_with(rows[1], path_id="b", edge=edge)], "Cut between autumn 1787 and spring 1788"),
    ):
        session = session_with(*paths)
        ends = [(item.series, item.offset) for item in combine(session).used]
        assert common_edge_meaning(session, ends, 1787, "recommended")["headline"] == headline


# --------------------------------------------------------------------------
# The adapter


def test_a_second_path_makes_the_year_certain(engine, tree):
    one = date(engine, sample(measured(tree, 1)))
    both = date(engine, sample(measured(tree, 1), measured(tree, 2)))

    assert (one["result"]["status"], one["year_text"]) == ("placed", "1787 ± 2")
    assert (both["result"]["status"], both["year_text"]) == ("recommended", "1787")
    assert both["settings"]["ring_count"] == "verified" and both["result"]["probability"] > 0.99
    assert one["result"]["next_step"] == "Measure a second path. If both paths give the same count, date again."
    assert both["basis"][0] == "This result uses the average of paths A and B, 130 rings in all."
    assert "felling" not in one["result"]


def test_an_unchecked_ring_count_must_be_checked_first(engine, tree):
    unchecked = sample(path_with(positions_of(measured(tree, 1)), reviewed=False))
    view = date(engine, unchecked)
    assert view["result"]["status"] != "recommended"
    assert view["result"]["next_step"] == "Check the marks first, then date again."
    # Without the right years, or with too few rings, a check does not help.
    early = date(engine, unchecked, years=(1650, 1750))
    assert early["result"]["next_step"] == "Search again with years that include 1787."
    peg = sample(path_with(positions_of(pattern(12, seed=6)), reviewed=False), name="Peg")
    (view, _), _ = joint(engine, peg, sample(measured(tree, 1), name="Sill"))
    assert view["result"]["next_step"].startswith("Use a longer sample")

    # The page says how many errors the engine allows for.
    errors = [round(100 * (missing + extra)) for _, missing, extra in RING_COUNT["automatic"]]
    page = (ROOT / "src/dendro/workbench/static/step-date.js").read_text(encoding="utf-8")
    assert f"allows for {min(errors)} to {max(errors)} errors in 100 rings" in page


def test_ring_numbers_of_a_result_are_those_of_a_path(engine, tree):
    rows = measured(tree[10:125], 1), measured(tree[:100], 2), measured(tree[60:], 3)
    view = date(engine, sample(*rows))
    result = view["result"]

    assert result["outer_ring_year"] == 1787 and result["sample"]["rings"] == 130
    blocks = [(block["series"], block["from_ring"], block["to_ring"], *block["years"]) for block in result["local_support"]]
    assert blocks[0] == ("b", 1, 20, 1658, 1677) and blocks[1] == ("a", 11, 30, 1678, 1697)
    assert blocks[-1] == ("c", 61, 70, 1778, 1787)
    (check,) = view["checks"]
    assert (check["series"], check["from_ring"], check["to_ring"], check["years"]) == ("c", 51, 70, [1768, 1787])
    assert check["question"] == "Count rings 51 to 70 of path C again"
    assert "too many" not in check["why"]


def test_a_path_that_does_not_match_never_enters_a_result(engine, tree):
    view = date(engine, sample(measured(tree, 1), pattern(120, seed=5)))
    alone = date(engine, sample(measured(tree, 1)))
    assert view["result"] == alone["result"]
    assert view["basis"] == [
        "This result uses path A with 130 rings.",
        "Path B is left out. It does not fit path A.",
    ]
    chosen = date(engine, sample(measured(tree, 1), measured(tree, 2)), without=["b"])
    assert chosen["basis"][1] == "Path B is left out. You switched it off."
    assert chosen["result"] == alone["result"]


def test_a_forgotten_mark_is_named_and_keeps_the_years_out_of_the_files(engine, tree):
    view = date(engine, sample(measured(missing_mark(tree, 60), 1)))
    (check,) = [item for item in view["checks"] if item["kind"] == "missing"]
    assert check["from_ring"] <= 60 <= check["to_ring"]
    assert check["question"] == f"A ring may be missing near rings {check['from_ring']} to {check['to_ring']}"
    assert "Look for a ring without a mark" in check["why"]
    # The rings before that place are one year older than the count says.
    certain = {**view, "result": {**view["result"], "status": "recommended"}}
    assert confirmed_years(certain) == {}


def test_a_stretch_that_fits_badly_is_named_in_the_words_of_the_page(engine):
    """The adapter finds the ring numbers in the sentence of the engine, so both must stay in step."""
    widths = World(seed=1).tree(1850, 230) / 2
    block = np.log(widths[100:120])
    widths[100:120] = np.exp(block.mean() - 1.5 * (block - block.mean()))  # Wide rings become narrow ones.
    view = date(engine, sample(widths[10:], widths[:-10]))

    assert view["result"]["outer_ring_year"] == 1850
    assert "Rings 91 to 110 of path A fit badly at this date. Check their marks." in view["result"]["warnings"]


def test_a_gap_at_the_bark_names_the_last_ring_with_a_width(engine):
    """The last three rings of path A lie in a crack. Path B starts earlier and does not reach them."""
    widths = World(seed=1).tree(1787, 140)
    marks = positions_of(widths[10:])
    cracked = path_with(
        [*marks, marks[-1] + 30], gaps=[{"start_px": marks[-1] + 5, "end_px": marks[-1] + 25, "rings": 3}]
    )
    view = date(engine, sample(cracked, measured(widths[:125], 1)))
    assert view["result"]["outer_ring_year"] == 1790
    assert (
        "Ring 130 of path A is the last one with a width. It grew in 1787. "
        "No reference can check the count of the rings after it."
    ) in view["result"]["warnings"]
    assert not [text for text in view["result"]["warnings"] if "boundaries" in text]


def test_a_better_year_outside_the_search_comes_with_wider_years(engine, tree):
    view = date(engine, sample(measured(tree, 1)), years=(1650, 1750))
    assert (view["result"]["status"], view["year_text"], view["checks"]) == ("undated", "No date", [])
    assert view["outside"]["year"] == 1787
    assert (view["outside"]["year_from"], view["outside"]["year_to"]) == (1650, 1820)
    again = date(engine, sample(measured(tree, 1)), years=(1650, 1820))
    assert again["result"]["outer_ring_year"] == 1787 and again["outside"] is None


def test_wood_of_unknown_species_gets_a_ranking_and_a_known_species_does_not(engine, tree):
    session = sample(measured(tree, 1), measured(tree, 2))
    assert date(engine, session, species="TSCA")["likely_wood"] == []
    ranking = date(engine, session, species="conifer")["likely_wood"]
    assert {item["name"] for item in ranking} <= {"Eastern hemlock", "Eastern white pine"}
    assert [item["probability"] for item in ranking] == sorted((i["probability"] for i in ranking), reverse=True)


def test_every_wood_group_of_the_engine_has_its_words():
    assert set(WOOD_TYPES) == set(WOOD_GROUPS)


def test_wood_choices_follow_the_references(engine):
    groups = {group["title"]: group["choices"] for group in engine.describe()["wood"]}
    known = {item["value"]: item["count"] for item in groups["The species is known"]}
    types = {item["value"]: item["count"] for item in groups["Only the type of wood is known"]}
    sites = Counter(site.species for site in engine.model.bank.sites)
    assert known == sites
    # No reference is maple, birch or beech.
    assert types == {"conifer": sites["TSCA"] + sites["PIST"], "ring-porous": sites["QUAL"]}
    assert engine.check_wood("conifer") == "conifer" and engine.check_wood("") is None
    with pytest.raises(WorkbenchError, match="no references for this kind of wood"):
        engine.check_wood("diffuse-porous")
    with pytest.raises(WorkbenchError, match="[Uu]nknown species"):
        engine.check_wood("plastic")
    assert (wood_name(None), wood_name("TSCA")) == ("Not known", "Eastern hemlock")


def test_a_program_without_references_says_what_to_do(monkeypatch, tree):
    monkeypatch.setattr(dating, "DEFAULT_BANK", "missing.npz")
    engine = DatingEngine()
    described = engine.describe()
    assert described["count"] == 0 and "Start the workbench with --bank" in described["problem"]
    # The kind of wood can be recorded all the same.
    assert {"value": "TSCA", "name": "Eastern hemlock", "count": None} in described["wood"][0]["choices"]
    with pytest.raises(NoReferences, match="without reference trees"):
        date(engine, sample(measured(tree, 1)))


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04 cut off", b"year,width\n1787,0.5\n", None])
def test_a_file_that_is_no_reference_bank_is_named(tmp_path, content):
    file = tmp_path / "other.npz"
    if content is None:
        np.savez(file, widths=np.arange(3))
    else:
        file.write_bytes(content)
    with pytest.raises(NoReferences, match=r"other\.npz is not a readable reference bank"):
        _ = DatingEngine(file).model


def test_the_engine_speaks_the_words_of_the_pages():
    advice = "Measure a second radius. If both radii give the same count, date again with a verified ring count."
    assert page_words(advice) == "Measure a second path. If both paths give the same count, date again."
    assert page_words(advice, several=True) == "Measure another path. If all paths give the same count, date again."
    assert page_words("The year 1787 is over 99.9 % certain.") == "The year 1787 is over 99.9% certain."
    assert page_words(None) is None
    assert (dating.percent(None), dating.percent(0.99996)) == ("not known", "over 99.9%")


# --------------------------------------------------------------------------
# A stored result and the present state of the sample


def test_a_result_says_when_the_sample_has_changed_or_offers_more(engine, tree):
    session = sample(measured(tree, 1))
    rings = combine(session)
    request = DatingRequest("Beam", rings, "TSCA", rings.ring_count, False)
    stored = stored_dating(request, engine.date(request, PLACE, YEARS), place=PLACE, years=YEARS, by_hand=False)

    now = view_dating(session, stored)
    assert (now["stale"], now["news"]) == (False, "")
    two = sample(measured(tree, 1), measured(tree, 2))
    assert view_dating(two, stored)["news"] == "Path B is not part of this result yet."
    # A mark that moved makes the result old, and an old result gives no years.
    marks = positions_of(measured(tree, 1))
    marks[40] += 2
    moved = view_dating(session_with(path_with(marks)), stored)
    assert (moved["stale"], moved["news"], confirmed_years(moved)) == (True, "", {})
    # The path was deleted: its name stays readable.
    gone = view_dating(session_with(), stored)
    assert gone["stale"] and gone["basis"] == ["This result uses path A with 130 rings."] and gone["meaning"] is None


def test_an_old_result_never_gives_the_year_of_a_deleted_path_to_another_one(engine, tree):
    edge = {"outer_edge": "bark", "last_ring_complete": "yes"}
    first = path_with(positions_of(measured(tree, 1)), edge=edge)
    second = path_with(positions_of(measured(tree[:-4], 2)), path_id="b", edge=edge)
    dated = date(engine, session_with(first, second), ring_count="verified")
    assert (dated["year_text"], dated["meaning"]["path"]) == ("1787", "a")

    stored = {key: dated[key] for key in STORED}
    left = view_dating(session_with(second), stored)
    assert left["stale"] and left["meaning"]["path"] == "b"
    assert left["meaning"]["headline"] == "Cut between autumn 1783 and spring 1784"


def test_reviewed_marks_and_a_second_path_make_the_ring_count_more_certain(engine, tree):
    unchecked = session_with(path_with(positions_of(measured(tree, 1)), reviewed=False))
    view = date(engine, unchecked)
    stored = {key: view[key] for key in STORED}
    assert view["settings"]["ring_count"] == "automatic"
    assert view_dating(sample(measured(tree, 1)), stored)["news"].startswith("The ring count is more certain now")
    # The user's own word about the count is not overruled.
    by_hand = {**stored, "settings": {**stored["settings"], "by_hand": True}}
    assert view_dating(sample(measured(tree, 1)), by_hand)["news"] == ""


def test_a_ring_count_that_is_in_doubt_again_takes_the_years_away(engine, tree):
    rows = measured(tree, 1), measured(tree, 2)
    dated = date(engine, sample(*rows))
    assert (dated["label"], confirmed_years(dated)) == ("Dated", {"a": 1787, "b": 1787})
    stored = {key: dated[key] for key in STORED}

    # The user takes back the review of one path. No ring changes, so the result does not become old.
    marks = [positions_of(row) for row in rows]
    unsure = view_dating(session_with(path_with(marks[0]), path_with(marks[1], path_id="b", reviewed=False)), stored)
    assert not unsure["stale"] and unsure["news"].startswith("The ring count is less certain now")
    assert confirmed_years(unsure) == {}
    # A new path shows one ring less.
    more = view_dating(sample(*rows, measured(missing_mark(tree, 60), 3)), stored)
    assert more["news"] == "Path C is not part of this result yet." and confirmed_years(more) == {}
    # A new path that agrees changes nothing.
    more = view_dating(sample(*rows, measured(tree, 3)), stored)
    assert more["news"] == "Path C is not part of this result yet." and confirmed_years(more) == confirmed_years(dated)
    # The user's own word holds until a ring changes.
    by_hand = {**stored, "settings": {**stored["settings"], "by_hand": True}}
    assert confirmed_years(view_dating(sample(rows[0], path_with(marks[1], path_id="b", reviewed=False)), by_hand))


def test_a_result_for_another_kind_of_wood_says_so(engine, tree):
    dated = date(engine, sample(measured(tree, 1), measured(tree, 2), wood="TSCA"))
    stored = {key: dated[key] for key in STORED}
    assert dated["news"] == ""
    changed = view_dating(sample(measured(tree, 1), measured(tree, 2), wood="PCRU"), stored)
    assert changed["news"] == "The kind of wood has changed since this result was calculated."


def test_only_paths_with_a_certain_count_get_years(engine, tree):
    paths = measured(tree, 1), measured(tree[:-3], 2), measured(missing_mark(tree, 60), 3), pattern(90, seed=5)
    view = date(engine, sample(*paths))
    assert [item["role"] for item in view["used"]] == ["reference", "agree", "differ"]
    certain = {**view, "result": {**view["result"], "status": "recommended", "rings_to_check": []}}
    # Path C fits, but it lacks one ring, so its rings have no certain years.
    assert confirmed_years(certain) == {"a": 1787, "b": 1784}
    assert confirmed_years({**certain, "stale": True}) == {} == confirmed_years(None)
    for status in ("placed", "candidate"):
        assert confirmed_years({**certain, "result": {**certain["result"], "status": status}}) == {}


@pytest.mark.parametrize(
    ("status", "year", "text"),
    [("recommended", 1787, "1787"), ("placed", 1787, "1787 ± 2"), ("candidate", 1787, "1787?"), ("undated", None, "No date")],
)
def test_the_year_shows_how_certain_it_is(status, year, text):
    assert year_text({"status": status, "outer_ring_year": year}) == text


# --------------------------------------------------------------------------
# All timbers of a building


def joint(engine: DatingEngine, *sessions: dict) -> tuple[list[dict], dict]:
    """Date samples together as the server does. Returns one view for each sample and the whole answer."""
    requests = []
    for session in sessions:
        rings = combine(session)
        requests.append(DatingRequest(session["sample"]["name"], rings, "TSCA", rings.ring_count, False))
    found = engine.date_together(requests, PLACE, YEARS)
    views = []
    for session, request, result in zip(sessions, requests, found["timbers"], strict=True):
        matches = [m for m in found["matches"] if request.name in (m["first"], m["second"])]
        together = {"timbers": len(requests), "matches": matches, "warnings": found["warnings"]}
        stored = stored_dating(request, result, place=PLACE, years=YEARS, by_hand=False, together=together)
        views.append(view_dating(session, json.loads(json.dumps(stored, allow_nan=False))))
    return views, found


def test_timbers_of_one_building_support_each_other(engine):
    world = World(seed=1)
    sill, post, rafter = world.tree(1787, 130), world.tree(1785, 70), world.tree(1787, 55)
    views, found = joint(
        engine,
        sample(measured(sill, 1), measured(sill, 2), name="Sill"),
        sample(post, name="Post"),
        sample(rafter, name="Rafter"),
        sample(pattern(90, seed=5), name="Stray"),
        sample(pattern(12, seed=6), name="Peg"),
    )
    sill, post, rafter, stray, peg = views
    assert [view["result"]["outer_ring_year"] for view in views] == [1787, 1785, 1787, None, None]
    assert found["warnings"] == []

    # The rafter has too few rings to be dated alone.
    assert rafter["result"]["status"] == "candidate" and rafter["result"]["alone"]["probability"] < 0.5
    assert rafter["company"]["sentences"] == [
        "Dated together with 4 other timbers of the building.",
        "Sill and Post support this date.",
        "Alone, this sample has no date.",
    ]
    assert post["company"]["sentences"][1:] == [
        "Sill supports this date.",
        f"Alone, this sample gives 1785 with a probability of {dating.percent(post['result']['alone']['probability'])}.",
    ]
    # Relative dates hold without any calendar year.
    texts = [match["text"] for match in sill["company"]["matches"]]
    assert any(re.match("Sill (probably )?ends 2 years after Post", text) for text in texts)

    # Neither the stray nor a peg with 12 rings stops the others or enters a match.
    assert (stray["label"], peg["label"]) == ("No date", "No date")
    assert not [m for m in found["matches"] if {"Stray", "Peg"} & {m["first"], m["second"]}]
    assert "20 measured rings" in peg["result"]["warnings"][0]
    assert len(stray["company"]["sentences"]) == 2


def test_many_supporting_timbers_are_counted_and_not_named(engine, tree):
    session = sample(measured(tree, 1), name="Sill")
    rings = combine(session)
    request = DatingRequest("Sill", rings, "TSCA", rings.ring_count, False)
    result = engine.date(request, PLACE, YEARS)

    def sentences(supporters: int) -> list[str]:
        result["supported_by"] = [f"Post {number}" for number in range(1, supporters + 1)]
        together = {"timbers": 9, "matches": [], "warnings": []}
        stored = stored_dating(request, result, place=PLACE, years=YEARS, by_hand=False, together=together)
        return view_dating(session, stored)["company"]["sentences"]

    assert sentences(5)[1] == "Post 1, Post 2, Post 3, Post 4 and Post 5 support this date."
    assert sentences(6)[1] == "6 of them support this date."


def test_timbers_of_one_tree_are_named(engine, tree):
    """They count as one witness, so every timber that they support must say it."""
    views, found = joint(
        engine,
        sample(measured(tree, 1), name="Sill"),
        sample(measured(tree, 2), name="Plate"),
        sample(World(seed=1).tree(1785, 70), name="Post"),
        sample(pattern(90, seed=5), name="Stray"),
    )
    (warning,) = found["warnings"]
    assert warning == "Sill and Plate probably come from one tree. They count as one witness."
    assert [view["company"]["warnings"] for view in views] == [[warning], [warning], [warning], []]
    # Nothing is wrong here. The page knows the end of this sentence and leaves out the warning sign.
    page = (ROOT / "src" / "dendro" / "workbench" / "static" / "step-date.js").read_text(encoding="utf-8")
    assert f'const FACT = "{warning.split(". ")[1]}";' in page


@pytest.mark.parametrize(
    ("offset", "status", "text", "chance"),
    [
        (0, "recommended", "Sill and Post end in the same year.", 0.95),
        (2, "recommended", "Post ends 2 years after Sill.", 0.95),
        (-1, "recommended", "Sill ends one year after Post.", 0.95),
        (-12, "placed", "Sill ends 12 years after Post, give or take two years.", 0.99),
        (0, "placed", "Sill and Post end in the same year, give or take two years.", 0.99),
        (-2, "candidate", "Sill probably ends 2 years after Post.", 0.95),
        (0, "candidate", "Sill and Post probably end in the same year.", 0.95),
    ],
)
def test_relative_dates_in_words(offset, status, text, chance):
    match = {"first": "Sill", "second": "Post", "offset": offset, "status": status}
    found = in_words({**match, "probability": 0.95, "placement_probability": 0.99})
    assert (found["text"], found["text_probability"]) == (text, chance)


def test_the_table_of_matches_marks_the_fewest_that_connect_all_timbers():
    """The engine names the most certain matches first."""
    pairs = [{"first": first, "second": second} for first, second in ("BC", "AC", "AB", "DE")]
    assert [match["needed"] for match in mark_needed(pairs)] == [True, True, False, True]
