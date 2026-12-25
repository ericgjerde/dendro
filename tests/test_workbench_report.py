"""The charts and the printed report."""

from __future__ import annotations

import re
from collections.abc import Mapping
from html.parser import HTMLParser
from xml.etree import ElementTree

import numpy as np
import pytest

from dendro.workbench import charts
from dendro.workbench.compare import combine
from dendro.workbench.dating import DatingEngine, DatingRequest
from dendro.workbench.report import build_report
from dendro.workbench.results import stored_dating
from dendro.workbench.summary import describe_sample

from .dating_world import PLACE, World
from .workbench_samples import path_with, pattern, positions_of, session_with
from .workbench_scan import ROOT

YEARS = (1650, 1900)
BARK = {"outer_edge": "bark", "last_ring_complete": "yes"}


@pytest.fixture(scope="module")
def world() -> World:
    return World(seed=1)


@pytest.fixture(scope="module")
def engine(world, tmp_path_factory) -> DatingEngine:
    file = tmp_path_factory.mktemp("bank") / "test.npz"
    world.bank.save(file)
    return DatingEngine(file)


@pytest.fixture(scope="module")
def sill(world) -> dict:
    """A sill with two paths. Its last ring grew in 1787."""
    widths = world.tree(1787, 130)
    noise = np.random.default_rng(2).normal(1, 0.06, len(widths))
    return session_with(
        path_with(positions_of(0.9 * widths), edge=BARK), path_with(positions_of(0.9 * widths * noise), path_id="b", edge=BARK)
    )


def request_for(session: Mapping, name: str = "Beam", species: str = "TSCA") -> DatingRequest:
    rings = combine(session)
    return DatingRequest(name, rings, species, rings.ring_count, True)


@pytest.fixture(scope="module")
def dated(engine, sill) -> dict:
    request = request_for(sill)
    return stored_dating(request, engine.date(request, PLACE, YEARS), place=PLACE, years=YEARS, by_hand=False)


def with_result(stored: dict, **values) -> dict:
    return {**stored, "result": {**stored["result"], **values}}


def report_for(session: dict, stored: dict | None, *, name: str = "Beam") -> str:
    session = {**session, "sample": {**session["sample"], "name": name}}
    return build_report(
        project={"name": "House & barn", "place": {"name": "Walpole"}, "years": {}},
        session=session,
        scan={**session["scan"], "file_name": "beam.tif"},
        description=describe_sample(session, stored),
        preview=np.full((50, 100, 3), 180, dtype=np.uint8),
    )


class _Page(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.words: list[str] = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.words.append(data)

    @property
    def text(self) -> str:
        return " ".join(self.words)


# --------------------------------------------------------------------------
# Charts


def test_charts_are_valid_svg_and_differ_by_more_than_color(dated):
    lines = [
        charts.Line("Path A <1>", "s1", [(1, 0.5, "a"), (2, None, "gap"), (3, 0.0, "absent"), (4, 1.2, "b")]),
        charts.Line("Path B", "s2", [(1, 0.4, "c"), (2, 0.7, "d")]),
    ]
    curve = dated["result"]["curve"]
    support = [{"years": [1700, 1719], "support": -1.5}, {"years": [1720, 1739], "support": 3.0}]
    pictures = [
        charts.line_chart(lines, width=600, height=200, x_name="Ring", log=True),
        charts.line_chart(lines[:1], width=600, height=200, x_name="Ring"),
        charts.probability_chart([[1786, 0.1], [1787, 0.85]], width=600, height=200, year_range=[1786, 1787], best=1787),
        charts.offset_chart(
            [{"offset": 0, "correlation": 0.8, "t": 9.0, "overlap": 40}], width=300, height=200, chosen=0
        ),
        charts.curve_chart(curve, support, width=720),
    ]
    for picture in pictures:
        ElementTree.fromstring(picture)
    assert "Path A &lt;1&gt;" in pictures[0] and 'class="line s2"' in pictures[0]
    # A stretch against the date has stripes and a name. A stretch for the date has neither.
    assert pictures[4].count('class="weak"') == 1 and pictures[4].count(">weak</text>") == 1
    css = (ROOT / "src/dendro/workbench/static/charts.css").read_text()
    assert "stroke-dasharray" in css and "url(#weak)" in css


def test_the_curve_shows_every_year_once_and_breaks_at_a_ring_without_a_width():
    years = [year for year in range(1700, 1800) if year != 1770]  # A ring without a mark in 1770.
    sample = [None if year == 1720 else (-1) ** year * 1.0 for year in years]
    curve = {"years": years, "sample": sample, "expected": [0.5] * len(years)}
    picture = charts.curve_chart(curve, [], width=400)

    tips = [int(tip) for tip in re.findall(r'data-tip="(\d+)', picture)]
    assert tips == years
    assert "1720\nThis sample: no width" in picture and "1721\nThis sample: narrow" in picture
    # Two rows of 50 years. The sample breaks in 1720 and in 1770, the references only in 1770.
    rows = re.findall(r'polyline class="line (s\d)"', picture)
    assert (rows.count("s1"), rows.count("s2")) == (4, 3)


def test_charts_with_no_data_are_empty():
    assert charts.line_chart([], width=600, height=200, x_name="Ring") == ""
    assert charts.probability_chart([], width=600, height=200, year_range=None, best=None) == ""
    assert charts.curve_chart(None, [], width=600) == ""
    assert charts.offset_chart([], width=600, height=200, chosen=0) == ""


# --------------------------------------------------------------------------
# Report


def test_report_stands_alone_and_shows_everything(sill, dated):
    evidence = dated["result"]["evidence"]
    stored = with_result(
        dated,
        status="placed",
        probability=0.81,
        placement_probability=0.996,
        year_range=[1786, 1788],
        next_step="Check rings 20 to 30.",
        alternatives=[{"year": 1788, "probability": 0.12}],
        rings_to_check=[
            {"series": "a", "from_ring": 20, "to_ring": 30, "kind": "missing", "count": 1, "probability": 0.12, "years": [1677, 1687]},
            {"series": "b", "from_ring": 5, "to_ring": 9, "kind": "extra", "count": 2, "probability": 0.4, "years": [1662, 1666]},
            {"series": "a", "from_ring": 111, "to_ring": 130, "kind": "count", "count": 1, "probability": 0.19, "years": [1768, 1787]},
        ],
        warnings=["The place is not known."],
        evidence=[{**evidence[0], "name": "<b>Guilford</b> Meeting House", "confirmed": False}, *evidence[1:]],
        likely_species=[{"species": "TSCA", "probability": 0.8}, {"species": "PIST", "probability": 0.01}],
    )
    text = report_for(sill, stored)
    page = _Page(text)

    tags = [tag for tag, _ in page.tags]
    assert "script" not in tags and "link" not in tags and "img" not in tags
    addresses = [value for _, attrs in page.tags for key, value in attrs.items() if key in ("href", "src")]
    assert addresses and all(address.startswith("data:image/jpeg;base64,") for address in addresses)
    assert "url(" not in text.replace("url(#weak)", "")
    for part in (
        "1787",
        "Dated to within two years",
        "Cut within two years of 1787",
        "Check rings 20 to 30.",
        "The last dated ring grew in 1787 81%",
        "It grew from 1785 to 1789 99.6%",
        "1786 to 1788",
        "A ring may be missing near rings 20 to 30 of path A",
        "About 2 marks may be too many near rings 5 to 9 of path B",
        "Count rings 111 to 130 of path A again",
        "Guilford",
        "No other site confirms the dates of this reference",
        "Eastern hemlock (80%)",
        "not an identification of the wood",
        "1788 (12%)",
        "1650 to 1900",
        "43, -72.4",
        "Confirmed on two paths",
        "The place is not known.",
        "254 DPI",
        "Bark edge present",
        "average of paths A and B, 130 rings in all",
        dated["result"]["engine"],
        dated["result"]["reference_bank"]["fingerprint"],
        "Paths compared",
        "a" * 64,
    ):
        assert part in page.text, part
    assert "Eastern white pine (1" not in page.text


def test_report_escapes_every_text(sill, dated):
    evidence = [{**dated["result"]["evidence"][0], "name": "<b>Guilford</b>"}]
    text = report_for(sill, with_result(dated, evidence=evidence), name='<img src=x onerror="alert(1)">')
    assert "<img" not in text and "<b>Guilford" not in text
    assert "&lt;img" in text and "House &amp; barn" in text


def test_report_gives_years_to_both_radii_and_keeps_labels_apart(sill, dated):
    assert dated["result"]["status"] == "recommended"
    text = report_for(sill, dated)
    assert text.count("<tr><td>1780</td>") == 2
    # Both paths start at the left edge, 50 pixels apart.
    places = {name: float(y) for y, name in re.findall(r'<text x="0" y="([\d.]+)"[^>]*>([AB]) pith side', text)}
    assert abs(places["A"] - places["B"]) > 2000 / 46


def test_report_lists_ring_numbers_until_the_date_is_confirmed(sill, dated):
    text = report_for(sill, with_result(dated, status="placed"))
    assert "<tr><td>1780</td>" not in text and text.count("<tr><td>121</td>") == 2


def test_report_shows_distances_only_when_one_is_known(sill, dated):
    assert "<th class=number>Distance</th>" in report_for(sill, dated)
    evidence = [{**item, "distance_km": None} for item in dated["result"]["evidence"]]
    unknown = report_for(sill, with_result(dated, evidence=evidence))
    assert "Distance" not in unknown and "Test site" in unknown


def test_report_of_an_undated_sample_makes_no_claim(engine, sill):
    text = report_for(sill, None)
    assert "has not been dated yet" in text
    assert "The date will be a cutting date" in text
    assert not re.search(r"Cut (in|between|during)", text)

    # A search in the wrong years finds nothing. The report names the better year only as a hint.
    request = request_for(sill)
    wrong = stored_dating(request, engine.date(request, PLACE, (1650, 1700)), place=PLACE, years=(1650, 1700), by_hand=False)
    page = _Page(report_for(sill, wrong))
    assert "No date" in page.text and "Reference site" not in page.text
    assert "The best year there is 1787." in page.text
    assert not re.search(r"Cut (in|between|during|within)", page.text)


def test_report_shows_the_other_timbers_of_the_building(engine, world, sill):
    post = session_with(path_with(positions_of(world.tree(1785, 90))), name="Post")
    stray = session_with(path_with(positions_of(pattern(90, seed=5))), name="Stray")
    requests = [request_for(sill, "Beam"), request_for(post, "Post"), request_for(stray, "Stray")]
    found = engine.date_together(requests, PLACE, YEARS)
    result = found["timbers"][0]
    matches = [m for m in found["matches"] if "Beam" in (m["first"], m["second"])]
    together = {"timbers": 3, "matches": matches, "warnings": ["Beam & Post may come from one tree."]}
    stored = stored_dating(requests[0], result, place=PLACE, years=YEARS, by_hand=False, together=together)

    text = _Page(report_for(sill, stored)).text
    assert "Dated together with 2 other timbers of the building. Post supports this date." in text
    assert "Other timbers of the building" in text and "ends 2 years after Post." in text
    assert "Beam & Post may come from one tree." in text
    assert "Stray" not in text


def test_report_names_the_errors_that_the_detector_expects(sill):
    found = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10.0, "found": 128}
    for expected, words in ((3.7, ", about 4 wrong or missed marks expected before the check"), (None, "")):
        path = {**sill["paths"][0], "detection": {**found, "expected_errors": expected}}
        page = report_for({**sill, "paths": [path]}, None)
        assert f"widths from 0.1 to 10 mm, 128 marks found{words}</td>" in page


@pytest.mark.parametrize(
    ("marks", "gaps", "note"),
    [
        ([10, 20, 30, 36], [], "The last ring is not complete. It measures 0.60 mm and is not listed."),
        (
            [10, 20, 30, 60],
            [{"start_px": 35, "end_px": 50, "rings": 1}],
            "The last ring is not complete. It has no width and is not listed.",
        ),
        (
            [10, 20, {"position_px": 30, "absent": 1}, 36],
            [],
            "The last ring is not complete. It measures 0.60 mm and is not listed. "
            "One absent ring at the outer end is not listed.",
        ),
    ],
)
def test_the_list_of_widths_names_the_rings_that_it_leaves_out(marks, gaps, note):
    edge = {"outer_edge": "bark", "last_ring_complete": "no"}
    page = report_for(session_with(path_with(marks, gaps=gaps, edge=edge)), None)
    assert f"</table><p>{note}</p>" in page
