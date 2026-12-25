"""The parts of the workbench below the pages: series, meaning, files, scan pixels and jobs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dendro.imaging.session import validate_session
from dendro.reference.measurements import load_measurement_values
from dendro.reference.tucson_parser import parse_rwl_file
from dendro.workbench import scans
from dendro.workbench.compare import combine
from dendro.workbench.errors import NotFound, ScanUnavailable, WorkbenchError
from dendro.workbench.exports import combined_csv, series_code, widths_csv, widths_tucson
from dendro.workbench.jobs import Jobs
from dendro.workbench.meaning import outer_ring_meaning
from dendro.workbench.scans import DETECTION, OpenScan, ScanCache, find_rings
from dendro.workbench.series import sample_series, sapwood_rings
from dendro.workbench.summary import coarse_scan, describe_sample, scale_disagreement

from .workbench_samples import path_with, pattern, positions_of, session_with
from .workbench_scan import make_scan, write_scan

# --------------------------------------------------------------------------
# Series


def test_unknown_gap_splits_a_path_and_never_becomes_a_wide_ring():
    path = path_with(
        [10, 20, 30, 60, 70, 80],
        gaps=[{"start_px": 35, "end_px": 50, "rings": None}],
    )
    inner, outer = sample_series(session_with(path))

    assert [(item.key, item.name, item.part, item.is_outermost) for item in (inner, outer)] == [
        ("a-1", "A, part 1 of 2", 1, False),
        ("a-2", "A, part 2 of 2", 2, True),
    ]
    np.testing.assert_allclose(inner.widths_mm, [1, 1])
    np.testing.assert_allclose(outer.widths_mm, [1, 1])
    assert inner.rings_outside == 2


def test_known_gap_keeps_the_ring_count_and_an_absent_ring_has_no_width():
    path = path_with(
        [10, 20, {"position_px": 30, "absent": 1}, 60, 70],
        gaps=[{"start_px": 35, "end_px": 50, "rings": 2}],
    )
    (series,) = sample_series(session_with(path))

    np.testing.assert_allclose(series.widths_mm, [1, 1, 0, np.nan, np.nan, 1])
    assert series.key == "a"


def test_an_unfinished_last_ring_is_kept_out_of_the_dated_series():
    path = path_with([10, 20, 30, 36], edge={"outer_edge": "bark", "last_ring_complete": "no"}, sapwood_px=20)
    (series,) = sample_series(session_with(path))

    assert len(series.rings) == 2
    assert series.unfinished_ring.width_mm == pytest.approx(0.6)
    assert sapwood_rings(path, series) == 2


@pytest.mark.parametrize(
    ("before", "at_the_end", "complete", "headline"),
    [
        # Rings of 1785, 1786 and 1787 follow the last dated ring, or some of them.
        (1, 0, "no", "Cut during the growing season of 1786"),
        (2, 0, "no", "Cut during the growing season of 1787"),
        (0, 1, "yes", "Cut between autumn 1785 and spring 1786"),
        (0, 2, "unknown", "Cut in 1786 or in the winter after it"),
        (1, 0, "yes", "Cut between autumn 1784 and spring 1785"),  # The last ring is a dated one.
    ],
)
def test_an_absent_ring_at_the_outer_end_counts_for_the_year(before, at_the_end, complete, headline):
    """No wood is left of such a ring. It cannot be the last dated one, as in the engine, but its year passed."""
    marks = [10, 20, 30, {"position_px": 40, "absent": before}, {"position_px": 46, "absent": at_the_end}]
    edge = {"outer_edge": "bark", "last_ring_complete": complete}
    session = session_with(path_with(marks, edge=edge, sapwood_px=20))
    (path,), (series,) = session["paths"], sample_series(session)

    assert series.rings[-1].kind == "measured"
    assert outer_ring_meaning(path, series, 1784, "recommended")["headline"] == headline
    assert sapwood_rings(path, series) == 3 + before + at_the_end


def test_widths_need_a_scale():
    assert sample_series(session_with(path_with([10, 20, 30]), dpi=None)) == []


# --------------------------------------------------------------------------
# Meaning of the outer ring


def meaning(edge: dict, year: int | None = 1787, status: str = "recommended", **values) -> dict:
    session = session_with(path_with([10, 20, 30, 40], edge=edge, **values))
    return outer_ring_meaning(session["paths"][0], sample_series(session)[-1], year, status)


@pytest.mark.parametrize(
    ("edge", "kind", "headline"),
    [
        ({"outer_edge": "bark", "last_ring_complete": "yes"}, "cutting_date", "Cut between autumn 1787 and spring 1788"),
        ({"outer_edge": "bark", "last_ring_complete": "unknown"}, "cutting_date", "Cut in 1787 or in the winter after it"),
        ({"outer_edge": "waney", "last_ring_complete": "yes"}, "not_before", "Not cut before 1787"),
        ({"outer_edge": "none"}, "not_before", "Not cut before 1787"),
        ({}, "not_before", "Not cut before 1787"),
        ({"outer_edge": "none", "unmeasured_outer_rings": 4}, "not_before", "Not cut before 1791"),
        ({"outer_edge": "bark", "unmeasured_outer_rings": None}, "not_before", "Not cut before 1787"),
    ],
)
def test_only_a_confirmed_bark_edge_gives_a_cutting_date(edge, kind, headline):
    result = meaning(edge)
    assert (result["kind"], result["headline"]) == (kind, headline)


@pytest.mark.parametrize(
    ("marks", "rings", "counted", "headline"),
    [
        # Nobody knows how many rings lie between the last measured ring and the bark.
        ([10, 20, 30, 40], None, 0, "Not cut before 1787"),
        ([10, 20, 30, 40, 90], None, 0, "Not cut before 1787"),
        ([10, 20, 30, 40], 3, None, "Not cut before 1787"),
        ([10, 20, 30, 40], 3, 0, "Cut between autumn 1790 and spring 1791"),
        # The user can count the rings of the gap a second time, for the outer edge.
        ([10, 20, 30, 40], 3, 3, "Cut between autumn 1790 and spring 1791"),
        ([10, 20, 30, 40], 3, 5, "Cut between autumn 1792 and spring 1793"),
        # With a mark on both sides, the rings of the gap are part of the dated series.
        ([10, 20, 30, 40, 90], 3, 0, "Cut between autumn 1787 and spring 1788"),
    ],
)
def test_a_gap_under_the_bark_holds_rings_that_count(marks, rings, counted, headline):
    """Crushed or eaten sapwood is common in old timber. Its rings grew after the last measured one."""
    edge = {"outer_edge": "bark", "last_ring_complete": "yes", "unmeasured_outer_rings": counted}
    session = session_with(path_with(marks, edge=edge, gaps=[{"start_px": 45, "end_px": 85, "rings": rings}]))
    (series,) = sample_series(session)
    assert outer_ring_meaning(session["paths"][0], series, 1787, "recommended")["headline"] == headline


def test_an_unfinished_ring_under_the_bark_moves_the_cutting_year():
    result = meaning({"outer_edge": "bark", "last_ring_complete": "no"})
    # Two complete rings are dated to 1787, so the unfinished ring grew in 1788.
    assert result["headline"] == "Cut during the growing season of 1788"
    assert result["year"] == 1788


@pytest.mark.parametrize(
    ("edge", "status", "headline", "words"),
    [
        ("bark", "placed", "Cut within two years of 1787", "certain to within two years"),
        ("none", "placed", "Not cut before about 1787", "certain to within two years"),
        ("bark", "candidate", "Possible date: cut between autumn 1787 and spring 1788", "not confirmed"),
        ("none", "candidate", "Possible date: not cut before 1787", "not confirmed"),
    ],
)
def test_meaning_stays_conditional_until_the_year_is_recommended(edge, status, headline, words):
    result = meaning({"outer_edge": edge, "last_ring_complete": "yes"}, status=status)
    assert result["headline"] == headline and words in result["text"]


@pytest.mark.parametrize(
    ("complete", "words"),
    [
        ("yes", "after this ring grew and before growth began in the next year"),
        ("no", "while this ring was growing"),
        ("unknown", "in the year of this ring or in the winter after it"),
    ],
)
def test_an_undated_sample_has_no_year(complete, words):
    result = meaning({"outer_edge": "bark", "last_ring_complete": complete}, year=None, status="undated")
    assert result["year"] is None and words in result["text"]


@pytest.mark.parametrize(
    ("edge", "end", "kind"),
    [
        ("bark", 40, "cutting_date"),
        ("bark", 42.9, "cutting_date"),  # The user did not hit the last mark exactly with the end of the path.
        ("bark", 46, "not_before"),
        ("waney", 46, "not_before"),
    ],
)
def test_wood_between_the_last_mark_and_the_bark_leaves_the_cutting_year_open(edge, end, kind):
    """It can be the last ring. The program must not name a cutting year that a forgotten mark would change."""
    dated = meaning({"outer_edge": edge, "last_ring_complete": "yes"}, end=end)
    later = meaning({"outer_edge": edge, "last_ring_complete": "yes"}, end=end, year=None, status="undated")
    assert dated["kind"] == later["kind"] == kind
    assert dated["headline"].startswith("Cut between" if kind == "cutting_date" else "Not cut before 1787")
    if kind == "not_before":
        assert "“not before”" in later["headline"]
    for text in (dated["text"], later["text"]):
        assert ("If wood is there, it is one more ring." in text) == (edge == "bark" and kind == "not_before")


def test_a_part_inside_an_unknown_gap_never_gives_a_cutting_date():
    session = session_with(
        path_with(
            [10, 20, 30, 60, 70, 80],
            gaps=[{"start_px": 35, "end_px": 50, "rings": None}],
            edge={"outer_edge": "bark", "last_ring_complete": "yes"},
        )
    )
    path = session["paths"][0]
    inner, outer = sample_series(session)
    assert outer_ring_meaning(path, inner, 1700, "recommended")["headline"] == "Not cut before 1703"
    assert outer_ring_meaning(path, outer, 1700, "recommended")["kind"] == "cutting_date"

    # An absent ring and an unfinished one near the bark grew after the inner part too.
    marks = [10, 20, 30, 60, 70, {"position_px": 80, "absent": 1}, 86]
    gap = {"start_px": 35, "end_px": 50, "rings": None}
    session = session_with(path_with(marks, gaps=[gap], edge={"outer_edge": "bark", "last_ring_complete": "no"}))
    (path,), (inner, outer) = session["paths"], sample_series(session)
    assert outer_ring_meaning(path, inner, 1700, "recommended")["headline"] == "Not cut before 1705"
    assert outer_ring_meaning(path, outer, 1703, "recommended")["headline"] == "Cut during the growing season of 1705"


# --------------------------------------------------------------------------
# Exports


def test_csv_reads_back_with_gaps_absent_rings_and_years(tmp_path):
    path = path_with(
        [10, 20, {"position_px": 30, "absent": 1}, 60, {"position_px": 70, "uncertain": True}, 80],
        gaps=[{"start_px": 35, "end_px": 50, "rings": 1}],
    )
    (series,) = sample_series(session_with(path))

    plain, dated = tmp_path / "plain.csv", tmp_path / "dated.csv"
    plain.write_text(widths_csv(series))
    dated.write_text(widths_csv(series, last_year=1787))

    np.testing.assert_allclose(load_measurement_values(plain), [1, 1, 0, np.nan, 1, 1])
    np.testing.assert_allclose(load_measurement_values(dated), [1, 1, 0, np.nan, 1, 1])
    rows = dated.read_text().splitlines()
    assert rows[0] == "ring_index,calendar_year,width_mm,ring,kind,uncertain"
    assert rows[1].startswith("1,1782,1.0000") and rows[-1].startswith("6,1787,1.0000")


def test_csv_leaves_out_rings_without_a_width_at_the_ends(tmp_path):
    path = path_with([10, 40, 50, 60], gaps=[{"start_px": 12, "end_px": 30, "rings": 1}])
    (series,) = sample_series(session_with(path))
    target = tmp_path / "widths.csv"
    target.write_text(widths_csv(series, last_year=1787))

    np.testing.assert_allclose(load_measurement_values(target), [1, 1])
    assert target.read_text().splitlines()[1].startswith("1,1786,1.0000,2,")


def test_tucson_keeps_the_years_on_both_sides_of_a_gap(tmp_path):
    widths = pattern(40)
    positions = positions_of(widths)
    gap = {"start_px": positions[20] + 1, "end_px": positions[20] + 3, "rings": 1}
    (series,) = sample_series(session_with(path_with(positions, gaps=[gap])))
    target = tmp_path / "beam.rwl"
    target.write_text(widths_tucson("north-sill", [(series, 1787)]))

    parsed = parse_rwl_file(target)
    blocks = list(parsed.series.values() if isinstance(parsed.series, dict) else parsed.series)
    assert [(block.start_year, block.end_year) for block in blocks] == [(1748, 1767), (1769, 1787)]
    values = np.concatenate([np.asarray(block.values, dtype=float) for block in blocks])
    np.testing.assert_allclose(values / values.mean(), np.delete(widths, 20) / np.delete(widths, 20).mean(), rtol=0.01)


@pytest.mark.parametrize(
    ("samples", "codes"),
    [
        (("north-beam-1", "north-beam-2", "north-beam-12"), ("NOBE1", "NOBE2", "NOB12")),
        (("north-sill", "north-post", "sill"), ("NORSI", "NORPO", "SILL")),
        (("joist12", "joist-7", "2nd-floor-joist"), ("JOI12", "JOIS7", "2NDFJ")),
        (("scan-20240101", "7", "a"), ("40101", "7", "A")),
    ],
)
def test_samples_keep_different_names_in_a_file_of_many(samples, codes):
    """A series name has eight characters in Tucson format, and three of them are for the path."""
    assert tuple(series_code(name) for name in samples) == codes


def test_the_average_of_the_paths_has_its_own_file(tmp_path):
    widths = np.round(pattern(60) + 0.4, 2)
    positions = positions_of(widths[:50])
    gap = {"start_px": positions[20] + 1, "end_px": positions[20] + 2, "rings": 1}
    session = session_with(
        path_with(positions, gaps=[gap]), path_with(positions_of(widths[10:]), path_id="b"), path_with([1, 9], path_id="c")
    )
    rings = combine(session)
    target = tmp_path / "average.csv"
    target.write_text(combined_csv(rings, last_year=1787))

    rows = target.read_text().splitlines()
    assert rows[0] == "ring_index,calendar_year,width_mm,paths" and len(rows) == 61
    count = [int(row.rsplit(",", 1)[1]) for row in rows[1:]]
    # Rings 1 to 10 are on path A only, and ring 21 lies in its gap. The last ten are on path B only.
    assert count == [1] * 10 + [2] * 10 + [1] + [2] * 29 + [1] * 10
    assert rows[1].startswith("1,1728,") and rows[-1].startswith("60,1787,")
    assert np.corrcoef(np.log(load_measurement_values(target)), np.log(widths))[0, 1] > 0.99


# --------------------------------------------------------------------------
# Summary


def open_points(session: dict) -> list[dict]:
    return describe_sample(session)["open_points"]


def test_open_points_name_what_is_missing():
    session = session_with(path_with([10, 20, 30], reviewed=False))
    texts = " ".join(item["text"] for item in open_points(session))
    for part in ("scale is not confirmed", "which end is the pith side", "every ring was checked", "outer edge"):
        assert part in texts
    assert open_points(session_with(dpi=None))[0]["text"].startswith("The scale is not set")


def test_an_unfinished_review_is_an_open_point():
    """The count stays unchecked until a person confirms every ring, and the last ones separately."""
    found = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10}

    def review(expected=None, **values):
        path = path_with([10, 20, 30], detection={**found, "expected_errors": expected}, **values)
        return [item["text"] for item in open_points(session_with(path)) if item["step"] == "rings" and "nobody" in item["text"]]

    start = "Path A: nobody confirmed that every ring was checked."
    assert review(reviewed=False) == [start]
    for expected, errors in (
        (0.4, "less than one wrong or missed mark"),
        (1.0, "about 1 wrong or missed mark"),
        (3.5, "about 4 wrong or missed marks"),
    ):
        assert review(expected, reviewed=False) == [f"{start} The program expects {errors} on this path."]
    (last,) = review(3.5, last_rings_checked=False)
    assert last.startswith("Path A: nobody confirmed the last rings one by one.")
    assert review(3.5) == []


def test_rings_that_contradict_the_direction_are_an_open_point():
    """A path in the wrong direction cannot be dated, and the detector notices most of them."""
    detection = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10, "expected_errors": 90}

    marks = positions_of(pattern(30))

    def points(confirmed: bool, **values) -> list[str]:
        path = path_with(marks, reviewed=False, direction_confirmed=confirmed, detection={**detection, **values})
        return [item["text"] for item in open_points(session_with(path)) if item["step"] in ("path", "rings")]

    doubt = "Path A: the rings look as if the pith side and the bark side are swapped. Check both ends."
    plain = "Path A: nobody confirmed which end is the pith side."
    unchecked = "Path A: nobody confirmed that every ring was checked."
    errors = " The program expects about 90 wrong or missed marks on this path."
    assert points(False, direction_agrees=False) == [doubt, unchecked + errors]
    assert points(True, direction_agrees=False) == [unchecked + errors]
    assert points(False, direction_agrees=True) == points(False) == [plain, unchecked + errors]
    # After a swap, the result of the search says nothing about the path any more.
    assert points(False, direction_agrees=False, swapped=True) == [plain, unchecked]


@pytest.mark.parametrize(
    ("values", "found"),
    [
        ({"edge": {"outer_edge": "bark"}}, True),
        ({"edge": {"outer_edge": "waney"}}, True),
        ({"edge": {"outer_edge": "none"}}, False),
        ({"edge": {"outer_edge": "bark", "unmeasured_outer_rings": 1}}, False),
        ({"edge": {"outer_edge": "bark"}, "gaps": [{"start_px": 1885, "end_px": 1895, "rings": 1}]}, False),
    ],
)
def test_wood_outside_the_last_mark_is_an_open_point(values, found):
    """The ring under the bark is easy to forget, and the date is then one year too early."""
    session = session_with(path_with([1850, 1860, 1870, 1880], end=1900, **values))
    points = [item for item in open_points(session) if item.get("last_ring")]
    assert len(points) == found
    if found:
        # The program cannot tell wood from bark, so it must not call the piece wood.
        assert points[0]["text"].startswith("Path A goes on for 2.00 mm after the last mark. If wood is there,")
        assert points[0]["path"] == "a"


@pytest.mark.parametrize(
    ("scale", "words"),
    [
        ({"dpi": 1200, "metadata_dpi": 1200, "source": "metadata"}, []),
        ({"dpi": 1200, "metadata_dpi": 600, "source": "calibrated"}, ["The scan file says 600 DPI, but 1200 DPI is used."]),
        ({"dpi": 1200, "metadata_dpi": 72, "source": "entered"}, ["The scan file says 72 DPI, but 1200 DPI is used."]),
        # Many programs write 72 or 96, so two measured points are better evidence. A JPEG file can say 72.009.
        ({"dpi": 1200, "metadata_dpi": 72.009, "source": "calibrated"}, []),
        ({"dpi": 1200, "metadata_dpi": 95.9866, "source": "calibrated"}, []),
        ({"dpi": 300, "metadata_dpi": 300, "source": "metadata"}, ["Rings narrower than 0.4 mm are easily missed on it."]),
    ],
)
def test_doubts_about_the_scale_are_open_points(scale, words):
    points = scale_disagreement(scale), coarse_scan(scale)
    found = [text for text in points if text]
    assert len(found) == len(words) and all(part in text for part, text in zip(words, found, strict=True))


def test_a_coarse_scan_stays_in_the_open_points():
    session = session_with(path_with([1880, 1890, 1900], edge={"outer_edge": "bark"}), dpi=300)
    session["scale"].update(dpi=300, source="metadata", confirmed=True)
    assert "coarse" in " ".join(item["text"] for item in open_points(session) if item["step"] == "scale")


def test_a_mark_at_the_end_of_the_path_leaves_no_open_point():
    session = session_with(path_with([1880, 1890, 1899], end=1900, edge={"outer_edge": "bark"}))
    assert not [item for item in open_points(session) if item.get("last_ring")]


# --------------------------------------------------------------------------
# Scan pixels


def test_tiles_strip_and_profile_agree_on_the_position_of_an_edge():
    """A mark must sit on the same edge in the picture, the strip and the measurement."""
    image = np.full((400, 1500), 40_000, dtype=np.uint16)
    image[:, 700:] = 10_000
    scan = OpenScan(image)
    points = [[100, 200], [1300, 200]]

    strip = np.hstack([decode(scan.strip_tile(points, 0, column, 0)) for column in range(3)])
    assert strip.shape == (512, 1201)
    assert np.argmax(strip[256] < 128) == 600  # Pixel 700 is 600 pixels from the start.
    assert np.argmax(np.array(scan.profile(points)) < 500) == 600
    assert np.argmax(decode(scan.tile(0, 1, 0))[200] < 128) == 700 - 512


@pytest.mark.parametrize("turned", [False, True])
def test_the_small_picture_of_a_long_core_shows_its_middle(turned):
    """The whole core would be a line of a few pixels."""
    image = np.zeros((100, 9000), dtype=np.uint8)
    image[:, 4375:4500], image[:, 4500:4625] = 100, 255
    small = OpenScan(image.T if turned else image).thumbnail(640)
    small = small.T if turned else small
    assert small.shape == (100, 250)
    assert np.all(small[:, :125] < 120) and np.all(small[:, 125:] > 200)
    whole = OpenScan(np.zeros((1000, 2000), dtype=np.uint8)).thumbnail(640)
    assert whole.shape == (320, 640)


def test_strip_follows_a_bent_path_and_marks_what_lies_outside():
    image = np.zeros((600, 900), dtype=np.uint8)
    image[90:111, :] = 200
    image[:, 690:711] = 200
    scan = OpenScan(image)
    points = [[50, 100], [700, 100], [700, 560]]

    strip = np.hstack([decode(scan.strip_tile(points, 0, column, 0)) for column in range(3)])
    middle = strip[256, 5:1100]
    assert middle.min() > 190
    assert strip[0, 300] == 128  # 256 pixels above row 100 there is no scan.


def test_strip_beside_a_very_long_scan_is_empty():
    scan = OpenScan(np.zeros((60, 40_000), dtype=np.uint8))  # OpenCV maps from at most 32,767 pixels.
    points = [[100, 0], [100, 59]]
    assert np.any(decode(scan.strip_tile(points, 0, 0, 0)) == 0)
    assert np.all(decode(scan.strip_tile(points, 0, 0, 1)) == 128)  # 156 to 667 pixels left of the scan.


def test_reduced_levels_line_up_with_the_scan():
    image = np.zeros((1000, 3001), dtype=np.uint8)
    image[:, 1600:] = 255
    scan = OpenScan(image)
    for level in range(len(scan.levels)):
        row = np.hstack([decode(scan.tile(level, column, 0))[10] for column in range(-(-3001 // (512 << level)))])
        edge = np.interp(127.5, row.astype(float)[: len(row)], np.arange(len(row)))
        # Pixel k of level n covers k * 2**n - 0.5 to (k + 1) * 2**n - 0.5.
        assert (np.floor(edge) + 1) * 2**level == pytest.approx(1600, abs=2**level)


def test_16_bit_color_keeps_its_hue_and_measures_original_values():
    rng = np.random.default_rng(5)
    image = np.empty((300, 400, 3), dtype=np.uint16)
    image[...] = (9_000, 21_000, 34_000)
    image += rng.integers(0, 3_000, size=image.shape, dtype=np.uint16)
    scan = OpenScan(image)
    blue, green, red = scan.levels[0].reshape(-1, 3).mean(axis=0)
    assert blue < green < red
    assert scan.gray.dtype == np.uint16


def test_large_16_bit_scan_opens_and_serves_tiles(tmp_path):
    """20,000 x 8,000 pixels are above the limit of Pillow and use 320 MB."""
    block = (np.arange(20_000, dtype=np.uint32) * 257 % 50_000 + 5_000).astype(np.uint16)
    path = tmp_path / "large.tif"
    assert cv2.imwrite(str(path), np.broadcast_to(block, (8_000, 20_000)), [cv2.IMWRITE_TIFF_COMPRESSION, 5])

    from dendro.imaging.session import file_sha256, read_scan_info

    info = read_scan_info(path)
    assert (info.width, info.height, info.bits) == (20_000, 8_000, 16)
    scan = ScanCache().open(path, file_sha256(path))
    assert len(scan.levels) == 7
    assert decode(scan.tile(0, 39, 15)).shape == (8_000 - 15 * 512, 20_000 - 39 * 512)
    points = [[10, 4000], [19_990, 4100]]
    assert decode(scan.strip_tile(points, 0, 20, 0)).shape == (512, 512)
    assert len(scan.profile(points)) == 19_982


def test_tiles_outside_the_scan_are_refused():
    scan = OpenScan(np.zeros((600, 600), dtype=np.uint8))
    for level, column, row in ((0, 2, 0), (0, -1, 0), (9, 0, 0), (-1, 0, 0)):
        with pytest.raises(NotFound):
            scan.tile(level, column, row)
    with pytest.raises(WorkbenchError, match="outside the scan"):
        scan.strip_tile([[0, 0], [700, 10]], 0, 0, 0)
    with pytest.raises(WorkbenchError, match="outside the scan"):
        scan.strip_tile([[0, 0], [float("nan"), 10]], 0, 0, 0)


def test_a_changed_scan_is_never_opened(tmp_path):
    path = write_scan(tmp_path / "scan.tif", make_scan(pattern(12), dpi=300, height=200, color=False))
    from dendro.imaging.session import file_sha256

    fingerprint = file_sha256(path)
    cache = ScanCache()
    assert cache.open(path, fingerprint) is cache.open(path, fingerprint)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ScanUnavailable, match="not the scan that was measured"):
        cache.open(path, fingerprint)
    path.unlink()
    with pytest.raises(ScanUnavailable, match="Connect the drive"):
        cache.open(path, fingerprint)


def test_detected_rings_lie_on_the_true_boundaries(tmp_path):
    widths = np.random.default_rng(8).uniform(1.2, 2.4, 40)
    scan = make_scan(widths, dpi=600, height=500, color=False)
    path = write_scan(tmp_path / "scan.tif", scan)
    found = find_rings(path, scan.path_a.points, dpi=600, **DETECTION)
    positions = np.array([item["position_px"] for item in found["boundaries"]])
    assert np.all(np.diff(positions) > 0)
    assert all(0 <= item["confidence"] <= 1 for item in found["boundaries"])
    nearest = np.abs(positions[:, None] - scan.path_a.boundaries_px[None, :-1]).min(axis=0)
    assert np.mean(nearest < 5) > 0.9
    assert 0 < found["expected_errors"] < 8 and found["direction_agrees"] is not False

    # With the bark end taken for the pith end, the marks are useless and the program says so.
    turned = find_rings(path, scan.path_a.points[::-1], dpi=600, **DETECTION)
    assert turned["direction_agrees"] is False and turned["expected_errors"] > 8

    # The page stores all of it in the session, so nothing may be refused there.
    height, width = scan.image.shape[:2]
    for answer in (json.loads(json.dumps(found)), json.loads(json.dumps(turned))):
        record = {**DETECTION, **answer, "found": len(answer.pop("boundaries"))}
        session = session_with(path_with([10, 20], points=scan.path_a.points, detection=record))
        session["scan"].update(width=width, height=height)
        clean = validate_session(session)["paths"][0]["detection"]
        assert {key: clean[key] for key in answer} == answer


def test_the_detectors_own_doubts_reach_the_page(tmp_path, monkeypatch):
    """The detector measures from the bark end, rates each interval and words some warnings for programmers."""

    def review_list(min_risk):
        assert min_risk == pytest.approx(0.05)
        return [
            SimpleNamespace(kind="interval", start_mm=0.0, end_mm=1.0, risk=0.3),
            SimpleNamespace(kind="boundary", start_mm=4.0, end_mm=4.0, risk=0.2),
            SimpleNamespace(kind="interval", start_mm=4.0, end_mm=7.5, risk=0.55),
        ]

    resolution = "The image file states 600 DPI, but 254 DPI was given."
    result = SimpleNamespace(
        boundaries=[SimpleNamespace(position=share, confidence=sure) for share, sure in ((0.1, 0.99), (0.4, 0.8))],
        path_length_mm=10.0,
        expected_errors=1.06,
        review_list=review_list,
        direction_agrees=False,
        dpi_check=SimpleNamespace(message=resolution),
        warnings=[
            resolution,
            "The rings suggest that the path runs from the pith to the bark. Draw it from the bark to the pith.",
            "Places that need a review: 3. The expected number of errors is 1.1. See review_list().",
            "Rings wider than the expected maximum of 5 mm: 1 (at 4.0-9.5 mm). Check them for missed boundaries.",
            "The path crosses the rings at an angle. The raw widths are 5 % too wide in total. Use widths_corrected.",
            "Low contrast along the path: the brightness varies by 1.2 % of the range. See check_contrast().",
        ],
    )
    monkeypatch.setattr(scans, "detect_rings", lambda *args, **settings: result)

    found = find_rings(
        tmp_path / "beam.tif", [[0, 0], [100, 0]], dpi=254, sensitivity=0.5, min_ring_width_mm=0.1, max_ring_width_mm=5
    )

    assert found["boundaries"] == [
        {"position_px": pytest.approx(60), "confidence": 0.8},
        {"position_px": pytest.approx(90), "confidence": 0.99},
    ]
    assert (found["weak_below"], found["expected_errors"]) == (0.95, 1.1)
    assert found["missed"] == [
        {"start_px": pytest.approx(25), "end_px": pytest.approx(60), "probability": 0.55},
        {"start_px": pytest.approx(90), "end_px": 100, "probability": 0.3},
    ]
    # The pages say the others themselves.
    assert found["direction_agrees"] is False
    assert found["warnings"] == [
        "The path crosses the rings at an angle, so the widths are about 5% too large. "
        "Draw it at right angles to the rings to get exact widths. On a narrow core this is not possible. "
        "The same angle along the whole path does no harm to the date.",
        "Low contrast along the path: the brightness varies by 1.2% of the range.",
    ]


@pytest.mark.parametrize("bands", [0, 4])
def test_a_path_with_few_rings_is_explained(tmp_path, bands):
    """The detector's own words name settings of its Python interface."""
    image = np.full((60, 900), 60, dtype=np.uint8)
    for band in range(bands):
        image[:, 200 * band + 60 : 200 * band + 200] = np.linspace(210, 40, 140, dtype=np.uint8)
    path = tmp_path / "beam.png"
    cv2.imwrite(str(path), image)
    found = find_rings(path, [[0, 30], [890, 30]], dpi=600, **DETECTION)
    rings = len(found["boundaries"]) - 1
    assert (rings > 1) == (bands > 0)
    words = f"only {rings} rings" if bands else "no rings"
    assert [text for text in found["warnings"] if text.startswith(f"The program found {words} on this path.")]
    assert not [text for text in found["warnings"] if "Consider adjusting" in text]


def decode(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


# --------------------------------------------------------------------------
# Jobs


def wait_for(jobs: Jobs, *ids: str) -> list[dict]:
    end = time.monotonic() + 20
    while any(jobs.active(job_id) for job_id in ids) and time.monotonic() < end:
        time.sleep(0.01)
    return [jobs.get(job_id) for job_id in ids]


def test_a_job_says_that_it_waits_for_another_one():
    jobs, may_end = Jobs(), threading.Event()
    try:
        first = jobs.start(lambda progress: may_end.wait(20))
        second = jobs.start(lambda progress: "answer")
        waiting = jobs.get(second)
        assert waiting["state"] == "waiting"
        assert waiting["message"] == "Another calculation is running. This one starts after it."
    finally:
        may_end.set()
    done, answer = wait_for(jobs, first, second)
    assert done["state"] == "done" and answer["result"] == "answer"


def test_jobs_report_progress_results_and_problems():
    jobs = Jobs()

    def finish(progress):
        progress("Half way")
        return {"answer": 1}

    def fail(progress):
        raise ValueError("The file is damaged")

    ids = [jobs.start(work) for work in (finish, fail)]
    done, failed = wait_for(jobs, *ids)
    assert done["state"] == "done" and done["result"] == {"answer": 1}
    assert failed["state"] == "failed" and failed["message"] == "The file is damaged."
    assert not jobs.active(ids[0]) and not jobs.active("unknown")
    with pytest.raises(NotFound):
        jobs.get("unknown")


def test_a_running_job_does_not_keep_the_program_alive():
    """After Ctrl+C the terminal must be free at once, and not when the calculation ends."""
    program = (
        "import threading; from dendro.workbench.jobs import Jobs; jobs, runs = Jobs(), threading.Event();"
        "jobs.start(lambda progress: (runs.set(), threading.Event().wait(30))); assert runs.wait(10)"
    )
    source = str(Path(scans.__file__).parents[2])
    subprocess.run([sys.executable, "-c", program], env={**os.environ, "PYTHONPATH": source}, check=True, timeout=15)
