"""The calculations behind the workbench: series, comparison, meaning, exports, charts and dating."""

from __future__ import annotations

import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import cv2
import numpy as np
import pytest

from dendro.imaging.session import new_path, new_session, validate_session
from dendro.reference.chronology_index import MANIFEST_FILENAME, ChronologyIndex
from dendro.reference.measurements import load_measurement_values
from dendro.reference.tucson_parser import parse_rwl_file
from dendro.workbench import charts, dating, scans
from dendro.workbench.compare import compare_series
from dendro.workbench.contract import complete_result
from dendro.workbench.errors import NotFound, ScanUnavailable, WorkbenchError
from dendro.workbench.exports import confirmed_years, widths_csv, widths_tucson
from dendro.workbench.jobs import Jobs
from dendro.workbench.meaning import outer_ring_meaning
from dendro.workbench.report import build_report
from dendro.workbench.scans import OpenScan, ScanCache, find_rings
from dendro.workbench.series import (
    compare_paths,
    find_series,
    ring_count_status,
    sample_series,
    sapwood_rings,
)
from dendro.workbench.summary import describe_sample, last_years, open_points

from .workbench_scan import ROOT, make_scan, real_widths, write_scan

REFERENCES = ROOT / "data" / "reference" / MANIFEST_FILENAME


def session_with(*paths: dict, dpi: float | None = 254.0) -> dict:
    """A session on a scan of 2000 x 1000 pixels. At 254 DPI ten pixels are one millimeter."""
    session = new_session(
        sample_id="beam",
        name="Beam",
        scan={"file_name": "beam.tif", "sha256": "a" * 64, "width": 2000, "height": 1000, "bits": 16, "channels": 1},
        metadata_dpi=dpi,
    )
    return validate_session({**session, "paths": list(paths)})


def path_with(positions, *, path_id="a", gaps=(), reviewed=True, **values) -> dict:
    marks = [item if isinstance(item, dict) else {"position_px": item} for item in positions]
    row = 100 + 50 * (ord(path_id) - ord("a"))
    path = new_path(path_id, path_id.upper(), [[0, row], [1900, row]])
    return {**path, "boundaries": marks, "gaps": list(gaps), "reviewed": reviewed, **values}


def positions_of(widths_mm: np.ndarray, start: float = 5.0) -> list[float]:
    return [round(float(value), 3) for value in start + np.concatenate([[0], np.cumsum(widths_mm * 10)])]


def pattern(count: int, seed: int = 1) -> np.ndarray:
    return np.round(np.random.default_rng(seed).uniform(0.4, 1.6, count), 2)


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


def test_widths_need_a_scale():
    assert sample_series(session_with(path_with([10, 20, 30]), dpi=None)) == []


def test_ring_count_is_confirmed_only_when_two_reviewed_paths_agree():
    widths = pattern(60)
    same, fewer = positions_of(widths), positions_of(np.delete(widths, 30))

    def status(*paths):
        return ring_count_status(session_with(*paths), "a")

    assert status(path_with(same, reviewed=False)) == "automatic"
    assert status(path_with(same)) == "reviewed"
    assert status(path_with(same), path_with(same, path_id="b", reviewed=False)) == "reviewed"
    assert status(path_with(same), path_with(same, path_id="b")) == "verified"
    assert status(path_with(same), path_with(fewer, path_id="b")) == "reviewed"


# --------------------------------------------------------------------------
# Comparison of two paths


def test_comparison_finds_the_place_of_a_missed_ring():
    first = real_widths(1787)
    noise = np.random.default_rng(3).normal(1, 0.08, len(first))
    # Ring 150 was missed on path B, so rings 150 and 151 became one.
    second = first * noise
    second = np.concatenate([second[:149], [second[149] + second[150]], second[151:]])

    result = compare_series(first, second, "A", "B")

    assert result["best_offset"] == 0 and not result["agrees"]
    (step,) = result["steps"]
    assert step["more_on"] == "a" and step["count"] == 1
    assert step["rings_a"][0] <= 150 <= step["rings_a"][1] + 1
    assert "Path A has one ring more than path B" in result["text"]


def test_comparison_accepts_equal_counts_and_reports_a_shorter_outer_end():
    first = real_widths(1787)
    second = first * np.random.default_rng(4).normal(1, 0.08, len(first))

    assert compare_series(first, second)["agrees"]
    shorter = compare_series(first, second[:-3], "A", "B")
    assert shorter["best_offset"] == -3 and not shorter["agrees"]
    assert "Path A ends 3 rings later than path B" in shorter["text"]


def test_comparison_does_not_judge_unrelated_or_short_series():
    first, second = pattern(80, seed=1), pattern(80, seed=2)
    unrelated = compare_series(first, second)
    assert not unrelated["agrees"] and unrelated["steps"] == []
    assert "do not match" in unrelated["text"]
    short = compare_series(first[:12], first[:12])
    assert short["best_offset"] is None and "too few rings" in short["text"]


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


def dated_view(**values) -> dict:
    result = {"status": "recommended", "outer_ring_year": 1787}
    return {"stale": False, "series": "a", "result": {**result, **values.pop("result", {})}, **values}


def test_only_a_valid_recommended_date_enters_an_export():
    series = sample_series(session_with(path_with([10, 20, 30])))
    assert confirmed_years(dated_view(), series, []) == {"a": 1787}
    assert confirmed_years(dated_view(stale=True), series, []) == {}
    assert confirmed_years(dated_view(result={"status": "placed"}), series, []) == {}
    assert confirmed_years(None, series, []) == {}
    assert last_years(dated_view(result={"status": "placed"}), series, []) == {"a": 1787}
    assert last_years(dated_view(result={"status": "undated", "outer_ring_year": None}), series, []) == {}


def test_a_second_path_gets_its_years_only_when_the_rings_match():
    widths = pattern(80)
    noise = np.random.default_rng(5).normal(1, 0.05, len(widths))

    def years(other, dated="a"):
        session = session_with(path_with(positions_of(widths)), path_with(positions_of(other), path_id="b"))
        return last_years(dated_view(series=dated), sample_series(session), compare_paths(session))

    assert years(widths * noise) == {"a": 1787, "b": 1787}
    # Four outer rings of path B are lost.
    assert years((widths * noise)[:-4]) == {"a": 1787, "b": 1783}
    assert years((widths * noise)[:-4], dated="b") == {"b": 1787, "a": 1791}
    # One ring in the middle was missed, or the paths come from different trees.
    assert years(np.delete(widths, 40)) == {"a": 1787}
    assert years(pattern(80, seed=9)) == {"a": 1787}


# --------------------------------------------------------------------------
# Summary


def test_open_points_name_what_is_missing():
    session = session_with(path_with([10, 20, 30], reviewed=False))
    texts = " ".join(item["text"] for item in open_points(session, []))
    for part in ("scale is not confirmed", "which end is the pith side", "every ring was checked", "outer edge"):
        assert part in texts
    assert open_points(session_with(dpi=None), [])[0]["text"].startswith("The scale is not set")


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
    session = session_with(path_with([1850, 1860, 1870, 1880], **values))
    points = [item for item in open_points(session, []) if item.get("last_ring")]
    assert len(points) == found
    if found:
        assert "2.00 mm of wood outside the last mark" in points[0]["text"] and points[0]["path"] == "a"


def test_a_mark_at_the_end_of_the_path_leaves_no_open_point():
    session = session_with(path_with([1880, 1890, 1899], edge={"outer_edge": "bark"}))
    assert not [item for item in open_points(session, []) if item.get("last_ring")]


def test_a_changed_ring_makes_a_dating_result_stale():
    session = session_with(path_with([10, 20, 30]))
    series = find_series(session, "a")
    stored = {
        "at": "2026-12-24T00:00:00Z",
        "series": "a",
        "digest": series.digest,
        "result": complete_result({"status": "recommended", "outer_ring_year": 1787, "summary": "Dated."}),
    }
    view = describe_sample(session, stored)["dating"]
    assert view["stale"] is False and view["rings"] == 2
    session["paths"][0]["boundaries"][1]["position_px"] = 21
    view = describe_sample(session, stored)["dating"]
    assert view["stale"] is True and view["label"] == "Dated"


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
    found = find_rings(
        path, scan.path_a.points, dpi=600, sensitivity=0.8, min_ring_width_mm=0.3, max_ring_width_mm=10
    )
    positions = np.array([item["position_px"] for item in found["boundaries"]])
    assert np.all(np.diff(positions) > 0)
    assert all(item["confidence"] is None or 0 <= item["confidence"] <= 1 for item in found["boundaries"])
    nearest = np.abs(positions[:, None] - scan.path_a.boundaries_px[None, :-1]).min(axis=0)
    assert np.mean(nearest < 5) > 0.9


def test_the_detectors_own_doubts_reach_the_page(tmp_path, monkeypatch):
    """The newer detector measures from the bark end, rates each interval and words some warnings for programmers."""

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
        review_list=review_list,
        direction_agrees=False,
        dpi_check=SimpleNamespace(message=resolution),
        warnings=[
            resolution,
            "The rings suggest that the path runs from the pith to the bark. Draw it from the bark to the pith.",
            "Places that need a review: 3. The expected number of errors is 1.1. See review_list().",
            "The path crosses the rings at an angle. The raw widths are 5 % too wide in total. Use widths_corrected.",
            "Low contrast along the path.",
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
    assert found["weak_below"] == 0.95
    assert found["missed"] == [
        {"start_px": pytest.approx(25), "end_px": pytest.approx(60), "probability": 0.55},
        {"start_px": pytest.approx(90), "end_px": 100, "probability": 0.3},
    ]
    assert "pith side and the bark side are swapped" in found["warnings"][0]
    assert found["warnings"][1:] == [
        "The path crosses the rings at an angle. The raw widths are 5 % too wide in total.",
        "Low contrast along the path.",
    ]


def test_a_detector_without_a_review_list_works_too(tmp_path, monkeypatch):
    result = SimpleNamespace(boundaries=[SimpleNamespace(position=0.25)], path_length_mm=10.0, warnings=["Only one."])
    monkeypatch.setattr(scans, "detect_rings", lambda *args, **settings: result)
    found = find_rings(
        tmp_path / "beam.tif", [[0, 0], [100, 0]], dpi=254, sensitivity=0.5, min_ring_width_mm=0.1, max_ring_width_mm=5
    )
    assert found == {
        "boundaries": [{"position_px": 75.0, "confidence": None}],
        "weak_below": 0.5,
        "missed": [],
        "warnings": ["Only one."],
    }


def test_the_start_value_of_the_sensitivity_fits_the_detector(monkeypatch):
    monkeypatch.setattr(scans, "DetectionResult", SimpleNamespace(review_list=None))
    assert scans.detection_start()["sensitivity"] == 0.5
    monkeypatch.setattr(scans, "DetectionResult", SimpleNamespace())
    assert scans.detection_start()["sensitivity"] == 0.8


def decode(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


# --------------------------------------------------------------------------
# Dating


@pytest.fixture(scope="module")
def references(tmp_path_factory) -> Path:
    """The tracked references without the site that the test timber comes from."""
    whole = tmp_path_factory.mktemp("references")
    shutil.copy(REFERENCES, whole / MANIFEST_FILENAME)
    reduced = tmp_path_factory.mktemp("references-without-vt013")
    ChronologyIndex(whole).subset_excluding(site_ids=["VT013"]).save_manifest(reduced / MANIFEST_FILENAME)
    return reduced


def dating_input(widths: np.ndarray, **values) -> dating.DatingInput:
    settings = {
        "name": "North sill",
        "species": "TSCA",
        "location": (43.08, -72.43),
        "year_from": 1600,
        "year_to": 1900,
        "ring_count": "reviewed",
        "bark_edge": True,
    }
    return dating.DatingInput(widths_mm=widths, **{**settings, **values})


def test_adapter_dates_a_real_timber_without_its_own_site(references):
    messages = []
    result = complete_result(dating.date_sample(dating_input(real_widths(1787)), references, messages.append))

    assert (result["status"], result["outer_ring_year"]) == ("recommended", 1787)
    assert "1787" in result["summary"] and result["probability"] is None
    assert result["evidence"] and all(item["reference"] != "VT013" for item in result["evidence"])
    best = result["evidence"][0]
    assert best["t"] > 6 and best["first_year"] <= 1787 <= best["last_year"]
    assert best["overlap"] <= best["last_year"] - best["first_year"] + 1
    # The table shows every reference that the sentence counts.
    matches = sum(item["t"] >= dating.MATCH_T for item in result["evidence"])
    assert f"matches {matches} reference sites" in result["summary"]
    assert result["sample"]["ring_count"] == "reviewed"
    assert len(messages) >= 2
    json.dumps(result, allow_nan=False)


def test_adapter_never_gives_a_year_for_random_rings(references):
    result = dating.date_sample(dating_input(pattern(90, seed=11)), references)
    assert result["status"] != "recommended"
    assert result["next_step"]


def test_adapter_respects_the_possible_years(references):
    result = dating.date_sample(dating_input(real_widths(1787), year_from=1790, year_to=1900), references)
    assert result["outer_ring_year"] != 1787


@pytest.mark.parametrize(
    ("warning", "plain"),
    [
        (
            "2 missing or zero widths retained in calendar order.",
            "Rings without a width: 2. They keep their place in the ring count.",
        ),
        (
            "Same-species coverage is extremely sparse (3 references). Recommendation is disabled.",
            "References for this species and these years: 3. That is too few for a reliable date.",
        ),
        ("Detrending failed.", "Detrending failed."),
    ],
)
def test_adapter_words_the_warnings_of_the_engine_plainly(warning, plain):
    assert dating._plain_warning(warning) == plain


def test_building_dating_waits_for_the_new_engine(references):
    with pytest.raises(NotImplementedError):
        dating.date_building([dating_input(pattern(60))], references)


def test_contract_fills_missing_fields_and_accepts_numpy_values():
    result = complete_result(
        {
            "status": "placed",
            "outer_ring_year": np.int64(1787),
            "probability": np.float32(0.5),
            "year_range": (np.int64(1786), np.int64(1788)),
            "posterior": np.array([[1787, 0.5]]),
            "evidence": None,
            "local_support": [{"support": float("nan")}],
        }
    )
    assert result["year_range"] == [1786, 1788] and result["evidence"] == []
    assert result["local_support"] == [{"support": None}] and result["warnings"] == []
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="unknown status"):
        complete_result({"status": "certain"})
    with pytest.raises(ValueError, match="without a year"):
        complete_result({"status": "placed"})


# --------------------------------------------------------------------------
# Jobs


def test_jobs_report_progress_results_and_problems():
    jobs = Jobs()

    def finish(progress):
        progress("Half way")
        return {"answer": 1}

    def fail(progress):
        raise ValueError("The file is damaged")

    def unavailable(progress):
        raise NotImplementedError("Not yet")

    ids = [jobs.start(work) for work in (finish, fail, unavailable)]
    jobs._pool.shutdown(wait=True)
    done, failed, missing = (jobs.get(job_id) for job_id in ids)
    assert done["state"] == "done" and done["result"] == {"answer": 1}
    assert failed["state"] == "failed" and failed["message"] == "The file is damaged."
    assert missing["state"] == "unavailable" and missing["message"] == "Not yet."
    with pytest.raises(NotFound):
        jobs.get("unknown")


# --------------------------------------------------------------------------
# Charts and report

SUPPORT = [
    {"from_ring": 1, "to_ring": 20, "first_year": 1700, "support": 3.2},
    {"from_ring": 21, "to_ring": 40, "first_year": 1720, "support": -1.4},
]


def test_charts_are_valid_svg_and_differ_by_more_than_color():
    lines = [
        charts.Line("Path A <1>", "s1", [(1, 0.5, "a"), (2, None, "gap"), (3, 0.0, "absent"), (4, 1.2, "b")]),
        charts.Line("Path B", "s2", [(1, 0.4, "c"), (2, 0.7, "d")]),
    ]
    pictures = [
        charts.line_chart(lines, width=600, height=200, x_name="Ring", log=True),
        charts.line_chart(lines[:1], width=600, height=200, x_name="Ring"),
        charts.probability_chart([[1786, 0.1], [1787, 0.85]], width=600, height=200, year_range=[1786, 1787], best=1787),
        charts.support_chart(SUPPORT, width=600, height=200),
        charts.offset_chart(
            [{"offset": 0, "correlation": 0.8, "t": 9.0, "overlap": 40}], width=300, height=200, chosen=0
        ),
    ]
    for picture in pictures:
        ElementTree.fromstring(picture)
    assert "Path A &lt;1&gt;" in pictures[0] and 'class="line s2"' in pictures[0]
    assert 'class="bar against"' in pictures[3] and 'class="bar for"' in pictures[3]
    css = (ROOT / "src/dendro/workbench/static/charts.css").read_text()
    assert "stroke-dasharray" in css and "url(#against)" in css


def test_charts_with_no_data_are_empty():
    assert charts.line_chart([], width=600, height=200, x_name="Ring") == ""
    assert charts.probability_chart([], width=600, height=200, year_range=None, best=None) == ""
    assert charts.support_chart([], width=600, height=200) == ""


def test_probabilities_never_claim_more_than_they_hold():
    words = {
        None: "not known",
        0.99996: "more than 99.9%",
        0.997: "99.7%",
        0.99: "99.0%",
        0.98999: "98.9%",
        0.984: "98%",
        0.42: "42%",
        0.06: "6%",
        0.0094: "0.9%",
        0.001: "0.1%",
        0.0002: "less than 0.1%",
    }
    assert {value: charts.percent(value) for value in words} == words


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.words: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.words.append(data)


def full_result(**values) -> dict:
    return complete_result(
        {
            "status": "placed",
            "outer_ring_year": 1787,
            "probability": 0.81,
            "placement_probability": 0.996,
            "year_range": [1786, 1788],
            "summary": "The last ring grew close to 1787.",
            "next_step": "Check rings 20 to 30.",
            "alternatives": [{"year": 1788, "probability": 0.12}],
            "posterior": [[1786, 0.07], [1787, 0.81], [1788, 0.12]],
            "rings_to_check": [
                {"from_ring": 20, "to_ring": 30, "kind": "missing", "probability": 0.12, "years": [1760, 1770]},
                {"from_ring": 5, "to_ring": 9, "kind": "extra", "count": 2, "probability": 0.4, "years": [1752, 1756]},
                {"from_ring": 21, "to_ring": 40, "kind": "count", "probability": 0.19, "years": [1768, 1787]},
            ],
            "local_support": SUPPORT,
            "evidence": [
                {
                    "reference": "VT012",
                    "name": "<b>Guilford</b> Meeting House",
                    "species": "TSCA",
                    "distance_km": 41.2,
                    "correlation": 0.61,
                    "t": 9.1,
                    "overlap": 40,
                    "first_year": 1570,
                    "last_year": 1869,
                }
            ],
            "warnings": ["The place is not known."],
            "sample": {"name": "Beam", "rings": 40, "species": ["TSCA", "PCRU"], "search": "free"},
            "engine": "test engine 1",
            **values,
        }
    )


def report_for(result: dict | None, *, name: str = "Beam") -> str:
    widths = pattern(40)
    path = path_with(positions_of(widths), edge={"outer_edge": "bark", "last_ring_complete": "yes"})
    session = session_with(path, path_with(positions_of(widths), path_id="b"))
    session["sample"]["name"] = name
    series = find_series(session, "a")
    stored = result and {
        "at": "2026-12-24T00:00:00Z",
        "series": "a",
        "digest": series.digest,
        "settings": {
            "rings": 40,
            "species": "TSCA",
            "location": [43.08, -72.43],
            "year_from": 1600,
            "year_to": 1900,
            "ring_count": "reviewed",
        },
        "result": result,
    }
    scan = {**session["scan"], "file_name": "beam.tif"}
    return build_report(
        project={"name": "House & barn", "place": {"name": "Walpole"}, "years": {}},
        session=session,
        scan=scan,
        description=describe_sample(session, stored),
        preview=np.full((50, 100, 3), 180, dtype=np.uint8),
    )


def test_report_stands_alone_and_shows_everything():
    page = _Page()
    text = report_for(full_result())
    page.feed(text)
    words = " ".join(page.words)

    tags = [tag for tag, _ in page.tags]
    assert "script" not in tags and "link" not in tags and "img" not in tags
    addresses = [value for _, attrs in page.tags for key, value in attrs.items() if key in ("href", "src")]
    assert addresses and all(address.startswith("data:image/jpeg;base64,") for address in addresses)
    assert "url(" not in text.replace("url(#against)", "")
    for part in (
        "1787",
        "Dated to within two years",
        "Check rings 20 to 30.",
        "Probability of exactly this year: 81%",
        "from 1786 to 1788",
        "A ring may be missing",
        "About 2 marks may be too many",
        "Count these rings again",
        "Guilford",
        "Eastern hemlock",
        "1570 to 1869",
        "1600 to 1900",
        "43.08, -72.43",
        "Reviewed once by a person",
        "The place is not known.",
        "254 DPI",
        "Bark edge present",
        "test engine 1",
        "Paths compared",
        "a" * 64,
    ):
        assert part in words, part


def test_report_escapes_every_text():
    text = report_for(full_result(), name='<img src=x onerror="alert(1)">')
    assert "<img" not in text and "<b>Guilford" not in text
    assert "&lt;img" in text and "House &amp; barn" in text


def test_report_gives_years_to_both_radii_and_keeps_labels_apart():
    text = report_for(full_result(status="recommended"))
    assert text.count("<tr><td>1780</td>") == 2
    # Both paths start at the left edge, 50 pixels apart.
    places = {name: float(y) for y, name in re.findall(r'<text x="0" y="([\d.]+)"[^>]*>([AB]) pith side', text)}
    assert abs(places["A"] - places["B"]) > 2000 / 46


def test_report_lists_ring_numbers_until_the_date_is_confirmed():
    text = report_for(full_result(status="placed"))
    assert "<tr><td>1780</td>" not in text and text.count("<tr><td>31</td>") == 2
    assert "Year, if the date is correct" in text


def test_report_shows_distances_only_when_one_is_known():
    evidence = full_result()["evidence"]
    assert "41 km" in report_for(full_result())
    unknown = report_for(full_result(evidence=[{**evidence[0], "distance_km": None}]))
    assert "Distance" not in unknown and "Guilford" in unknown


def test_report_of_an_undated_sample_makes_no_claim():
    text = report_for(None)
    assert "has not been dated yet" in text
    assert "The date will be a cutting date" in text
    assert not re.search(r"Cut (in|between|during)", text)
