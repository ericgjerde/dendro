"""The scoring rules of scripts/validate_imaging.py and the readers of scripts/fetch_imaging_data.py."""

from __future__ import annotations

import csv
import io
import json
import zipfile

import numpy as np
import pytest

from scripts import fetch_imaging_data as fetch
from scripts import validate_imaging as V


def _circle(radius: float, centre: tuple[float, float] = (0.0, 0.0), points: int = 720) -> np.ndarray:
    angle = np.linspace(0, 2 * np.pi, points, endpoint=False)
    return np.column_stack([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)])


def test_crossings_are_distances_along_the_path():
    path = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    assert V.crossings(path, np.array([[4.0, -1.0], [4.0, 1.0]])) == pytest.approx([4.0])
    assert V.crossings(path, np.array([[9.0, 5.0], [11.0, 5.0]])) == pytest.approx([15.0])
    ring = _circle(20.0)
    assert V.crossings(np.array([[0.0, 0.0], [40.0, 0.1]]), ring, closed=True) == pytest.approx([20.0], abs=0.01)


def test_tolerance_follows_the_narrower_ring_within_limits():
    truth = np.array([0.0, 100.0, 140.0, 142.0, 2000.0])
    # 25 % of the narrower neighbour, at least 3 px, at most 1 mm (47.2 px at 1200 DPI).
    assert V.tolerance_px(truth, 1200) == pytest.approx([25.0, 10.0, 3.0, 3.0, 47.244], abs=1e-3)


def test_matching_is_one_to_one_and_prefers_more_pairs():
    truth, found = np.array([10.0, 20.0]), np.array([14.0, 15.5])
    assert V.match_boundaries(truth, found, np.array([6.0, 6.0])) == [(0, 0), (1, 1)]
    # The closest pair alone (20 with 15.5) would leave 10 with 14 in place; a second detection stays unmatched.
    assert V.match_boundaries(np.array([10.0]), np.array([9.0, 11.5]), np.array([3.0])) == [(0, 0)]


def test_score_counts_missed_and_false_boundaries_inside_the_window():
    truth = np.array([50.0, 100.0, 150.0, 200.0, 250.0])
    detection = {
        "positions": np.array([51.0, 101.0, 124.0, 199.0, 252.0]),
        "confidence": np.array([0.9, 0.8, 0.6, 0.7, 0.9]),
        "missed": np.array([0.0, 0.1, 0.2, 0.4, 0.0, 0.0]),
        "expected_missed": np.array([0.5, 0.1, 0.2, 1.5, 0.0, 0.0]),
        "length": 300.0,
    }
    row = V.score_radius(truth, detection, (60.0, 240.0), dpi=1200)
    assert (row["annotated"], row["correct"], row["missed"], row["false"]) == (3, 2, 1, 1)
    # The wide tolerance is 25 px here, so the detection at 124 still belongs to no ring edge.
    assert (row["wide_missed"], row["wide_false"]) == (1, 1)
    assert row["boundary_scores"] == [(0.8, 1), (0.6, 0), (0.7, 1)]
    # 150 is missing between the detections at 124 and 199.
    assert row["interval_scores"] == [(0.2, 0), (0.4, 1)]
    assert [hidden for _, hidden in row["end_scores"]] == [0, 0]
    # The piece from 51 to 101 is scored from 60 on, so it counts with 41 / 50 of its expected number.
    assert row["stated_errors"] == pytest.approx((0.2 + 0.4 + 0.3) + 0.1 * 41 / 50 + 0.2 + 1.5)


def test_perfect_and_empty_detections():
    truth = np.arange(20.0, 400.0, 20.0)
    perfect = V.score_radius(truth, {"positions": truth}, (0.0, 400.0), 1200)
    assert perfect["missed"] == perfect["false"] == 0 and perfect["width_pairs"] == len(truth) - 1
    nothing = V.score_radius(truth, {"positions": np.array([])}, (0.0, 400.0), 1200)
    assert nothing["missed"] == len(truth) and nothing["width_pairs"] == 0


def test_baseline_keeps_the_behaviour_of_the_released_detector():
    # The released sampler cut coordinates to whole pixels. The package rounds them now, the baseline must not.
    ramp = np.tile(np.arange(60, dtype=np.uint8), (30, 1))
    profile, positions = V._released_profile(ramp, np.array([[5.0, 5.0], [45.0, 22.0]]))
    x = np.linspace(5, 45, len(profile))
    np.testing.assert_allclose(profile, np.trunc(x))
    assert positions[-1] == pytest.approx(np.hypot(40, 17))

    # Its cutoff follows the largest gradient, so one black crack hides all rings.
    wood = np.tile(np.concatenate([np.linspace(150, 110, 40)] * 12), (20, 1)).astype(np.uint8)
    line = np.array([[0.0, 10.0], [479.0, 10.0]])
    assert len(V.baseline_detector(wood, line, 1200.0)["positions"]) == 11
    wood[:, 235:245] = 0
    assert len(V.baseline_detector(wood, line, 1200.0)["positions"]) == 1


def test_classical_method_finds_rings_beside_a_crack():
    rng = np.random.default_rng(3)
    # From bark to pith each ring starts with dark latewood.
    rings = [np.linspace(90, 170, width) for width in rng.integers(30, 50, 25)]
    wood = np.tile(np.concatenate(rings), (80, 1)) + rng.normal(0, 4, (80, sum(map(len, rings))))
    truth = np.cumsum([len(r) for r in rings])[:-1] - 0.5
    crack = int(truth[12]) + 18
    wood[:, crack : crack + 4] = 0
    path = np.array([[0.0, 40.0], [wood.shape[1] - 1.0, 40.0]])
    found = V.classical_detector(wood.astype(np.uint8), path, 1200.0)["positions"]
    pairs = V.match_boundaries(truth, found, np.full(len(truth), 3.0))
    assert len(pairs) >= 22
    assert len(found) - len(pairs) <= 2


def test_split_keeps_trees_whole_and_does_not_depend_on_the_order():
    trees = {("urudendro1", f"T{i}"): "Pinus taeda" for i in range(9)}
    trees |= {("gleditsia", "G1"): "Gleditsia triacanthos", ("spruce", "core_id10"): "Picea abies"}
    split = V.assign_split(trees)
    assert split == V.assign_split(dict(reversed(trees.items())))
    assert sum(split["urudendro1", f"T{i}"] == "dev" for i in range(9)) == 5
    assert split["gleditsia", "G1"] == "external"
    assert split["spruce", "core_id10"] == "heldout"


def test_committed_split_covers_every_core_radius():
    split = V.load_split()
    assert {side for side in split.values()} == {"dev", "heldout", "external"}
    assert all(split[key] == "external" for key in split if key[0] in V.EXTERNAL)
    assert split["spruce", "core_id10"] == "heldout"
    assert all(abs(a - b) > 0 for spans in V.load_parts().values() for a, b in spans)


def test_folds_hold_each_development_tree_once():
    split, folds = V.load_split(), V.training_folds()
    assert set(folds) == {key for key, side in split.items() if side == "dev"}
    assert set(folds.values()) == set(range(V.FOLDS))
    for dataset in V.TUNED:
        sizes = np.bincount([fold for (source, _), fold in folds.items() if source == dataset], minlength=V.FOLDS)
        assert sizes.min() >= 1 and sizes.max() <= 2 * sizes.min() + 1


def test_networks_from_cross_validation_are_only_for_development_trees(tmp_path):
    with pytest.raises(SystemExit):
        V.main(["score", "--data", str(tmp_path), "--split", "heldout", "--networks", str(tmp_path)])
    with pytest.raises(FileNotFoundError):
        V.load_networks([])


def test_tiles_join_without_a_seam_and_without_the_black_padding(tmp_path):
    cv2 = pytest.importorskip("cv2")
    # Stated sizes are four times the stored ones. 42 / 4 is rounded to 10, which leaves one column empty.
    first, last = np.full((20, 10, 3), 100, np.uint8), np.full((20, 40, 3), 140, np.uint8)
    last[:, 25:] = 0
    tiles = []
    for name, off, width, image in (("a", 400, 42, first), ("b", 442, 160, last)):
        assert cv2.imwrite(str(tmp_path / f"{name}.png"), image)
        tiles.append({"off": off, "w": width, "h": 80, "image": tmp_path / f"{name}.png"})
    assert V._padding(tiles[1]) == 15 and V._padding(tiles[0]) == 0
    tiles[1]["off"] += 2  # now the second tile starts at stored column 11
    canvas = V._stitch(tiles, 42 + 2 + 100)
    assert canvas.shape == (21, 37, 3)
    assert canvas[5, :, 0].tolist() == [100] * 10 + [120] + [140] * 25 + [0]


def test_paths_stay_inside_the_image(tmp_path):
    # Some hardwood bark lines are drawn on the image border, one pixel below the last row.
    cv2 = pytest.importorskip("cv2")
    root = tmp_path / "hardwood/data/train-data"
    (root / "label").mkdir(parents=True)
    (root / "image").mkdir()
    assert cv2.imwrite(str(root / "image/024-0-0-1.jpg"), np.full((300, 128, 3), 120, np.uint8))
    rings = [40, 90, 150, 210, 260]
    lines = "".join(f'<polyline label="Ring" points="0,{y};128,{y}"/>' for y in rings)
    lines += '<polyline label="Bark Edge" points="0,300;128,300"/>'
    name = f"slices/{next(iter(V.HARDWOOD_SPECIES))}/0/0/1/024-0-0-1.jpg"
    (root / "label/annotations.xml").write_text(
        f'<annotations><image name="{name}" width="128" height="300">{lines}</image></annotations>'
    )
    (case,) = V.hardwood(tmp_path)
    (radius,) = V.radii(case, np.zeros((300, 128), np.uint8), 0)
    assert radius.path.tolist() == [[64.0, 299.0], [64.0, 15.0]]
    assert radius.truth.tolist() == [299.0 - y for y in reversed(rings)]

    # The end of a core is rounded to column 200 of an image with 200 columns.
    core = V.Case("spruce", "a", "a", "Picea abies", 3231.0, None, [np.array([[0.0, 5.0], [200.0, 5.0]])],
                  [[(t, None) for t in (30.0, 80.0, 130.0, 170.0)]], [(12.0, 12.0)])
    (radius,) = V.radii(core, np.zeros((10, 200), np.uint8), 0)
    assert radius.path[-1].tolist() == [199.0, 5.0]
    assert radius.truth == pytest.approx([30, 80, 130, 170], abs=1)


def _rows(trees: int = 8) -> list[dict]:
    rows = []
    for tree in range(trees):
        for radius in range(3):
            false = int(tree % 2 == 0 and radius == 0)
            missed = int(tree == 1)
            rows.append({
                "dataset": "urudendro1", "image": f"i{tree}", "tree": f"t{tree}", "species": "Pinus taeda", "dpi": 0,
                "annotated": 20, "detected": 20 + false - missed, "correct": 20 - missed, "missed": missed, "false": false,
                "wide_missed": missed, "wide_false": false, "width_pairs": 10, "width_abs_mm": 0.1,
                "width_rel": [0.01] * 10, "offset_px": [0.5] * 20,
                "boundary_scores": [(0.99, 1)] * (20 - missed) + [(0.6, 0)] * false,
                "interval_scores": [(0.01, 0)] * 18 + [(0.4, missed)], "end_scores": [(0.0, 0), (0.0, 0)],
                "stated_errors": 0.2 + 0.4 * false + 0.6,
            })
    return rows


def test_intervals_resample_whole_trees():
    rows = _rows()
    limits = V.tree_intervals(rows)
    summary = V.summarize(rows)
    for key in V.RATES:
        low, high = limits[key]
        assert low <= summary[key] <= high
    assert limits["errors_per_100"][0] < limits["errors_per_100"][1]
    assert V.tree_intervals([r for r in rows if r["tree"] in ("t0", "t1")]) == {}


def test_reliability_compares_stated_with_found():
    rng = np.random.default_rng(0)
    stated = rng.uniform(0, 1, 20000)
    fair = V.reliability(list(zip(stated, rng.uniform(0, 1, 20000) < stated, strict=True)), V.CONFIDENCE_BINS)
    assert fair["calibration_error"] < 0.02 and fair["ranking"] == pytest.approx(5 / 6, abs=0.02)
    boastful = V.reliability([(0.95, 0), (0.95, 1), (0.99, 1), (0.99, 0)], V.CONFIDENCE_BINS)
    assert boastful["stated"] == pytest.approx(0.97) and boastful["found"] == 0.5
    assert sum(b["count"] for b in boastful["bins"]) == 4
    assert V.reliability([(1.0, 1)], V.CONFIDENCE_BINS)["bins"][0]["from"] == 0.98


def test_review_effect_counts_what_a_reviewer_would_correct():
    rows = _rows()
    table = {t["risk"]: t for t in V.review_effect(rows)}
    # False boundaries were stated at 0.6 (risk 0.4), missed rings at 0.4.
    assert table[0.5]["errors_found"] == 0.0
    assert table[0.3]["errors_found"] == 1.0 and table[0.3]["zero_errors_after"] == 1.0
    assert table[0.3]["places_per_100_rings"] < 10


def test_expected_errors_are_compared_with_the_errors_that_were_made():
    rows = [
        {"annotated": 20, "missed": 1, "false": 1, "stated_errors": 1.0},
        {"annotated": 20, "missed": 0, "false": 0, "stated_errors": 0.0},
        {"annotated": 10, "missed": 4, "false": 0, "stated_errors": 3.5},
    ]
    assert V.expected_errors(rows) == {"stated_per_100": 9.0, "found_per_100": 12.0, "rank_correlation": 1.0}
    for row, detected in zip(rows, (20, 20, 6), strict=True):
        row["detected"] = detected
    table = V.radii_by_stated_errors(rows, V.STATED_SHARES, per_boundary=True)
    assert [(t["from"], t["to"], t["radii"]) for t in table] == [(0.0, 0.05, 1), (0.05, 0.1, 1), (0.4, 0.7, 1)]
    assert [t["found_per_100"] for t in table] == [0.0, 10.0, 40.0]
    assert [t["stated_per_100"] for t in table] == [0.0, 5.0, 35.0]
    assert [t["zero_errors"] for t in table] == [1.0, 0.0, 0.0]
    table = V.radii_by_stated_errors(rows, V.STATED_COUNTS, per_boundary=False)
    assert [(t["from"], t["to"], t["radii"], t["zero_errors"]) for t in table] == [
        (0.0, 1.0, 1, 1.0), (1.0, 2.0, 1, 0.0), (2.0, 4.0, 1, 0.0),
    ]


def test_report_writes_tables(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(V, "STUDY", tmp_path)
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps(_rows()))
    assert V.main(["report", "--rows", str(rows), "--name", "test"]) == 0
    summary = json.loads((tmp_path / "test.json").read_text())
    entry = summary["source"]["urudendro1 @stored"]
    assert entry["radii"] == 24 and entry["interval_95"]["recall"][0] <= entry["recall"]
    assert entry["boundary_confidence"]["count"] == 24 * 20 - 3 + 4
    assert summary["all"]["all sources @stored"]["annotated"] == 480
    with (tmp_path / "test-images.csv").open(newline="") as handle:
        lines = list(csv.DictReader(handle))
    assert len(lines) == 8 and sum(int(line["annotated"]) for line in lines) == 480
    assert sum(int(line["missed"]) + int(line["false"]) for line in lines) == entry["missed"] + entry["false"]
    for measure in ("recall", "precision", "zero_errors", "at_most_one", "abs_net_count_error", "width_error_median_rel"):
        assert sum(int(line["radii"]) * float(line[measure]) for line in lines) / 24 == pytest.approx(entry[measure], abs=0.02)
    assert "urudendro1 @stored" in capsys.readouterr().out


def test_width_alignment_counts_missed_and_false_rings():
    rng = np.random.default_rng(5)
    human = np.round(1.2 * np.exp(rng.normal(0, 0.3, 90)), 2)
    edges = np.cumsum(human) * 1.02
    beyond = edges[-1] + np.cumsum(rng.uniform(0.5, 2, 6))  # wood after the last measured ring
    clean = V.align_widths(human, np.diff(np.concatenate([[0.0], edges, beyond])))
    assert (clean["missed"], clean["false"], len(clean["pairs"])) == (0, 0, 90)
    bark = V.align_widths(human, np.diff(np.concatenate([[0.0, 3.1, 7.4], 7.4 + edges, 7.4 + beyond])))
    assert (bark["missed"], bark["false"], bark["outside"]) == (0, 2, 2)
    fewer = np.delete(edges, [10, 40, 41, 70])
    extra = np.sort(np.append(fewer, [edges[20] + 0.4 * human[21], edges[60] + 0.5 * human[61]]))
    changed = V.align_widths(human, np.diff(np.concatenate([[0.0], extra, beyond])))
    assert (changed["missed"], changed["false"]) == (4, 2)
    short = V.align_widths(human, np.diff(np.concatenate([[0.0], edges[:80]])))
    assert (short["missed"], short["false"]) == (10, 0)


def test_oblique_paths_reach_45_degrees_and_true_widths_are_shorter():
    centre = np.array([500.0, 500.0])
    rings = [_circle(r, tuple(centre)) for r in range(100, 401, 20)]
    path = np.array([[900.0, 500.0], centre])
    truth = [(400.0 - r, np.vstack([c, c[:1]])) for r, c in zip(range(400, 99, -20), reversed(rings), strict=True)]
    case = V.Case("urudendro1", "x", "t", "Pinus taeda", 300.0, lambda: None, [path], [truth], [(0.0, 0.0)])
    for degrees, oblique, marks in V.oblique_paths(case):
        inward = (centre - oblique[-1]) / np.hypot(*(centre - oblique[-1]))
        along = (oblique[-1] - oblique[0]) / np.hypot(*(oblique[-1] - oblique[0]))
        assert np.degrees(np.arccos(inward @ along)) == pytest.approx(45.0, abs=0.5)
        assert np.degrees(np.arccos(along @ np.array([-1.0, 0.0]))) == pytest.approx(abs(degrees), abs=0.5)
        gaps = np.diff([m[0] for m in marks])
        assert np.all(gaps[1:] > 20 / np.cos(np.radians(24)))
        a, b = (V.point_at(oblique, marks[k][0]) for k in (3, 4))
        assert V.distance_to_curve(a, marks[4][1]) == pytest.approx(20, abs=0.1)
        assert V.distance_to_curve(b, marks[3][1]) == pytest.approx(20, abs=0.1)


def test_wood_line_skips_the_dark_holder():
    gray = np.full((100, 1000), 150, np.uint8)
    gray[:, :80] = 10
    gray[:, 950:] = 12
    assert V.wood_line(gray, 0.5).tolist() == [[80.0, 50.0], [949.0, 50.0]]


# --------------------------------------------------------------------------- downloads


@pytest.mark.parametrize("name", ["../x", "/etc/passwd", "a/../../x"])
def test_archive_entries_cannot_leave_the_destination(tmp_path, name):
    with pytest.raises(RuntimeError, match="leaves the destination"):
        fetch._inside(tmp_path, name)
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("good.txt", "x")
        handle.writestr(name, "x")
    with pytest.raises(RuntimeError, match="leaves the destination"):
        fetch.unpack(archive, tmp_path / "out")
    assert not (tmp_path / "out/good.txt").exists()


def test_links_in_archives_are_refused(tmp_path):
    archive = tmp_path / "link.zip"
    entry = zipfile.ZipInfo("link")
    entry.external_attr = 0o120777 << 16
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(entry, "/etc/passwd")
    with pytest.raises(RuntimeError, match="is a link"):
        fetch.unpack(archive, tmp_path / "out")


def test_single_files_are_read_from_a_split_archive(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    contents = {"a/one.txt": b"one " * 500, "two.bin": bytes(range(256)) * 20, "__MACOSX/x": b"skip"}
    with zipfile.ZipFile(buffer, "w") as handle:
        for name, data in contents.items():
            handle.writestr(name, data, zipfile.ZIP_DEFLATED if name.endswith("txt") else zipfile.ZIP_STORED)
    raw = buffer.getvalue()
    archive = fetch.RemoteArchive("1", [{"file": "x.zip", "bytes": len(raw)}])
    monkeypatch.setattr(archive, "_range", lambda url, start, count: raw[start : start + count])
    entries = {e.name: e for e in archive.entries()}
    assert set(entries) == {"a/one.txt", "two.bin"}
    assert all(archive.read(entries[name]) == contents[name] for name in entries)
    # The same bytes in two parts: a file may start in one part and end in the next.
    cut = entries["two.bin"].offset + 100
    split = fetch.RemoteArchive("1", [{"file": "x.z01", "bytes": cut}, {"file": "x.zip", "bytes": len(raw) - cut}])
    pieces = {split.parts[0][0]: raw[:cut], split.parts[1][0]: raw[cut:]}
    monkeypatch.setattr(split, "_range", lambda url, start, count: pieces[url][start : start + count])
    assert split.read(entries["two.bin"]) == contents["two.bin"]
    damaged = fetch.Entry(**{**entries["two.bin"].__dict__, "crc": 1})
    with pytest.raises(RuntimeError, match="checksum"):
        archive.read(damaged)


def test_downloads_are_checked_against_the_source_list(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"data"))
    good = {"bytes": 4, "md5": "8d777f385d3dfec8815d20f7496026dc"}
    assert fetch.download("https://example.org/x", tmp_path / "x", good).read_bytes() == b"data"
    with pytest.raises(RuntimeError, match="md5"):
        fetch.download("https://example.org/x", tmp_path / "y", good | {"md5": "0" * 32})
    with pytest.raises(RuntimeError, match="expected 5"):
        fetch.download("https://example.org/x", tmp_path / "z", {"bytes": 5})
    assert not (tmp_path / "y").exists() and not (tmp_path / "z").exists()


def test_every_source_states_licence_and_checksums():
    assert set(fetch.FETCH) == set(fetch.SOURCES)
    for source in fetch.SOURCES.values():
        assert source["licence"] and source["url"].startswith("https://")
        assert all(f["bytes"] > 0 and ("md5" in f or "sha256" in f) for f in source["files"])
