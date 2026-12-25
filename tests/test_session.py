"""The shared session format: validation, older versions, scan identity and saving."""

import json
import math
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from dendro.imaging import session as sessions
from dendro.imaging.session import MeasurementSession, ScanMismatchError, SessionError

SHA = "ab" * 32


def make_session(**path_values):
    payload = sessions.new_session(
        sample_id="beam-1",
        name="Beam 1",
        scan={"file_name": "beam.tif", "sha256": SHA, "width": 1000, "height": 400},
        metadata_dpi=1200,
    )
    path = {**sessions.new_path("a", "A", [(0, 10), (900, 10)]), **path_values}
    payload["paths"] = [path]
    return payload


def marks(*positions, **values):
    return [{"position_px": position, **values} for position in positions]


# Saving


def test_failed_save_keeps_the_old_file_and_leaves_nothing_behind(tmp_path, monkeypatch):
    target = tmp_path / "beam.session.json"
    sessions.atomic_write_json(target, {"value": 1})

    def full_disk(*_):
        raise OSError("No space left on device")

    monkeypatch.setattr(sessions.os, "replace", full_disk)
    with pytest.raises(OSError, match="No space"):
        sessions.atomic_write_json(target, {"value": 2})

    assert json.loads(target.read_text()) == {"value": 1}
    assert [item.name for item in tmp_path.iterdir()] == [target.name]


def test_save_flushes_before_it_renames(tmp_path, monkeypatch):
    calls = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(sessions.os, "fsync", lambda fd: (calls.append("flush"), real_fsync(fd))[1])
    monkeypatch.setattr(sessions.os, "replace", lambda a, b: (calls.append("rename"), real_replace(a, b))[1])

    sessions.atomic_write_bytes(tmp_path / "file", b"data")

    assert calls[:2] == ["flush", "rename"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_save_keeps_permissions_and_follows_links(tmp_path):
    target = tmp_path / "real.json"
    target.write_text("{}")
    target.chmod(0o640)
    link = tmp_path / "link.json"
    link.symlink_to(target)

    sessions.atomic_write_json(link, {"value": 2})

    assert link.is_symlink()
    assert json.loads(target.read_text()) == {"value": 2}
    assert target.stat().st_mode & 0o777 == 0o640


def test_save_rejects_numbers_that_json_cannot_hold(tmp_path):
    with pytest.raises(ValueError):
        sessions.atomic_write_json(tmp_path / "file.json", {"value": math.nan})
    assert not list(tmp_path.iterdir())


def test_damaged_files_give_a_clear_error(tmp_path):
    path = tmp_path / "beam.session.json"
    path.write_text('{"schema_version": 3, "paths": [')
    with pytest.raises(SessionError, match="damaged"):
        sessions.read_session(path)
    path.write_text("[]")
    with pytest.raises(SessionError, match="expected a JSON object"):
        sessions.read_session(path)
    with pytest.raises(SessionError, match="Could not read"):
        sessions.read_session(tmp_path / "missing.json")


# Scan identity


def test_scan_check_uses_the_fingerprint_first():
    scan = {"file_name": "beam.tif", "sha256": SHA, "width": 10, "height": 20}
    assert sessions.check_scan(scan, sha256=SHA, width=10, height=20, file_name="renamed.tif") == "verified"
    with pytest.raises(ScanMismatchError, match="different scan"):
        sessions.check_scan(scan, sha256="cd" * 32, width=10, height=20, file_name="beam.tif")


def test_scan_check_opens_older_sessions_as_unverified_unless_something_disagrees():
    scan = {"file_name": "beam.tif", "sha256": None, "width": 10, "height": 20}
    assert sessions.check_scan(scan, sha256=SHA, width=10, height=20, file_name="beam.tif") == "unverified"
    with pytest.raises(ScanMismatchError, match="10 x 20"):
        sessions.check_scan(scan, sha256=SHA, width=20, height=10)
    with pytest.raises(sessions.ScanNameError, match="not from other.tif"):
        sessions.check_scan(scan, sha256=SHA, width=10, height=20, file_name="other.tif")


def test_a_file_that_is_no_session_is_named_as_such():
    with pytest.raises(SessionError, match="does not hold a Dendro session"):
        sessions.upgrade_session({"name": "a list", "items": []})


@pytest.mark.parametrize("name", ["scan.tif", "scan.png", "scan.jpg", "scan.bmp"])
def test_scan_info_reads_resolution_without_truncating_it(tmp_path, name):
    path = tmp_path / name
    Image.fromarray(np.zeros((20, 30), dtype=np.uint8)).save(path, dpi=(1200, 1200))
    info = sessions.read_scan_info(path)
    assert (info.width, info.height, info.bits, info.channels) == (30, 20, 8, 1)
    assert (info.dpi_x, info.dpi_y) == (1200.0, 1200.0)


@pytest.mark.parametrize("name", ["scan.tif", "scan.png"])
def test_scan_info_reads_bit_depth(tmp_path, name):
    path = tmp_path / name
    assert cv2.imwrite(str(path), np.zeros((20, 30, 3), dtype=np.uint16))
    info = sessions.read_scan_info(path)
    assert (info.bits, info.channels) == (16, 3)


def test_scan_info_ignores_placeholder_resolution(tmp_path):
    path = tmp_path / "scan.tif"
    assert cv2.imwrite(str(path), np.zeros((20, 30), dtype=np.uint8))  # OpenCV stores 1 DPI.
    assert sessions.read_scan_info(path).dpi_x is None


def test_scan_info_reads_very_large_headers_and_restores_the_limit(tmp_path):
    path = tmp_path / "large.png"
    limit = Image.MAX_IMAGE_PIXELS
    Image.new("1", (20_000, 9_500)).save(path, dpi=(1200, 1200))
    info = sessions.read_scan_info(path)
    assert (info.width, info.height, info.dpi_x) == (20_000, 9_500, 1200.0)
    assert Image.MAX_IMAGE_PIXELS == limit


def test_scan_info_rejects_files_that_are_not_images(tmp_path):
    path = tmp_path / "notes.tif"
    path.write_text("not an image")
    with pytest.raises(SessionError, match="notes.tif is not an image"):
        sessions.read_scan_info(path)


# Validation


def test_validation_returns_a_complete_clean_copy():
    payload = make_session(boundaries=marks(0, 10.5, 30))
    payload["unknown_field"] = "dropped"
    clean = sessions.validate_session(payload)

    assert "unknown_field" not in clean
    assert clean["paths"][0]["boundaries"][1] == {
        "position_px": 10.5,
        "source": "manual",
        "confidence": None,
        "uncertain": False,
        "checked": False,
        "absent": 0,
    }
    assert clean["paths"][0]["edge"]["outer_edge"] == "unknown"
    assert clean["paths"][0]["last_rings_checked"] is False  # Sessions of earlier versions do not have it.
    assert sessions.validate_session(clean) == clean
    assert json.loads(sessions.session_bytes(clean)) == clean


def detection(**values) -> dict:
    return {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10, **values}


def test_the_detection_keeps_what_the_program_was_not_sure_about():
    payload = make_session(boundaries=marks(0, 10.5, 30))
    payload["paths"][0]["detection"] = detection()
    plain = sessions.validate_session(payload)["paths"][0]["detection"]
    assert (plain["weak_below"], plain["missed"], plain["expected_errors"]) == (0.5, [], None)
    assert (plain["direction_agrees"], plain["swapped"], plain["warnings"]) == (None, False, [])

    missed = [{"start_px": 10.5, "end_px": 30, "probability": 0.4}]
    said = {"direction_agrees": False, "swapped": True, "warnings": ["Low contrast along the path."]}
    payload["paths"][0]["detection"] = detection(weak_below=0.95, missed=missed, expected_errors=2.6, **said)
    clean = sessions.validate_session(payload)
    assert {key: clean["paths"][0]["detection"][key] for key in said} == said
    assert clean["paths"][0]["detection"]["weak_below"] == 0.95
    assert clean["paths"][0]["detection"]["missed"] == missed
    assert clean["paths"][0]["detection"]["expected_errors"] == 2.6
    assert sessions.validate_session(clean) == clean
    payload["paths"][0]["detection"] = detection(expected_errors=-1)
    with pytest.raises(sessions.SessionError, match="expected_errors"):
        sessions.validate_session(payload)


def test_scan_name_never_keeps_a_folder():
    payload = make_session()
    payload["scan"]["file_name"] = "C:\\Users\\someone\\Scans\\beam.tif"
    assert sessions.validate_session(payload)["scan"]["file_name"] == "beam.tif"
    payload["scan"]["file_name"] = "/home/someone/beam.tif"
    assert sessions.validate_session(payload)["scan"]["file_name"] == "beam.tif"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p.update(format="other"), "not a Dendro session"),
        (lambda p: p.update(schema_version=4), "newer version"),
        (lambda p: p.update(schema_version=True), "invalid schema version"),
        (lambda p: p.update(schema_version="3"), "invalid schema version"),
        (lambda p: p.update(revision=-1), "revision"),
        (lambda p: p["sample"].update(id="../../etc"), "lowercase letters"),
        (lambda p: p["sample"].update(id="beam.1"), "lowercase letters"),
        (lambda p: p["sample"].update(name=["x"]), "must be text"),
        (lambda p: p["scan"].update(sha256="xyz"), "fingerprint"),
        (lambda p: p["scan"].update(sha256=None), "cannot be verified"),
        (lambda p: p["scan"].update(width=0), "scan.width"),
        (lambda p: p["scale"].update(dpi=math.nan), "scale.dpi"),
        (lambda p: p["scale"].update(dpi=0), "scale.dpi"),
        (lambda p: p["scale"].update(dpi=None, confirmed=True), "without a value"),
        (lambda p: p["scale"].update(source="guess"), "scale.source"),
        (lambda p: p["scale"].update(calibration={"points": [[1, 1]], "distance_mm": 5}), "two points"),
        (lambda p: p["scale"].update(calibration={"points": [[1, 1], [2, 2]], "distance_mm": 0}), "distance_mm"),
        (lambda p: p["paths"][0].update(points=[[0, 10], [1000, 10]]), "outside the scan"),
        (lambda p: p["paths"][0].update(points=[[0, 10], [5, 10]]), "too short"),
        (lambda p: p["paths"][0].update(points=[[0, 10, 3], [50, 10]]), "limit is 2"),
        (lambda p: p["paths"][0].update(boundaries=marks(5, 5)), "on top of each other"),
        (lambda p: p["paths"][0].update(boundaries=marks(9, 5)), "out of order"),
        (lambda p: p["paths"][0].update(boundaries=marks(5, 901)), "out of range"),
        (lambda p: p["paths"][0].update(boundaries=marks(-1, 5)), "out of range"),
        (lambda p: p["paths"][0].update(boundaries=marks(True, 5)), "must be a number"),
        (lambda p: p["paths"][0].update(boundaries=marks(5, checked=1)), "true or false"),
        (lambda p: p["paths"][0].update(boundaries=marks(5, absent=1.5)), "whole number"),
        (lambda p: p["paths"][0].update(gaps=[{"start_px": 5, "end_px": 5}]), "empty"),
        (
            lambda p: p["paths"][0].update(gaps=[{"start_px": 5, "end_px": 9}, {"start_px": 8, "end_px": 12}]),
            "overlap",
        ),
        (
            lambda p: p["paths"][0].update(gaps=[{"start_px": 5, "end_px": 9}], boundaries=marks(7)),
            "inside a gap",
        ),
        (lambda p: p["paths"][0].update(edge={"outer_edge": "bark?"}), "outer_edge"),
        (lambda p: p["paths"][0].update(detection=detection(weak_below=95)), "weak_below"),
        (
            lambda p: p["paths"][0].update(detection=detection(missed=[{"start_px": 5, "end_px": 901}])),
            "missed.end_px",
        ),
        (lambda p: p["paths"].append(dict(p["paths"][0])), "same id"),
        (lambda p: p.update(paths={}), None),
        (lambda p: p.update(paths="ab"), "must be a list"),
    ],
)
def test_validation_names_what_is_wrong(change, message):
    payload = make_session()
    change(payload)
    if message is None:
        assert sessions.validate_session(payload)["paths"] == []
        return
    with pytest.raises(SessionError, match=message):
        sessions.validate_session(payload)


def test_a_mark_may_sit_on_the_edge_of_a_gap_and_at_both_ends_of_the_path():
    payload = make_session(boundaries=marks(0, 20, 30, 900), gaps=[{"start_px": 20, "end_px": 30, "rings": 2}])
    assert len(sessions.validate_session(payload)["paths"][0]["boundaries"]) == 4


# Rings


def rings(**path_values):
    return sessions.rings_along_path(sessions.validate_session(make_session(**path_values))["paths"][0], 0.1)


def test_widths_follow_the_distance_between_marks():
    (part,) = rings(boundaries=marks(0, 10, 25, 65))
    np.testing.assert_allclose(sessions.ring_widths(part), [1.0, 1.5, 4.0])
    assert [ring.number for ring in part] == [1, 2, 3]
    assert {ring.kind for ring in part} == {"measured"}


def test_a_gap_with_a_known_count_becomes_missing_rings():
    (part,) = rings(boundaries=marks(0, 10, 100, 120), gaps=[{"start_px": 40, "end_px": 60, "rings": 3}])
    np.testing.assert_allclose(sessions.ring_widths(part), [1.0, np.nan, np.nan, np.nan, 2.0])
    assert [ring.kind for ring in part] == ["measured", "missing", "missing", "missing", "measured"]


def test_two_cracks_in_one_ring_are_one_missing_ring():
    gaps = [{"start_px": 40, "end_px": 45, "rings": 1}, {"start_px": 70, "end_px": 75, "rings": 1}]
    (part,) = rings(boundaries=marks(0, 10, 100, 120), gaps=gaps)
    assert [ring.kind for ring in part] == ["measured", "missing", "measured"]


def test_a_gap_with_an_unknown_count_splits_the_series():
    inner, outer = rings(
        boundaries=marks(0, 10, 20, 100, 120, 150),
        gaps=[{"start_px": 40, "end_px": 60, "rings": None}],
    )
    np.testing.assert_allclose(sessions.ring_widths(inner), [1.0, 1.0])
    np.testing.assert_allclose(sessions.ring_widths(outer), [2.0, 3.0])
    assert [ring.number for ring in outer] == [1, 2]


def test_a_gap_that_touches_only_the_edge_of_a_ring_does_not_affect_that_ring():
    (part,) = rings(boundaries=marks(0, 10, 20, 30), gaps=[{"start_px": 10, "end_px": 20, "rings": 1}])
    assert [ring.kind for ring in part] == ["measured", "missing", "measured"]


def test_absent_rings_have_zero_width_between_their_neighbors():
    boundaries = marks(0, 10, 30)
    boundaries[1]["absent"] = 2
    (part,) = rings(boundaries=boundaries)
    np.testing.assert_allclose(sessions.ring_widths(part), [1.0, 0.0, 0.0, 2.0])
    assert [ring.number for ring in part] == [1, 2, 3, 4]


def test_an_absent_mark_without_two_neighbors_adds_nothing():
    boundaries = marks(0, 10, 30, absent=1)
    (part,) = rings(boundaries=boundaries)
    np.testing.assert_allclose(sessions.ring_widths(part), [1.0, 0.0, 2.0])


def test_no_rings_without_two_marks():
    assert rings(boundaries=marks(10)) == []
    assert rings() == []


# Older versions


def old_session(version, **values):
    # Path: 300 px along x, then 400 px down. Bark end first.
    return {
        "image_path": "/scans/beam.tif",
        "dpi": 600,
        "image_shape": [500, 800],
        "path_points": [[10, 20], [310, 20], [310, 420]],
        "ring_boundaries_px": [0, 100, 350, 700],
        "warnings": [],
        "notes": ["Sanded to 400 grit"],
        "is_finalized": True,
        "schema_version": version,
        **values,
    }


@pytest.mark.parametrize("version", [1, 2])
def test_upgrade_turns_the_path_around_and_keeps_the_widths(version):
    payload = old_session(version)
    if version == 2:
        payload["ring_boundaries_mm"] = [index * 25.4 / 600 for index in payload["ring_boundaries_px"]]
    upgraded = sessions.upgrade_session(payload, sample_id="beam-1")

    path = upgraded["paths"][0]
    assert path["points"] == [[310, 420], [310, 20], [10, 20]]
    np.testing.assert_allclose([mark["position_px"] for mark in path["boundaries"]], [0, 350, 600, 700], atol=1e-9)
    assert {mark["source"] for mark in path["boundaries"]} == {"imported"}
    (part,) = sessions.rings_along_path(path, 25.4 / 600)
    np.testing.assert_allclose(sessions.ring_widths(part), np.array([350, 250, 100]) * 25.4 / 600)
    assert upgraded["scan"]["binding"] == "unverified"
    assert upgraded["scan"]["file_name"] == "beam.tif"
    assert (upgraded["scan"]["width"], upgraded["scan"]["height"]) == (800, 500)
    assert upgraded["scale"]["dpi"] == 600
    assert upgraded["scale"]["confirmed"] is False
    assert upgraded["sample"] == {"id": "beam-1", "name": "beam", "wood": "", "notes": "Sanded to 400 grit"}


def test_upgrade_of_a_version_2_draft_uses_the_sample_grid():
    # A path of 9.5 px has 11 samples, so one sample step is 0.95 px.
    payload = old_session(
        2, path_points=[[0, 0], [30, 5]], ring_boundaries_px=[0, 10, 31], is_finalized=False, ring_boundaries_mm=[]
    )
    length = math.hypot(30, 5)
    path = sessions.upgrade_session(payload)["paths"][0]
    spacing = length / math.ceil(length)
    np.testing.assert_allclose(
        [mark["position_px"] for mark in path["boundaries"]], [0, length - 10 * spacing, length], atol=1e-9
    )
    assert not any(mark["checked"] for mark in path["boundaries"])


def test_upgrade_keeps_a_recorded_fingerprint():
    upgraded = sessions.upgrade_session(old_session(2, image_sha256=SHA, metadata_dpi=600.0))
    assert upgraded["scan"]["sha256"] == SHA
    assert upgraded["scan"]["binding"] == "verified"
    assert upgraded["scale"]["metadata_dpi"] == 600.0


def test_upgrade_leaves_current_sessions_alone():
    current = sessions.validate_session(make_session(boundaries=marks(1, 2)))
    assert sessions.upgrade_session(current) == current


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"image_shape": []}, "size of its scan"),
        ({"dpi": 0}, "dpi"),
        ({"ring_boundaries_px": [0, 100, 90]}, "must increase"),
        ({"ring_boundaries_px": [0, 100, 9000]}, "beyond the end"),
        ({"path_points": [[10, 20], [310]]}, "an x and a y"),
        ({"path_points": [[10, 20], [5000, 20]]}, "outside the scan"),
        ({"path_points": "ab"}, "must be a list"),
    ],
)
def test_upgrade_refuses_sessions_that_make_no_sense(values, message):
    with pytest.raises(SessionError, match=message):
        sessions.upgrade_session(old_session(1, **values))


def test_single_path_session_reads_back_what_it_saved(tmp_path):
    path = tmp_path / "beam.session.json"
    original = MeasurementSession(
        image_path="beam.tif",
        dpi=1200,
        image_shape=(400, 1000),
        path_points=[(1, 2), (300, 4)],
        ring_boundaries_px=[1, 20],
        image_sha256=SHA,
        metadata_dpi=1200.0,
    )
    original.save(path)

    loaded = MeasurementSession.from_dict(sessions.read_session(path))

    assert loaded == original
    assert loaded.saved_at
    assert loaded.scan == {"sha256": SHA, "file_name": "beam.tif", "width": 1000, "height": 400}


def test_single_path_reader_points_to_the_workbench_for_newer_sessions():
    with pytest.raises(SessionError, match="dendro workbench"):
        MeasurementSession.from_dict(make_session())
