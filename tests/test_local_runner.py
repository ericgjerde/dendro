"""Contract tests for local known-date suite execution."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dendro.cli.validation import validate_suite
from dendro.imaging.path_sampler import SamplePath, sample_along_path
from dendro.validation.intake import add_local_validation_case, init_local_validation_suite
from dendro.validation.runner import DEFAULT_ERA_END, DEFAULT_ERA_START, run_local_validation_suite


def _make_case(root: Path, *, outcome: str = "supported_dateable") -> tuple[Path, Path]:
    suite_dir = root / "suite"
    init_local_validation_suite(suite_dir)
    case_file = add_local_validation_case(
        suite_dir,
        case_id="case_1",
        label="Case one",
        sample_origin="firewood",
        expected_policy_outcome=outcome,
        known_species_name="Eastern hemlock" if outcome == "supported_dateable" else "White ash",
        known_species_code="TSCA" if outcome == "supported_dateable" else "FRAM",
        known_material_group="hemlock" if outcome == "supported_dateable" else None,
        true_outer_ring_year=2026,
        has_bark_edge=True,
        scan_dpi=300,
    )
    case_dir = case_file.parent
    artifacts = case_dir / "artifacts"
    image = np.full((20, 20), 127, dtype=np.uint8)
    scan_path = artifacts / "scan.tif"
    assert cv2.imwrite(str(scan_path), image)

    points = [[1, 1], [7, 7]]
    boundaries = np.asarray([0, 3, 6, 9], dtype=np.int64)
    profile = sample_along_path(image, SamplePath.from_points(points), dpi=300)
    boundary_positions_mm = profile.positions_mm[boundaries]
    widths = np.diff(boundary_positions_mm)
    exported = widths[::-1]
    session = {
        "schema_version": 2,
        "image_path": "scan.tif",
        "dpi": 300,
        "image_shape": list(image.shape),
        "path_points": points,
        "ring_boundaries_px": boundaries.tolist(),
        "ring_boundaries_mm": boundary_positions_mm.tolist(),
        "ring_widths_mm_bark_to_pith": widths.tolist(),
        "exported_widths_mm_oldest_to_newest": exported.tolist(),
        "measured_orientation": "bark_to_pith",
        "export_orientation": "oldest_to_newest",
        "is_finalized": True,
    }
    (artifacts / "measurement.session.json").write_text(json.dumps(session))
    rows = ["ring_index,width_mm"] + [f"{index},{value:.6f}" for index, value in enumerate(exported, start=1)]
    (artifacts / "measurements.csv").write_text("\n".join(rows) + "\n")
    return suite_dir, case_file


def _analyzer(year: int | None, *, status: str | None = None, calls: list | None = None):
    def analyze(matcher, values, **kwargs):
        if calls is not None:
            calls.append((np.asarray(values).copy(), kwargs))
        actual_status = status or ("inconclusive" if year is None else "recommended")
        candidate = None if year is None else SimpleNamespace(outer_ring_year=year)
        return SimpleNamespace(
            status=actual_status,
            best_candidate=candidate,
            warnings=[],
            diagnostics={
                "era_start": kwargs.get("era_start"),
                "era_end": kwargs.get("era_end"),
                "species_filter": kwargs.get("species_filter"),
                "material_group": kwargs.get("material_group"),
            },
        )

    return analyze


def _reference_dir(root: Path) -> Path:
    path = root / "references"
    path.mkdir(parents=True, exist_ok=True)
    # A minimal RWL sample that the real index can parse: the year ends in
    # column 12 and each line has ten widths.
    (path / "sample.rwl").write_text(
        "".join(
            f"SERIES  {1900 + first}" + "".join(f"{100 + first + i:6d}" for i in range(10)) + "\n"
            for first in (0, 10, 20)
        )
        + "SERIES  1930   999\n"
    )
    return path


def test_default_search_era_is_local_firewood_range():
    assert DEFAULT_ERA_START == 1600
    assert DEFAULT_ERA_END == date.today().year


def test_runner_executes_csv_session_and_scan_boundary_replay(tmp_path: Path):
    suite_dir, _ = _make_case(tmp_path)
    calls: list = []

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        era_start=1600,
        era_end=2026,
        analyzer=_analyzer(2026, calls=calls),
    )

    assert result["summary"]["passed"] == 1
    assert result["summary"]["failed"] == 0
    assert result["configuration"]["known_year_used_to_restrict_search"] is False
    assert result["configuration"]["era_start"] == 1600
    assert result["configuration"]["era_end"] == 2026
    case = result["cases"][0]
    assert set(case["tracks"]) == {"csv", "session", "scan_replay"}
    assert {track["source_kind"] for track in case["tracks"].values()} == {
        "measurement_csv",
        "saved_session_replay",
        "scan_plus_saved_manual_boundaries",
    }
    assert len(calls) == 3
    assert {call[1]["era_start"] for call in calls} == {1600}
    assert {call[1]["era_end"] for call in calls} == {2026}
    assert all(call[1]["species_filter"] == ["TSCA"] for call in calls)
    assert all(call[1]["material_group"] is None for call in calls)
    assert all(call[1]["auto_material"] is False for call in calls)
    np.testing.assert_allclose(calls[0][0], calls[1][0], atol=0.00051)
    np.testing.assert_allclose(calls[0][0], calls[2][0], atol=0.00051)
    legacy_widths = np.diff([0, 3, 6, 9]).astype(np.float64) * (25.4 / 300)
    assert not np.allclose(calls[2][0], legacy_widths[::-1], rtol=0.0, atol=0.00051)
    assert case["tracks"]["csv"]["diagnostics"]["species_filter"] == ["TSCA"]
    assert case["tracks"]["csv"]["diagnostics"]["era_start"] == 1600


def test_scan_replay_keeps_legacy_integer_pixel_interpretation(tmp_path: Path):
    suite_dir, case_file = _make_case(tmp_path)
    artifact_dir = case_file.parent / "artifacts"
    session_path = artifact_dir / "measurement.session.json"
    session = json.loads(session_path.read_text())
    boundaries = np.asarray(session["ring_boundaries_px"], dtype=np.int64)
    legacy_bark_to_pith = np.diff(boundaries).astype(np.float64) * (25.4 / 300)
    legacy_export = legacy_bark_to_pith[::-1]
    session["schema_version"] = 1
    session.pop("ring_boundaries_mm")
    session["ring_widths_mm_bark_to_pith"] = legacy_bark_to_pith.tolist()
    session["exported_widths_mm_oldest_to_newest"] = legacy_export.tolist()
    session_path.write_text(json.dumps(session))
    rows = ["ring_index,width_mm"] + [
        f"{index},{value:.6f}" for index, value in enumerate(legacy_export, start=1)
    ]
    (artifact_dir / "measurements.csv").write_text("\n".join(rows) + "\n")

    calls: list = []
    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        analyzer=_analyzer(2026, calls=calls),
    )

    assert result["summary"]["passed"] == 1
    np.testing.assert_allclose(calls[0][0], legacy_export, atol=0.00051)
    np.testing.assert_allclose(calls[2][0], legacy_export, atol=0.00051)


def test_supported_case_wrong_date_fails_even_when_candidate_is_recommended(tmp_path: Path):
    suite_dir, _ = _make_case(tmp_path)
    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        analyzer=_analyzer(1926, status="recommended"),
    )

    assert result["summary"]["failed"] == 1
    assert result["cases"][0]["status"] == "failed"
    assert result["cases"][0]["tracks"]["csv"]["evaluation"]["error_years"] == -100


def test_unsupported_case_runs_auto_material_and_requires_inconclusive(tmp_path: Path):
    suite_dir, _ = _make_case(tmp_path, outcome="unsupported_inconclusive")
    calls: list = []
    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=("csv",),
        analyzer=_analyzer(None, calls=calls),
    )

    assert result["summary"]["passed"] == 1
    kwargs = calls[0][1]
    assert kwargs["auto_material"] is True
    assert kwargs["species_filter"] is None
    assert kwargs["context"].state == "NH"


def test_unsupported_case_that_returns_a_candidate_fails(tmp_path: Path):
    suite_dir, _ = _make_case(tmp_path, outcome="unsupported_inconclusive")
    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=("csv",),
        analyzer=_analyzer(2026, status="ranked"),
    )

    assert result["summary"]["failed"] == 1


def test_group_only_supported_case_uses_strict_material_group_constraint(tmp_path: Path):
    suite_dir, case_file = _make_case(tmp_path)
    payload = json.loads(case_file.read_text())
    payload["known_species_code"] = ""
    case_file.write_text(json.dumps(payload))
    calls: list = []

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=("csv",),
        analyzer=_analyzer(2026, calls=calls),
    )

    assert result["summary"]["passed"] == 1
    assert calls[0][1]["species_filter"] is None
    assert calls[0][1]["material_group"] == "hemlock"
    assert result["cases"][0]["tracks"]["csv"]["diagnostics"]["material_group"] == "hemlock"


def test_runner_rejects_species_code_outside_declared_material_group(tmp_path: Path):
    suite_dir, case_file = _make_case(tmp_path)
    payload = json.loads(case_file.read_text())
    payload["known_species_code"] = "FRAM"
    case_file.write_text(json.dumps(payload))
    calls: list = []

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=("csv",),
        analyzer=_analyzer(2026, calls=calls),
    )

    assert result["summary"]["failed"] == 1
    assert not calls
    assert "not a member of material group" in result["cases"][0]["tracks"]["csv"]["error"]


def test_measurement_only_is_explicit_and_does_not_claim_scan_coverage(tmp_path: Path):
    suite_dir, _ = _make_case(tmp_path)
    case_dir = suite_dir / "cases" / "case_1" / "artifacts"
    (case_dir / "scan.tif").unlink()
    (case_dir / "measurement.session.json").unlink()

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=("csv",),
        analyzer=_analyzer(2026),
    )

    assert result["summary"]["passed"] == 1
    assert result["configuration"]["tracks"] == ["csv"]
    assert set(result["cases"][0]["tracks"]) == {"csv"}


@pytest.mark.parametrize("track", ["csv", "session"])
def test_validation_rejects_gaps_in_reviewed_manual_measurements(tmp_path: Path, track: str):
    suite_dir, case_file = _make_case(tmp_path)
    artifact_dir = case_file.parent / "artifacts"
    if track == "csv":
        (artifact_dir / "measurements.csv").write_text("ring_index,width_mm\n1,1.905\n2,\n3,2.116\n")
    else:
        session_path = artifact_dir / "measurement.session.json"
        session = json.loads(session_path.read_text())
        session["exported_widths_mm_oldest_to_newest"][1] = float("nan")
        session_path.write_text(json.dumps(session))

    calls: list = []
    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=(track,),
        analyzer=_analyzer(2026, calls=calls),
    )

    assert result["summary"]["failed"] == 1
    assert result["cases"][0]["status"] == "failed"
    assert not calls
    assert any("gap" in error.lower() or "finite" in error.lower() for error in result["cases"][0]["errors"])


def test_full_run_fails_for_missing_required_scan_and_session(tmp_path: Path):
    suite_dir, _ = _make_case(tmp_path)
    case_dir = suite_dir / "cases" / "case_1" / "artifacts"
    (case_dir / "scan.tif").unlink()
    (case_dir / "measurement.session.json").unlink()

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        analyzer=_analyzer(2026),
    )

    assert result["summary"]["failed"] == 1
    assert result["summary"]["track_summary"]["scan_replay"]["failed"] == 1
    assert result["cases"][0]["status"] == "failed"
    assert any(
        "required measurement_session" in error or "required scan_image" in error
        for error in result["cases"][0]["errors"]
    )


def test_runner_rejects_mismatched_csv_and_session_widths(tmp_path: Path):
    suite_dir, case_file = _make_case(tmp_path)
    csv_path = case_file.parent / "artifacts" / "measurements.csv"
    csv_path.write_text("ring_index,width_mm\n1,0.1\n2,0.2\n3,0.3\n")

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        analyzer=_analyzer(2026),
    )

    assert result["summary"]["failed"] == 1
    assert "widths do not match" in result["cases"][0]["errors"][0]


def test_runner_fails_when_declared_case_json_is_missing(tmp_path: Path):
    suite_dir, case_file = _make_case(tmp_path)
    case_file.unlink()

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        analyzer=_analyzer(2026),
    )

    assert result["summary"]["required_cases"] == 1
    assert result["summary"]["failed"] == 1
    assert any("missing case.json" in error for error in result["summary"]["errors"])


def test_empty_suite_fails_as_a_missing_required_case(tmp_path: Path):
    suite_dir = tmp_path / "empty_suite"
    init_local_validation_suite(suite_dir)

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=("csv",),
        analyzer=_analyzer(2026),
    )

    assert result["summary"]["required_cases"] == 1
    assert result["summary"]["failed"] == 1
    assert result["summary"]["pass_rate"] == 0.0
    assert "suite has no cases" in result["summary"]["errors"]


def test_runner_rejects_artifact_path_outside_case_directory(tmp_path: Path):
    suite_dir, case_file = _make_case(tmp_path)
    payload = json.loads(case_file.read_text())
    payload["artifacts"]["measurement_csv"] = "../../outside.csv"
    case_file.write_text(json.dumps(payload))

    result = run_local_validation_suite(
        suite_dir,
        _reference_dir(tmp_path),
        tracks=("csv",),
        analyzer=_analyzer(2026),
    )

    assert result["summary"]["failed"] == 1
    assert "escapes its case directory" in result["cases"][0]["errors"][0]


def test_validate_suite_command_propagates_failure_and_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from dendro.cli import validation as validation_cli

    def fake_run(*args, **kwargs):
        return {
            "suite": {"name": "case suite"},
            "summary": {"passed": 0, "case_count": 1, "failed": 1},
            "cases": [{"status": "failed", "label": "bad case", "errors": ["bad width"], "tracks": {}}],
        }

    monkeypatch.setattr(validation_cli, "run_local_validation_suite", fake_run)
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    report = tmp_path / "report.json"

    from click.testing import CliRunner

    result = CliRunner().invoke(
        validate_suite,
        [str(suite_dir), "--reference", str(suite_dir), "--output", str(report), "--json"],
    )

    assert result.exit_code == 1
    assert json.loads(report.read_text())["summary"]["failed"] == 1
    assert "bad width" in result.output
