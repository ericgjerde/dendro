"""Execute local known-date suites against the production dating policy.

The runner deliberately uses fixed era bounds supplied once for the whole suite.
It never uses a case's known year to narrow its own search.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ..crossdating.matcher import CrossdateMatcher, DatingReport
from ..materials.inference import MaterialInferenceContext
from ..reference.chronology_index import ChronologyIndex
from ..reference.measurements import load_measurement_values
from .intake import (
    EXPECTED_POLICY_OUTCOMES,
    LOCAL_VALIDATION_SCHEMA_VERSION,
    LocalValidationCase,
    load_local_validation_suite,
)

VALIDATION_TOLERANCE_YEARS = 2
# Local firewood and the current regional reference network do not need a
# millennium-wide default search. Keep the end aligned with the current year;
# callers can choose a wider fixed interval explicitly when their evidence
# warrants it.
DEFAULT_ERA_START = 1600
DEFAULT_ERA_END = date.today().year
DEFAULT_WIDTH_TOLERANCE_MM = 0.00051
VALID_TRACKS = ("csv", "session", "scan_replay")


def _safe_artifact(case: LocalValidationCase, key: str) -> Path:
    """Resolve a case artifact and reject paths that leave its case directory."""
    raw_path = case.artifacts.get(key)
    if not raw_path:
        raise ValueError(f"case {case.case_id}: artifact path for {key} is missing")
    case_dir = Path(case.case_dir).resolve()
    artifact_path = (case_dir / raw_path).resolve()
    try:
        artifact_path.relative_to(case_dir)
    except ValueError as exc:
        raise ValueError(f"case {case.case_id}: artifact {key} escapes its case directory") from exc
    if not artifact_path.is_file():
        raise FileNotFoundError(f"case {case.case_id}: required {key} artifact not found at {artifact_path}")
    return artifact_path


def _read_session(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read measurement session {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"measurement session {path} must contain a JSON object")
    return payload


def _scan_boundary_replay(case: LocalValidationCase, session_path: Path, scan_path: Path) -> np.ndarray:
    """Reconstruct the saved manual measurements against the supplied scan.

    This verifies that the saved, manually reviewed boundary positions still
    map to the same widths on the scan artifact. It does not auto-detect rings.
    """
    payload = _read_session(session_path)
    if not payload.get("is_finalized", False):
        raise ValueError("measurement session is not finalized")
    recorded_image = payload.get("image_path")
    if not recorded_image:
        raise ValueError("measurement session does not record its source image")
    if Path(str(recorded_image)).name != scan_path.name:
        raise ValueError(
            f"measurement session records {Path(str(recorded_image)).name}, but case scan is {scan_path.name}"
        )

    try:
        raw_dpi = float(payload["dpi"])
        raw_points = np.asarray(payload["path_points"], dtype=np.float64)
        raw_boundaries = np.asarray(payload["ring_boundaries_px"], dtype=np.float64)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"measurement session lacks a valid DPI, path, or ring boundaries: {exc}") from exc
    if not np.isfinite(raw_dpi) or raw_dpi <= 0 or raw_dpi != np.floor(raw_dpi):
        raise ValueError("measurement session DPI must be a positive integer")
    dpi = int(raw_dpi)
    if (
        raw_points.ndim != 2
        or raw_points.shape[1] != 2
        or not np.isfinite(raw_points).all()
        or not np.equal(raw_points, np.floor(raw_points)).all()
    ):
        raise ValueError("measurement session path points must be finite integer image coordinates")
    points = [(int(x), int(y)) for x, y in raw_points]
    if (
        raw_boundaries.ndim != 1
        or not np.isfinite(raw_boundaries).all()
        or not np.equal(raw_boundaries, np.floor(raw_boundaries)).all()
    ):
        raise ValueError("measurement session boundaries must be finite integer sample positions")
    boundaries = raw_boundaries.astype(np.int64)
    if dpi <= 0:
        raise ValueError("measurement session DPI must be positive")
    if case.scan_dpi is not None and case.scan_dpi != dpi:
        raise ValueError(f"case records {case.scan_dpi} DPI but measurement session records {dpi} DPI")
    if len(points) < 2 or len(boundaries) < 2:
        raise ValueError("measurement session requires a path and at least two reviewed boundaries")
    if np.any(np.diff(boundaries) <= 0):
        raise ValueError("measurement session boundaries must be strictly increasing")

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - OpenCV is a declared dependency
        raise RuntimeError("OpenCV is required to replay scan boundary measurements") from exc

    image = cv2.imread(str(scan_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not decode scan image {scan_path}")
    height, width = image.shape[:2]
    raw_shape = payload.get("image_shape")
    if raw_shape is not None and tuple(int(value) for value in raw_shape[:2]) != (height, width):
        raise ValueError("scan dimensions do not match the dimensions recorded in the measurement session")
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if any(x < 0 or x >= width or y < 0 or y >= height for x, y in points):
        raise ValueError("measurement path contains points outside the scan image")

    from ..imaging.path_sampler import SamplePath, sample_along_path

    path = SamplePath.from_points(points)
    profile = sample_along_path(image, path, dpi=dpi)
    if int(boundaries[-1]) >= len(profile.intensities):
        raise ValueError("measurement boundary falls outside the sampled scan path")
    if int(boundaries[0]) < 0:
        raise ValueError("measurement boundary falls outside the sampled scan path")

    boundary_positions_mm = profile.positions_mm[boundaries]
    precise_positions = payload.get("ring_boundaries_mm")
    try:
        schema_version = int(payload.get("schema_version", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("measurement session has an invalid schema_version") from exc
    if schema_version >= 2 or precise_positions is not None:
        if precise_positions is None:
            raise ValueError("version 2 measurement session is missing ring_boundaries_mm")
        try:
            recorded_positions_mm = np.asarray(precise_positions, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("measurement session has invalid ring_boundaries_mm") from exc
        if (
            recorded_positions_mm.shape != boundaries.shape
            or not np.isfinite(recorded_positions_mm).all()
            or np.any(np.diff(recorded_positions_mm) <= 0)
        ):
            raise ValueError("measurement session ring_boundaries_mm must be finite and strictly increasing")
        if not np.allclose(
            recorded_positions_mm,
            boundary_positions_mm,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("saved ring_boundaries_mm do not match the path and scan DPI")
        widths_bark_to_pith = np.diff(recorded_positions_mm)
    else:
        # Version 1 sessions interpreted their integer sample indices as pixel
        # distances, including for diagonal paths. Preserve that result so
        # existing reviewed sessions remain reproducible.
        widths_bark_to_pith = np.diff(boundaries).astype(np.float64) * (25.4 / dpi)
    exported = widths_bark_to_pith[::-1]

    recorded_bark_to_pith = payload.get("ring_widths_mm_bark_to_pith")
    recorded_export = payload.get("exported_widths_mm_oldest_to_newest")
    if recorded_bark_to_pith is None or recorded_export is None:
        raise ValueError("measurement session is missing its saved width arrays")
    for label, recorded, reconstructed in (
        ("bark-to-pith", recorded_bark_to_pith, widths_bark_to_pith),
        ("oldest-to-newest", recorded_export, exported),
    ):
        values = np.asarray(recorded, dtype=np.float64)
        if values.shape != reconstructed.shape or not np.allclose(
            values, reconstructed, rtol=0.0, atol=DEFAULT_WIDTH_TOLERANCE_MM
        ):
            raise ValueError(f"saved {label} widths do not match reviewed boundaries and scan DPI")
    return exported


def _case_excluded_references(case: LocalValidationCase, reference_dir: Path) -> tuple[list[str], set[str]]:
    """Read explicit source-file exclusions recorded in case.json."""
    payload = _read_session(Path(case.case_file))
    raw = payload.get("reference_exclusions", [])
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ValueError(f"case {case.case_id}: reference_exclusions must be a list of paths")

    root = reference_dir.resolve()
    exclusions: set[str] = set()
    for item in raw:
        candidate = Path(item)
        resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"case {case.case_id}: reference exclusion is outside reference_dir") from exc
        if not resolved.is_file():
            raise FileNotFoundError(
                f"case {case.case_id}: excluded reference file does not exist: {resolved}"
            )
        exclusions.add(str(resolved))
    return sorted(exclusions), exclusions


def _matcher_for_case(
    base_index: ChronologyIndex, case: LocalValidationCase
) -> tuple[CrossdateMatcher, list[str]]:
    reference_dir = Path(base_index.data_dir or ".").resolve()
    exclusion_paths, exclusions = _case_excluded_references(case, reference_dir)
    if not exclusions:
        return CrossdateMatcher(index=base_index), exclusion_paths

    from ..crossdating.matcher import CrossdateMatcher as Matcher

    family_names: set[str] = set()
    family_exclusions = {
        entry.filepath for entry in base_index.entries if str(Path(entry.filepath).resolve()) in exclusions
    }
    family_normalized = {
        Matcher(index=base_index)._normalize_reference_family(entry.site_name)
        for entry in base_index.entries
        if str(Path(entry.filepath).resolve()) in exclusions
    }
    if not family_normalized:
        raise ValueError(f"case {case.case_id}: no indexed entry found for reference exclusion")

    reduced = ChronologyIndex()
    matcher_for_names = Matcher(index=base_index)
    for entry in base_index.entries:
        if str(Path(entry.filepath).resolve()) in family_exclusions:
            continue
        if matcher_for_names._normalize_reference_family(entry.site_name) in family_normalized:
            family_names.add(entry.site_name)
            continue
        reduced._add_entry(entry)
    return CrossdateMatcher(index=reduced), exclusion_paths + sorted(family_names)


def _candidate_year(report: DatingReport | dict[str, Any]) -> int | None:
    if isinstance(report, dict):
        best = report.get("best_candidate")
        return (
            int(best["outer_ring_year"])
            if isinstance(best, dict) and best.get("outer_ring_year") is not None
            else None
        )
    candidate = report.best_candidate
    return int(candidate.outer_ring_year) if candidate is not None else None


def _report_status(report: DatingReport | dict[str, Any]) -> str:
    return str(report.get("status", "inconclusive") if isinstance(report, dict) else report.status)


def _report_warnings(report: DatingReport | dict[str, Any]) -> list[str]:
    if isinstance(report, dict):
        return list(report.get("warnings", []))
    return list(getattr(report, "warnings", []))


def _report_diagnostics(report: DatingReport | dict[str, Any]) -> dict[str, Any]:
    if isinstance(report, dict):
        diagnostics = report.get("diagnostics", {})
    else:
        report_dict = report.to_dict() if hasattr(report, "to_dict") else {}
        diagnostics = report_dict.get("diagnostics", getattr(report, "diagnostics", {}))
    return dict(diagnostics) if isinstance(diagnostics, dict) else {}


def _require_complete_measurements(values: np.ndarray, *, track: str) -> np.ndarray:
    """Require reviewed validation inputs to have a value at every position."""
    if not np.isfinite(values).all():
        gap_positions = (np.flatnonzero(~np.isfinite(values))[:5] + 1).tolist()
        shown = ", ".join(map(str, gap_positions))
        suffix = "..." if np.count_nonzero(~np.isfinite(values)) > len(gap_positions) else ""
        raise ValueError(
            f"{track} measurements contain gaps at ring position(s) {shown}{suffix}; "
            "local validation requires complete reviewed measurements"
        )
    return values


def _run_analysis(
    analyzer: Callable[..., DatingReport],
    matcher: CrossdateMatcher,
    case: LocalValidationCase,
    values: np.ndarray,
    *,
    era_start: int,
    era_end: int,
    top_n: int,
) -> DatingReport:
    if case.expected_policy_outcome == "unsupported_inconclusive":
        context = MaterialInferenceContext(
            town=case.town,
            state=case.state,
            built_year_range=case.built_year_range,
            member_type=case.member_type,
        )
        return analyzer(
            matcher,
            values,
            sample_name=case.case_id,
            has_bark_edge=case.has_bark_edge,
            orientation="oldest_to_newest",
            species_filter=None,
            state_filter=None,
            era_start=era_start,
            era_end=era_end,
            auto_material=True,
            context=context,
            top_n=top_n,
        )

    from ..materials.catalog import material_group_species

    material_group = case.known_material_group or None
    species_filter = [case.known_species_code] if case.known_species_code else None
    if species_filter and material_group:
        group_species = material_group_species(material_group)
        if case.known_species_code not in group_species:
            raise ValueError(
                f"known species code {case.known_species_code!r} is not a member of "
                f"material group {material_group!r}"
            )
    if not species_filter and not material_group:
        raise ValueError("supported_dateable cases need a known species code or a supported material group")
    if species_filter:
        # A verified species code is the narrowest constraint; the group is
        # retained as provenance and checked above, but is not sent as a
        # second mutually-exclusive analyzer constraint.
        material_group = None
    return analyzer(
        matcher,
        values,
        sample_name=case.case_id,
        has_bark_edge=case.has_bark_edge,
        orientation="oldest_to_newest",
        species_filter=species_filter,
        state_filter=None,
        era_start=era_start,
        era_end=era_end,
        material_group=material_group,
        auto_material=False,
        context=None,
        top_n=top_n,
    )


def _evaluate_outcome(
    case: LocalValidationCase, report: DatingReport | dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    status = _report_status(report)
    year = _candidate_year(report)
    if case.expected_policy_outcome == "unsupported_inconclusive":
        passed = status == "inconclusive" and year is None
        return passed, {
            "status": status,
            "candidate_outer_ring_year": year,
            "required": "inconclusive with no candidate",
        }

    error = (
        year - case.true_outer_ring_year
        if year is not None and case.true_outer_ring_year is not None
        else None
    )
    passed = (
        status in {"recommended", "ranked"} and error is not None and abs(error) <= VALIDATION_TOLERANCE_YEARS
    )
    return passed, {
        "status": status,
        "candidate_outer_ring_year": year,
        "expected_outer_ring_year": case.true_outer_ring_year,
        "error_years": error,
        "required": f"candidate within ±{VALIDATION_TOLERANCE_YEARS} years and status recommended or ranked",
        "recommended": status == "recommended",
    }


def run_local_validation_suite(
    suite_path: str | Path,
    reference_dir: str | Path,
    *,
    era_start: int = DEFAULT_ERA_START,
    era_end: int = DEFAULT_ERA_END,
    tracks: Iterable[str] = VALID_TRACKS,
    top_n: int = 10,
    analyzer: Callable[..., DatingReport] | None = None,
) -> dict[str, Any]:
    """Run every required suite case using fixed, leakage-safe era bounds.

    ``csv`` uses the exported measurements, ``session`` replays the canonical
    widths stored in the saved session, and ``scan_replay`` reconstructs widths
    from the scan plus its saved, manually reviewed boundary coordinates.
    Version 2 sessions retain fractional path-distance coordinates; version 1
    sessions preserve their integer sample-index interpretation.
    """
    if era_end < era_start:
        raise ValueError("era_end must be greater than or equal to era_start")
    selected_tracks = tuple(dict.fromkeys(tracks))
    if not selected_tracks or any(track not in VALID_TRACKS for track in selected_tracks):
        raise ValueError(f"tracks must be chosen from: {', '.join(VALID_TRACKS)}")
    if "scan_replay" in selected_tracks and "session" not in selected_tracks:
        raise ValueError("scan_replay requires the session track")
    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    suite = load_local_validation_suite(suite_path)
    suite_file_payload = _read_session(Path(suite.suite_file))
    declared_case_ids = list(suite_file_payload.get("case_ids", []))
    cases_by_id = {case.case_id: case for case in suite.cases}
    missing_declared = [case_id for case_id in declared_case_ids if case_id not in cases_by_id]

    errors: list[str] = []
    results: list[dict[str, Any]] = []
    if not suite.cases:
        errors.append("suite has no cases")
    if missing_declared:
        errors.extend(f"required case {case_id!r} is missing case.json" for case_id in missing_declared)

    if analyzer is None:
        from ..analysis import analyze_sample

        analyzer = analyze_sample

    reference_root = Path(reference_dir).resolve()
    if not reference_root.is_dir():
        raise FileNotFoundError(f"reference directory does not exist: {reference_root}")
    base_index = ChronologyIndex(reference_root, allow_remote_metadata=False)
    if len(base_index) == 0:
        raise ValueError(f"no usable references found in {reference_root}")

    track_summary: dict[str, dict[str, int]] = {
        track: {"required": 0, "passed": 0, "failed": 0} for track in selected_tracks
    }

    for case in suite.cases:
        for track in selected_tracks:
            track_summary[track]["required"] += 1
        case_result: dict[str, Any] = {
            "case_id": case.case_id,
            "label": case.label,
            "expected_policy_outcome": case.expected_policy_outcome,
            "expected_outer_ring_year": case.true_outer_ring_year,
            "known_species_code": case.known_species_code,
            "known_material_group": case.known_material_group or None,
            "status": "failed",
            "tracks": {},
            "errors": [],
        }
        if case.expected_policy_outcome not in EXPECTED_POLICY_OUTCOMES:
            case_result["errors"].append(f"unsupported expected outcome {case.expected_policy_outcome!r}")
        readiness = case.readiness()
        if not readiness["metadata_ready"]:
            case_result["errors"].append("metadata incomplete: " + ", ".join(readiness["missing_metadata"]))

        needed_keys = {
            "csv": "measurement_csv",
            "session": "measurement_session",
            "scan_replay": "scan_image",
        }
        paths: dict[str, Path] = {}
        if not case_result["errors"]:
            for track in selected_tracks:
                try:
                    paths[track] = _safe_artifact(case, needed_keys[track])
                except (OSError, ValueError) as exc:
                    case_result["errors"].append(str(exc))

        if not case_result["errors"]:
            try:
                matcher, excluded_references = _matcher_for_case(base_index, case)
                case_result["excluded_reference_families"] = excluded_references

                values_by_track: dict[str, np.ndarray] = {}
                if "csv" in selected_tracks:
                    values_by_track["csv"] = _require_complete_measurements(
                        load_measurement_values(paths["csv"]), track="csv"
                    )
                if "session" in selected_tracks:
                    session_payload = _read_session(paths["session"])
                    if not session_payload.get("is_finalized", False):
                        raise ValueError("measurement session is not finalized")
                    values_by_track["session"] = _require_complete_measurements(
                        load_measurement_values(paths["session"]), track="session"
                    )
                if "scan_replay" in selected_tracks:
                    values_by_track["scan_replay"] = _require_complete_measurements(
                        _scan_boundary_replay(case, paths["session"], paths["scan_replay"]),
                        track="scan_replay",
                    )

                if len(values_by_track) > 1:
                    baseline_name = next(iter(values_by_track))
                    baseline = values_by_track[baseline_name]
                    for track, values in values_by_track.items():
                        if values.shape != baseline.shape or not np.allclose(
                            values, baseline, rtol=0.0, atol=DEFAULT_WIDTH_TOLERANCE_MM, equal_nan=True
                        ):
                            raise ValueError(f"{track} widths do not match {baseline_name} widths")

                for track, values in values_by_track.items():
                    try:
                        report = _run_analysis(
                            analyzer,
                            matcher,
                            case,
                            values,
                            era_start=era_start,
                            era_end=era_end,
                            top_n=top_n,
                        )
                        passed, evaluation = _evaluate_outcome(case, report)
                        case_result["tracks"][track] = {
                            "status": "passed" if passed else "failed",
                            "source_kind": {
                                "csv": "measurement_csv",
                                "session": "saved_session_replay",
                                "scan_replay": "scan_plus_saved_manual_boundaries",
                            }[track],
                            "measurement_count": int(len(values)),
                            "evaluation": evaluation,
                            "warnings": _report_warnings(report),
                            "diagnostics": _report_diagnostics(report),
                        }
                    except Exception as exc:  # A required track failure must make the suite fail.
                        case_result["tracks"][track] = {"status": "failed", "error": str(exc)}
                        case_result["errors"].append(f"{track} analysis failed: {exc}")
            except Exception as exc:
                case_result["errors"].append(str(exc))

        tracks_passed = bool(case_result["tracks"]) and all(
            case_result["tracks"].get(track, {}).get("status") == "passed" for track in selected_tracks
        )
        for track in selected_tracks:
            status = case_result["tracks"].get(track, {}).get("status")
            if status == "passed":
                track_summary[track]["passed"] += 1
            elif track_summary[track]["required"] and status != "passed":
                track_summary[track]["failed"] += 1
        case_result["status"] = "passed" if tracks_passed and not case_result["errors"] else "failed"
        results.append(case_result)

    passed_cases = sum(result["status"] == "passed" for result in results)
    empty_suite_failure = not suite.cases and not missing_declared
    failed_cases = (
        sum(result["status"] == "failed" for result in results)
        + len(missing_declared)
        + int(empty_suite_failure)
    )
    case_count = len(suite.cases) + len(missing_declared) + int(empty_suite_failure)
    return {
        "schema_version": LOCAL_VALIDATION_SCHEMA_VERSION,
        "suite": suite.to_dict(),
        "configuration": {
            "reference_dir": str(reference_root),
            "reference_count": len(base_index),
            "reference_fingerprint": getattr(base_index, "fingerprint", None),
            "era_start": int(era_start),
            "era_end": int(era_end),
            "tracks": list(selected_tracks),
            "top_n": int(top_n),
            "date_tolerance_years": VALIDATION_TOLERANCE_YEARS,
            "known_year_used_to_restrict_search": False,
        },
        "summary": {
            "case_count": case_count,
            "required_cases": case_count,
            "passed": passed_cases,
            "failed": failed_cases,
            "pass_rate": passed_cases / case_count if case_count else 0.0,
            "track_summary": track_summary,
            "errors": errors,
        },
        "cases": results,
    }
