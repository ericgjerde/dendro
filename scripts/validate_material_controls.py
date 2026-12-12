"""Stress-test material inference and dating on held-out RWL windows.

The regional cases are 79-ring windows for 1701–1779, extracted from every
indexed RWL file. Each case is evaluated after excluding every reference in
the source's normalized site-name family. The shuffled BP7S cases are negative
controls and are reported separately from unsupported species/materials.

Run from the repository root, for example:

    python scripts/validate_material_controls.py --output /tmp/material-controls.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_DIR = REPOSITORY_ROOT / "data" / "reference"
DEFAULT_BP7S_PATH = REPOSITORY_ROOT / "tests" / "fixtures" / "walpole" / "bp7s_measurements.csv"
WINDOW_START_YEAR = 1701
WINDOW_END_YEAR = 1779
WINDOW_LENGTH = WINDOW_END_YEAR - WINDOW_START_YEAR + 1
CONTEXT_BUILT_YEAR_RANGE = (1760, 1800)
CONTEXT_ERA_START = CONTEXT_BUILT_YEAR_RANGE[0] - 25
CONTEXT_ERA_END = CONTEXT_BUILT_YEAR_RANGE[1] + 25
DEFAULT_SEED = 421
DEFAULT_SHUFFLE_TRIALS = 100
DATE_TOLERANCE_YEARS = 2


@dataclass(frozen=True)
class RegionalWindow:
    """One complete regional reference-series window with its source metadata."""

    case_id: str
    filepath: str
    site_id: str
    site_name: str
    site_family: str
    series_id: str
    species_code: str
    expected_material: str | None
    values: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "filepath": self.filepath,
            "site_id": self.site_id,
            "site_name": self.site_name,
            "normalized_site_family": self.site_family,
            "series_id": self.series_id,
            "species_code": self.species_code,
            "expected_material": self.expected_material,
            "window_start_year": WINDOW_START_YEAR,
            "window_end_year": WINDOW_END_YEAR,
            "window_length": int(len(self.values)),
        }


def extract_complete_window(
    series: Any,
    *,
    start_year: int = WINDOW_START_YEAR,
    end_year: int = WINDOW_END_YEAR,
) -> tuple[np.ndarray | None, str | None]:
    """Return an exact, finite, positive calendar window or its exclusion reason."""
    if end_year < start_year:
        raise ValueError("end_year must be greater than or equal to start_year")
    if series.start_year > start_year or series.end_year < end_year:
        return None, "does_not_cover_window"
    values = np.asarray(series.values, dtype=np.float64)
    first = start_year - int(series.start_year)
    stop = end_year - int(series.start_year) + 1
    window = values[first:stop]
    if window.size != end_year - start_year + 1:
        return None, "does_not_cover_window"
    if not np.isfinite(window).all():
        return None, "missing_or_nonfinite_width"
    if np.any(window <= 0.0):
        return None, "nonpositive_width"
    return window.copy(), None


def _material_outcome(expected: str, recommendation: str | None) -> str:
    if recommendation is None:
        return "abstained"
    return "correct" if recommendation == expected else "false"


def _dating_summary(report: Any, true_outer_year: int = WINDOW_END_YEAR) -> dict[str, Any]:
    best = report.best_candidate
    year = int(best.outer_ring_year) if best is not None else None
    error = year - true_outer_year if year is not None else None
    return {
        "status": report.status,
        "best_outer_ring_year": year,
        "error_years": error,
        "within_two_years": error is not None and abs(error) <= DATE_TOLERANCE_YEARS,
        "recommended": report.status == "recommended" and best is not None,
        "recommended_correct": (
            report.status == "recommended" and error is not None and abs(error) <= DATE_TOLERANCE_YEARS
        ),
    }


def _resolved_material_inference(report: Any) -> dict[str, Any] | None:
    if report.material_inference is None:
        return None
    if isinstance(report.material_inference, dict):
        return report.material_inference
    return report.material_inference.to_dict()


def _collect_regional_windows(
    reference_dir: Path, matcher: Any
) -> tuple[list[RegionalWindow], dict[str, Any]]:
    """Parse each RWL on disk and classify every series spanning the target years."""
    from dendro.materials.catalog import infer_material_group_from_species
    from dendro.reference.tucson_parser import parse_rwl_file

    entries_by_file: dict[Path, list[Any]] = defaultdict(list)
    for entry in matcher.index.entries:
        if entry.file_type.lower() == "rwl":
            entries_by_file[Path(entry.filepath).resolve()].append(entry)

    paths = sorted(path.resolve() for path in reference_dir.rglob("*.rwl"))
    windows: list[RegionalWindow] = []
    parsed_series_count = 0
    rejected_series: Counter[str] = Counter()
    files_without_index_entry: list[str] = []
    parse_errors: list[dict[str, str]] = []
    unsupported_windows: list[dict[str, Any]] = []

    for filepath in paths:
        entries = entries_by_file.get(filepath, [])
        if not entries:
            files_without_index_entry.append(str(filepath))
            continue
        try:
            parsed = parse_rwl_file(filepath)
        except Exception as exc:
            parse_errors.append({"filepath": str(filepath), "error": str(exc)})
            continue

        # A raw RWL can have one or more manifest rows in unusual corpora. Keep
        # all index metadata matches deterministic and avoid analyzing a series
        # against duplicate file entries.
        entry = sorted(entries, key=lambda item: (item.site_id, item.species, item.site_name))[0]
        family = matcher._normalize_reference_family(entry.site_name)
        for series_id, series in sorted(parsed.series.items()):
            parsed_series_count += 1
            values, reason = extract_complete_window(series)
            if values is None:
                rejected_series[reason or "unknown"] += 1
                continue
            species_code = str(entry.species or "").strip().upper()
            material = infer_material_group_from_species(species_code) or None
            case = RegionalWindow(
                case_id=f"{entry.site_id}:{series_id}:{WINDOW_START_YEAR}-{WINDOW_END_YEAR}",
                filepath=str(filepath),
                site_id=entry.site_id,
                site_name=entry.site_name,
                site_family=family,
                series_id=series_id,
                species_code=species_code,
                expected_material=material,
                values=values,
            )
            if material is None:
                unsupported_windows.append(
                    {**case.to_dict(), "reason": "species_not_mapped_to_a_material_group"}
                )
            else:
                windows.append(case)

    return windows, {
        "rwl_files_on_disk": len(paths),
        "rwl_files_indexed": len(entries_by_file),
        "files_without_index_entry": files_without_index_entry,
        "parse_errors": parse_errors,
        "parsed_series_count": parsed_series_count,
        "complete_positive_window_count": len(windows) + len(unsupported_windows),
        "eligible_mapped_window_count": len(windows),
        "unsupported_window_count": len(unsupported_windows),
        "unsupported_by_species": dict(
            sorted(Counter(item["species_code"] for item in unsupported_windows).items())
        ),
        "rejected_series_by_reason": dict(sorted(rejected_series.items())),
        "unsupported_cases": unsupported_windows,
    }


def _held_out_matcher(index: Any, base_matcher: Any, family: str) -> tuple[Any, int]:
    """Build an indexed view excluding the full normalized source site family."""
    retained = [
        entry
        for entry in index.entries
        if base_matcher._normalize_reference_family(entry.site_name) != family
    ]
    excluded_count = len(index.entries) - len(retained)
    if excluded_count < 1:
        raise ValueError(f"no indexed reference matched source family {family!r}")
    return type(base_matcher)(index=index.subset(retained)), excluded_count


def _new_group_aggregate() -> dict[str, Any]:
    return {
        "window_count": 0,
        "top_material_counts": Counter(),
        "top_material_correct_count": 0,
        "recommendations": Counter(),
        "auto_path_recommendations": Counter(),
        "auto_path_statuses": Counter(),
        "oracle_group_dating_statuses": Counter(),
        "oracle_group_dates_within_two_years": 0,
        "oracle_group_recommended_correct_dates": 0,
    }


def _finish_group_aggregate(aggregate: dict[str, Any]) -> dict[str, Any]:
    return {
        "window_count": int(aggregate["window_count"]),
        "top_material_counts": dict(sorted(aggregate["top_material_counts"].items())),
        "top_material_correct_count": int(aggregate["top_material_correct_count"]),
        "top_material_accuracy": (
            aggregate["top_material_correct_count"] / aggregate["window_count"]
            if aggregate["window_count"]
            else None
        ),
        "recommendations": {
            outcome: int(aggregate["recommendations"].get(outcome, 0))
            for outcome in ("correct", "false", "abstained")
        },
        "auto_path_recommendations": {
            outcome: int(aggregate["auto_path_recommendations"].get(outcome, 0))
            for outcome in ("correct", "false", "abstained")
        },
        "auto_path_statuses": dict(sorted(aggregate["auto_path_statuses"].items())),
        "oracle_group_dating_statuses": dict(sorted(aggregate["oracle_group_dating_statuses"].items())),
        "oracle_group_dates_within_two_years": int(aggregate["oracle_group_dates_within_two_years"]),
        "oracle_group_recommended_correct_dates": int(aggregate["oracle_group_recommended_correct_dates"]),
    }


def run_study(
    reference_dir: str | Path = DEFAULT_REFERENCE_DIR,
    bp7s_path: str | Path = DEFAULT_BP7S_PATH,
    *,
    seed: int = DEFAULT_SEED,
    shuffle_trials: int = DEFAULT_SHUFFLE_TRIALS,
    progress: bool = False,
) -> dict[str, Any]:
    """Run held-out regional windows plus shuffled negative controls."""
    from dendro.analysis import analyze_materials, analyze_sample
    from dendro.crossdating.matcher import CrossdateMatcher
    from dendro.materials.catalog import SUPPORTED_MATERIAL_GROUPS
    from dendro.materials.inference import MaterialInferenceContext
    from dendro.materials.walpole import load_walpole_profile
    from dendro.reference.chronology_index import ChronologyIndex
    from dendro.reference.measurements import load_measurement_values

    reference_root = Path(reference_dir).resolve()
    if not reference_root.is_dir():
        raise FileNotFoundError(f"reference directory does not exist: {reference_root}")
    if shuffle_trials < 0:
        raise ValueError("shuffle_trials must be nonnegative")

    index = ChronologyIndex(reference_root, allow_remote_metadata=False)
    base_matcher = CrossdateMatcher(index=index)
    windows, corpus = _collect_regional_windows(reference_root, base_matcher)
    profile = load_walpole_profile()
    context = MaterialInferenceContext(
        town="Walpole",
        state="NH",
        built_year_range=CONTEXT_BUILT_YEAR_RANGE,
        member_type="frame",
        profile_id=profile.profile_id,
    )
    groups = {group: _new_group_aggregate() for group in SUPPORTED_MATERIAL_GROUPS}
    excluded_family_counts: Counter[str] = Counter()
    matcher_cache: dict[str, Any] = {}
    case_results: list[dict[str, Any]] = []
    material_outcomes: Counter[str] = Counter()
    auto_material_outcomes: Counter[str] = Counter()
    oracle_dating_statuses: Counter[str] = Counter()
    oracle_dates_within_two_years = 0
    oracle_recommended_correct_dates = 0

    for case_number, case in enumerate(windows, start=1):
        matcher = matcher_cache.get(case.site_family)
        if matcher is None:
            matcher, excluded_count = _held_out_matcher(index, base_matcher, case.site_family)
            matcher_cache[case.site_family] = matcher
            excluded_family_counts[case.site_family] = excluded_count

        material_report = analyze_materials(
            matcher,
            case.values,
            sample_name=case.case_id,
            context=context,
            has_bark_edge=False,
            orientation="auto",
            era_start=None,
            era_end=None,
            top_n=5,
            min_overlap=30,
        )
        top_candidate = material_report.candidates[0] if material_report.candidates else None
        top_material = top_candidate.material_group if top_candidate else None
        recommendation = material_report.recommended_material
        material_outcome = _material_outcome(case.expected_material or "", recommendation)
        material_outcomes[material_outcome] += 1

        # Exercise the public automatic-selection path and compare its embedded
        # inference result with the direct material report above.
        auto_report = analyze_sample(
            matcher,
            case.values,
            sample_name=case.case_id,
            has_bark_edge=False,
            orientation="auto",
            auto_material=True,
            context=context,
            era_start=None,
            era_end=None,
            top_n=10,
            min_overlap=30,
        )
        embedded = _resolved_material_inference(auto_report)
        auto_recommendation = embedded.get("recommended_material") if embedded is not None else None
        auto_outcome = _material_outcome(case.expected_material or "", auto_recommendation)
        auto_material_outcomes[auto_outcome] += 1

        # This separate constrained date run measures calendar matching when
        # the source wood group is known from the manifest. It is an oracle
        # control, not an automatic material-selection result.
        oracle_report = analyze_sample(
            matcher,
            case.values,
            sample_name=case.case_id,
            has_bark_edge=False,
            orientation="auto",
            material_group=case.expected_material,
            era_start=CONTEXT_ERA_START,
            era_end=CONTEXT_ERA_END,
            top_n=10,
            min_overlap=30,
        )
        oracle_dating = _dating_summary(oracle_report)
        oracle_dating_statuses[oracle_report.status] += 1
        oracle_dates_within_two_years += int(oracle_dating["within_two_years"])
        oracle_recommended_correct_dates += int(oracle_dating["recommended_correct"])

        group_aggregate = groups[case.expected_material or ""]
        group_aggregate["window_count"] += 1
        if top_material is not None:
            group_aggregate["top_material_counts"][top_material] += 1
        group_aggregate["top_material_correct_count"] += int(top_material == case.expected_material)
        group_aggregate["recommendations"][material_outcome] += 1
        group_aggregate["auto_path_recommendations"][auto_outcome] += 1
        group_aggregate["auto_path_statuses"][auto_report.status] += 1
        group_aggregate["oracle_group_dating_statuses"][oracle_report.status] += 1
        group_aggregate["oracle_group_dates_within_two_years"] += int(oracle_dating["within_two_years"])
        group_aggregate["oracle_group_recommended_correct_dates"] += int(oracle_dating["recommended_correct"])

        case_results.append(
            {
                **case.to_dict(),
                "source_family_reference_count_excluded": excluded_family_counts[case.site_family],
                "resolved_material_era": material_report.diagnostics.get("effective_era"),
                "top_ranked_material": top_material,
                "top_ranked_material_score": top_candidate.score if top_candidate else None,
                "top_ranked_material_correct": top_material == case.expected_material,
                "material_recommendation": recommendation,
                "material_recommendation_outcome": material_outcome,
                "automatic_path_material_recommendation": auto_recommendation,
                "automatic_path_material_outcome": auto_outcome,
                "automatic_path_dating": _dating_summary(auto_report),
                "oracle_group_dating": oracle_dating,
            }
        )
        if progress and (case_number % 25 == 0 or case_number == len(windows)):
            print(f"regional windows: {case_number}/{len(windows)}", file=sys.stderr)

    # Locate BP7S's source site from the inventory, then exclude that complete
    # normalized family for both the shuffled material and date controls.
    bp7s_entries = [
        entry
        for entry in index.entries
        if entry.file_type.lower() == "rwl" and entry.site_id.upper() == "CT001"
    ]
    if not bp7s_entries:
        raise ValueError("could not find CT001 BP7S's source reference in the indexed corpus")
    bp7s_family = base_matcher._normalize_reference_family(bp7s_entries[0].site_name)
    bp7s_matcher, bp7s_excluded_count = _held_out_matcher(index, base_matcher, bp7s_family)
    bp7s_values = np.asarray(load_measurement_values(bp7s_path), dtype=np.float64)
    if (
        bp7s_values.shape != (WINDOW_LENGTH,)
        or not np.isfinite(bp7s_values).all()
        or np.any(bp7s_values <= 0)
    ):
        raise ValueError(f"BP7S control must contain {WINDOW_LENGTH} complete positive widths")

    rng = np.random.default_rng(seed)
    control_top_materials: Counter[str] = Counter()
    control_material_recommendations: Counter[str] = Counter()
    control_auto_material_recommendations: Counter[str] = Counter()
    control_auto_statuses: Counter[str] = Counter()
    control_date_statuses: Counter[str] = Counter()
    control_recommended_dates = 0
    control_date_trials: list[dict[str, Any]] = []

    for trial in range(1, shuffle_trials + 1):
        shuffled = rng.permutation(bp7s_values)
        control_name = f"bp7s-shuffled-{trial:03d}"
        inference = analyze_materials(
            bp7s_matcher,
            shuffled,
            sample_name=control_name,
            context=context,
            has_bark_edge=False,
            orientation="auto",
            era_start=None,
            era_end=None,
            top_n=5,
            min_overlap=30,
        )
        top_candidate = inference.candidates[0] if inference.candidates else None
        top_material = top_candidate.material_group if top_candidate else None
        if top_material:
            control_top_materials[top_material] += 1
        control_material_recommendations[
            "false_positive" if inference.recommended_material else "abstained"
        ] += 1

        auto_report = analyze_sample(
            bp7s_matcher,
            shuffled,
            sample_name=control_name,
            has_bark_edge=False,
            orientation="auto",
            auto_material=True,
            context=context,
            era_start=None,
            era_end=None,
            top_n=10,
            min_overlap=30,
        )
        embedded = _resolved_material_inference(auto_report)
        auto_recommendation = embedded.get("recommended_material") if embedded is not None else None
        control_auto_material_recommendations["false_positive" if auto_recommendation else "abstained"] += 1
        control_auto_statuses[auto_report.status] += 1

        # Date every shuffled series without a material filter as an independent
        # null check. Any recommended year is a false positive by construction.
        date_report = analyze_sample(
            bp7s_matcher,
            shuffled,
            sample_name=control_name,
            has_bark_edge=False,
            orientation="auto",
            era_start=CONTEXT_ERA_START,
            era_end=CONTEXT_ERA_END,
            top_n=10,
            min_overlap=30,
        )
        control_date_statuses[date_report.status] += 1
        control_recommended_dates += int(date_report.status == "recommended")
        trial_result = {
            "trial": trial,
            "top_ranked_material": top_material,
            "material_recommendation": inference.recommended_material,
            "automatic_path_material_recommendation": auto_recommendation,
            "automatic_path_status": auto_report.status,
            "date_status": date_report.status,
            "date_best_outer_ring_year": (
                int(date_report.best_candidate.outer_ring_year)
                if date_report.best_candidate is not None
                else None
            ),
            "date_recommended": date_report.status == "recommended",
        }
        control_date_trials.append(trial_result)
        if progress and trial % 10 == 0:
            print(f"shuffled BP7S controls: {trial}/{shuffle_trials}", file=sys.stderr)

    group_counts = {group: _finish_group_aggregate(value) for group, value in groups.items()}
    confusion: dict[str, dict[str, int]] = {}
    for expected_group, result in group_counts.items():
        confusion[expected_group] = dict(result["top_material_counts"])

    resolved_era = [CONTEXT_ERA_START, CONTEXT_ERA_END]
    return {
        "schema_version": 1,
        "study": "held-out regional material windows and shuffled BP7S controls",
        "reference_snapshot": {
            "directory": str(reference_root),
            "fingerprint": index.fingerprint,
            "rwl_file_count": len([path for path in reference_root.rglob("*.rwl")]),
            "normalized_site_family_holdout": True,
            "holdout_method": "CrossdateMatcher._normalize_reference_family(entry.site_name)",
            "held_out_bp7s_site_family": bp7s_family,
            "bp7s_references_excluded": bp7s_excluded_count,
        },
        "configuration": {
            "window_start_year": WINDOW_START_YEAR,
            "window_end_year": WINDOW_END_YEAR,
            "window_length": WINDOW_LENGTH,
            "material_truth_source": "indexed species code mapped through the Walpole material profile",
            "validation_scope": "leave-normalized-site-family-out reference-corpus stress test; not independent field validation",
            "date_truth_source": "the extracted window's outer year is 1779 by construction",
            "context": context.to_dict(),
            "era_start": resolved_era[0],
            "era_end": resolved_era[1],
            "era_source": "analyze_* default resolved from 1760-1800 context +/- 25 years",
            "seed": int(seed),
            "shuffle_trials": int(shuffle_trials),
            "min_overlap": 30,
            "date_tolerance_years": DATE_TOLERANCE_YEARS,
        },
        "corpus": corpus,
        "regional_results": {
            "mapped_window_count": len(windows),
            "unsupported_window_count": corpus["unsupported_window_count"],
            "unique_source_families_held_out": len(matcher_cache),
            "held_out_reference_counts_by_family": dict(sorted(excluded_family_counts.items())),
            "material_recommendations": {
                outcome: int(material_outcomes.get(outcome, 0))
                for outcome in ("correct", "false", "abstained")
            },
            "automatic_path_material_recommendations": {
                outcome: int(auto_material_outcomes.get(outcome, 0))
                for outcome in ("correct", "false", "abstained")
            },
            "automatic_path_statuses": dict(
                sorted(Counter(result["automatic_path_dating"]["status"] for result in case_results).items())
            ),
            "oracle_group_dating": {
                "statuses": dict(sorted(oracle_dating_statuses.items())),
                "within_two_years": int(oracle_dates_within_two_years),
                "recommended_correct_dates": int(oracle_recommended_correct_dates),
            },
            "top_material_confusion_counts": confusion,
            "groups": group_counts,
            "cases": case_results,
        },
        "unsupported_cases": {
            "count": corpus["unsupported_window_count"],
            "by_species": corpus["unsupported_by_species"],
            "reason": "complete positive 1701-1779 windows whose manifest species code has no Walpole material mapping",
            "cases": corpus["unsupported_cases"],
        },
        "negative_controls": {
            "kind": "shuffled_bp7s_width_order",
            "trials": int(shuffle_trials),
            "width_distribution_preserved": True,
            "calendar_order_destroyed": True,
            "held_out_source_family": bp7s_family,
            "top_ranked_material_counts": dict(sorted(control_top_materials.items())),
            "material_recommendation_outcomes": {
                outcome: int(control_material_recommendations.get(outcome, 0))
                for outcome in ("false_positive", "abstained")
            },
            "automatic_path_material_recommendation_outcomes": {
                outcome: int(control_auto_material_recommendations.get(outcome, 0))
                for outcome in ("false_positive", "abstained")
            },
            "automatic_path_statuses": dict(sorted(control_auto_statuses.items())),
            "unfiltered_date_statuses": dict(sorted(control_date_statuses.items())),
            "unfiltered_recommended_date_false_positives": int(control_recommended_dates),
            "trials_detail": control_date_trials,
        },
    }


def _default_output_path() -> Path:
    return Path(tempfile.gettempdir()) / "dendro-material-controls.json"


def _write_report(output_path: Path, payload: dict[str, Any]) -> Path:
    resolved = output_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--bp7s", type=Path, default=DEFAULT_BP7S_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--shuffle-trials", type=int, default=DEFAULT_SHUFFLE_TRIALS)
    parser.add_argument("--output", type=Path, default=_default_output_path())
    parser.add_argument("--quiet", action="store_true", help="Suppress progress updates.")
    args = parser.parse_args(argv)

    try:
        report = run_study(
            args.reference_dir,
            args.bp7s,
            seed=args.seed,
            shuffle_trials=args.shuffle_trials,
            progress=not args.quiet,
        )
        output_path = _write_report(args.output, report)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Report: {output_path}")
    regional = report["regional_results"]
    print(f"Mapped windows: {regional['mapped_window_count']}")
    print(f"Unsupported windows: {regional['unsupported_window_count']}")
    print("Material recommendations:", regional["material_recommendations"])
    print("Automatic-path material outcomes:", regional["automatic_path_material_recommendations"])
    print("Shuffled controls:", report["negative_controls"]["material_recommendation_outcomes"])
    print(
        "Shuffled unfiltered date recommendation false positives:",
        report["negative_controls"]["unfiltered_recommended_date_false_positives"],
        "/",
        report["negative_controls"]["trials"],
    )
    print("By expected material group:")
    for group, result in regional["groups"].items():
        print(
            f"  {group}: n={result['window_count']} top={result['top_material_counts']} "
            f"recommendations={result['recommendations']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
