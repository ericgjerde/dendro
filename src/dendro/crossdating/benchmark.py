"""
Corpus-scale benchmark helpers for assisted ranking validation.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..materials.catalog import SUPPORTED_MATERIAL_GROUPS, material_group_species, normalize_material_group
from ..materials.inference import MaterialInferenceContext, parse_built_year_range
from ..reference.chronology_index import ChronologyIndex
from ..reference.measurements import load_measurement_values
from ..reference.tucson_parser import load_measurement_session, load_measurements_csv, parse_rwl_file
from .matcher import CrossdateMatcher

PASS_TOLERANCE_YEARS = 2
NEAR_MISS_TOLERANCE_YEARS = 5
DEFAULT_BENCHMARK_SLICES_PATH = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "benchmark_slices_v1.json"
DEFAULT_WALPOLE_BENCHMARK_PATH = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "walpole_benchmark_v1.json"
DEFAULT_HOLDOUT_BENCHMARK_PATH = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "holdouts_v1.json"
_WORKER_BASE_INDEX: ChronologyIndex | None = None
WALPOLE_SUPPORTED_MATERIAL_GROUPS: tuple[str, ...] = tuple(SUPPORTED_MATERIAL_GROUPS)


@dataclass(frozen=True)
class BenchmarkCase:
    """Single known-date validation case from the bundled corpus."""

    test_file: str
    series_id: str
    state: str
    species: str
    site_id: str
    site_name: str
    true_start_year: int
    true_end_year: int
    length: int
    curated_suite_case: bool = False

    def to_dict(self) -> dict:
        return {
            "test_file": self.test_file,
            "series_id": self.series_id,
            "state": self.state,
            "species": self.species,
            "site_id": self.site_id,
            "site_name": self.site_name,
            "true_start_year": int(self.true_start_year),
            "true_end_year": int(self.true_end_year),
            "length": int(self.length),
            "curated_suite_case": bool(self.curated_suite_case),
        }


@dataclass
class BenchmarkCaseResult:
    """Structured outcome for a single benchmark case."""

    case: BenchmarkCase
    status: str
    reference_count: int
    candidate_count: int
    top1_outer_ring_year: int | None
    top1_error: int | None
    excluded_reference_count: int = 0
    excluded_site_family_count: int = 0
    top1_reference_name: str = ""
    top1_reference_state: str = ""
    top1_reference_species: str = ""
    top1_score: float | None = None
    top1_correlation: float | None = None
    top1_t_value: float | None = None
    correct_year_rank: int | None = None
    correct_year_in_top5: bool = False
    correct_year_in_top10: bool = False
    category: str = ""
    likely_causes: list[str] = field(default_factory=list)
    warning_count: int = 0
    primary_slice_id: str = "unclassified"
    overlay_ids: list[str] = field(default_factory=list)
    primary_slice_matched: bool = False

    @property
    def top1_abs_error(self) -> int | None:
        return abs(self.top1_error) if self.top1_error is not None else None

    @property
    def passed_top1(self) -> bool:
        return self.top1_abs_error is not None and self.top1_abs_error <= PASS_TOLERANCE_YEARS

    def to_dict(self) -> dict:
        return {
            "case": self.case.to_dict(),
            "status": self.status,
            "reference_count": int(self.reference_count),
            "candidate_count": int(self.candidate_count),
            "excluded_reference_count": int(self.excluded_reference_count),
            "excluded_site_family_count": int(self.excluded_site_family_count),
            "top1_outer_ring_year": int(self.top1_outer_ring_year) if self.top1_outer_ring_year is not None else None,
            "top1_error": int(self.top1_error) if self.top1_error is not None else None,
            "top1_reference_name": self.top1_reference_name,
            "top1_reference_state": self.top1_reference_state,
            "top1_reference_species": self.top1_reference_species,
            "top1_score": round(float(self.top1_score), 4) if self.top1_score is not None else None,
            "top1_correlation": round(float(self.top1_correlation), 4) if self.top1_correlation is not None else None,
            "top1_t_value": round(float(self.top1_t_value), 3) if self.top1_t_value is not None and np.isfinite(self.top1_t_value) else None,
            "correct_year_rank": int(self.correct_year_rank) if self.correct_year_rank is not None else None,
            "correct_year_in_top5": bool(self.correct_year_in_top5),
            "correct_year_in_top10": bool(self.correct_year_in_top10),
            "category": self.category,
            "likely_causes": list(self.likely_causes),
            "warning_count": int(self.warning_count),
            "benchmark_slices": {
                "primary_slice_id": self.primary_slice_id,
                "overlay_ids": list(self.overlay_ids),
                "primary_slice_matched": bool(self.primary_slice_matched),
            },
        }


@dataclass(frozen=True)
class BenchmarkSliceDefinition:
    """Primary slice or overlay definition loaded from fixture metadata."""

    id: str
    description: str
    inclusion: dict
    targets: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkSliceCatalog:
    """Loaded benchmark slice taxonomy."""

    source_path: str
    primary_slices: tuple[BenchmarkSliceDefinition, ...]
    overlays: tuple[BenchmarkSliceDefinition, ...]
    taxonomy_order: tuple[str, ...]

    @property
    def primary_by_id(self) -> dict[str, BenchmarkSliceDefinition]:
        return {slice_def.id: slice_def for slice_def in self.primary_slices}

    @property
    def overlay_by_id(self) -> dict[str, BenchmarkSliceDefinition]:
        return {slice_def.id: slice_def for slice_def in self.overlays}


@dataclass(frozen=True)
class HoldoutBenchmarkCase:
    """A committed, raw-reference-free dating or abstention holdout."""

    id: str
    label: str
    measurement_artifact: str
    mode: str
    era_start: int
    era_end: int
    species_filter: tuple[str, ...] = ()
    state_filter: tuple[str, ...] = ()
    expected_outer_ring_year: int | None = None
    expected_material: str | None = None
    expected_state: str | None = None
    max_abs_error: int = PASS_TOLERANCE_YEARS
    expected_year_rank_max: int | None = None
    require_not_recommended: bool = False
    expect_material_abstention: bool = False
    source_site_ids: tuple[str, ...] = ()
    source_site_names: tuple[str, ...] = ()
    require_family_exclusion: bool = True
    has_bark_edge: bool = False
    built_year_range: tuple[int, int] | None = None
    town: str = "Walpole"
    state: str = "NH"
    member_type: str = "unknown"
    permutation_seed: int | None = None
    expected_skip: bool = False


@dataclass(frozen=True)
class HoldoutBenchmarkSuite:
    """Fixed-window holdout suite evaluated against the committed manifest."""

    source_path: str
    name: str
    description: str
    era_start: int
    era_end: int
    targets: dict
    cases: tuple[HoldoutBenchmarkCase, ...]


@dataclass
class HoldoutBenchmarkCaseResult:
    """Production-pipeline result for one fixed-window holdout."""

    case: HoldoutBenchmarkCase
    status: str
    sample_length: int = 0
    excluded_reference_count: int = 0
    reference_count: int = 0
    candidate_count: int = 0
    correct_year_rank: int | None = None
    analysis_status: str = ""
    top1_outer_ring_year: int | None = None
    top1_error: int | None = None
    top1_reference_name: str = ""
    top1_reference_species: str = ""
    top1_recommended: bool = False
    recommended_material: str | None = None
    material_inference_status: str = ""
    skip_reason: str = ""
    warning_count: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def abs_error(self) -> int | None:
        return abs(self.top1_error) if self.top1_error is not None else None

    @property
    def correct_within_tolerance(self) -> bool:
        return self.abs_error is not None and self.abs_error <= self.case.max_abs_error

    @property
    def within_two_years(self) -> bool:
        return self.abs_error is not None and self.abs_error <= PASS_TOLERANCE_YEARS

    def to_dict(self) -> dict:
        return {
            "case": {
                "id": self.case.id,
                "label": self.case.label,
                "mode": self.case.mode,
                "measurement_artifact": self.case.measurement_artifact,
                "era_start": int(self.case.era_start),
                "era_end": int(self.case.era_end),
                "species_filter": list(self.case.species_filter),
                "state_filter": list(self.case.state_filter),
                "expected_outer_ring_year": self.case.expected_outer_ring_year,
                "max_abs_error": self.case.max_abs_error,
                "expected_year_rank_max": self.case.expected_year_rank_max,
                "require_not_recommended": self.case.require_not_recommended,
                "source_site_ids": list(self.case.source_site_ids),
                "source_site_names": list(self.case.source_site_names),
            },
            "status": self.status,
            "sample_length": int(self.sample_length),
            "excluded_reference_count": int(self.excluded_reference_count),
            "reference_count": int(self.reference_count),
            "candidate_count": int(self.candidate_count),
            "correct_year_rank": self.correct_year_rank,
            "analysis_status": self.analysis_status,
            "top1_outer_ring_year": self.top1_outer_ring_year,
            "top1_error": self.top1_error,
            "top1_reference_name": self.top1_reference_name,
            "top1_reference_species": self.top1_reference_species,
            "top1_recommended": bool(self.top1_recommended),
            "recommended_material": self.recommended_material,
            "material_inference_status": self.material_inference_status,
            "skip_reason": self.skip_reason,
            "warning_count": int(self.warning_count),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class WalpoleBenchmarkTrack:
    """A Walpole benchmark track covering a single input modality."""

    id: str
    description: str
    input_kind: str
    cases: tuple[WalpoleBenchmarkCase, ...]


@dataclass(frozen=True)
class WalpoleBenchmarkSuite:
    """Loaded Walpole-specific benchmark schema."""

    source_path: str
    name: str
    description: str
    scope: str
    town: str
    state: str
    built_year_range: tuple[int, int]
    supported_material_groups: tuple[str, ...]
    tracks: tuple[WalpoleBenchmarkTrack, ...]


@dataclass(frozen=True)
class WalpoleBenchmarkCase:
    """A deterministic Walpole benchmark case."""

    id: str
    label: str
    track: str
    input_kind: str
    material_group: str
    member_type: str
    town: str
    state: str
    built_year_start: int
    built_year_end: int
    measurement_artifact: str | None = None
    session_artifact: str | None = None
    scan_artifact: str | None = None
    source_file: str | None = None
    series_id: str | None = None
    expected_outer_ring_year: int | None = None
    has_bark_edge: bool = False
    skip_if_missing_scan_artifact: bool = True
    skip_if_missing_session_artifact: bool = True
    expected_skip: bool = False
    species_filter: tuple[str, ...] = ()
    state_filter: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "track": self.track,
            "input_kind": self.input_kind,
            "material_group": self.material_group,
            "member_type": self.member_type,
            "town": self.town,
            "state": self.state,
            "built_year_start": int(self.built_year_start),
            "built_year_end": int(self.built_year_end),
            "measurement_artifact": self.measurement_artifact,
            "session_artifact": self.session_artifact,
            "scan_artifact": self.scan_artifact,
            "source_file": self.source_file,
            "series_id": self.series_id,
            "expected_outer_ring_year": int(self.expected_outer_ring_year) if self.expected_outer_ring_year is not None else None,
            "has_bark_edge": bool(self.has_bark_edge),
            "skip_if_missing_scan_artifact": bool(self.skip_if_missing_scan_artifact),
            "skip_if_missing_session_artifact": bool(self.skip_if_missing_session_artifact),
            "expected_skip": bool(self.expected_skip),
            "species_filter": list(self.species_filter),
            "state_filter": list(self.state_filter),
            "notes": self.notes,
        }


@dataclass
class WalpoleBenchmarkCaseResult:
    """Structured outcome for a single Walpole benchmark case."""

    case: WalpoleBenchmarkCase
    status: str
    analysis_status: str = ""
    material_inference_status: str = ""
    auto_analysis_status: str = ""
    auto_candidate_count: int = 0
    recommended_material: str = ""
    top_material_group: str = ""
    material_match_rank: int | None = None
    material_match_in_top2: bool = False
    input_artifact_kind: str = ""
    input_artifact_path: str = ""
    reference_count: int = 0
    excluded_reference_count: int = 0
    excluded_site_family_count: int = 0
    candidate_count: int = 0
    top1_outer_ring_year: int | None = None
    top1_error: int | None = None
    top1_reference_name: str = ""
    top1_reference_state: str = ""
    top1_reference_species: str = ""
    top1_score: float | None = None
    top1_correlation: float | None = None
    top1_t_value: float | None = None
    correct_year_rank: int | None = None
    correct_year_in_top5: bool = False
    skip_reason: str = ""
    warning_count: int = 0
    warnings: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def top1_abs_error(self) -> int | None:
        return abs(self.top1_error) if self.top1_error is not None else None

    @property
    def passed_top1(self) -> bool:
        return self.status == "passed" and self.top1_abs_error is not None and self.top1_abs_error <= PASS_TOLERANCE_YEARS

    def to_dict(self) -> dict:
        return {
            "case": self.case.to_dict(),
            "status": self.status,
            "analysis_status": self.analysis_status,
            "material_inference_status": self.material_inference_status,
            "auto_analysis_status": self.auto_analysis_status,
            "auto_candidate_count": int(self.auto_candidate_count),
            "recommended_material": self.recommended_material,
            "top_material_group": self.top_material_group,
            "material_match_rank": int(self.material_match_rank) if self.material_match_rank is not None else None,
            "material_match_in_top2": bool(self.material_match_in_top2),
            "input_artifact_kind": self.input_artifact_kind,
            "input_artifact_path": self.input_artifact_path,
            "reference_count": int(self.reference_count),
            "excluded_reference_count": int(self.excluded_reference_count),
            "excluded_site_family_count": int(self.excluded_site_family_count),
            "candidate_count": int(self.candidate_count),
            "top1_outer_ring_year": int(self.top1_outer_ring_year) if self.top1_outer_ring_year is not None else None,
            "top1_error": int(self.top1_error) if self.top1_error is not None else None,
            "top1_reference_name": self.top1_reference_name,
            "top1_reference_state": self.top1_reference_state,
            "top1_reference_species": self.top1_reference_species,
            "top1_score": round(float(self.top1_score), 4) if self.top1_score is not None else None,
            "top1_correlation": round(float(self.top1_correlation), 4) if self.top1_correlation is not None else None,
            "top1_t_value": round(float(self.top1_t_value), 3) if self.top1_t_value is not None and np.isfinite(self.top1_t_value) else None,
            "correct_year_rank": int(self.correct_year_rank) if self.correct_year_rank is not None else None,
            "correct_year_in_top5": bool(self.correct_year_in_top5),
            "skip_reason": self.skip_reason,
            "warning_count": int(self.warning_count),
            "warnings": list(self.warnings),
            "notes": self.notes,
        }


def _default_slice_catalog_path() -> Path:
    return DEFAULT_BENCHMARK_SLICES_PATH


@lru_cache(maxsize=8)
def _load_benchmark_slice_catalog_cached(path_str: str) -> BenchmarkSliceCatalog:
    path = Path(path_str)
    if not path.exists():
        return BenchmarkSliceCatalog(
            source_path=str(path),
            primary_slices=(),
            overlays=(),
            taxonomy_order=(),
        )

    payload = json.loads(path.read_text())
    primary_slices = tuple(
        BenchmarkSliceDefinition(
            id=str(item["id"]),
            description=str(item.get("description", "")),
            inclusion=dict(item.get("inclusion", {})),
            targets=dict(item.get("targets", {})),
        )
        for item in payload.get("primary_slices", [])
    )
    overlays = tuple(
        BenchmarkSliceDefinition(
            id=str(item["id"]),
            description=str(item.get("description", "")),
            inclusion=dict(item.get("inclusion", {})),
            targets=dict(item.get("targets", {})),
        )
        for item in payload.get("overlays", [])
    )
    taxonomy_order = tuple(str(item) for item in payload.get("taxonomy_order", []))
    if not taxonomy_order:
        taxonomy_order = tuple(slice_def.id for slice_def in primary_slices)

    return BenchmarkSliceCatalog(
        source_path=str(path),
        primary_slices=primary_slices,
        overlays=overlays,
        taxonomy_order=taxonomy_order,
    )


def load_benchmark_slice_catalog(slice_config_path: str | Path | None = None) -> BenchmarkSliceCatalog:
    """Load the benchmark slice taxonomy, defaulting to the shipped fixture."""
    if slice_config_path is None:
        slice_config_path = _default_slice_catalog_path()
    return _load_benchmark_slice_catalog_cached(str(Path(slice_config_path).resolve()))


def _normalize_rule_values(values: object) -> set:
    if values is None:
        return set()
    if isinstance(values, str):
        return {values.upper()}
    return {str(value).upper() for value in values}


def _matches_benchmark_slice(
    slice_def: BenchmarkSliceDefinition,
    result: BenchmarkCaseResult,
    *,
    primary_slice_id: str | None = None,
    respect_length: bool = True,
) -> bool:
    inclusion = slice_def.inclusion or {}
    case = result.case
    species = (case.species or "").upper()
    state = (case.state or "").upper()
    reference_count = int(result.reference_count)

    if "exclude_slice_ids" in inclusion and primary_slice_id in _normalize_rule_values(inclusion.get("exclude_slice_ids")):
        return False

    allowlist = inclusion.get("species_state_allowlist")
    if allowlist:
        normalized_allowlist = {
            (str(item[0]).upper(), str(item[1]).upper())
            for item in allowlist
            if isinstance(item, (list, tuple)) and len(item) >= 2
        }
        if (species, state) not in normalized_allowlist:
            return False

    species_any_of = _normalize_rule_values(inclusion.get("species_any_of"))
    if species_any_of and species not in species_any_of:
        return False

    states_any_of = _normalize_rule_values(inclusion.get("states_any_of"))
    if states_any_of and state not in states_any_of:
        return False

    min_length = inclusion.get("min_length")
    if respect_length and min_length is not None and case.length < int(min_length):
        return False

    max_length = inclusion.get("max_length")
    if max_length is not None and case.length > int(max_length):
        return False

    min_reference_count = inclusion.get("min_reference_count_after_exclusion")
    if min_reference_count is not None and reference_count < int(min_reference_count):
        return False

    max_reference_count = inclusion.get("max_reference_count_after_exclusion")
    if max_reference_count is not None and reference_count > int(max_reference_count):
        return False

    return True


def assign_benchmark_slices(
    result: BenchmarkCaseResult,
    *,
    slice_config_path: str | Path | None = None,
) -> BenchmarkCaseResult:
    """Assign a primary slice and overlays to a benchmark result."""
    catalog = load_benchmark_slice_catalog(slice_config_path)

    primary_slice_id = "unclassified"
    primary_slice_matched = False
    ordered_primary_ids = [
        slice_id
        for slice_id in catalog.taxonomy_order
        if slice_id in catalog.primary_by_id
    ]
    ordered_primary_ids.extend(
        slice_def.id
        for slice_def in catalog.primary_slices
        if slice_def.id not in ordered_primary_ids
    )

    for slice_id in ordered_primary_ids:
        slice_def = catalog.primary_by_id[slice_id]
        if _matches_benchmark_slice(
            slice_def,
            result,
            primary_slice_id=slice_id,
            respect_length=False,
        ):
            primary_slice_id = slice_id
            primary_slice_matched = True
            break

    overlay_ids = [
        slice_def.id
        for slice_def in catalog.overlays
        if _matches_benchmark_slice(slice_def, result, primary_slice_id=primary_slice_id)
    ]

    result.primary_slice_id = primary_slice_id
    result.primary_slice_matched = primary_slice_matched
    result.overlay_ids = overlay_ids
    return result


def _result_group_summary(grouped_results: list[BenchmarkCaseResult]) -> dict:
    count = len(grouped_results)
    if count == 0:
        return {"count": 0}

    exact = sum(result.top1_error == 0 for result in grouped_results)
    exact_recommendations = sum(
        result.top1_error == 0 and result.status == "recommended" for result in grouped_results
    )
    gross_errors = sum(
        result.top1_abs_error is not None and result.top1_abs_error >= 50 for result in grouped_results
    )
    top1_passes = sum(1 for result in grouped_results if result.passed_top1)
    top5_hits = sum(1 for result in grouped_results if result.correct_year_in_top5)
    recommended = sum(1 for result in grouped_results if result.category == "correct_recommended")
    recommended_outputs = sum(1 for result in grouped_results if result.status == "recommended")
    no_matches = sum(1 for result in grouped_results if result.category == "no_match")
    long_offsets = sum(1 for result in grouped_results if result.category == "long_offset_false_positive")
    ranking_misses = sum(1 for result in grouped_results if result.category == "ranking_miss")
    recommended_precision = (
        round(recommended / recommended_outputs, 4)
        if recommended_outputs > 0
        else None
    )

    return {
        "count": count,
        "top1_exact": exact,
        "top1_exact_rate": round(exact / count, 4),
        "top1_errors_at_least_50_years": gross_errors,
        "recommended_exact": exact_recommendations,
        "recommended_exact_precision": (
            round(exact_recommendations / recommended_outputs, 4) if recommended_outputs else None
        ),
        "top1_within_2_years": top1_passes,
        "top1_within_2_years_rate": round(top1_passes / count, 4),
        "top5_within_2_years": top5_hits,
        "top5_within_2_years_rate": round(top5_hits / count, 4),
        "recommended": recommended,
        "recommended_rate": round(recommended / count, 4),
        "recommended_outputs": recommended_outputs,
        "recommended_outputs_rate": round(recommended_outputs / count, 4),
        "recommended_precision": recommended_precision,
        "no_match": no_matches,
        "no_match_rate": round(no_matches / count, 4),
        "ranking_miss": ranking_misses,
        "ranking_miss_rate": round(ranking_misses / count, 4),
        "long_offset_false_positive": long_offsets,
        "long_offset_false_positive_rate": round(long_offsets / count, 4),
    }


def _evaluate_target(summary: dict, target_key: str, target_value: float) -> dict:
    metric_map = {
        "top1_within_2_years_rate": ("top1_within_2_years_rate", "gte"),
        "top5_within_2_years_rate": ("top5_within_2_years_rate", "gte"),
        "long_offset_false_positive_rate": ("long_offset_false_positive_rate", "lte"),
        "no_match_rate": ("no_match_rate", "lte"),
        "recommended_precision": ("recommended_precision", "gte"),
        "recommended_rate_max": ("recommended_outputs_rate", "lte"),
    }
    actual_key, comparison = metric_map.get(target_key, (target_key, "gte"))
    actual_value = summary.get(actual_key)
    passed = False
    delta = None

    if actual_value is not None:
        actual_float = float(actual_value)
        target_float = float(target_value)
        if comparison == "lte":
            passed = actual_float <= target_float
            delta = round(target_float - actual_float, 4)
        else:
            passed = actual_float >= target_float
            delta = round(actual_float - target_float, 4)

    return {
        "metric": actual_key,
        "comparison": comparison,
        "target": float(target_value),
        "actual": actual_value,
        "passed": bool(passed),
        "delta": delta,
    }


def _slice_summary(
    slice_def: BenchmarkSliceDefinition,
    grouped_results: list[BenchmarkCaseResult],
    *,
    kind: str,
) -> dict:
    summary = _result_group_summary(grouped_results)
    target_checks = {
        target_key: _evaluate_target(summary, target_key, target_value)
        for target_key, target_value in slice_def.targets.items()
    }
    return {
        "id": slice_def.id,
        "kind": kind,
        "description": slice_def.description,
        "count": summary["count"],
        "summary": summary,
        "targets": dict(slice_def.targets),
        "target_checks": target_checks,
        "targets_met": all(check["passed"] for check in target_checks.values()) if target_checks else None,
        "unmet_targets": [key for key, check in target_checks.items() if not check["passed"]],
    }


def load_curated_suite_cases(suite_file: str | Path | None) -> set[tuple[str, str]]:
    """Load curated suite pairs of (test_file, series_id)."""
    if suite_file is None:
        return set()

    suite_path = Path(suite_file)
    payload = json.loads(suite_path.read_text())
    cases = set()
    for item in payload.get("cases", []):
        raw_path = item.get("test_file")
        if not raw_path:
            continue
        path = Path(raw_path)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        cases.add((str(path), str(item["series_id"])))
    return cases


def discover_benchmark_cases(
    reference_dir: str | Path,
    *,
    min_length: int = 50,
    max_start_year: int = 1780,
    min_end_year: int = 1800,
    scope: str = "all",
    curated_suite_file: str | Path | None = None,
) -> list[BenchmarkCase]:
    """Discover eligible benchmark cases from RWL files."""
    reference_dir = Path(reference_dir)
    base_index = ChronologyIndex(reference_dir)
    curated_cases = load_curated_suite_cases(curated_suite_file)
    metadata_by_file = {
        str(Path(entry.filepath).resolve()): entry
        for entry in base_index.entries
        if entry.file_type == "rwl"
    }

    cases: list[BenchmarkCase] = []
    for rwl_path in sorted(reference_dir.rglob("*.rwl")):
        try:
            rwl = parse_rwl_file(rwl_path)
        except Exception:
            continue

        metadata = metadata_by_file.get(str(rwl_path.resolve()))
        eligible: list[BenchmarkCase] = []
        for series_id, series in sorted(rwl.series.items()):
            if series.length < min_length:
                continue
            if series.start_year > max_start_year:
                continue
            if series.end_year < min_end_year:
                continue

            eligible.append(
                BenchmarkCase(
                    test_file=str(rwl_path.resolve()),
                    series_id=series_id,
                    state=rwl_path.parent.name.upper(),
                    species=metadata.species if metadata is not None else "",
                    site_id=metadata.site_id if metadata is not None else rwl_path.stem.upper(),
                    site_name=metadata.site_name if metadata is not None else rwl_path.stem,
                    true_start_year=int(series.start_year),
                    true_end_year=int(series.end_year),
                    length=int(series.length),
                    curated_suite_case=(str(rwl_path.resolve()), series_id) in curated_cases,
                )
            )

        if scope == "representative" and eligible:
            cases.append(eligible[0])
        else:
            cases.extend(eligible)

    return cases


def build_subset_index(base_index: ChronologyIndex, excluded_file: str) -> ChronologyIndex:
    """Return a correctly indexed view that excludes the source file."""
    return base_index.subset_excluding(filepaths=[excluded_file])


def build_family_subset_index(base_index: ChronologyIndex, case: BenchmarkCase) -> ChronologyIndex:
    """Exclude the source file and all manifest entries for its site family."""
    site_ids, site_names = expand_site_family_selectors(
        base_index,
        site_ids=[case.site_id] if case.site_id else (),
        site_names=[case.site_name] if case.site_name else (),
    )
    subset = base_index.subset_excluding(
        filepaths=[case.test_file],
        site_ids=site_ids,
        site_names=site_names,
    )
    if any(
        entry.site_id in site_ids or entry.site_name in site_names
        or Path(entry.filepath).resolve() == Path(case.test_file).resolve()
        for entry in subset.entries
    ):
        raise RuntimeError(f"Source family still present for {case.test_file}")
    return subset


def count_site_family_entries(
    index: ChronologyIndex,
    *,
    site_ids: tuple[str, ...] | list[str] = (),
    site_names: tuple[str, ...] | list[str] = (),
) -> int:
    expanded_ids, expanded_names = expand_site_family_selectors(
        index,
        site_ids=site_ids,
        site_names=site_names,
    )
    id_keys = {value.casefold() for value in expanded_ids}
    name_keys = {_normalized_site_family(value) for value in expanded_names}
    return sum(
        entry.site_id.strip().casefold() in id_keys
        or _normalized_site_family(entry.site_name) in name_keys
        for entry in index.entries
    )



_normalized_site_family = CrossdateMatcher._normalize_reference_family


def expand_site_family_selectors(
    index: ChronologyIndex,
    *,
    site_ids: tuple[str, ...] | list[str] = (),
    site_names: tuple[str, ...] | list[str] = (),
) -> tuple[set[str], set[str]]:
    """Expand source selectors to manifest aliases for a complete site family."""
    id_keys = {value.strip().casefold() for value in site_ids if value.strip()}
    name_keys = {_normalized_site_family(value) for value in site_names if _normalized_site_family(value)}
    aliases = [
        (entry.site_id, entry.site_name, entry.site_id.strip().casefold(), _normalized_site_family(entry.site_name))
        for entry in index.entries
    ]
    # A renamed collection may connect two names through a shared ID. Follow
    # aliases to closure so manifest order cannot leave a related site behind.
    expanded_ids: set[str] = set()
    expanded_names: set[str] = set()
    previous = None
    while previous != (len(id_keys), len(name_keys)):
        previous = (len(id_keys), len(name_keys))
        for site_id, name, id_key, name_key in aliases:
            if id_key not in id_keys and name_key not in name_keys:
                continue
            if id_key:
                id_keys.add(id_key)
                expanded_ids.add(site_id)
            if name_key:
                name_keys.add(name_key)
                expanded_names.add(name)
    return expanded_ids, expanded_names


def classify_case_result(result: BenchmarkCaseResult) -> tuple[str, list[str]]:
    """Assign a failure bucket and likely-cause labels."""
    case = result.case
    causes: list[str] = []

    if result.top1_error is None:
        category = "no_match"
        if result.reference_count <= 3:
            causes.append("sparse_filtered_reference_coverage")
        if case.length < 120:
            causes.append("short_or_low_signal_series")
        causes.append("candidate_search_returned_no_usable_alignment")
        return category, causes

    if result.top1_abs_error is not None and result.top1_abs_error <= PASS_TOLERANCE_YEARS:
        if result.status == "recommended":
            return "correct_recommended", []
        return "correct_ranked", ["conservative_recommendation_policy"]

    if result.correct_year_rank is not None:
        category = "ranking_miss"
        causes.append("correct_year_survives_but_scores_below_false_peak")
        if result.top1_abs_error is not None and result.top1_abs_error >= 50:
            causes.append("long_offset_aliasing_not_penalized_enough")
        if result.reference_count >= 15:
            causes.append("species_filter_still_leaves_broad_search_space")
        return category, causes

    if result.top1_abs_error is not None and result.top1_abs_error <= NEAR_MISS_TOLERANCE_YEARS:
        return "near_miss", ["boundary_placement_or_outer_ring_instability"]

    if result.top1_abs_error is not None and result.top1_abs_error >= 50:
        category = "long_offset_false_positive"
        causes.append("false_high_correlation_peak_dominates_ranking")
        if result.top1_correlation is not None and result.top1_correlation >= 0.45:
            causes.append("cross_site_periodicity_or_aliasing")
        if result.reference_count >= 15:
            causes.append("ranking_features_lack_calendar_context_penalties")
        return category, causes

    category = "search_miss"
    if result.reference_count <= 5:
        causes.append("thin_reference_coverage_after_exclusion")
    else:
        causes.append("correct_year_not_surfaced_near_top_candidates")
    return category, causes


def run_benchmark_case(
    case: BenchmarkCase,
    *,
    base_index: ChronologyIndex,
    matcher_cache: dict[str, CrossdateMatcher],
    rwl_cache: dict[str, object],
    top_n: int = 20,
    min_overlap: int = 30,
    slice_config_path: str | Path | None = None,
    fixed_era: tuple[int, int] | None = None,
    family_holdout: bool = False,
    assume_bark_edge: bool = False,
) -> BenchmarkCaseResult:
    """Run a single leave-one-file-out benchmark case."""
    excluded_name = Path(case.test_file).name
    matcher_key = f"{case.site_id}:{case.site_name}" if family_holdout else excluded_name
    matcher = matcher_cache.get(matcher_key)
    if matcher is None:
        subset_index = build_family_subset_index(base_index, case) if family_holdout else build_subset_index(base_index, excluded_name)
        matcher = CrossdateMatcher(index=subset_index)
        matcher_cache[matcher_key] = matcher

    rwl = rwl_cache.get(case.test_file)
    if rwl is None:
        rwl = parse_rwl_file(case.test_file)
        rwl_cache[case.test_file] = rwl
    series = rwl.series[case.series_id]

    from ..analysis import analyze_sample

    report = analyze_sample(
        matcher,
        values=series.values,
        sample_name=case.series_id,
        has_bark_edge=assume_bark_edge,
        species_filter=[case.species] if case.species else None,
        era_start=fixed_era[0] if fixed_era else case.true_start_year - 50,
        era_end=fixed_era[1] if fixed_era else case.true_end_year + 50,
        min_overlap=min_overlap,
        top_n=top_n,
    )

    top1 = report.best_candidate
    correct_year_rank = None
    for rank, candidate in enumerate(report.candidates, start=1):
        if abs(candidate.outer_ring_year - case.true_end_year) <= PASS_TOLERANCE_YEARS:
            correct_year_rank = rank
            break

    result = BenchmarkCaseResult(
        case=case,
        status=report.status,
        reference_count=int(report.diagnostics.get("reference_count", 0)),
        candidate_count=len(report.candidates),
        excluded_reference_count=len(base_index.entries) - len(matcher.index.entries),
        excluded_site_family_count=(
            count_site_family_entries(base_index, site_ids=[case.site_id], site_names=[case.site_name])
            if family_holdout else 0
        ),
        top1_outer_ring_year=top1.outer_ring_year if top1 is not None else None,
        top1_error=(top1.outer_ring_year - case.true_end_year) if top1 is not None else None,
        top1_reference_name=top1.reference_name if top1 is not None else "",
        top1_reference_state=top1.reference_state if top1 is not None else "",
        top1_reference_species=top1.reference_species if top1 is not None else "",
        top1_score=top1.composite_score if top1 is not None else None,
        top1_correlation=top1.correlation if top1 is not None else None,
        top1_t_value=top1.t_value if top1 is not None else None,
        correct_year_rank=correct_year_rank,
        correct_year_in_top5=(correct_year_rank is not None and correct_year_rank <= 5),
        correct_year_in_top10=(correct_year_rank is not None and correct_year_rank <= 10),
        warning_count=len(report.warnings),
    )
    result.category, result.likely_causes = classify_case_result(result)
    return assign_benchmark_slices(result, slice_config_path=slice_config_path)


def sweep_corpus(
    reference_dir: str | Path,
    *,
    scope: str = "all",
    curated_suite_file: str | Path | None = None,
    top_n: int = 20,
    min_overlap: int = 30,
    progress_every: int = 0,
    max_workers: int = 1,
    slice_config_path: str | Path | None = None,
    min_length: int = 50,
    max_start_year: int = 1780,
    min_end_year: int = 1800,
    fixed_era: tuple[int, int] | None = None,
    family_holdout: bool = False,
    assume_bark_edge: bool = False,
) -> list[BenchmarkCaseResult]:
    """Run a leave-one-file-out sweep across the corpus."""
    reference_dir = Path(reference_dir)
    cases = discover_benchmark_cases(
        reference_dir,
        scope=scope,
        curated_suite_file=curated_suite_file,
        min_length=min_length,
        max_start_year=max_start_year,
        min_end_year=min_end_year,
    )

    if max_workers <= 1:
        base_index = ChronologyIndex(reference_dir)
        matcher_cache: dict[str, CrossdateMatcher] = {}
        rwl_cache: dict[str, object] = {}
        results: list[BenchmarkCaseResult] = []
        total = len(cases)
        for index, case in enumerate(cases, start=1):
            results.append(
                run_benchmark_case(
                    case,
                    base_index=base_index,
                    matcher_cache=matcher_cache,
                    rwl_cache=rwl_cache,
                    top_n=top_n,
                    min_overlap=min_overlap,
                    slice_config_path=slice_config_path,
                    fixed_era=fixed_era,
                    family_holdout=family_holdout,
                    assume_bark_edge=assume_bark_edge,
                )
            )
            if progress_every and index % progress_every == 0:
                print(f"Processed {index}/{total} cases...", flush=True)
        return results

    grouped_cases: dict[str, list[BenchmarkCase]] = defaultdict(list)
    for case in cases:
        grouped_cases[case.test_file].append(case)

    max_workers = max(1, min(max_workers, os.cpu_count() or 1))
    results: list[BenchmarkCaseResult] = []
    total = len(cases)
    processed = 0

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(str(reference_dir),),
    ) as executor:
        futures = [
            executor.submit(
                _run_file_cases,
                file_cases,
                top_n=top_n,
                min_overlap=min_overlap,
                slice_config_path=str(slice_config_path) if slice_config_path is not None else None,
                fixed_era=fixed_era,
                family_holdout=family_holdout,
                assume_bark_edge=assume_bark_edge,
            )
            for file_cases in grouped_cases.values()
        ]
        for future in as_completed(futures):
            file_results = future.result()
            results.extend(file_results)
            processed += len(file_results)
            if progress_every:
                print(f"Processed {processed}/{total} cases...", flush=True)

    results.sort(key=lambda result: (result.case.test_file, result.case.series_id))
    return results


def summarize_corpus_results(
    results: list[BenchmarkCaseResult],
    *,
    slice_config_path: str | Path | None = None,
) -> dict:
    """Aggregate corpus sweep results into actionable buckets."""
    category_counts = Counter(result.category for result in results)
    status_counts = Counter(result.status for result in results)
    likely_cause_counts = Counter(
        cause
        for result in results
        for cause in result.likely_causes
    )

    def length_bucket(length: int) -> str:
        if length < 100:
            return "050-099"
        if length < 150:
            return "100-149"
        if length < 250:
            return "150-249"
        return "250+"

    by_state: dict[str, list[BenchmarkCaseResult]] = defaultdict(list)
    by_species: dict[str, list[BenchmarkCaseResult]] = defaultdict(list)
    by_length_bucket: dict[str, list[BenchmarkCaseResult]] = defaultdict(list)
    by_primary_slice: dict[str, list[BenchmarkCaseResult]] = defaultdict(list)
    by_overlay: dict[str, list[BenchmarkCaseResult]] = defaultdict(list)

    for result in results:
        by_state[result.case.state].append(result)
        by_species[result.case.species or "UNKNOWN"].append(result)
        by_length_bucket[length_bucket(result.case.length)].append(result)
        by_primary_slice[result.primary_slice_id or "unclassified"].append(result)
        for overlay_id in result.overlay_ids:
            by_overlay[overlay_id].append(result)

    representative_failures = []
    for result in sorted(
        [result for result in results if not result.passed_top1],
        key=lambda result: (
            result.top1_abs_error is None,
            -(result.top1_abs_error or 0),
            result.case.length,
        ),
    )[:20]:
        representative_failures.append(
            {
                "test_file": result.case.test_file,
                "series_id": result.case.series_id,
                "state": result.case.state,
                "species": result.case.species,
                "length": result.case.length,
                "true_end_year": result.case.true_end_year,
                "top1_outer_ring_year": result.top1_outer_ring_year,
                "top1_error": result.top1_error,
                "top1_reference_name": result.top1_reference_name,
                "category": result.category,
                "likely_causes": result.likely_causes,
                "correct_year_rank": result.correct_year_rank,
            }
        )

    benchmark_slice_catalog = load_benchmark_slice_catalog(slice_config_path)
    primary_summaries = []
    for slice_def in benchmark_slice_catalog.primary_slices:
        primary_summaries.append(
            _slice_summary(
                slice_def,
                by_primary_slice.get(slice_def.id, []),
                kind="primary",
            )
        )
    if "unclassified" in by_primary_slice:
        primary_summaries.append(
            {
                "id": "unclassified",
                "kind": "primary",
                "description": "Cases that did not match any configured primary benchmark slice.",
                "count": len(by_primary_slice["unclassified"]),
                "summary": _result_group_summary(by_primary_slice["unclassified"]),
                "targets": {},
                "target_checks": {},
                "targets_met": None,
                "unmet_targets": [],
            }
        )

    overlay_summaries = [
        _slice_summary(
            slice_def,
            by_overlay.get(slice_def.id, []),
            kind="overlay",
        )
        for slice_def in benchmark_slice_catalog.overlays
    ]

    return {
        "overall": _result_group_summary(results),
        "category_counts": dict(category_counts),
        "status_counts": dict(status_counts),
        "likely_cause_counts": dict(likely_cause_counts),
        "state_summary": {
            key: _result_group_summary(value)
            for key, value in sorted(by_state.items())
        },
        "species_summary": {
            key: _result_group_summary(value)
            for key, value in sorted(by_species.items())
        },
        "length_bucket_summary": {
            key: _result_group_summary(value)
            for key, value in sorted(by_length_bucket.items())
        },
        "benchmark_slices": {
            "config_path": benchmark_slice_catalog.source_path,
            "taxonomy_order": list(benchmark_slice_catalog.taxonomy_order),
            "primary_slices": primary_summaries,
            "overlays": overlay_summaries,
        },
        "representative_failures": representative_failures,
    }
def _resolve_artifact_path(raw_path: str | Path | None, suite_path: Path) -> str | None:
    if raw_path in {None, ""}:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        path = (suite_path.parent / path).resolve()
    return str(path)


def _species_filter_for_material_group(material_group: str) -> tuple[str, ...]:
    return material_group_species(material_group)


def _parse_year_range_with_fallback(raw_range: object, fallback: tuple[int, int]) -> tuple[int, int]:
    if raw_range is None:
        return fallback
    if isinstance(raw_range, dict) and "start" in raw_range and "end" in raw_range:
        return int(raw_range["start"]), int(raw_range["end"])
    parsed = parse_built_year_range(str(raw_range)) if isinstance(raw_range, str) else None
    if parsed is not None:
        return parsed
    if isinstance(raw_range, (list, tuple)) and len(raw_range) >= 2:
        return int(raw_range[0]), int(raw_range[1])
    return fallback


def _load_walpole_case(
    raw_case: dict,
    *,
    suite_path: Path,
    track_id: str,
    input_kind: str,
    default_town: str,
    default_state: str,
    default_year_range: tuple[int, int],
) -> WalpoleBenchmarkCase:
    built_year_range = _parse_year_range_with_fallback(raw_case.get("built_year_range"), default_year_range)
    material_group = normalize_material_group(raw_case.get("material_group", ""))
    species_filter = tuple(
        str(item).upper()
        for item in raw_case.get("species_filter", _species_filter_for_material_group(material_group))
    )
    state_filter = tuple(
        str(item).upper()
        for item in raw_case.get("state_filter", [])
    )
    return WalpoleBenchmarkCase(
        id=str(raw_case.get("id") or raw_case.get("label") or f"{track_id}:{len(raw_case)}"),
        label=str(raw_case.get("label", raw_case.get("id", f"{track_id}:{material_group}"))),
        track=track_id,
        input_kind=input_kind,
        material_group=material_group,
        member_type=str(raw_case.get("member_type", "unknown")).strip().lower(),
        town=str(raw_case.get("town", default_town)),
        state=str(raw_case.get("state", default_state)).upper(),
        built_year_start=int(built_year_range[0]),
        built_year_end=int(built_year_range[1]),
        measurement_artifact=_resolve_artifact_path(raw_case.get("measurement_artifact"), suite_path),
        session_artifact=_resolve_artifact_path(raw_case.get("session_artifact"), suite_path),
        scan_artifact=_resolve_artifact_path(raw_case.get("scan_artifact"), suite_path),
        source_file=_resolve_artifact_path(raw_case.get("source_file"), suite_path) or raw_case.get("source_file"),
        series_id=str(raw_case.get("series_id")) if raw_case.get("series_id") is not None else None,
        expected_outer_ring_year=int(raw_case["expected_outer_ring_year"]) if raw_case.get("expected_outer_ring_year") is not None else None,
        has_bark_edge=bool(raw_case.get("has_bark_edge", False)),
        skip_if_missing_scan_artifact=bool(raw_case.get("skip_if_missing_scan_artifact", True)),
        skip_if_missing_session_artifact=bool(raw_case.get("skip_if_missing_session_artifact", True)),
        expected_skip=bool(raw_case.get("expected_skip", False)),
        species_filter=species_filter,
        state_filter=state_filter,
        notes=str(raw_case.get("notes", "")),
    )


def load_holdout_benchmark_suite(
    suite_file: str | Path | None = None,
) -> HoldoutBenchmarkSuite:
    """Load a committed holdout suite whose samples do not depend on raw RWLs."""
    suite_path = Path(suite_file or DEFAULT_HOLDOUT_BENCHMARK_PATH).resolve()
    payload = json.loads(suite_path.read_text())
    raw_era = payload.get("era", [1500, 2050])
    if isinstance(raw_era, dict):
        default_era = (int(raw_era["start"]), int(raw_era["end"]))
    else:
        default_era = (int(raw_era[0]), int(raw_era[1]))
    if default_era[0] > default_era[1]:
        raise ValueError("Holdout suite era must be in chronological order")

    cases: list[HoldoutBenchmarkCase] = []
    seen_ids: set[str] = set()
    for raw_case in payload.get("cases", []):
        case_id = str(raw_case.get("id", "")).strip()
        if not case_id or case_id in seen_ids:
            raise ValueError(f"Holdout case id is missing or duplicated: {case_id!r}")
        seen_ids.add(case_id)
        mode = str(raw_case.get("mode", "date")).strip().lower()
        if mode not in {"date", "auto_material_abstention"}:
            raise ValueError(f"Unsupported holdout mode {mode!r} for {case_id}")
        raw_case_era = raw_case.get("era", default_era)
        if isinstance(raw_case_era, dict):
            era = (int(raw_case_era["start"]), int(raw_case_era["end"]))
        else:
            era = (int(raw_case_era[0]), int(raw_case_era[1]))
        if era[0] > era[1]:
            raise ValueError(f"Holdout era is invalid for {case_id}")
        built_range = raw_case.get("built_year_range")
        if built_range is not None:
            if isinstance(built_range, dict):
                built_range = (int(built_range["start"]), int(built_range["end"]))
            else:
                built_range = (int(built_range[0]), int(built_range[1]))
        artifact = _resolve_artifact_path(raw_case.get("measurement_artifact"), suite_path)
        if not artifact:
            raise ValueError(f"Holdout case {case_id} has no measurement artifact")
        cases.append(
            HoldoutBenchmarkCase(
                id=case_id,
                label=str(raw_case.get("label", case_id)),
                measurement_artifact=artifact,
                mode=mode,
                era_start=era[0],
                era_end=era[1],
                species_filter=tuple(str(item).upper() for item in raw_case.get("species_filter", [])),
                state_filter=tuple(str(item).upper() for item in raw_case.get("state_filter", [])),
                expected_outer_ring_year=(
                    int(raw_case["expected_outer_ring_year"])
                    if raw_case.get("expected_outer_ring_year") is not None
                    else None
                ),
                expected_material=(str(raw_case["expected_material"]) if raw_case.get("expected_material") else None),
                expected_state=(str(raw_case["expected_state"]).upper() if raw_case.get("expected_state") else None),
                max_abs_error=int(raw_case.get("max_abs_error", PASS_TOLERANCE_YEARS)),
                expected_year_rank_max=(int(raw_case["expected_year_rank_max"]) if raw_case.get("expected_year_rank_max") is not None else None),
                require_not_recommended=bool(raw_case.get("require_not_recommended", False)),
                expect_material_abstention=bool(raw_case.get("expect_material_abstention", mode == "auto_material_abstention")),
                source_site_ids=tuple(str(item) for item in raw_case.get("source_site_ids", [])),
                source_site_names=tuple(str(item) for item in raw_case.get("source_site_names", [])),
                require_family_exclusion=bool(raw_case.get("require_family_exclusion", True)),
                has_bark_edge=bool(raw_case.get("has_bark_edge", False)),
                built_year_range=built_range,
                town=str(raw_case.get("town", "Walpole")),
                state=str(raw_case.get("state", "NH")).upper(),
                member_type=str(raw_case.get("member_type", "unknown")).lower(),
                permutation_seed=(int(raw_case["permutation_seed"]) if raw_case.get("permutation_seed") is not None else None),
                expected_skip=bool(raw_case.get("expected_skip", False)),
            )
        )
    if not cases:
        raise ValueError("Holdout suite must contain at least one case")
    return HoldoutBenchmarkSuite(
        source_path=str(suite_path),
        name=str(payload.get("name", suite_path.stem)),
        description=str(payload.get("description", "")),
        era_start=default_era[0],
        era_end=default_era[1],
        targets=dict(payload.get("targets", {})),
        cases=tuple(cases),
    )


def run_holdout_benchmark_case(
    case: HoldoutBenchmarkCase,
    *,
    base_index: ChronologyIndex,
    top_n: int = 10,
    min_overlap: int = 30,
) -> HoldoutBenchmarkCaseResult:
    """Run one holdout through the same analysis API used by the CLI."""
    from ..analysis import analyze_sample

    try:
        values = load_measurement_values(case.measurement_artifact)
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        return HoldoutBenchmarkCaseResult(
            case=case,
            status="skipped",
            skip_reason=f"Could not load measurement artifact: {exc}",
        )

    family_ids, family_names = expand_site_family_selectors(
        base_index,
        site_ids=case.source_site_ids,
        site_names=case.source_site_names,
    )
    subset = base_index.subset_excluding(site_ids=family_ids, site_names=family_names)
    excluded_count = len(base_index.entries) - len(subset.entries)
    result = HoldoutBenchmarkCaseResult(
        case=case,
        status="failed",
        sample_length=len(values),
        excluded_reference_count=excluded_count,
        reference_count=len(subset.entries),
    )
    if case.require_family_exclusion and excluded_count == 0:
        result.warnings.append("Required source site family was not found in the manifest.")
        result.warning_count = len(result.warnings)
        return result

    matcher = CrossdateMatcher(index=subset)
    context = MaterialInferenceContext(
        town=case.town,
        state=case.state,
        built_year_range=case.built_year_range,
        member_type=case.member_type,
    )
    try:
        report = analyze_sample(
            matcher,
            values,
            sample_name=case.id,
            has_bark_edge=case.has_bark_edge,
            orientation="auto",
            species_filter=list(case.species_filter) or None,
            state_filter=list(case.state_filter) or None,
            era_start=case.era_start,
            era_end=case.era_end,
            auto_material=case.mode == "auto_material_abstention",
            context=context if case.mode == "auto_material_abstention" else None,
            min_overlap=min_overlap,
            top_n=top_n,
        )
    except (ValueError, OSError) as exc:
        result.warnings.append(f"Analysis failed: {exc}")
        result.warning_count = len(result.warnings)
        return result

    result.candidate_count = len(report.candidates)
    result.analysis_status = report.status
    result.material_inference_status = str((report.material_inference or {}).get("status", ""))
    result.recommended_material = (report.material_inference or {}).get("recommended_material")
    result.warning_count = len(report.warnings)
    result.warnings.extend(report.warnings)
    top1 = report.best_candidate
    if top1 is not None:
        result.top1_outer_ring_year = top1.outer_ring_year
        result.top1_reference_name = top1.reference_name
        result.top1_reference_species = top1.reference_species
        result.top1_recommended = bool(top1.is_recommended)
        if case.expected_outer_ring_year is not None:
            result.top1_error = top1.outer_ring_year - case.expected_outer_ring_year
    if case.expected_outer_ring_year is not None:
        for rank, candidate in enumerate(report.candidates, start=1):
            if abs(candidate.outer_ring_year - case.expected_outer_ring_year) <= PASS_TOLERANCE_YEARS:
                result.correct_year_rank = rank
                break

    if case.mode == "auto_material_abstention":
        abstained = (
            result.recommended_material is None
            and report.status == "inconclusive"
            and report.best_candidate is None
        )
        result.status = "passed" if case.expect_material_abstention and abstained else "failed"
        if not abstained:
            result.warnings.append("Automatic material mode did not follow the configured abstention policy.")
    else:
        rank_passed = (
            case.expected_year_rank_max is None
            or (result.correct_year_rank is not None and result.correct_year_rank <= case.expected_year_rank_max)
        )
        recommendation_passed = not case.require_not_recommended or not result.top1_recommended
        result.status = "passed" if result.correct_within_tolerance and rank_passed and recommendation_passed else "failed"
        if case.expected_outer_ring_year is None:
            result.status = "failed"
            result.warnings.append("Date holdout is missing expected_outer_ring_year.")
        if not rank_passed:
            result.warnings.append("Expected-year candidate fell outside the configured rank bound.")
        if not recommendation_passed:
            result.warnings.append("A constrained ranked-regression case was unexpectedly recommended.")
    result.warning_count = len(result.warnings)
    return result


def summarize_holdout_benchmark_results(
    results: list[HoldoutBenchmarkCaseResult],
    *,
    suite: HoldoutBenchmarkSuite,
) -> dict:
    """Report accuracy, coverage, precision, and policy gates separately."""
    executed = [item for item in results if item.status != "skipped"]
    dated = [item for item in executed if item.candidate_count > 0 and item.case.mode == "date"]
    date_cases = [item for item in executed if item.case.mode == "date"]
    exact = sum(item.top1_error == 0 for item in date_cases)
    within_2 = sum(item.within_two_years for item in date_cases)
    top5_hits = sum(item.correct_year_rank is not None and item.correct_year_rank <= 5 for item in date_cases)
    recommendations = [item for item in dated if item.top1_recommended]
    correct_recommendations = sum(item.within_two_years for item in recommendations)
    coverage = len(dated) / len(date_cases) if date_cases else None
    within2_rate = within_2 / len(date_cases) if date_cases else None
    exact_rate = exact / len(date_cases) if date_cases else None
    recommendation_precision = (
        correct_recommendations / len(recommendations) if recommendations else None
    )
    covered_exact = sum(item.top1_error == 0 for item in dated)
    covered_within_2 = sum(item.within_two_years for item in dated)
    unexpected_skips = [item.case.id for item in results if item.status == "skipped" and not item.case.expected_skip]
    missing_expected_skips = [item.case.id for item in results if item.case.expected_skip and item.status != "skipped"]
    family_exclusion_cases = [item for item in results if item.case.require_family_exclusion]
    family_exclusion_passed = sum(item.excluded_reference_count > 0 for item in family_exclusion_cases)
    abstention_cases = [item for item in executed if item.case.mode == "auto_material_abstention"]
    abstention_passed = sum(item.status == "passed" for item in abstention_cases)
    ranked_regressions = [item for item in executed if item.case.require_not_recommended]
    by_species: dict[str, list[HoldoutBenchmarkCaseResult]] = defaultdict(list)
    for item in date_cases:
        key = "+".join(item.case.species_filter) if item.case.species_filter else "UNFILTERED"
        by_species[key].append(item)
    species_summaries = {}
    for species, items in sorted(by_species.items()):
        species_covered = [item for item in items if item.candidate_count > 0]
        species_recommended = [item for item in species_covered if item.top1_recommended]
        species_summaries[species] = {
            "count": len(items),
            "covered": len(species_covered),
            "coverage": len(species_covered) / len(items),
            "exact_accuracy": sum(item.top1_error == 0 for item in items) / len(items),
            "within_2_years_accuracy": sum(item.within_two_years for item in items) / len(items),
            "top5_recall": sum(item.correct_year_rank is not None and item.correct_year_rank <= 5 for item in items) / len(items),
            "recommendation_count": len(species_recommended),
            "recommendation_precision": (
                sum(item.within_two_years for item in species_recommended) / len(species_recommended)
                if species_recommended else None
            ),
        }
    targets = {
        "minimum_coverage": 0.95,
        "minimum_within_2_years": 0.75,
        "minimum_top5_recall": 0.75,
        **suite.targets,
    }
    target_checks = {
        "coverage": coverage is not None and coverage >= float(targets["minimum_coverage"]),
        "within_2_years": within2_rate is not None and within2_rate >= float(targets["minimum_within_2_years"]),
        "top5_recall": (top5_hits / len(date_cases) if date_cases else 0) >= float(targets["minimum_top5_recall"]),
        "site_family_exclusion": len(family_exclusion_cases) > 0 and family_exclusion_passed == len(family_exclusion_cases),
        "expected_skips": not unexpected_skips and not missing_expected_skips,
        "cases_passed": all(item.status == "passed" for item in executed),
        "auto_material_abstention": all(item.status == "passed" for item in abstention_cases),
    }
    return {
        "suite": {"name": suite.name, "description": suite.description, "source_path": suite.source_path},
        "overall": {
            "case_count": len(results),
            "executed": len(executed),
            "skipped": sum(item.status == "skipped" for item in results),
            "passed": sum(item.status == "passed" for item in executed),
            "failed": sum(item.status == "failed" for item in executed),
            "candidate_coverage": len(dated),
            "coverage": coverage,
            "date_case_count": len(date_cases),
            "exact_matches": exact,
            "exact_accuracy": exact_rate,
            "exact_accuracy_of_covered": covered_exact / len(dated) if dated else None,
            "within_2_years": within_2,
            "within_2_years_accuracy": within2_rate,
            "within_2_years_accuracy_of_covered": covered_within_2 / len(dated) if dated else None,
            "top5_recall": top5_hits / len(date_cases) if date_cases else None,
            "recommendation_count": len(recommendations),
            "recommendation_coverage": len(recommendations) / len(date_cases) if date_cases else None,
            "recommendation_precision": recommendation_precision,
            "family_exclusion_cases": len(family_exclusion_cases),
            "family_exclusion_passed": family_exclusion_passed,
            "auto_material_abstention_cases": len(abstention_cases),
            "auto_material_abstention_passed": abstention_passed,
            "ranked_regression_cases": len(ranked_regressions),
            "ranked_regression_passed": sum(item.status == "passed" for item in ranked_regressions),
            "unexpected_skips": unexpected_skips,
            "missing_expected_skips": missing_expected_skips,
        },
        "targets": targets,
        "target_checks": target_checks,
        "species_summary": species_summaries,
        "gate": {"passed": all(target_checks.values()), "failed_checks": [key for key, value in target_checks.items() if not value]},
        "results": [item.to_dict() for item in results],
    }


def run_holdout_benchmark_suite(
    reference_dir: str | Path,
    suite_file: str | Path | None = None,
    *,
    top_n: int = 10,
    min_overlap: int = 30,
) -> dict:
    """Run fixed-window, source-family-excluded holdouts from committed inputs."""
    suite = load_holdout_benchmark_suite(suite_file)
    base_index = ChronologyIndex(reference_dir)
    results = [
        run_holdout_benchmark_case(
            case,
            base_index=base_index,
            top_n=top_n,
            min_overlap=min_overlap,
        )
        for case in suite.cases
    ]
    payload = {
        "reference_dir": str(Path(reference_dir).resolve()),
        "manifest_only": True,
        "reference_fingerprint": base_index.fingerprint,
    }
    payload.update(summarize_holdout_benchmark_results(results, suite=suite))
    return payload


def load_walpole_benchmark_suite(suite_file: str | Path | None = None) -> WalpoleBenchmarkSuite:
    """Load a Walpole-specific benchmark suite."""
    if suite_file is None:
        suite_file = DEFAULT_WALPOLE_BENCHMARK_PATH

    suite_path = Path(suite_file).resolve()
    payload = json.loads(suite_path.read_text())
    default_town = str(payload.get("town", "Walpole"))
    default_state = str(payload.get("state", "NH")).upper()
    default_year_range = _parse_year_range_with_fallback(payload.get("built_year_range"), (1760, 1800))
    supported_material_groups = tuple(
        normalize_material_group(item)
        for item in payload.get("supported_material_groups", WALPOLE_SUPPORTED_MATERIAL_GROUPS)
    )

    tracks: list[WalpoleBenchmarkTrack] = []
    raw_tracks = payload.get("tracks")
    if raw_tracks is None and payload.get("cases") is not None:
        raw_tracks = [
            {
                "id": payload.get("track_id", "measurements_to_date"),
                "description": payload.get("description", ""),
                "input_kind": payload.get("input_kind", "measurements"),
                "cases": payload.get("cases", []),
            }
        ]

    for raw_track in raw_tracks or []:
        track_id = str(raw_track.get("id", "measurements_to_date"))
        input_kind = str(raw_track.get("input_kind", "measurements"))
        cases = tuple(
            _load_walpole_case(
                raw_case,
                suite_path=suite_path,
                track_id=track_id,
                input_kind=input_kind,
                default_town=default_town,
                default_state=default_state,
                default_year_range=default_year_range,
            )
            for raw_case in raw_track.get("cases", [])
        )
        tracks.append(
            WalpoleBenchmarkTrack(
                id=track_id,
                description=str(raw_track.get("description", "")),
                input_kind=input_kind,
                cases=cases,
            )
        )

    return WalpoleBenchmarkSuite(
        source_path=str(suite_path),
        name=str(payload.get("name", suite_path.stem)),
        description=str(payload.get("description", "")),
        scope=str(payload.get("scope", "walpole_nh_late_1700s_house")),
        town=default_town,
        state=default_state,
        built_year_range=default_year_range,
        supported_material_groups=supported_material_groups,
        tracks=tuple(tracks),
    )


def _load_walpole_sample_values(
    case: WalpoleBenchmarkCase,
) -> tuple[np.ndarray, str]:
    """Load sample values for a Walpole benchmark case."""
    if case.input_kind == "measurements":
        if not case.measurement_artifact:
            raise FileNotFoundError("Missing measurement artifact")
        frame = load_measurements_csv(case.measurement_artifact)
        return np.asarray(frame["width"], dtype=np.float64), case.measurement_artifact

    if case.input_kind == "scan_session":
        if case.skip_if_missing_scan_artifact and not case.scan_artifact:
            raise FileNotFoundError("Missing scan artifact")
        if case.skip_if_missing_scan_artifact and case.scan_artifact and not Path(case.scan_artifact).exists():
            raise FileNotFoundError(f"Missing scan artifact at {case.scan_artifact}")
        if not case.session_artifact:
            raise FileNotFoundError("Missing measurement session artifact")
        frame = load_measurement_session(case.session_artifact)
        return np.asarray(frame["width"], dtype=np.float64), case.session_artifact

    raise ValueError(f"Unsupported Walpole input kind: {case.input_kind}")


def run_walpole_benchmark_case(
    case: WalpoleBenchmarkCase,
    *,
    reference_dir: str | Path,
    base_index: ChronologyIndex | None = None,
    matcher_cache: dict[str, CrossdateMatcher] | None = None,
    artifact_cache: dict[str, np.ndarray] | None = None,
    top_n: int = 10,
    min_overlap: int = 30,
) -> WalpoleBenchmarkCaseResult:
    """Run a single Walpole benchmark case."""
    matcher_cache = matcher_cache if matcher_cache is not None else {}
    artifact_cache = artifact_cache if artifact_cache is not None else {}
    reference_dir = Path(reference_dir)
    base_index = base_index or ChronologyIndex(reference_dir)

    source_name = Path(case.source_file).name if case.source_file else ""
    matcher = matcher_cache.get(source_name)
    if matcher is None:
        if source_name:
            source_entries = [
                entry for entry in base_index.entries
                if Path(entry.filepath).name.casefold() == source_name.casefold()
            ]
            family_ids, family_names = expand_site_family_selectors(
                base_index,
                site_ids=[entry.site_id for entry in source_entries],
                site_names=[entry.site_name for entry in source_entries],
            )
            subset = base_index.subset_excluding(
                filepaths=[case.source_file],
                site_ids=family_ids,
                site_names=family_names,
            )
        else:
            subset = base_index
        matcher = CrossdateMatcher(index=subset)
        matcher_cache[source_name] = matcher
    if source_name:
        source_entries = [
            entry for entry in base_index.entries
            if Path(entry.filepath).name.casefold() == source_name.casefold()
        ]
        excluded_family_count = count_site_family_entries(
            base_index,
            site_ids=[entry.site_id for entry in source_entries],
            site_names=[entry.site_name for entry in source_entries],
        )
    else:
        excluded_family_count = 0

    skip_reason = ""
    try:
        values = artifact_cache.get(case.id)
        artifact_path = ""
        if values is None:
            values, artifact_path = _load_walpole_sample_values(case)
            artifact_cache[case.id] = values
        else:
            artifact_path = case.measurement_artifact or case.session_artifact or ""
    except FileNotFoundError as exc:
        skip_reason = str(exc)
        return WalpoleBenchmarkCaseResult(
            case=case,
            status="skipped",
            analysis_status="skipped",
            skip_reason=skip_reason,
        )

    state_filter = list(case.state_filter)
    era_start = case.built_year_start - 25
    era_end = case.built_year_end + 25
    from ..analysis import analyze_sample

    context = MaterialInferenceContext(
        town=case.town,
        state=case.state,
        built_year_range=(case.built_year_start, case.built_year_end),
        member_type=case.member_type,
        profile_id="walpole_nh_late_1700s_house",
    )
    auto_report = analyze_sample(
        matcher,
        values,
        sample_name=case.series_id or case.id,
        has_bark_edge=case.has_bark_edge,
        orientation="auto",
        state_filter=state_filter or None,
        era_start=era_start,
        era_end=era_end,
        auto_material=True,
        context=context,
        min_overlap=min_overlap,
        top_n=top_n,
    )
    inference = auto_report.material_inference or {}
    inference_candidates = inference.get("material_candidates", [])

    material_match_rank = None
    for rank, candidate in enumerate(inference_candidates, start=1):
        if candidate.get("material_group") == case.material_group:
            material_match_rank = rank
            break

    # Validate the known manual material separately from automatic inference.
    report = analyze_sample(
        matcher,
        values,
        sample_name=case.series_id or case.id,
        has_bark_edge=case.has_bark_edge,
        orientation="auto",
        state_filter=state_filter or None,
        era_start=era_start,
        era_end=era_end,
        material_group=case.material_group,
        min_overlap=min_overlap,
        top_n=top_n,
    )

    top1 = report.best_candidate
    correct_year_rank = None
    if case.expected_outer_ring_year is not None:
        for rank, candidate in enumerate(report.candidates, start=1):
            if abs(candidate.outer_ring_year - case.expected_outer_ring_year) <= PASS_TOLERANCE_YEARS:
                correct_year_rank = rank
                break

    abstained_as_required = (
        inference.get("recommended_material") is None
        and auto_report.status == "inconclusive"
        and auto_report.best_candidate is None
    )
    date_correct = (
        top1 is not None
        and case.expected_outer_ring_year is not None
        and abs(top1.outer_ring_year - case.expected_outer_ring_year) <= PASS_TOLERANCE_YEARS
    )
    benchmark_status = "passed" if date_correct and abstained_as_required else "failed"

    result = WalpoleBenchmarkCaseResult(
        case=case,
        status=benchmark_status,
        analysis_status=report.status,
        material_inference_status=str(inference.get("status", "")),
        auto_analysis_status=auto_report.status,
        auto_candidate_count=len(auto_report.candidates),
        recommended_material=inference.get("recommended_material") or "",
        top_material_group=inference_candidates[0].get("material_group", "") if inference_candidates else "",
        material_match_rank=material_match_rank,
        material_match_in_top2=material_match_rank is not None and material_match_rank <= 2,
        input_artifact_kind=case.input_kind,
        input_artifact_path=artifact_path,
        reference_count=int(report.diagnostics.get("reference_count", 0)),
        excluded_reference_count=len(base_index.entries) - len(matcher.index.entries),
        excluded_site_family_count=excluded_family_count,
        candidate_count=len(report.candidates),
        top1_outer_ring_year=top1.outer_ring_year if top1 is not None else None,
        top1_error=(top1.outer_ring_year - case.expected_outer_ring_year) if top1 is not None and case.expected_outer_ring_year is not None else None,
        top1_reference_name=top1.reference_name if top1 is not None else "",
        top1_reference_state=top1.reference_state if top1 is not None else "",
        top1_reference_species=top1.reference_species if top1 is not None else "",
        top1_score=top1.composite_score if top1 is not None else None,
        top1_correlation=top1.correlation if top1 is not None else None,
        top1_t_value=top1.t_value if top1 is not None else None,
        correct_year_rank=correct_year_rank,
        correct_year_in_top5=correct_year_rank is not None and correct_year_rank <= 5,
        warning_count=len(report.warnings) + len(inference.get("warnings", [])),
        warnings=list(inference.get("warnings", [])) + list(report.warnings),
    )
    if benchmark_status == "passed":
        result.notes = "Automatic material selection abstained; the known manual material recovered within tolerance."
    else:
        result.notes = "Automatic material abstention and known-material dating did not both pass."
    return result


def summarize_walpole_benchmark_results(results: list[WalpoleBenchmarkCaseResult], *, suite: WalpoleBenchmarkSuite | None = None) -> dict:
    """Aggregate Walpole benchmark results into track and material summaries."""
    executed = [result for result in results if result.status != "skipped"]
    skipped = [result for result in results if result.status == "skipped"]

    def _summary(grouped_results: list[WalpoleBenchmarkCaseResult]) -> dict:
        count = len(grouped_results)
        if count == 0:
            return {
                "count": 0,
                "passed": 0,
                "failed": 0,
                "skipped": 0,
                "pass_rate": None,
                "material_top1": 0,
                "material_top1_rate": None,
                "material_top2": 0,
                "material_top2_rate": None,
                "material_recommended_precision": None,
                "top1_within_2_years": 0,
                "top1_within_2_years_rate": None,
                "top5_within_2_years": 0,
                "top5_within_2_years_rate": None,
                "recommended": 0,
                "recommended_rate": None,
            }

        passed = sum(1 for result in grouped_results if result.status == "passed")
        failed = sum(1 for result in grouped_results if result.status == "failed")
        skipped_count = sum(1 for result in grouped_results if result.status == "skipped")
        evaluable_count = count - skipped_count
        material_top1 = sum(1 for result in grouped_results if result.material_match_rank == 1)
        material_top2 = sum(1 for result in grouped_results if result.material_match_in_top2)
        recommended_materials = [result for result in grouped_results if result.recommended_material]
        recommended_material_correct = sum(1 for result in recommended_materials if result.recommended_material == result.case.material_group)
        top1_passes = sum(1 for result in grouped_results if result.top1_abs_error is not None and result.top1_abs_error <= PASS_TOLERANCE_YEARS)
        top5_hits = sum(1 for result in grouped_results if result.correct_year_in_top5)
        return {
            "count": count,
            "passed": passed,
            "failed": failed,
            "skipped": skipped_count,
            "evaluable": evaluable_count,
            "pass_rate": round(passed / evaluable_count, 4) if evaluable_count else None,
            "material_top1": material_top1,
            "material_top1_rate": round(material_top1 / evaluable_count, 4) if evaluable_count else None,
            "material_top2": material_top2,
            "material_top2_rate": round(material_top2 / evaluable_count, 4) if evaluable_count else None,
            "material_recommended_precision": (
                round(recommended_material_correct / len(recommended_materials), 4)
                if recommended_materials
                else None
            ),
            "top1_within_2_years": top1_passes,
            "top1_within_2_years_rate": round(top1_passes / evaluable_count, 4) if evaluable_count else None,
            "top5_within_2_years": top5_hits,
            "top5_within_2_years_rate": round(top5_hits / evaluable_count, 4) if evaluable_count else None,
            "recommended": sum(1 for result in grouped_results if result.analysis_status == "recommended"),
            "recommended_rate": (
                round(sum(1 for result in grouped_results if result.analysis_status == "recommended") / evaluable_count, 4)
                if evaluable_count else None
            ),
        }

    by_track: dict[str, list[WalpoleBenchmarkCaseResult]] = defaultdict(list)
    by_material_group: dict[str, list[WalpoleBenchmarkCaseResult]] = defaultdict(list)
    by_input_kind: dict[str, list[WalpoleBenchmarkCaseResult]] = defaultdict(list)
    by_skip_reason: Counter[str] = Counter()

    for result in results:
        by_track[result.case.track].append(result)
        by_material_group[result.case.material_group].append(result)
        by_input_kind[result.case.input_kind].append(result)
        if result.status == "skipped" and result.skip_reason:
            by_skip_reason[result.skip_reason] += 1

    unexpected_skips = [result.case.id for result in results if result.status == "skipped" and not result.case.expected_skip]
    missing_expected_skips = [result.case.id for result in results if result.case.expected_skip and result.status != "skipped"]
    required_cases_passed = all(result.status == "passed" for result in results if result.status != "skipped")
    source_families_excluded = all(
        result.excluded_site_family_count > 0
        for result in results
        if result.status != "skipped"
    )
    gate_checks = {
        "required_cases_passed": required_cases_passed and bool(executed),
        "source_site_families_excluded": source_families_excluded and bool(executed),
        "expected_skips": not unexpected_skips and not missing_expected_skips,
    }
    return {
        "suite": {
            "name": suite.name if suite is not None else None,
            "description": suite.description if suite is not None else None,
            "scope": suite.scope if suite is not None else None,
            "town": suite.town if suite is not None else None,
            "state": suite.state if suite is not None else None,
            "built_year_range": list(suite.built_year_range) if suite is not None else None,
            "supported_material_groups": list(suite.supported_material_groups) if suite is not None else [],
        },
        "overall": _summary(results),
        "executed": _summary(executed),
        "skipped": _summary(skipped),
        "track_summary": {
            key: _summary(value)
            for key, value in sorted(by_track.items())
        },
        "material_group_summary": {
            key: _summary(value)
            for key, value in sorted(by_material_group.items())
        },
        "input_kind_summary": {
            key: _summary(value)
            for key, value in sorted(by_input_kind.items())
        },
        "skip_reasons": dict(by_skip_reason),
        "gate": {
            "passed": all(gate_checks.values()),
            "checks": gate_checks,
            "unexpected_skips": unexpected_skips,
            "missing_expected_skips": missing_expected_skips,
        },
    }


def run_walpole_benchmark_suite(
    reference_dir: str | Path,
    suite_file: str | Path,
    *,
    top_n: int = 10,
    min_overlap: int = 30,
) -> dict:
    """Run the Walpole benchmark suite and return structured output."""
    suite = load_walpole_benchmark_suite(suite_file)
    base_index = ChronologyIndex(reference_dir)
    matcher_cache: dict[str, CrossdateMatcher] = {}
    artifact_cache: dict[str, np.ndarray] = {}
    results: list[WalpoleBenchmarkCaseResult] = []

    for track in suite.tracks:
        for case in track.cases:
            results.append(
                run_walpole_benchmark_case(
                    case,
                    reference_dir=reference_dir,
                    base_index=base_index,
                    matcher_cache=matcher_cache,
                    artifact_cache=artifact_cache,
                    top_n=top_n,
                    min_overlap=min_overlap,
                )
            )

    payload = {
        "reference_dir": str(Path(reference_dir).resolve()),
        "suite_file": suite.source_path,
        "results": [result.to_dict() for result in results],
        "summary": summarize_walpole_benchmark_results(results, suite=suite),
    }
    payload["gate"] = payload["summary"]["gate"]
    return payload


def _init_worker(reference_dir: str):
    global _WORKER_BASE_INDEX
    _WORKER_BASE_INDEX = ChronologyIndex(reference_dir)


def _run_file_cases(
    file_cases: list[BenchmarkCase],
    *,
    top_n: int,
    min_overlap: int,
    slice_config_path: str | Path | None = None,
    fixed_era: tuple[int, int] | None = None,
    family_holdout: bool = False,
    assume_bark_edge: bool = False,
) -> list[BenchmarkCaseResult]:
    global _WORKER_BASE_INDEX
    if _WORKER_BASE_INDEX is None:
        raise RuntimeError("Worker index was not initialized")

    matcher_cache: dict[str, CrossdateMatcher] = {}
    rwl_cache: dict[str, object] = {}
    return [
        run_benchmark_case(
            case,
            base_index=_WORKER_BASE_INDEX,
            matcher_cache=matcher_cache,
            rwl_cache=rwl_cache,
            top_n=top_n,
            min_overlap=min_overlap,
            slice_config_path=slice_config_path,
            fixed_era=fixed_era,
            family_holdout=family_holdout,
            assume_bark_edge=assume_bark_edge,
        )
        for case in file_cases
    ]
