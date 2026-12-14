"""
Benchmark-driven assisted ranking for cross-dating.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd

from ..materials.catalog import infer_material_group_from_species
from ..reference.chronology_index import ChronologyIndex, ReferenceManifestEntry
from .correlator import (
    CorrelationResult,
    _compute_sliding_stats,
    _prepare_series_stats,
    _segment_statistics,
    _SeriesStats,
    calculate_pvalue,
)
from .detrend import DetrendMethod, crossdate_transform, detrend_series, standardize

POLICY_VERSION = "2026.12-assisted-ranking-v3"
# Recommendation gate. The search compares a sample against every lag of every
# reference (about 1e5 alignments by default), so the best chance alignment of
# signal-free input reaches t of about 6. In leave-one-file-out runs over every
# eligible reference series (2026-11), 1 of 1,481 dates recommended at t >= 7.0
# was wrong; at t >= 5.0, 153 of 1,817 were wrong on series outside the tuning
# benchmark. A reference that covers under half of the sample leaves most of it
# uncompared, so such alignments stay ranked-only.
RECOMMEND_MIN_T_VALUE = 7.0
# A search across taxa must have a second, same-taxon site family at the
# exact winning year. This is a corroboration check, never a standalone gate.
CORROBORATION_MIN_T_VALUE = 5.0
RECOMMEND_MIN_CORRELATION = 0.40
RECOMMEND_MIN_OVERLAP = 50
RECOMMEND_MIN_OVERLAP_FRACTION = 0.5
YEAR_CONSENSUS_WINDOW = 2
TOP_PEAKS_PER_REFERENCE = 8
SPARSE_REFERENCE_WARNING_THRESHOLD = 8
SPARSE_REFERENCE_FORCE_BROAD_SEARCH_THRESHOLD = 3
GENUS_FALLBACK_MIN_REFERENCES = 8
GENUS_FALLBACK_MIN_STATES = 2
GENUS_FALLBACK_PENALTY = 0.025
BROAD_FALLBACK_PENALTY = 0.04
SUPPORTED_GENUS_FALLBACKS = {"PI", "QU"}
# Stand-in for a non-finite t-value: r = +1 gives t = +inf (capped high), r = -1
# gives t = -inf (capped low). A NaN t-value is never treated as evidence.
NON_FINITE_T_CAP = 15.0


def _finite_t(t_values):
    """Map +inf to the cap and -inf (or NaN) to its negative; finite values pass through."""
    # Most references produce finite t-values. Avoid allocating and copying a new
    # array for every reference in that common case.
    if np.isfinite(t_values).all():
        return t_values
    return np.nan_to_num(t_values, nan=-NON_FINITE_T_CAP, posinf=NON_FINITE_T_CAP, neginf=-NON_FINITE_T_CAP)


def _finite_median_inplace(values: np.ndarray) -> float:
    """Median of a nonempty finite 1-D scratch vector, without NaN/axis dispatch."""
    middle = values.size // 2
    if values.size % 2:
        values.partition(middle)
        return float(values[middle])
    values.partition((middle - 1, middle))
    return 0.5 * (float(values[middle - 1]) + float(values[middle]))


def _finite_t_scalar(t_value: float) -> float:
    """Map non-finite scalar t-values without allocating a NumPy array."""
    if math.isfinite(t_value):
        return t_value
    return NON_FINITE_T_CAP if t_value > 0.0 else -NON_FINITE_T_CAP


def _json_safe(value):
    """Normalize report values to strict JSON-compatible built-in types."""
    if isinstance(value, dict):
        return {str(key): _json_safe(subvalue) for key, subvalue in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def condition_sample(values: np.ndarray, detrend_method: DetrendMethod = DetrendMethod.SPLINE) -> np.ndarray:
    """Condition an oldest-to-newest sample exactly as ranking scores it."""
    if detrend_method == DetrendMethod.SPLINE:
        return crossdate_transform(values, spline_period=20.0, prewhiten_order=1)
    detrended, _ = detrend_series(values, method=detrend_method)
    return standardize(detrended, method="zscore")


def scored_reference(
    entry: ReferenceManifestEntry,
    detrend_method: DetrendMethod = DetrendMethod.SPLINE,
) -> np.ndarray:
    """Return the reference series a conditioned sample is correlated against."""
    if detrend_method == DetrendMethod.SPLINE:
        return entry.master_crossdate_values
    return entry.master_values


@dataclass
class SearchLane:
    """A single reference search lane used during candidate ranking."""

    name: str
    entries: list[ReferenceManifestEntry]
    lane_penalty: float = 0.0
    species_filter: list[str] | None = None
    rationale: str = ""
    fallback: bool = False


@dataclass
class SearchPlan:
    """Resolved search lanes and diagnostics for a dating run."""

    lanes: list[SearchLane]
    reference_count: int
    combined_reference_count: int
    recommendation_blocked: bool = False
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


@dataclass
class DatingCandidate:
    """Ranked candidate alignment for a sample."""

    reference_id: str
    reference_name: str
    reference_species: str
    reference_state: str
    reference_file_type: str
    reference_material_group: str
    proposed_start_year: int
    proposed_end_year: int
    correlation: float
    t_value: float
    p_value: float
    overlap: int
    gleichlauf: float
    segment_correlations: list[tuple[int, float, float]] = field(default_factory=list)
    segment_consistency: float = 0.0
    composite_score: float = 0.0
    score_gap_to_next: float = 0.0
    year_cluster_support: int = 1
    year_cluster_unique_families: int = 1
    year_cluster_bonus: float = 0.0
    search_lane: str = "species_primary"
    search_lane_penalty: float = 0.0
    is_recommended: bool = False
    rationale: list[str] = field(default_factory=list)
    corroborating_families: int | None = None

    @property
    def outer_ring_year(self) -> int:
        return self.proposed_end_year

    @property
    def felling_year(self) -> int:
        # Backwards-compatible alias. The CLI treats this as a candidate outer ring
        # year unless bark-edge and recommendation criteria are both satisfied.
        return self.outer_ring_year

    @property
    def confidence(self) -> str:
        if self.is_recommended:
            return "RECOMMENDED"
        if self.composite_score >= 0.4:
            return "RANKED"
        return "WEAK"

    def to_dict(self) -> dict:
        return _json_safe({
            "reference_id": self.reference_id,
            "reference_name": self.reference_name,
            "reference_species": self.reference_species,
            "reference_material_group": self.reference_material_group,
            "reference_state": self.reference_state,
            "reference_file_type": self.reference_file_type,
            "proposed_start_year": int(self.proposed_start_year),
            "outer_ring_year": int(self.outer_ring_year),
            "correlation": float(round(self.correlation, 4)),
            "t_value": float(round(self.t_value, 3)),
            "p_value": float(round(self.p_value, 6)),
            "overlap": int(self.overlap),
            "gleichlauf": float(round(self.gleichlauf, 2)),
            "segment_consistency": float(round(self.segment_consistency, 4)),
            "composite_score": float(round(self.composite_score, 4)),
            "score_gap_to_next": float(round(self.score_gap_to_next, 4)),
            "year_cluster_support": int(self.year_cluster_support),
            "year_cluster_unique_families": int(self.year_cluster_unique_families),
            "corroborating_families": self.corroborating_families,
            "year_cluster_bonus": float(round(self.year_cluster_bonus, 4)),
            "search_lane": self.search_lane,
            "search_lane_penalty": float(round(self.search_lane_penalty, 4)),
            "is_recommended": bool(self.is_recommended),
            "rationale": list(self.rationale),
            "segment_correlations": [
                {
                    "start_index": int(start),
                    "correlation": float(round(corr, 4)),
                    "t_value": float(round(t_val, 3)),
                }
                for start, corr, t_val in self.segment_correlations
            ],
        })


@dataclass
class DatingReport:
    """Stable machine-readable dating report."""

    sample_name: str
    sample_length: int
    bark_edge: bool
    requested_orientation: str
    chosen_orientation: str
    analysis_orientation: str
    status: str
    policy_version: str
    candidates: list[DatingCandidate]
    material_inference: dict | None = None
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    @property
    def best_candidate(self) -> DatingCandidate | None:
        return self.candidates[0] if self.candidates else None

    @property
    def matches(self) -> list[DatingCandidate]:
        return self.candidates

    @property
    def has_bark_edge(self) -> bool:
        return self.bark_edge

    @property
    def consensus_year(self) -> int | None:
        if self.status == "recommended" and self.best_candidate is not None:
            return self.best_candidate.outer_ring_year
        return None

    @property
    def consensus_confidence(self) -> str:
        return self.status.upper()

    @property
    def detrend_method(self) -> str:
        return str(self.diagnostics.get("detrend_method", "spline"))

    def to_dict(self) -> dict:
        return _json_safe({
            "status": self.status,
            "policy_version": self.policy_version,
            "sample": {
                "name": self.sample_name,
                "length": int(self.sample_length),
                "bark_edge": bool(self.bark_edge),
                "requested_orientation": self.requested_orientation,
                "chosen_orientation": self.chosen_orientation,
                "analysis_orientation": self.analysis_orientation,
            },
            "best_candidate": self.best_candidate.to_dict() if self.best_candidate else None,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "material_inference": self.material_inference,
            "diagnostics": self.diagnostics,
            "warnings": list(self.warnings),
        })

    def _normalize_scalars(self, value):
        # Kept as a compatibility hook for older callers.
        return _json_safe(value)


# Backwards-compatible aliases for older imports/tests.
MatchResult = DatingCandidate
CrossdateReport = DatingReport


class CrossdateMatcher:
    """Cross-dating engine producing ranked candidate reports."""

    def __init__(
        self,
        index: ChronologyIndex | None = None,
        reference_dir: str | Path | None = None,
        *,
        allow_remote_metadata: bool = False,
    ):
        if index is not None:
            self.index = index
        elif reference_dir is not None:
            self.index = ChronologyIndex(reference_dir, allow_remote_metadata=allow_remote_metadata)
        else:
            self.index = ChronologyIndex(allow_remote_metadata=allow_remote_metadata)

        # Indexed masters are immutable. Keep their moments across searches,
        # including repeated controls, without ever retaining a user's sample.
        self._reference_stats: dict[int, _SeriesStats] = {}

    def search_plan(
        self,
        *,
        sample_length: int,
        species_filter: list[str] | None = None,
        state_filter: list[str] | None = None,
        era_start: int = 1600,
        era_end: int = 1900,
        min_overlap: int = 30,
        max_references: int = 250,
        allow_sparse_fallback: bool = True,
    ) -> SearchPlan:
        """Resolve the same reference lanes that ``date_sample`` would search."""
        requested_species = [code.upper() for code in species_filter] if species_filter else None
        requested_states = [code.upper() for code in state_filter] if state_filter else None
        return self._build_search_plan(
            species_filter=requested_species,
            state_filter=requested_states,
            min_year=era_start - sample_length,
            max_year=era_end,
            min_overlap=min_overlap,
            max_references=max_references,
            allow_sparse_fallback=allow_sparse_fallback,
        )

    def date_sample(
        self,
        values: np.ndarray,
        sample_name: str = "sample",
        has_bark_edge: bool = False,
        orientation: str = "auto",
        species_filter: list[str] | None = None,
        state_filter: list[str] | None = None,
        era_start: int = 1600,
        era_end: int = 1900,
        detrend_method: DetrendMethod = DetrendMethod.SPLINE,
        min_overlap: int = 30,
        max_references: int = 250,
        top_n: int = 10,
        allow_sparse_fallback: bool = True,
    ) -> DatingReport:
        values = np.asarray(values, dtype=np.float64)
        top_n = max(1, int(top_n))
        warnings: list[str] = []
        requested_species = [code.upper() for code in species_filter] if species_filter else None
        requested_states = [code.upper() for code in state_filter] if state_filter else None

        if len(values) < 10:
            warnings.append("Sample too short for assisted ranking. Minimum 10 rings required.")
            return self._build_report(
                sample_name=sample_name,
                sample_length=len(values),
                bark_edge=has_bark_edge,
                requested_orientation=orientation,
                chosen_orientation="oldest_to_newest",
                status="inconclusive",
                candidates=[],
                warnings=warnings,
                diagnostics={
                    "detrend_method": detrend_method.value,
                    "reference_count": 0,
                    "min_overlap": min_overlap,
                    "failed_recommendation_criteria": ["no_candidate_alignment"],
                },
            )

        search_plan = self.search_plan(
            sample_length=len(values),
            species_filter=requested_species,
            state_filter=requested_states,
            era_start=era_start,
            era_end=era_end,
            min_overlap=min_overlap,
            max_references=max_references,
            allow_sparse_fallback=allow_sparse_fallback,
        )
        warnings.extend(search_plan.warnings)

        if not search_plan.lanes:
            warnings.append("No reference chronologies matched the requested filters and era.")
            return self._build_report(
                sample_name=sample_name,
                sample_length=len(values),
                bark_edge=has_bark_edge,
                requested_orientation=orientation,
                chosen_orientation="oldest_to_newest",
                status="inconclusive",
                candidates=[],
                warnings=warnings,
                diagnostics={
                    "detrend_method": detrend_method.value,
                    "reference_count": int(search_plan.reference_count),
                    "combined_reference_count": int(search_plan.combined_reference_count),
                    "min_overlap": min_overlap,
                    "failed_recommendation_criteria": ["no_candidate_alignment"],
                    **search_plan.diagnostics,
                },
            )

        orientation_runs = self._resolve_orientations(values, orientation)
        best_run: tuple[str, list[DatingCandidate], np.ndarray] | None = None
        if len(self._reference_stats) > 2 * len(self.index):
            self._reference_stats.clear()
        reference_stats_cache = self._reference_stats

        for assumed_orientation, normalized_values in orientation_runs:
            try:
                sample_std = condition_sample(normalized_values, detrend_method)
            except Exception as exc:
                warnings.append(f"Detrending failed for {assumed_orientation}: {exc}")
                continue

            ranked_candidates = self._rank_candidates(
                sample_std=sample_std,
                bark_edge=has_bark_edge,
                search_lanes=search_plan.lanes,
                era_start=era_start,
                era_end=era_end,
                min_overlap=min_overlap,
                top_n=top_n,
                species_filter=requested_species,
                state_filter=requested_states,
                detrend_method=detrend_method,
                reference_stats_cache=reference_stats_cache,
            )

            if best_run is None:
                best_run = (assumed_orientation, ranked_candidates, sample_std)
                continue

            current_best = ranked_candidates[0].composite_score if ranked_candidates else -1.0
            previous_best = best_run[1][0].composite_score if best_run[1] else -1.0
            if current_best > previous_best:
                best_run = (assumed_orientation, ranked_candidates, sample_std)

        if best_run is None:
            warnings.append("All analysis attempts failed during sample preparation.")
            return self._build_report(
                sample_name=sample_name,
                sample_length=len(values),
                bark_edge=has_bark_edge,
                requested_orientation=orientation,
                chosen_orientation="oldest_to_newest",
                status="inconclusive",
                candidates=[],
                warnings=warnings,
                diagnostics={
                    "detrend_method": detrend_method.value,
                    "reference_count": int(search_plan.reference_count),
                    "combined_reference_count": int(search_plan.combined_reference_count),
                    "min_overlap": min_overlap,
                    "failed_recommendation_criteria": ["no_candidate_alignment"],
                    **search_plan.diagnostics,
                },
            )

        chosen_orientation, ranked_candidates, sample_std = best_run
        if ranked_candidates:
            ranked_candidates[0].is_recommended = self._is_recommended(
                ranked_candidates[0],
                recommendation_blocked=search_plan.recommendation_blocked,
            )
            ranked_candidates = self._select_top_candidates(
                ranked_candidates,
                top_n=top_n,
                is_recommended=ranked_candidates[0].is_recommended,
            )
            recommendation_failures = self._recommendation_failures(
                ranked_candidates[0],
                recommendation_blocked=search_plan.recommendation_blocked,
            )
        else:
            recommendation_failures = ["no_candidate_alignment"]
        status = self._determine_status(ranked_candidates, warnings)

        if "no_exact_year_same_taxon_corroboration" in recommendation_failures:
            warnings.append(
                "Unrestricted searches require a second same-taxon site family "
                f"supporting the exact year with t >= {CORROBORATION_MIN_T_VALUE:g} "
                f"and at least {RECOMMEND_MIN_OVERLAP} paired rings."
            )
        if status == "ranked" and ranked_candidates:
            warnings.append(
                "Candidates were ranked, but no alignment cleared the recommendation policy. "
                "Treat the output as assisted ranking rather than a secure date."
            )
        if status == "inconclusive" and not ranked_candidates:
            warnings.append("No usable candidate alignments were produced.")

        return self._build_report(
            sample_name=sample_name,
            sample_length=len(values),
            bark_edge=has_bark_edge,
            requested_orientation=orientation,
            chosen_orientation=chosen_orientation,
            status=status,
            candidates=ranked_candidates[:top_n],
            warnings=warnings,
            diagnostics={
                "detrend_method": detrend_method.value,
                "reference_count": int(search_plan.reference_count),
                "combined_reference_count": int(search_plan.combined_reference_count),
                "min_overlap": int(min_overlap),
                "top_score": float(ranked_candidates[0].composite_score) if ranked_candidates else None,
                "top_correlation": float(ranked_candidates[0].correlation) if ranked_candidates else None,
                "top_t_value": float(ranked_candidates[0].t_value) if ranked_candidates else None,
                "failed_recommendation_criteria": recommendation_failures,
                **search_plan.diagnostics,
            },
        )

    def _resolve_orientations(
        self,
        values: np.ndarray,
        orientation: str,
    ) -> list[tuple[str, np.ndarray]]:
        if orientation == "oldest_to_newest":
            return [("oldest_to_newest", values)]
        if orientation == "bark_to_pith":
            return [("bark_to_pith", values[::-1])]
        return [
            ("oldest_to_newest", values),
            ("bark_to_pith", values[::-1]),
        ]

    def _build_search_plan(
        self,
        *,
        species_filter: list[str] | None,
        state_filter: list[str] | None,
        min_year: int,
        max_year: int,
        min_overlap: int,
        max_references: int,
        allow_sparse_fallback: bool = True,
    ) -> SearchPlan:
        warnings: list[str] = []
        lanes: list[SearchLane] = []
        lane_summaries: list[dict] = []

        if not species_filter:
            entries = self.index.search(
                states=state_filter,
                min_year=min_year,
                max_year=max_year,
                min_overlap=min_overlap,
            )[:max_references]
            if entries:
                lanes.append(
                    SearchLane(
                        name="all_references",
                        entries=entries,
                        rationale="all-reference search lane",
                    )
                )
                lane_summaries.append(
                    {
                        "name": "all_references",
                        "reference_count": len(entries),
                        "fallback": False,
                        "lane_penalty": 0.0,
                    }
                )
            return SearchPlan(
                lanes=lanes,
                reference_count=len(entries),
                combined_reference_count=len(entries),
                diagnostics={
                    "search_strategy": "all_references",
                    "search_lanes": lane_summaries,
                    "sparse_reference_coverage": False,
                },
            )

        primary_entries = self.index.search(
            species=species_filter,
            states=state_filter,
            min_year=min_year,
            max_year=max_year,
            min_overlap=min_overlap,
        )
        primary_count = len(primary_entries)
        sparse_coverage = primary_count < SPARSE_REFERENCE_WARNING_THRESHOLD

        if primary_entries:
            primary_lane_entries = primary_entries[:max_references]
            lanes.append(
                SearchLane(
                    name="species_primary",
                    entries=primary_lane_entries,
                    species_filter=species_filter,
                    rationale="same-species lane",
                )
            )
            lane_summaries.append(
                {
                    "name": "species_primary",
                    "reference_count": len(primary_lane_entries),
                    "fallback": False,
                    "lane_penalty": 0.0,
                }
            )

        fallback_species: set[str] = set(species_filter)
        if sparse_coverage and allow_sparse_fallback:
            genus_lane = self._build_genus_fallback_lane(
                species_filter=species_filter,
                state_filter=state_filter,
                min_year=min_year,
                max_year=max_year,
                min_overlap=min_overlap,
                max_references=max_references,
            )
            if genus_lane is not None:
                lanes.append(genus_lane)
                lane_summaries.append(
                    {
                        "name": genus_lane.name,
                        "reference_count": len(genus_lane.entries),
                        "fallback": True,
                        "lane_penalty": genus_lane.lane_penalty,
                    }
                )
                fallback_species.update(genus_lane.species_filter or [])

            if primary_count <= SPARSE_REFERENCE_FORCE_BROAD_SEARCH_THRESHOLD or genus_lane is None:
                broad_lane = self._build_broad_fallback_lane(
                    state_filter=state_filter,
                    min_year=min_year,
                    max_year=max_year,
                    min_overlap=min_overlap,
                    max_references=max_references,
                    exclude_species=sorted(fallback_species),
                )
                if broad_lane is not None:
                    lanes.append(broad_lane)
                    lane_summaries.append(
                        {
                            "name": broad_lane.name,
                            "reference_count": len(broad_lane.entries),
                            "fallback": True,
                            "lane_penalty": broad_lane.lane_penalty,
                        }
                    )

        if primary_count == 0:
            if allow_sparse_fallback:
                warnings.append(
                    "No same-species references matched the requested filters. Broader fallback lanes were used."
                )
            else:
                warnings.append("No same-species references matched the requested filters.")
        elif primary_count <= SPARSE_REFERENCE_FORCE_BROAD_SEARCH_THRESHOLD:
            if allow_sparse_fallback:
                warnings.append(
                    f"Same-species coverage is extremely sparse ({primary_count} references). "
                    "Broader fallback lanes were evaluated and recommendation is disabled."
                )
            else:
                warnings.append(
                    f"Same-species coverage is extremely sparse ({primary_count} references). "
                    "Recommendation is disabled."
                )
        elif sparse_coverage:
            if allow_sparse_fallback:
                warnings.append(
                    f"Same-species coverage is sparse ({primary_count} references). "
                    "Fallback lanes were evaluated and recommendation is disabled."
                )
            else:
                warnings.append(
                    f"Same-species coverage is sparse ({primary_count} references). "
                    "Recommendation is disabled."
                )

        combined_reference_count = sum(len(lane.entries) for lane in lanes)
        diagnostics = {
            "search_strategy": (
                "sparse_fallback"
                if (sparse_coverage and allow_sparse_fallback)
                else "species_primary"
            ),
            "search_lanes": lane_summaries,
            "sparse_reference_coverage": sparse_coverage,
            "requested_species_filter": list(species_filter),
        }
        if state_filter:
            diagnostics["requested_state_filter"] = list(state_filter)

        return SearchPlan(
            lanes=lanes,
            reference_count=primary_count,
            combined_reference_count=combined_reference_count,
            recommendation_blocked=sparse_coverage,
            warnings=warnings,
            diagnostics=diagnostics,
        )

    def _build_genus_fallback_lane(
        self,
        *,
        species_filter: list[str],
        state_filter: list[str] | None,
        min_year: int,
        max_year: int,
        min_overlap: int,
        max_references: int,
    ) -> SearchLane | None:
        genera = {self._species_genus_code(code) for code in species_filter if self._species_genus_code(code)}
        if len(genera) != 1:
            return None

        genus = next(iter(genera))
        if genus not in SUPPORTED_GENUS_FALLBACKS:
            return None

        alt_species = sorted(
            code
            for code in self.index.get_species()
            if self._species_genus_code(code) == genus and code not in species_filter
        )
        if not alt_species:
            return None

        entries = self.index.search(
            species=alt_species,
            states=state_filter,
            min_year=min_year,
            max_year=max_year,
            min_overlap=min_overlap,
        )
        fallback_states = {entry.state for entry in entries if entry.state}
        if len(entries) < GENUS_FALLBACK_MIN_REFERENCES or len(fallback_states) < GENUS_FALLBACK_MIN_STATES:
            return None

        return SearchLane(
            name=f"{genus.lower()}_genus_fallback",
            entries=entries[:max_references],
            lane_penalty=GENUS_FALLBACK_PENALTY,
            species_filter=alt_species,
            rationale=f"same-genus fallback ({genus}*)",
            fallback=True,
        )

    def _build_broad_fallback_lane(
        self,
        *,
        state_filter: list[str] | None,
        min_year: int,
        max_year: int,
        min_overlap: int,
        max_references: int,
        exclude_species: list[str],
    ) -> SearchLane | None:
        entries = self.index.search(
            states=state_filter,
            min_year=min_year,
            max_year=max_year,
            min_overlap=min_overlap,
        )
        filtered_entries = [
            entry for entry in entries
            if not entry.species or entry.species not in exclude_species
        ]
        if not filtered_entries:
            return None

        return SearchLane(
            name="broad_fallback",
            entries=filtered_entries[:max_references],
            lane_penalty=BROAD_FALLBACK_PENALTY,
            rationale="broad fallback lane",
            fallback=True,
        )

    def _species_genus_code(self, species_code: str) -> str:
        code = (species_code or "").upper()
        return code[:2] if len(code) >= 2 else ""

    def _rank_candidates(
        self,
        *,
        sample_std: np.ndarray,
        bark_edge: bool,
        search_lanes: list[SearchLane],
        era_start: int,
        era_end: int,
        min_overlap: int,
        top_n: int,
        species_filter: list[str] | None,
        state_filter: list[str] | None,
        detrend_method: DetrendMethod = DetrendMethod.SPLINE,
        reference_stats_cache: dict[int, _SeriesStats] | None = None,
    ) -> list[DatingCandidate]:
        n_sample = len(sample_std)
        sample_stats = _prepare_series_stats(sample_std)
        if reference_stats_cache is None:
            reference_stats_cache = {}
        min_position = int(era_start) - n_sample + 1
        max_position = int(era_end) - n_sample + 1

        # Pass 1: Collect top peaks per reference within the requested era and
        # build a cross-reference calendar-year evidence grid.
        raw_peaks: list[tuple[SearchLane, ReferenceManifestEntry, np.ndarray, CorrelationResult, float]] = []
        year_evidence: dict[int, float] = {}
        year_support_refs: dict[int, set[str]] = {}
        year_support_families: dict[int, set[str]] = {}
        seen_ref_ids: set[str] = set()

        primary_lane_count = sum(
            len(lane.entries) for lane in search_lanes if not lane.fallback
        )

        for lane in search_lanes:
            if not lane.fallback:
                lane_weight = 1.0
            elif lane.name.endswith("_genus_fallback"):
                lane_weight = 0.40 if primary_lane_count >= 2 else 0.70
            else:
                lane_weight = 0.15 if primary_lane_count >= 2 else 0.60

            for entry in lane.entries:
                ref_key = f"{entry.site_id}:{entry.filepath}"
                if ref_key in seen_ref_ids:
                    continue
                seen_ref_ids.add(ref_key)

                reference = scored_reference(entry, detrend_method)
                if len(reference) < min_overlap:
                    continue
                reference_key = id(reference)
                reference_stats = reference_stats_cache.get(reference_key)
                if reference_stats is None:
                    reference_stats = _prepare_series_stats(reference)
                    if not reference.flags.writeable:
                        reference_stats_cache[reference_key] = reference_stats

                positions, corrs, t_vals, p_vals, overlaps, glks = _compute_sliding_stats(
                    sample_std,
                    reference,
                    entry.master_start_year,
                    min_overlap=min_overlap,
                    min_position=min_position,
                    max_position=max_position,
                    # p-values affect only selected peaks, not the calendar-year
                    # evidence grid. GLK is calculated across the lag vector once;
                    # this is cheaper than running NumPy on each selected peak.
                    compute_glk=True,
                    compute_p=False,
                    sample_stats=sample_stats,
                    reference_stats=reference_stats,
                )
                usable = ~np.isnan(t_vals)
                if not usable.all():
                    # An undefined statistic is not an alignment; it must never win a peak.
                    positions, corrs, t_vals, p_vals, overlaps, glks = (
                        arr[usable] for arr in (positions, corrs, t_vals, p_vals, overlaps, glks)
                    )
                if len(positions) == 0:
                    continue

                t_finite = _finite_t(t_vals)
                # Reuse disposable working arrays so median selection does not make
                # another full copy for each of the two order statistics.
                t_med = _finite_median_inplace(t_finite.copy())
                t_deviations = np.abs(t_finite - t_med)
                t_mad = _finite_median_inplace(t_deviations) * 1.4826
                t_z_arr = (t_finite - t_med) / max(t_mad, 0.5)

                k = min(TOP_PEAKS_PER_REFERENCE, len(t_vals))
                top_idx = np.argpartition(t_finite, -k)[-k:]
                top_idx = top_idx[np.argsort(t_finite[top_idx])[::-1]]

                family_name = self._normalize_reference_family(entry.site_name)
                for rank_i, idx in enumerate(top_idx):
                    tf = float(t_finite[idx])
                    rf = float(corrs[idx])
                    if rank_i > 0 and (tf <= 2.0 or rf <= 0.12):
                        continue

                    result = CorrelationResult(
                        position=int(positions[idx]),
                        correlation=rf,
                        t_value=float(t_vals[idx]),
                        p_value=math.nan,  # Computed only for finalists in pass 3.
                        overlap=int(overlaps[idx]),
                        gleichlauf=float(glks[idx]),
                    )
                    tz = float(t_z_arr[idx])
                    raw_peaks.append((lane, entry, reference, result, tz))

                    if tf > 2.0 and rf > 0.12:
                        end_yr = int(result.position + n_sample - 1)
                        ov_ratio = float(result.overlap) / max(n_sample, 1)
                        contrib = (
                            max(0.0, tf - 2.0)
                            * max(0.0, rf)
                            * (ov_ratio ** 0.75)
                            * (1.0 + 0.2 * max(0.0, tz - 2.5))
                            * lane_weight
                        )
                        year_evidence[end_yr] = year_evidence.get(end_yr, 0.0) + contrib
                        year_support_refs.setdefault(end_yr, set()).add(entry.site_id)
                        year_support_families.setdefault(end_yr, set()).add(family_name)

        if not raw_peaks:
            return []

        max_year_ev = max(year_evidence.values()) if year_evidence else 0.0

        # Pass 2: Score peaks with multi-site year consensus and keep the best
        # alignment per reference site.
        best_per_ref: dict[str, tuple[float, SearchLane, ReferenceManifestEntry, np.ndarray, CorrelationResult, float, int, int, float]] = {}

        consensus_by_year: dict[int, tuple[int, int, float]] = {}
        for lane, entry, reference, result, tz in raw_peaks:
            end_yr = int(result.position + n_sample - 1)

            # All peaks in a given year share the same evidence neighborhood.
            if end_yr not in consensus_by_year:
                # Aggregate cluster support within +/- YEAR_CONSENSUS_WINDOW,
                # weighting exact-year evidence highest.
                cluster_refs: set[str] = set()
                cluster_families: set[str] = set()
                exact_ev = year_evidence.get(end_yr, 0.0)
                neighbor_ev = 0.0
                for delta in range(-YEAR_CONSENSUS_WINDOW, YEAR_CONSENSUS_WINDOW + 1):
                    yr_d = end_yr + delta
                    if yr_d in year_support_refs:
                        cluster_refs.update(year_support_refs[yr_d])
                        cluster_families.update(year_support_families[yr_d])
                    if delta != 0 and yr_d in year_evidence:
                        neighbor_ev += year_evidence[yr_d] * (0.25 if abs(delta) == 1 else 0.1)

                support = max(1, len(cluster_refs))
                unique_families = max(1, len(cluster_families))
                ev_ratio = ((exact_ev + neighbor_ev) / max_year_ev) if max_year_ev > 0.0 else 0.0

                # Consensus bonus rewards multi-site agreement and normalized year-grid dominance.
                cluster_bonus = self._compute_consensus_bonus(
                    support=support,
                    unique_families=unique_families,
                    ev_ratio=ev_ratio,
                    exact_ev=exact_ev,
                    max_year_ev=max_year_ev,
                )
                consensus_by_year[end_yr] = (support, unique_families, cluster_bonus)
            support, unique_families, cluster_bonus = consensus_by_year[end_yr]

            # Fast pre-score (without segment_correlation yet) to select best peak per reference.
            base_fast = self._score_candidate(
                result=result,
                segment_consistency=0.0,
                entry=entry,
                species_filter=species_filter,
                state_filter=state_filter,
                sample_length=n_sample,
                peak_z=tz,
            ) - lane.lane_penalty

            prelim_score = base_fast + cluster_bonus

            # Keep the strongest peak per (reference, year_bucket) so a strong
            # runner-up match at an alternate calendar year is not erased when
            # the same reference also happens to peak near another cluster.
            year_bucket = end_yr // (YEAR_CONSENSUS_WINDOW * 2 + 1)
            ref_key = f"{entry.site_id}:{entry.filepath}:{year_bucket}"
            prev = best_per_ref.get(ref_key)
            if prev is None or prelim_score > prev[0]:
                best_per_ref[ref_key] = (
                    prelim_score,
                    lane,
                    entry,
                    reference,
                    result,
                    tz,
                    support,
                    unique_families,
                    cluster_bonus,
                )

        # Pass 3: Compute exact segment correlations (supporting partial overlaps)
        # for the top candidate peaks and construct DatingCandidate objects.
        top_prelim = sorted(best_per_ref.values(), key=lambda item: item[0], reverse=True)
        eval_limit = max(top_n * 4, 50)
        finalists = top_prelim[:eval_limit]
        segments = self._candidate_segments(
            sample_std,
            [(ref, peak.position - entry.master_start_year) for _, _, entry, ref, peak, *_ in finalists],
        )
        ranked: list[DatingCandidate] = []
        for (
            _prelim,
            lane,
            entry,
            reference,
            best,
            tz,
            support,
            unique_families,
            cluster_bonus,
        ), seg_corrs in zip(finalists, segments, strict=True):
            proposed_end = int(best.position + n_sample - 1)
            segment_consistency = self._segment_consistency(seg_corrs)
            base_score = self._score_candidate(
                result=best,
                segment_consistency=segment_consistency,
                entry=entry,
                species_filter=species_filter,
                state_filter=state_filter,
                sample_length=n_sample,
                peak_z=tz,
            ) - lane.lane_penalty

            composite_score = max(0.0, base_score + cluster_bonus)
            rationale = self._candidate_rationale(best, segment_consistency, bark_edge, entry)
            if lane.rationale:
                rationale.append(lane.rationale)
            if unique_families >= 3:
                rationale.append("multi-family year consensus")
            elif support >= 2:
                rationale.append("limited year consensus")
            else:
                rationale.append("isolated-year candidate")
            if support >= 2:
                rationale.append(f"year-consensus={support}")

            ranked.append(
                DatingCandidate(
                    reference_id=entry.site_id,
                    reference_name=entry.site_name,
                    reference_species=entry.species,
                    reference_material_group=entry.material_group or infer_material_group_from_species(entry.species),
                    reference_state=entry.state,
                    reference_file_type=entry.file_type,
                    proposed_start_year=int(best.position),
                    proposed_end_year=proposed_end,
                    correlation=float(best.correlation),
                    t_value=float(best.t_value),
                    p_value=calculate_pvalue(best.t_value, best.overlap),
                    overlap=int(best.overlap),
                    gleichlauf=float(best.gleichlauf),
                    segment_correlations=seg_corrs,
                    segment_consistency=float(segment_consistency),
                    composite_score=float(composite_score),
                    year_cluster_support=int(support),
                    year_cluster_unique_families=int(unique_families),
                    year_cluster_bonus=float(cluster_bonus),
                    search_lane=lane.name,
                    search_lane_penalty=float(lane.lane_penalty),
                    rationale=rationale,
                )
            )

        ranked.sort(
            key=lambda candidate: (
                candidate.composite_score,
                candidate.year_cluster_bonus,
                candidate.year_cluster_support,
                candidate.t_value,
                candidate.correlation,
            ),
            reverse=True,
        )

        # Compute score_gap_to_next against the strongest candidate from a
        # DISTINCT calendar year (outside +/- YEAR_CONSENSUS_WINDOW) so that
        # strong multi-site agreement on the same year does not penalize itself!
        for candidate in ranked:
            next_distinct_score = 0.0
            for other in ranked:
                if abs(other.outer_ring_year - candidate.outer_ring_year) > YEAR_CONSENSUS_WINDOW:
                    next_distinct_score = other.composite_score
                    break
            candidate.score_gap_to_next = float(candidate.composite_score - next_distinct_score)

        if ranked and not species_filter:
            # Count only other families in the same orientation. The broad
            # +/-2 consensus also includes other taxa and related site updates.
            winner = ranked[0]
            family = self._normalize_reference_family(winner.reference_name)
            other_families = {
                self._normalize_reference_family(entry.site_name)
                for _, entry, _, peak, _ in raw_peaks
                if peak.position == winner.proposed_start_year
                and peak.t_value >= CORROBORATION_MIN_T_VALUE
                and peak.overlap >= RECOMMEND_MIN_OVERLAP
                and entry.site_id != winner.reference_id
                and entry.species == winner.reference_species
                and entry.species
            }
            winner.corroborating_families = len(other_families - {"", family}) if family else 0

        return ranked

    def _compute_consensus_bonus(
        self,
        *,
        support: int,
        unique_families: int,
        ev_ratio: float,
        exact_ev: float,
        max_year_ev: float,
    ) -> float:
        if support <= 1 and max_year_ev > 0.0:
            # Isolated single-site peak: penalize slightly unless it IS the dominant evidence.
            return 0.06 * ev_ratio - 0.04
        family_bonus = min(0.18, max(0.0, 0.025 * (support - 1) + 0.02 * (unique_families - 1)))
        exact_ratio = (exact_ev / max_year_ev) if max_year_ev > 0.0 else 0.0
        evidence_bonus = 0.28 * min(1.0, ev_ratio) + 0.10 * min(1.0, exact_ratio)
        return family_bonus + evidence_bonus

    @staticmethod
    def _normalize_reference_family(reference_name: str) -> str:
        normalized = re.sub(r"[^a-z0-9]+", " ", reference_name.lower()).strip()
        tokens = [
            token
            for token in normalized.split()
            if token not in {"update", "historical", "recollection", "core", "cores", "long", "new"}
        ]
        return " ".join(tokens) or normalized

    @staticmethod
    def _candidate_segments(
        sample: np.ndarray, alignments: list[tuple[np.ndarray, int]]
    ) -> list[list[tuple[int, float, float]]]:
        """Score all finalist windows of one length together, retaining sample coordinates."""
        results: list[list[tuple[int, float, float]]] = [[] for _ in alignments]
        windows: dict[int, list[tuple[int, int, np.ndarray]]] = defaultdict(list)
        for candidate, (reference, offset) in enumerate(alignments):
            first = max(0, -offset)
            end = min(len(sample), len(reference) - offset)
            overlap = end - first
            length = min(50, max(20, overlap // 2))
            lag = max(10, min(25, overlap // 4))
            for start in range(first, end - length + 1, lag):
                ref_start = start + offset
                windows[length].append((candidate, start, reference[ref_start : ref_start + length]))

        # Do not pad shorter rows. The reduction order and missing-year masks
        # must agree with scoring a single candidate, including near thresholds.
        for length, rows in windows.items():
            # Bound temporary matrices even for a large user-specified top_n.
            for chunk in batched(rows, 2048):
                candidates, starts, refs = zip(*chunk, strict=True)
                samples = sample[np.asarray(starts)[:, None] + np.arange(length)]
                for row, corr, t_value in _segment_statistics(samples, np.asarray(refs)):
                    results[candidates[row]].append((starts[row], corr, t_value))
        return results

    def _segment_consistency(self, segment_results: list[tuple[int, float, float]]) -> float:
        if not segment_results:
            return 0.0
        strong = sum(1 for _, _, t_val in segment_results if t_val >= 3.0)
        return strong / len(segment_results)

    def _score_candidate(
        self,
        *,
        result: CorrelationResult,
        segment_consistency: float,
        entry: ReferenceManifestEntry,
        species_filter: list[str] | None,
        state_filter: list[str] | None,
        sample_length: int | None = None,
        peak_z: float = 0.0,
    ) -> float:
        corr_score = max(0.0, min(result.correlation, 1.0))
        t_val = _finite_t_scalar(float(result.t_value))
        t_score = max(0.0, min(t_val / 8.0, 1.0))
        abs_overlap_score = max(0.0, min(result.overlap / 100.0, 1.0))
        if sample_length and sample_length > 0:
            frac_overlap = max(0.0, min(result.overlap / float(sample_length), 1.0))
            overlap_score = 0.45 * abs_overlap_score + 0.55 * (frac_overlap ** 0.75)
            # Attenuate short edge-sliver correlations on long samples so a 30-year
            # sliver cannot outrank a full-length match purely on inflated raw r.
            edge_factor = 0.65 + 0.35 * (frac_overlap ** 0.5)
        else:
            overlap_score = abs_overlap_score
            edge_factor = 1.0
        glk_score = max(0.0, min(result.gleichlauf / 100.0, 1.0))
        prominence_score = max(0.0, min((peak_z - 2.0) / 6.0, 1.0))

        meta_score = 1.0
        if not entry.species:
            meta_score -= 0.05
        if not entry.state:
            meta_score -= 0.03
        if species_filter and entry.species in species_filter:
            meta_score += 0.02
        if state_filter and entry.state in state_filter:
            meta_score += 0.02

        composite = (
            corr_score * 0.24
            + t_score * 0.32
            + overlap_score * 0.16
            + glk_score * 0.08
            + segment_consistency * 0.12
            + prominence_score * 0.08
        ) * edge_factor * max(0.0, meta_score)
        return composite

    def _recommendation_failures(
        self,
        candidate: DatingCandidate,
        *,
        recommendation_blocked: bool = False,
    ) -> list[str]:
        """List the date policy checks that prevent recommending this peak."""
        failed: list[str] = []
        if recommendation_blocked:
            failed.append("sparse_reference_coverage")
        if candidate.search_lane == "all_references" and not candidate.corroborating_families:
            failed.append("no_exact_year_same_taxon_corroboration")
        sample_length = candidate.proposed_end_year - candidate.proposed_start_year + 1
        checks = (
            (candidate.composite_score >= 0.62, "composite_score_below_threshold"),
            (candidate.correlation >= RECOMMEND_MIN_CORRELATION, "correlation_below_threshold"),
            (candidate.t_value >= RECOMMEND_MIN_T_VALUE, "t_value_below_threshold"),
            (candidate.overlap >= RECOMMEND_MIN_OVERLAP, "overlap_below_threshold"),
            (
                candidate.overlap >= RECOMMEND_MIN_OVERLAP_FRACTION * sample_length,
                "overlap_fraction_below_threshold",
            ),
            (candidate.segment_consistency >= 0.5, "segment_consistency_below_threshold"),
            (candidate.year_cluster_support >= 2, "year_consensus_support_below_threshold"),
            (candidate.score_gap_to_next >= 0.05, "score_gap_below_threshold"),
        )
        failed.extend(name for passed, name in checks if not passed)
        return failed

    def _candidate_rationale(
        self,
        result: CorrelationResult,
        segment_consistency: float,
        bark_edge: bool,
        entry: ReferenceManifestEntry,
    ) -> list[str]:
        rationale: list[str] = []

        if result.correlation >= 0.5:
            rationale.append("strong correlation")
        elif result.correlation >= 0.35:
            rationale.append("moderate correlation")
        else:
            rationale.append("weak correlation")

        # "high" is reserved for t-values that clear the recommendation gate.
        if result.t_value >= RECOMMEND_MIN_T_VALUE:
            rationale.append("high t-value")
        elif result.t_value >= 4.0:
            rationale.append("useful but not secure t-value")
        else:
            rationale.append("borderline t-value")

        if segment_consistency >= 0.7:
            rationale.append("consistent segments")
        elif segment_consistency > 0:
            rationale.append("mixed segment support")
        else:
            rationale.append("no segment consistency")

        if bark_edge:
            rationale.append("bark-edge supplied")
        else:
            rationale.append("outer-ring year only")

        if entry.species:
            rationale.append(f"species={entry.species}")

        return rationale

    def _select_top_candidates(
        self,
        ranked: list[DatingCandidate],
        *,
        top_n: int,
        is_recommended: bool,
    ) -> list[DatingCandidate]:
        """
        Select top_n candidates in strict descending composite_score order.

        For recommended dates, return the top-scoring distinct corroborating
        references directly. For non-recommended (assisted-ranking) dates, keep
        the strongest representative per +/-2-year cluster so runner-up
        alternative calendar years remain visible in the top-N output, then
        backfill any remaining slots.
        """
        if is_recommended:
            unique_refs: list[DatingCandidate] = []
            seen_refs: set[str] = set()
            for candidate in ranked:
                if candidate.reference_id in seen_refs:
                    continue
                seen_refs.add(candidate.reference_id)
                unique_refs.append(candidate)
                if len(unique_refs) >= top_n:
                    break
            return unique_refs

        selected: list[DatingCandidate] = []
        deferred: list[DatingCandidate] = []
        cluster_counts: list[tuple[int, int]] = []  # (anchor_year, count)

        for candidate in ranked:
            matched_idx = None
            for idx, (anchor_year, count) in enumerate(cluster_counts):
                if abs(candidate.outer_ring_year - anchor_year) <= YEAR_CONSENSUS_WINDOW:
                    matched_idx = idx
                    break
            if matched_idx is None:
                cluster_counts.append((candidate.outer_ring_year, 1))
                selected.append(candidate)
            else:
                deferred.append(candidate)
            if len(selected) >= top_n:
                break

        if len(selected) < top_n and deferred:
            selected.extend(deferred[: top_n - len(selected)])
            selected.sort(
                key=lambda candidate: (
                    candidate.composite_score,
                    candidate.year_cluster_bonus,
                    candidate.year_cluster_support,
                    candidate.t_value,
                    candidate.correlation,
                ),
                reverse=True,
            )

        return selected[:top_n]

    def _is_recommended(self, candidate: DatingCandidate, *, recommendation_blocked: bool = False) -> bool:
        return not self._recommendation_failures(
            candidate,
            recommendation_blocked=recommendation_blocked,
        )

    def _determine_status(self, candidates: list[DatingCandidate], warnings: list[str]) -> str:
        if not candidates:
            return "inconclusive"

        best = candidates[0]
        if best.is_recommended:
            return "recommended"

        if best.composite_score >= 0.25:
            return "ranked"

        warnings.append("Candidate scores were too weak to support even assisted ranking.")
        return "inconclusive"

    def _build_report(
        self,
        *,
        sample_name: str,
        sample_length: int,
        bark_edge: bool,
        requested_orientation: str,
        chosen_orientation: str,
        status: str,
        candidates: list[DatingCandidate],
        warnings: list[str],
        diagnostics: dict,
        material_inference: dict | None = None,
    ) -> DatingReport:
        return DatingReport(
            sample_name=sample_name,
            sample_length=sample_length,
            bark_edge=bark_edge,
            requested_orientation=requested_orientation,
            chosen_orientation=chosen_orientation,
            analysis_orientation="oldest_to_newest",
            status=status,
            policy_version=POLICY_VERSION,
            candidates=candidates,
            material_inference=material_inference,
            warnings=warnings,
            diagnostics=diagnostics,
        )


def date_measurements(
    measurements: np.ndarray | pd.DataFrame,
    reference_dir: str | Path,
    sample_name: str = "sample",
    has_bark_edge: bool = False,
    orientation: str = "auto",
    species: list[str] | None = None,
    states: list[str] | None = None,
    era_start: int = 1600,
    era_end: int = 1900,
) -> DatingReport:
    from ..analysis import analyze_sample
    from ..reference.tucson_parser import validate_measurement_frame

    if isinstance(measurements, pd.DataFrame):
        values = validate_measurement_frame(measurements)["width"].to_numpy()
    else:
        values = np.asarray(measurements)

    matcher = CrossdateMatcher(reference_dir=reference_dir)
    return analyze_sample(
        matcher,
        values=values,
        sample_name=sample_name,
        has_bark_edge=has_bark_edge,
        orientation=orientation,
        species_filter=species,
        state_filter=states,
        era_start=era_start,
        era_end=era_end,
    )
