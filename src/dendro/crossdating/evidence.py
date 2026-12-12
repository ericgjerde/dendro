"""Experimental family-level evidence aggregation for crossdating.

The primary matcher ranks individual reference matches and adds a year consensus
bonus.  This module explores a different view: treat independently named site
families as evidence units, calibrate each site's offset scores against its own
search background, collapse updates within a family, then combine evidence with
a robust Stouffer score.

This is experimental research code. Its score is useful for comparing candidate
years within one search, but is not a calibrated probability or recommendation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..reference.chronology_index import ReferenceManifestEntry
from .correlator import _compute_sliding_stats
from .detrend import DetrendMethod
from .matcher import condition_sample, scored_reference

METHOD_VERSION = "robust-family-stouffer-v1"
_MAX_REFERENCE_Z = 8.0
_MIN_NULL_SCALE = 0.5
_HUBER_CUTOFF = 1.5


@dataclass(frozen=True)
class YearEvidence:
    """Evidence for a proposed outer-ring calendar year."""

    outer_ring_year: int
    score: float
    supporting_families: int
    family_count: int
    support_fraction: float
    mean_family_z: float
    strongest_family_z: float

    def to_dict(self) -> dict:
        return {
            "outer_ring_year": int(self.outer_ring_year),
            "score": float(round(self.score, 6)),
            "supporting_families": int(self.supporting_families),
            "family_count": int(self.family_count),
            "support_fraction": float(round(self.support_fraction, 4)),
            "mean_family_z": float(round(self.mean_family_z, 6)),
            "strongest_family_z": float(round(self.strongest_family_z, 6)),
        }


@dataclass(frozen=True)
class GroupedEvidenceReport:
    """Candidate years and diagnostics from the experimental aggregator."""

    sample_name: str
    sample_length: int
    orientation: str
    method_version: str
    candidates: tuple[YearEvidence, ...]
    diagnostics: dict
    warnings: tuple[str, ...] = ()

    @property
    def best_candidate(self) -> YearEvidence | None:
        return self.candidates[0] if self.candidates else None

    @property
    def best_year(self) -> int | None:
        best = self.best_candidate
        return best.outer_ring_year if best is not None else None

    def to_dict(self) -> dict:
        return {
            "sample": {
                "name": self.sample_name,
                "length": int(self.sample_length),
                "orientation": self.orientation,
            },
            "method_version": self.method_version,
            "best_candidate": self.best_candidate.to_dict() if self.best_candidate else None,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "diagnostics": _plain_scalars(self.diagnostics),
            "warnings": list(self.warnings),
        }


def rank_grouped_year_evidence(
    values: np.ndarray,
    entries: Iterable[ReferenceManifestEntry],
    *,
    sample_name: str = "sample",
    era_start: int = 1600,
    era_end: int = 1900,
    orientation: str = "oldest_to_newest",
    species_filter: list[str] | None = None,
    state_filter: list[str] | None = None,
    min_overlap: int = 30,
    top_n: int = 10,
    detrend_method: DetrendMethod = DetrendMethod.SPLINE,
) -> GroupedEvidenceReport:
    """Rank candidate outer-ring years by robust, family-level evidence.

    Entries should already reflect the caller's source/site-family holdout and
    search policy. Repeated chronologies sharing a normalized site name are
    collapsed before evidence is combined, which reduces overweight from site
    updates. Each reference's Fisher-transformed correlation is scaled by an
    AR(1)-adjusted effective overlap and standardized against its own shifted-date
    search background. The robust Stouffer score combines independent-family
    z-scores, with extreme single-family scores winsorized.

    Results are comparative scores. The usual independent-year assumptions for
    a Stouffer z statistic do not hold exactly for spatially related chronologies
    or adjacent candidate years, so this module deliberately does not emit a
    probability or "recommended" status.
    """
    raw_values = np.asarray(values, dtype=np.float64)
    if raw_values.ndim != 1:
        raise ValueError("Sample measurements must be one-dimensional")
    if min_overlap < 3:
        raise ValueError("min_overlap must be at least 3")
    if era_end < era_start:
        raise ValueError("era_end must be greater than or equal to era_start")
    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    materialized = list(entries)
    species = {code.upper() for code in species_filter or []}
    states = {code.upper() for code in state_filter or []}
    if species:
        materialized = [entry for entry in materialized if entry.species.upper() in species]
    if states:
        materialized = [entry for entry in materialized if entry.state.upper() in states]

    orientation_runs: list[tuple[str, np.ndarray]]
    if orientation == "oldest_to_newest":
        orientation_runs = [("oldest_to_newest", raw_values)]
    elif orientation == "bark_to_pith":
        orientation_runs = [("bark_to_pith", raw_values[::-1])]
    elif orientation == "auto":
        orientation_runs = [
            ("oldest_to_newest", raw_values),
            ("bark_to_pith", raw_values[::-1]),
        ]
    else:
        raise ValueError(f"Unsupported orientation: {orientation}")

    runs = [
        _rank_one_orientation(
            sample=sample,
            entries=materialized,
            sample_name=sample_name,
            era_start=era_start,
            era_end=era_end,
            orientation=label,
            min_overlap=min_overlap,
            top_n=top_n,
            detrend_method=detrend_method,
        )
        for label, sample in orientation_runs
    ]
    return max(
        runs,
        key=lambda report: report.best_candidate.score if report.best_candidate else float("-inf"),
    )


def _rank_one_orientation(
    *,
    sample: np.ndarray,
    entries: list[ReferenceManifestEntry],
    sample_name: str,
    era_start: int,
    era_end: int,
    orientation: str,
    min_overlap: int,
    top_n: int,
    detrend_method: DetrendMethod,
) -> GroupedEvidenceReport:
    n_sample = len(sample)
    years = np.arange(era_start, era_end + 1, dtype=np.int64)
    family_rows: dict[str, list[np.ndarray]] = {}
    reference_count = 0
    excluded_short = 0
    warnings: list[str] = []

    try:
        conditioned_sample = condition_sample(sample, detrend_method)
    except (ValueError, FloatingPointError) as exc:
        return GroupedEvidenceReport(
            sample_name=sample_name,
            sample_length=n_sample,
            orientation=orientation,
            method_version=METHOD_VERSION,
            candidates=(),
            diagnostics={"reference_count": 0, "family_count": 0},
            warnings=(f"Sample conditioning failed: {exc}",),
        )

    sample_rho = _lag_one_correlation(conditioned_sample)
    min_position = int(era_start) - n_sample + 1
    max_position = int(era_end) - n_sample + 1

    for entry in entries:
        reference = scored_reference(entry, detrend_method)
        if len(reference) < min_overlap:
            excluded_short += 1
            continue

        positions, correlations, _, _, overlaps, _ = _compute_sliding_stats(
            conditioned_sample,
            reference,
            entry.master_start_year,
            min_overlap=min_overlap,
            min_position=min_position,
            max_position=max_position,
            compute_glk=False,
        )
        valid = np.isfinite(correlations) & np.isfinite(overlaps)
        positions = positions[valid]
        correlations = correlations[valid]
        overlaps = overlaps[valid]
        if not len(positions):
            continue

        reference_count += 1
        end_years = positions + n_sample - 1
        in_era = (end_years >= era_start) & (end_years <= era_end)
        if not np.any(in_era):
            continue

        correlations = correlations[in_era]
        overlaps = overlaps[in_era]
        end_years = end_years[in_era]
        reference_rho = _lag_one_correlation(reference)
        valid_products = sample_rho * reference_rho
        denominator = 1.0 + valid_products
        if abs(denominator) < 1e-8:
            effective_overlap = overlaps.astype(np.float64)
        else:
            effective_overlap = overlaps * (1.0 - valid_products) / denominator
        effective_overlap = np.clip(effective_overlap, 3.0, overlaps.astype(np.float64))

        clipped_correlations = np.clip(correlations, -0.999999, 0.999999)
        raw_evidence = np.arctanh(clipped_correlations) * np.sqrt(np.maximum(effective_overlap - 3.0, 1.0))
        null_center = float(np.median(raw_evidence))
        mad_scale = 1.4826 * float(np.median(np.abs(raw_evidence - null_center)))
        null_scale = max(_MIN_NULL_SCALE, mad_scale)
        standardized = np.clip(
            (raw_evidence - null_center) / null_scale,
            -_MAX_REFERENCE_Z,
            _MAX_REFERENCE_Z,
        )

        row = np.full(len(years), np.nan, dtype=np.float64)
        row[end_years - era_start] = standardized
        family = _normalized_family(entry.site_name)
        family_rows.setdefault(family, []).append(row)

    family_scores = []
    for rows in family_rows.values():
        # Updates and closely named series from one site count once per year.
        family_scores.append(_column_nanmedian(np.vstack(rows)))

    if not family_scores:
        warnings.append("No usable reference families overlap the requested era.")
        return GroupedEvidenceReport(
            sample_name=sample_name,
            sample_length=n_sample,
            orientation=orientation,
            method_version=METHOD_VERSION,
            candidates=(),
            diagnostics={
                "reference_count": reference_count,
                "family_count": 0,
                "excluded_short_references": excluded_short,
                "era_start": era_start,
                "era_end": era_end,
            },
            warnings=tuple(warnings),
        )

    family_matrix = np.vstack(family_scores)
    valid = np.isfinite(family_matrix)
    family_count = valid.sum(axis=0)
    raw_scores = _huber_stouffer(family_matrix)

    candidate_indices = np.flatnonzero(family_count > 0)
    if not len(candidate_indices) or np.ptp(raw_scores[candidate_indices]) <= 1e-12:
        warnings.append("Family-level evidence is flat across the requested era.")
        return GroupedEvidenceReport(
            sample_name=sample_name,
            sample_length=n_sample,
            orientation=orientation,
            method_version=METHOD_VERSION,
            candidates=(),
            diagnostics={
                "reference_count": reference_count,
                "family_count": len(family_scores),
                "excluded_short_references": excluded_short,
                "era_start": era_start,
                "era_end": era_end,
                "minimum_overlap": min_overlap,
                "aggregation": "site_family_median_then_huber_stouffer",
            },
            warnings=tuple(warnings),
        )

    ranked_indices = sorted(
        candidate_indices.tolist(),
        key=lambda idx: (raw_scores[idx], family_count[idx]),
        reverse=True,
    )
    clustered: list[int] = []
    for index in ranked_indices:
        if any(abs(int(years[index] - years[other])) <= 2 for other in clustered):
            continue
        clustered.append(index)
        if len(clustered) == top_n:
            break

    candidate_rows = []
    for index in clustered:
        values_at_year = family_matrix[:, index]
        support_count = int(np.sum(values_at_year >= 2.0))
        finite_values = values_at_year[np.isfinite(values_at_year)]
        candidate_rows.append(
            YearEvidence(
                outer_ring_year=int(years[index]),
                score=float(raw_scores[index]),
                supporting_families=support_count,
                family_count=int(family_count[index]),
                support_fraction=float(support_count / family_count[index]),
                mean_family_z=float(np.mean(finite_values)),
                strongest_family_z=float(np.max(finite_values)),
            )
        )

    if not candidate_rows:
        warnings.append("No candidate year has usable family-level evidence.")

    return GroupedEvidenceReport(
        sample_name=sample_name,
        sample_length=n_sample,
        orientation=orientation,
        method_version=METHOD_VERSION,
        candidates=tuple(candidate_rows),
        diagnostics={
            "reference_count": reference_count,
            "family_count": len(family_scores),
            "excluded_short_references": excluded_short,
            "era_start": era_start,
            "era_end": era_end,
            "minimum_overlap": min_overlap,
            "aggregation": "site_family_median_then_huber_stouffer",
        },
        warnings=tuple(warnings),
    )


def _lag_one_correlation(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    left = values[:-1]
    right = values[1:]
    valid = np.isfinite(left) & np.isfinite(right)
    if int(valid.sum()) < 8:
        return 0.0
    x = left[valid]
    y = right[valid]
    x = x - float(np.mean(x))
    y = y - float(np.mean(y))
    denominator = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    if denominator <= np.finfo(np.float64).tiny:
        return 0.0
    return float(np.clip(np.dot(x, y) / denominator, -0.95, 0.95))


def _normalized_family(site_name: str) -> str:
    """Match the primary matcher's site-family normalization policy."""
    normalized = re.sub(r"[^a-z0-9]+", " ", (site_name or "").lower()).strip()
    tokens = [
        token
        for token in normalized.split()
        if token not in {"update", "historical", "recollection", "core", "cores", "long", "new"}
    ]
    return " ".join(tokens) or normalized


def _column_nanmedian(values: np.ndarray) -> np.ndarray:
    """Compute column medians without NumPy's all-NaN slice warnings."""
    result = np.full(values.shape[1], np.nan, dtype=np.float64)
    for column in range(values.shape[1]):
        finite = values[:, column]
        finite = finite[np.isfinite(finite)]
        if len(finite):
            result[column] = float(np.median(finite))
    return result


def _huber_stouffer(scores: np.ndarray) -> np.ndarray:
    output = np.zeros(scores.shape[1], dtype=np.float64)
    for column in range(scores.shape[1]):
        column_values = scores[:, column]
        column_values = column_values[np.isfinite(column_values)]
        if not len(column_values):
            continue
        center = float(np.median(column_values))
        scale = max(
            _MIN_NULL_SCALE,
            1.4826 * float(np.median(np.abs(column_values - center))),
        )
        winsorized = np.clip(
            column_values,
            center - (_HUBER_CUTOFF * scale),
            center + (_HUBER_CUTOFF * scale),
        )
        output[column] = float(np.sum(winsorized) / np.sqrt(len(winsorized)))
    return output


def _plain_scalars(value):
    if isinstance(value, dict):
        return {str(key): _plain_scalars(subvalue) for key, subvalue in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_scalars(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value
