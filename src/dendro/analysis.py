"""Shared, reproducible analysis policy for the CLI and validation runners."""

import numpy as np

from .crossdating.matcher import POLICY_VERSION, CrossdateMatcher, DatingReport
from .materials.catalog import material_group_species, normalize_material_group
from .materials.inference import (
    MaterialInferenceContext,
    MaterialInferenceEngine,
    MaterialInferenceReport,
)
from .materials.walpole import load_walpole_profile


def _era(context: MaterialInferenceContext | None, start: int | None, end: int | None) -> tuple[int, int]:
    if start is None and end is None:
        if context is None:
            return 1600, 1900
        earliest, latest = context.built_year_range or load_walpole_profile().built_year_range
        return earliest - 25, latest + 25
    if start is None or end is None or start > end:
        raise ValueError("Specify both era bounds in chronological order.")
    return start, end


def _check_inputs(values: np.ndarray, orientation: str, min_overlap: int, top_n: int) -> np.ndarray:
    widths = np.asarray(values, dtype=np.float64)
    if widths.ndim != 1 or not widths.size:
        raise ValueError("Expected a nonempty, one-dimensional series of ring widths.")
    if np.isinf(widths).any() or (widths < 0).any():
        raise ValueError("Ring widths cannot be negative or infinite.")
    if orientation not in {"auto", "oldest_to_newest", "bark_to_pith"}:
        raise ValueError("Invalid ring order.")
    if min_overlap < 1 or top_n < 1:
        raise ValueError("Minimum overlap and candidate count must be positive.")
    return widths


def analyze_materials(
    matcher: CrossdateMatcher,
    values: np.ndarray,
    *,
    sample_name: str,
    context: MaterialInferenceContext,
    has_bark_edge: bool = False,
    orientation: str = "auto",
    era_start: int | None = None,
    era_end: int | None = None,
    top_n: int = 5,
    min_overlap: int = 30,
    state_filter: list[str] | None = None,
) -> MaterialInferenceReport:
    """Evaluate the same material hypotheses for direct and automatic inference."""
    start, end = _era(context, era_start, era_end)
    report = MaterialInferenceEngine(matcher=matcher).infer(
        _check_inputs(values, orientation, min_overlap, top_n),
        sample_name=sample_name,
        context=context,
        has_bark_edge=has_bark_edge,
        orientation=orientation,
        era_start=start,
        era_end=end,
        top_n=top_n,
        min_overlap=min_overlap,
        state_filter=state_filter,
    )
    effective_start, effective_end = report.diagnostics.get("effective_era", (start, end))
    report.diagnostics.update(
        era_start=effective_start,
        era_end=effective_end,
        requested_era=[start, end],
        reference_fingerprint=matcher.index.fingerprint,
    )
    if matcher.index.skipped_files:
        report.warnings.append(
            f"{len(matcher.index.skipped_files)} reference files could not be indexed. "
            "Run dendro info for the filenames."
        )
    return report


def analyze_sample(
    matcher: CrossdateMatcher,
    values: np.ndarray,
    *,
    sample_name: str,
    has_bark_edge: bool = False,
    orientation: str = "auto",
    species_filter: list[str] | None = None,
    state_filter: list[str] | None = None,
    era_start: int | None = None,
    era_end: int | None = None,
    material_group: str | None = None,
    auto_material: bool = False,
    context: MaterialInferenceContext | None = None,
    min_overlap: int = 30,
    top_n: int = 10,
) -> DatingReport:
    """Resolve constraints before searching. A material constraint is always strict."""
    values = _check_inputs(values, orientation, min_overlap, top_n)
    if sum(bool(option) for option in (species_filter, material_group, auto_material)) > 1:
        raise ValueError("Choose one of species, material group, or automatic material selection.")
    group = normalize_material_group(material_group)
    if material_group is not None and not material_group_species(group):
        raise ValueError(f"Unknown material group {material_group!r}.")
    if auto_material and context is None:
        raise ValueError("Automatic material selection requires an explicit context.")
    start, end = _era(context, era_start, era_end)
    diagnostics = {
        "era_start": start,
        "era_end": end,
        "reference_fingerprint": matcher.index.fingerprint,
        "state_filter": state_filter,
        "missing_width_count": int(np.count_nonzero(~np.isfinite(values) | (values == 0))),
    }
    inference = None
    if context is not None:
        inference = analyze_materials(
            matcher,
            values,
            sample_name=sample_name,
            context=context,
            has_bark_edge=has_bark_edge,
            orientation=orientation,
            era_start=start,
            era_end=end,
            min_overlap=min_overlap,
            top_n=top_n,
            state_filter=state_filter,
        )
        if auto_material:
            group = inference.recommended_material
            if not group or not material_group_species(group):
                return DatingReport(
                    sample_name=sample_name,
                    sample_length=len(values),
                    bark_edge=has_bark_edge,
                    requested_orientation=orientation,
                    chosen_orientation=orientation if orientation != "auto" else "oldest_to_newest",
                    analysis_orientation="oldest_to_newest",
                    status="inconclusive",
                    policy_version=POLICY_VERSION,
                    candidates=[],
                    material_inference=inference.to_dict(),
                    warnings=[
                        *inference.warnings,
                        "No validated material was selected. Dating was skipped.",
                    ],
                    diagnostics={
                        **diagnostics,
                        "material_auto_selection_failed": True,
                        "reference_count": 0,
                        "min_overlap": min_overlap,
                    },
                )
    species = list(material_group_species(group)) if group else species_filter
    report = matcher.date_sample(
        values,
        sample_name=sample_name,
        has_bark_edge=has_bark_edge,
        orientation=orientation,
        species_filter=species,
        state_filter=state_filter,
        era_start=start,
        era_end=end,
        min_overlap=min_overlap,
        top_n=top_n,
        allow_sparse_fallback=not group,
    )
    if inference:
        report.material_inference = inference.to_dict()
    report.diagnostics.update(diagnostics, material_group=group or None, species_filter=species)
    if diagnostics["missing_width_count"]:
        report.warnings.append(
            f"{diagnostics['missing_width_count']} missing or zero widths retained in calendar order."
        )
    if matcher.index.skipped_files:
        report.warnings.append(
            f"{len(matcher.index.skipped_files)} reference files could not be indexed. "
            "Run dendro info for the filenames."
        )
    return report
