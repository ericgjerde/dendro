"""Optional diagnostics that never alter a date, ring sequence or recommendation."""

from collections.abc import Iterator

import numpy as np

from ..analysis import analyze_sample
from .evidence import rank_grouped_year_evidence
from .matcher import CrossdateMatcher, condition_sample, scored_reference
from .slip import review_ring_slip


def _block_controls(widths: np.ndarray, *, block_size: int, trials: int, seed: int) -> Iterator[np.ndarray]:
    """Shuffle contiguous blocks in measured-width order, keeping gaps in place."""
    mask = np.isfinite(widths) & (widths > 0)
    measured = widths[mask]
    blocks = [measured[i : i + block_size] for i in range(0, len(measured), block_size)]
    if len(blocks) < 3:
        raise ValueError("Use a smaller block size to obtain at least three measured blocks.")
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        control = widths.copy()
        control[mask] = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        yield control


def audit_date(
    matcher: CrossdateMatcher,
    values: np.ndarray,
    *,
    sample_name: str,
    era_start: int = 1600,
    era_end: int = 1900,
    orientation: str = "auto",
    species_filter: list[str] | None = None,
    state_filter: list[str] | None = None,
    trials: int = 99,
    block_size: int = 5,
    seed: int = 421,
) -> dict:
    """Repeat the production search on block permutations and compare family evidence."""
    if trials < 0 or block_size < 1 or seed < 0:
        raise ValueError("Trials and seed must be nonnegative, and block size must be positive.")
    if era_end - era_start > 20_000:
        raise ValueError("Choose a search window of at most 20,001 years for the family analysis.")
    widths = np.asarray(values, dtype=np.float64)
    filters = dict(
        orientation=orientation,
        era_start=era_start,
        era_end=era_end,
        species_filter=species_filter,
        state_filter=state_filter,
    )
    observed = analyze_sample(matcher, widths, sample_name=sample_name, **filters)
    payload = {
        "schema_version": 1,
        "dating": observed.to_dict(),
        "experimental": True,
        "grouped_evidence": None,
        "block_permutation": None,
        "ring_slip_review": None,
        "interpretation": (
            "Diagnostics are conditional on this search and block model. The exceedance "
            "fraction measures chance competition under shuffling. It cannot establish "
            "the probability that a year is correct. No measurements or decisions are changed."
        ),
    }
    best = observed.best_candidate
    if best is None:
        return payload

    plan = matcher.search_plan(
        sample_length=len(widths),
        species_filter=species_filter,
        state_filter=state_filter,
        era_start=era_start,
        era_end=era_end,
    )
    entries = [entry for lane in plan.lanes for entry in lane.entries]
    grouped = rank_grouped_year_evidence(
        widths,
        entries,
        sample_name=sample_name,
        orientation=orientation,
        era_start=era_start,
        era_end=era_end,
    )
    payload["grouped_evidence"] = grouped.to_dict()

    matches = [
        entry
        for entry in entries
        if entry.site_id == best.reference_id
        and entry.file_type == best.reference_file_type
        and entry.site_name == best.reference_name
        and entry.species == best.reference_species
    ]
    if len(matches) == 1:
        ordered = widths[::-1] if observed.chosen_orientation == "bark_to_pith" else widths
        payload["ring_slip_review"] = review_ring_slip(
            condition_sample(ordered),
            scored_reference(matches[0]),
            sample_start_year=best.proposed_start_year,
            master_start_year=matches[0].master_start_year,
            conditioned=True,
        )
    else:
        payload["ring_slip_review"] = {
            "status": "ambiguous_reference",
            "applied_correction": False,
        }

    if trials:
        exceedances = recommended = no_candidate = 0
        for control in _block_controls(widths, block_size=block_size, trials=trials, seed=seed):
            report = analyze_sample(matcher, control, sample_name=sample_name, **filters)
            candidate = report.best_candidate
            if candidate is None:
                no_candidate += 1
                continue
            exceedances += int(candidate.composite_score >= best.composite_score)
            recommended += int(candidate.is_recommended)
        payload["block_permutation"] = {
            "trials": trials,
            "block_size": block_size,
            "seed": seed,
            "observed_winning_score": float(best.composite_score),
            "ties_or_stronger": exceedances,
            "no_candidate": no_candidate,
            "recommendations": recommended,
            "smoothed_exceedance_fraction": (exceedances + 1) / (trials + 1),
            "resolution": 1 / (trials + 1),
        }
    return payload
