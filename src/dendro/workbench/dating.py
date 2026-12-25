"""Adapter between the workbench and the dating engine. Replace the engine here.

``date_sample`` and ``date_building`` return the shape that ``contract.py``
describes, and ``describe_references`` says what the engine compares with. The
rest of the workbench does not know which engine is in use.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..analysis import analyze_sample
from ..crossdating.matcher import POLICY_VERSION, CrossdateMatcher
from ..materials.catalog import infer_material_group_from_species, material_group_species
from .species import species_name

ENGINE = f"dendro {__version__}, ranking policy {POLICY_VERSION}"
# A t value of 3.5 is the usual sign of a real match. Below 2 it is noise.
MATCH_T = 3.5
WEAK_T = 2.0
FEWEST_ROWS = 15


@dataclass(frozen=True, slots=True)
class DatingInput:
    """One measured series and what the user knows about it."""

    name: str
    widths_mm: np.ndarray  # Oldest ring first. NaN is a ring without a width, 0 is a locally absent ring.
    species: str | None  # NOAA code such as TSCA, or None when it is not known.
    location: tuple[float, float] | None  # Latitude and longitude.
    year_from: int  # Earliest and latest possible year of the last ring.
    year_to: int
    ring_count: str  # "verified", "reviewed" or "automatic".
    bark_edge: bool


def describe_references(reference_dir: Path) -> dict[str, Any]:
    """Count the references for each species. A missing folder is a normal state.

    ``folder`` is ``None`` for references that come with the program.
    """
    entries = (
        CrossdateMatcher(reference_dir=reference_dir, allow_remote_metadata=False).index.entries
        if reference_dir.is_dir()
        else []
    )
    counts = Counter(entry.species for entry in entries if entry.species)
    species = [{"code": code, "name": species_name(code), "count": count} for code, count in counts.items()]
    return {
        "folder": str(reference_dir),
        "count": len(entries),
        "first_year": min((entry.start_year for entry in entries), default=None),
        "last_year": max((entry.end_year for entry in entries), default=None),
        "species": sorted(species, key=lambda item: item["name"]),
    }


def date_sample(
    sample: DatingInput, reference_dir: Path, progress: Callable[[str], None] = lambda message: None
) -> dict[str, Any]:
    """Date one series with the current ranking engine, which has no probabilities."""
    progress("Loading the reference chronologies")
    matcher = CrossdateMatcher(reference_dir=reference_dir, allow_remote_metadata=False)
    progress(f"Comparing {len(sample.widths_mm)} rings with {len(matcher.index)} references")
    species = _species_codes(sample.species)
    report = analyze_sample(
        matcher,
        sample.widths_mm,
        sample_name=sample.name,
        has_bark_edge=sample.bark_edge,
        orientation="oldest_to_newest",
        species_filter=species,
        era_start=sample.year_from,
        era_end=sample.year_to,
        top_n=60,
    )
    status = {"recommended": "recommended", "ranked": "candidate"}.get(report.status, "undated")
    candidates = report.candidates
    best = candidates[0] if candidates else None
    year = best.outer_ring_year if best and status != "undated" else None
    supporting = {}
    for item in candidates:
        if item.outer_ring_year == year and item.reference_id not in supporting:
            supporting[item.reference_id] = item
    entries = {(entry.site_id, entry.file_type): entry for entry in matcher.index.entries}
    evidence = [
        _evidence(item, entries[item.reference_id, item.reference_file_type], sample)
        for item in sorted(supporting.values(), key=lambda item: -item.t_value)
        if item.t_value >= WEAK_T
    ]
    matches = sum(item["t"] >= MATCH_T for item in evidence)
    other_years = list(
        dict.fromkeys(item.outer_ring_year for item in candidates if item.outer_ring_year != year)
    )
    failures = report.diagnostics.get("failed_recommendation_criteria", [])
    return {
        "status": status,
        "outer_ring_year": year,
        "probability": None,
        "placement_probability": None,
        "year_range": None,
        "summary": _summary(status, year, evidence, matches),
        "next_step": None if status == "recommended" else _next_step(failures),
        # Below a recommended year the ranking holds only chance matches.
        "alternatives": []
        if status == "recommended"
        else [{"year": int(value), "probability": None} for value in other_years[:5]],
        "posterior": None,
        "rings_to_check": [],
        "local_support": [],
        # Every match, and weaker references only to fill a short table.
        "evidence": evidence[: max(matches, FEWEST_ROWS)],
        "warnings": [_plain_warning(str(warning)) for warning in report.warnings],
        "sample": {
            "name": sample.name,
            "rings": len(sample.widths_mm),
            "species": sample.species,
            "location": list(sample.location) if sample.location else None,
            "year_from": sample.year_from,
            "year_to": sample.year_to,
            "ring_count": sample.ring_count,
            "bark_edge": sample.bark_edge,
        },
        "engine": ENGINE,
    }


def date_building(
    samples: Sequence[DatingInput],
    reference_dir: Path,
    progress: Callable[[str], None] = lambda message: None,
) -> list[dict[str, Any]]:
    """Date the timbers of one building together.

    Returns one result for each sample, in the same order and the same shape as
    ``date_sample``, plus ``supported_by``: the names of the timbers that
    support its position.
    """
    raise NotImplementedError("Dating several timbers together needs the new dating engine.")


# --------------------------------------------------------------------------
# Wording for the current engine

_NEXT_STEPS = (
    (
        "no_candidate_alignment",
        "Widen the range of possible years, or measure more rings.",
    ),
    (
        "overlap_below_threshold",
        "Measure a longer path. A reliable date needs at least 50 rings that a reference also covers.",
    ),
    (
        "overlap_fraction_below_threshold",
        "The best reference covers less than half of these rings. Widen the range of possible years, "
        "or add references for this period.",
    ),
    (
        "segment_consistency_below_threshold",
        "Some stretches of rings do not match. Look for a missed or a false ring, and compare a second radius.",
    ),
    (
        "correlation_below_threshold",
        "The match is weak. Check the ring marks, then measure a second radius and compare the two.",
    ),
    (
        "t_value_below_threshold",
        "The match is weak. Check the ring marks, then measure a second radius and compare the two.",
    ),
    (
        "score_gap_below_threshold",
        "Another year fits almost as well. Measure a second radius or more rings to separate the two.",
    ),
    (
        "sparse_reference_coverage",
        "There are few references for this species. Clear the species to compare with all of them, "
        "or add more references.",
    ),
    (
        "year_consensus_support_below_threshold",
        "Only one reference site supports this year. Measure a second radius or date another timber.",
    ),
    (
        "no_exact_year_same_taxon_corroboration",
        "No second site of the same species gives this year. Measure a second radius or date another timber.",
    ),
    (
        "composite_score_below_threshold",
        "The match is weak. Check the ring marks, then measure a second radius and compare the two.",
    ),
)

_WARNINGS = (
    (
        r"(\d+) missing or zero widths",
        "Rings without a width: {}. They keep their place in the ring count.",
    ),
    (
        r"Same-species coverage .*\((\d+) references\)",
        "References for this species and these years: {}. That is too few for a reliable date.",
    ),
    (r"No same-species references", "There are no references for this species and these years."),
    (r"second same-taxon site", "No second site of the same species supports exactly this year."),
    (r"no alignment cleared the recommendation", "No year passes the limits for a reliable date."),
    (r"No usable candidate alignments", "No year gives enough shared rings to compare."),
    (r"No reference chronologies matched", "No reference covers the possible years."),
    (r"Sample too short", "The sample has fewer than 10 rings."),
    (
        r"(\d+) reference files could not be indexed",
        "Reference files that cannot be read: {}. The command dendro info lists them.",
    ),
)


def _plain_warning(text: str) -> str:
    """The current engine writes for specialists. An unknown warning stays as it is."""
    for pattern, plain in _WARNINGS:
        if found := re.search(pattern, text):
            return plain.format(*found.groups())
    return text


def _next_step(failures: Sequence[str]) -> str:
    return next(
        (text for code, text in _NEXT_STEPS if code in failures),
        "Check the ring marks, then measure a second radius and compare the two.",
    )


def _summary(status: str, year: int | None, evidence: Sequence[dict[str, Any]], matches: int) -> str:
    if status == "undated" or not evidence:
        return "No reliable year was found for this sample."
    sites = {0: "no reference site clearly", 1: "one reference site"}.get(
        matches, f"{matches} reference sites"
    )
    support = f"The ring pattern matches {sites} at this year. The closest match is {evidence[0]['name']}."
    if status == "recommended":
        return f"The last dated ring grew in {year}. {support}"
    return f"{year} is the best candidate for the last dated ring, but it is not certain. {support}"


def _species_codes(species: str | None) -> list[str] | None:
    if not species:
        return None
    if species == "QUSP":  # Oak whose species is not known: use every oak.
        return list(material_group_species(infer_material_group_from_species(species))) or [species]
    return [species]


def _evidence(candidate: Any, entry: Any, sample: DatingInput) -> dict[str, Any]:
    distance = None
    if sample.location and entry.latitude is not None and entry.longitude is not None:
        distance = round(distance_km(sample.location, (entry.latitude, entry.longitude)), 1)
    return {
        "reference": candidate.reference_id,
        "name": ", ".join(part for part in (candidate.reference_name, candidate.reference_state) if part),
        "species": candidate.reference_species,
        "distance_km": distance,
        "correlation": round(float(candidate.correlation), 3),
        "t": round(float(candidate.t_value), 1),
        "overlap": int(candidate.overlap),
        "first_year": int(entry.start_year),
        "last_year": int(entry.end_year),
    }


def distance_km(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Great-circle distance between two places."""
    lat1, lon1, lat2, lon2 = (math.radians(value) for value in (*first, *second))
    half = (
        math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(half))
