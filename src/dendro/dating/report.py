"""Describe dating results as plain sentences and as JSON-ready dictionaries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .building import BuildingDating
from .replicates import CombinedRadii, RadiusComparison
from .series import MIN_RINGS
from .single import ENGINE, LIKELY, SHORT_SERIES, SeriesDating
from .species import species_name


def percent(probability: float) -> str:
    """Probability for people. Never rounds up to certainty."""
    if probability >= 0.9995:
        return "over 99.9 %"
    if probability >= 0.99:
        return f"{np.floor(probability * 1000) / 10:.1f} %"
    return "under 1 %" if probability < 0.01 else f"{np.floor(probability * 100):.0f} %"


def felling(result: SeriesDating) -> str | None:
    """What the outer ring says about the cutting date."""
    year = result.outer_ring_year
    if result.status == "placed":
        if result.bark_edge:
            return f"The bark edge is present, so the tree was cut within two years of {year}."
        return f"The tree was cut about {year} or later."
    if result.status != "recommended":
        return None
    if result.bark_edge:
        return f"The bark edge is present, so the tree was cut between spring {year} and spring {year + 1}."
    if result.bark_edge is False:
        return f"The bark edge is missing, so the tree was cut in {year} or later."
    return f"The tree was cut in {year} or later. With the bark edge present, it was cut before growth began in {year + 1}."


def summary(result: SeriesDating) -> str:
    year = result.outer_ring_year
    if result.status == "recommended":
        return f"The outermost measured ring grew in {year} (probability {percent(result.probability)})."
    if result.status == "placed":
        return (
            f"The outermost measured ring grew in {year}, give or take two years "
            f"(probability {percent(result.placement_probability)}). A ring may be missing or counted twice, "
            f"so the exact year is not certain ({year}: {percent(result.probability)})."
        )
    if result.status == "candidate":
        return f"{year} is the most likely year (probability {percent(result.probability)}). That is not enough for a date."
    return "The rings do not match the references well enough for a date."


def next_step(result: SeriesDating) -> str | None:
    """The most useful thing to do now."""
    if result.status == "recommended":
        # The match cannot show an error in the last few rings, but it would move the date.
        return (
            None
            if result.ring_count == "verified"
            else "Count the last ten rings once more on the wood. A miscounted ring there moves the date by a year."
        )
    if result.outside is not None and result.outside[1] >= LIKELY:
        return f"Search again with years that include {result.outside[0]}."
    zones = [check for check in result.rings_to_check if check.kind in ("missing", "extra")]
    if result.status == "placed":
        if zones:
            return f"Look at rings {_zone_list(zones)} on the wood. Correct the count or measure a second radius, then date again."
        return "Measure a second radius. If both radii give the same count, date again with a verified ring count."
    if result.rings < MIN_RINGS:
        return "Use a longer sample."
    if result.rings < SHORT_SERIES:
        others = "date it together with other" if result.alone is None else "add more"
        return f"Use a longer sample, or {others} timbers from the same building."
    if zones and result.status == "candidate":
        return f"Look at rings {_zone_list(zones)} on the wood, or add a second radius or more timbers from the building."
    return "Add a second radius of this timber, more timbers from the same building, or a longer sample."


def _zone_list(zones) -> str:
    parts = []
    for zone in zones[:3]:
        problem = "missing" if zone.kind == "missing" else "counted twice"
        amount = "a ring" if zone.count == 1 else f"about {zone.count} rings"
        parts.append(f"{zone.from_ring}–{zone.to_ring} ({amount} may be {problem})")
    return " and ".join(parts)


def _numbers(values: np.ndarray) -> list[float | None]:
    return [round(float(value), 2) if np.isfinite(value) else None for value in values]


def to_dict(result: SeriesDating) -> dict:
    """JSON-ready description of one dated series.

    An undated sample has no year. Its best guess is only in ``best_candidate``.
    """
    shown = np.flatnonzero(result.posterior >= 5e-4)
    best = result.outer_ring_year
    dated = result.status != "undated"
    year = best if dated else None
    record = {
        "status": result.status,
        "outer_ring_year": year,
        "probability": round(result.probability, 6) if year is not None else None,
        "placement_probability": round(result.placement_probability, 6) if year is not None else None,
        "year_range": list(result.year_range) if result.year_range else None,
        "summary": summary(result),
        "felling": felling(result),
        "next_step": next_step(result),
        "alternatives": [
            {"year": y, "probability": round(p, 6)} for y, p in result.alternatives if y != year
        ],
        "posterior": [[int(result.years[i]), round(float(result.posterior[i]), 6)] for i in shown],
        "undatable_probability": round(result.undatable_probability, 6),
        "outside_search": None
        if result.outside is None or result.outside[1] < 0.01
        else {"year": result.outside[0], "probability": round(result.outside[1], 6)},
        "rings_to_check": [
            {
                "from_ring": check.from_ring,
                "to_ring": check.to_ring,
                "kind": check.kind,
                "probability": round(check.probability, 4),
                "years": list(check.years),
                "count": check.count,
            }
            for check in (result.rings_to_check if dated else ())
        ],
        "local_support": list(result.local_support) if dated else [],
        "curve": None
        if result.signal is None or not dated
        else {
            "years": result.ring_years.tolist(),
            "sample": _numbers(result.signal),
            "expected": _numbers(result.expected),
        },
        "evidence": [
            {
                "reference": item.reference,
                "name": item.name,
                "species": item.species,
                "species_name": species_name(item.species),
                "distance_km": None if item.distance_km is None else round(item.distance_km),
                "correlation": round(item.correlation, 3),
                "t": round(item.t, 2),
                "overlap": item.overlap,
                "first_year": item.first_year,
                "last_year": item.last_year,
                "weight": round(item.weight, 4),
                "confirmed": item.confirmed,
            }
            for item in result.evidence
        ],
        "likely_species": [
            {"species": code, "probability": round(p, 4)} for code, p in result.likely_species
        ],
        "warnings": list(result.warnings),
        "sample": {
            "name": result.name,
            "rings": result.rings,
            "first_ring_year": int(result.ring_years[0]) if dated and result.ring_years is not None else None,
            "bark_edge": result.bark_edge,
            "ring_count": result.ring_count,
            "orientation": result.orientation,
            "species": list(result.species),
            "location": None if result.location is None else list(result.location),
        },
        "search": {"first_year": result.search[0], "last_year": result.search[1]},
        "engine": ENGINE,
        "reference_bank": {"version": result.bank_version, "fingerprint": result.bank_fingerprint},
        "best_candidate": None
        if best is None
        else {"outer_ring_year": best, "probability": round(result.probability, 6)},
    }
    if result.alone is not None:
        record["supported_by"] = list(result.supported_by)
        record["alone"] = {"year": result.alone[0], "probability": round(result.alone[1], 6)}
    return record


def building_to_dict(building: BuildingDating) -> dict:
    return {
        "timbers": [to_dict(timber) for timber in building.timbers],
        "matches": [
            {
                "first": match.first,
                "second": match.second,
                "offset": match.offset,
                "status": match.status,
                "probability": round(match.probability, 4),
                "placement_probability": round(match.placement_probability, 4),
                "correlation": round(match.correlation, 3),
                "t": round(match.t, 2),
                "overlap": match.overlap,
                "one_tree": round(match.one_tree, 4),
            }
            for match in building.matches
        ],
        "warnings": list(building.warnings),
        "engine": ENGINE,
    }


def relative_date(match: Mapping[str, Any]) -> tuple[str, float]:
    """How the last measured rings of two timbers lie, in words, and the chance that this is right.

    ``match`` is an item of ``matches`` in ``building_to_dict``.
    """
    first, second, years, status = match["first"], match["second"], match["offset"], match["status"]
    perhaps = "probably " if status == "candidate" else ""
    if years:
        early, late = (first, second) if years > 0 else (second, first)
        distance = "one year" if abs(years) == 1 else f"{abs(years)} years"
        text = f"{late} {perhaps}ends {distance} after {early}"
    else:
        text = f"{first} and {second} {perhaps}end in the same year"
    if status == "placed":
        return f"{text}, give or take two years", match["placement_probability"]
    return text, match["probability"]


def describe_radii(comparison: RadiusComparison) -> str:
    """One sentence on two radii of the same timber."""
    a, b = comparison.first, comparison.second
    if comparison.status == "unmatched":
        return (
            f"{a} and {b} do not match. Check that both come from the same timber and run from pith to bark."
        )
    if comparison.status == "agree":
        return (
            f"{a} and {b} have the same ring count over {comparison.overlap} shared rings "
            f"(probability {percent(comparison.agreement)}).{_different_ends(comparison)}"
        )
    if comparison.status == "unclear" or not comparison.differences:
        return (
            f"{a} and {b} match over {comparison.overlap} shared rings, but too weakly to confirm the ring count."
            f"{_different_ends(comparison)}"
        )
    parts = [
        f"{item.longer} has one ring more than {item.shorter} between its rings {item.longer_rings[0]} and {item.longer_rings[1]} "
        f"({item.shorter}: rings {item.shorter_rings[0]} to {item.shorter_rings[1]})"
        for item in comparison.differences
    ]
    return "; ".join(parts) + f". Look at both places on the wood.{_different_ends(comparison)}"


def _different_ends(comparison: RadiusComparison) -> str:
    """A ring that is missing near the bark shows only as an earlier end."""
    if not comparison.offset:
        return ""
    early, late = comparison.second, comparison.first
    if comparison.offset > 0:
        early, late = late, early
    count = abs(comparison.offset)
    rings = "one ring" if count == 1 else f"{count} rings"
    return (
        f" {early} ends {rings} before {late}. If both reach the same outer edge, "
        f"{early} misses {rings} near the bark, or {late} has {rings} too many there."
    )


def radii_to_dict(combined: CombinedRadii) -> dict:
    return {
        "reference_radius": combined.reference,
        "older_rings": combined.older_rings,
        "newer_rings": combined.newer_rings,
        "ring_count": combined.ring_count,
        "rings": len(combined.widths),
        "comparisons": [
            {
                "first": item.first,
                "second": item.second,
                "status": item.status,
                "agreement": round(item.agreement, 4),
                "offset": item.offset,
                "overlap": item.overlap,
                "correlation": None if item.correlation is None else round(item.correlation, 3),
                "t": None if item.t is None else round(item.t, 2),
                "summary": describe_radii(item),
                "differences": [
                    {
                        "longer": diff.longer,
                        "longer_rings": list(diff.longer_rings),
                        "shorter": diff.shorter,
                        "shorter_rings": list(diff.shorter_rings),
                        "probability": round(diff.probability, 4),
                    }
                    for diff in item.differences
                ],
            }
            for item in combined.comparisons
        ],
    }
