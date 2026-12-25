"""The reference folder, in the words the Date page needs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ..crossdating.matcher import CrossdateMatcher

SPECIES_NAMES = {
    "ABBA": "Balsam fir",
    "ACSA": "Silver maple",
    "ACSH": "Sugar maple",
    "BELE": "Sweet birch",
    "CADN": "American chestnut",
    "CHTH": "Atlantic white cedar",
    "CYGL": "Pignut hickory",
    "CYOV": "Shagbark hickory",
    "FRAM": "White ash",
    "FRNI": "Black ash",
    "JUVI": "Eastern red cedar",
    "LITU": "Tulip tree",
    "PCRU": "Red spruce",
    "PIPA": "Longleaf pine",
    "PIRE": "Red pine",
    "PIRI": "Pitch pine",
    "PIST": "Eastern white pine",
    "QUAL": "White oak",
    "QUPR": "Chestnut oak",
    "QURU": "Northern red oak",
    "QUSP": "Oak, species not known",
    "QUST": "Post oak",
    "QUVE": "Black oak",
    "THOC": "Northern white cedar",
    "TSCA": "Eastern hemlock",
}


def species_name(code: str | None) -> str:
    return SPECIES_NAMES.get(code or "", code or "Not known")


def describe_references(folder: Path) -> dict[str, Any]:
    """Count the references for each species. A missing folder is a normal state."""
    empty = {"folder": str(folder), "count": 0, "first_year": None, "last_year": None, "species": []}
    if not folder.is_dir():
        return empty
    entries = CrossdateMatcher(reference_dir=folder, allow_remote_metadata=False).index.entries
    if not entries:
        return empty
    counts = Counter(entry.species for entry in entries if entry.species)
    species = [{"code": code, "name": species_name(code), "count": count} for code, count in counts.items()]
    return {
        "folder": str(folder),
        "count": len(entries),
        "first_year": min(entry.start_year for entry in entries),
        "last_year": max(entry.end_year for entry in entries),
        "species": sorted(species, key=lambda item: item["name"]),
    }
