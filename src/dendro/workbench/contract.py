"""The dating result that the Date page and the report expect.

``dating.py`` fills this shape. A field that the engine cannot fill stays
``None`` or empty, and the pages then leave out that part::

    status                 "recommended": the exact outer-ring year is at least 99% certain
                           "placed": certain to within 2 years, ring count near the bark not confirmed
                           "candidate": a likely position below 99%
                           "undated": no reliable position
    outer_ring_year        year of the last ring in the series, or None
    probability            for this exact year, or None
    placement_probability  for this year plus or minus 2, or None
    year_range             [first, last]: smallest range that holds 95% of the probability, or None
    summary                verdict in plain language
    next_step              what the user should do next, or None
    alternatives           [{"year", "probability"}]
    posterior              [[year, probability], ...] or None
    rings_to_check         [{"from_ring", "to_ring", "kind", "probability", "years"}], where kind is
                           "missing" (a ring was missed), "extra" (a mark is no ring) or "count"
                           (count these rings again); "count" may say how many rings
    local_support          [{"from_ring", "to_ring", "first_year", "support"}], positive supports the date
    evidence               [{"reference", "name", "species", "distance_km", "correlation", "t",
                             "overlap", "first_year", "last_year"}], best first, with every
                           reference that the summary counts; the years are those it covers
    warnings               [text]
    sample                 what was dated; the pages do not use it
    engine                 name and version
    supported_by           names of the timbers that support this one (dating a building only)

Ring numbers start at 1 for the oldest ring of the series.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

STATUS_LABELS = {
    "recommended": "Dated",
    "placed": "Dated to within two years",
    "candidate": "Not confirmed",
    "undated": "No date",
}
NO_RESULT: dict[str, Any] = {
    "status": "undated",
    "outer_ring_year": None,
    "probability": None,
    "placement_probability": None,
    "year_range": None,
    "summary": "",
    "next_step": None,
    "alternatives": [],
    "posterior": None,
    "rings_to_check": [],
    "local_support": [],
    "evidence": [],
    "warnings": [],
    "sample": {},
    "engine": "",
}


def complete_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Fill the fields an engine left out and turn numpy values into plain ones."""
    values = {**NO_RESULT, **_plain(result)}
    if values["status"] not in STATUS_LABELS:
        raise ValueError(f"The dating engine returned the unknown status {values['status']!r}.")
    if values["outer_ring_year"] is None and values["status"] != "undated":
        raise ValueError(f"The dating engine returned the status {values['status']!r} without a year.")
    for field in ("alternatives", "rings_to_check", "local_support", "evidence", "warnings"):
        values[field] = values[field] or []
    return values


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
