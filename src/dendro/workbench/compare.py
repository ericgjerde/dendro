"""The paths of one sample together: do they agree, and what is their common series?

The dating engine matches the paths, so the pages and ``dendro compare-radii``
give one answer. Only the table of shifts for the chart is computed here.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from ..dating import CombinedRadii, RadiusComparison, combine_radii
from ..dating.series import MIN_RINGS, standardize_widths
from ..imaging.session import point_on_path
from .series import Series, is_reviewed, mm_per_px, sample_series

RING_COUNTS = ("automatic", "reviewed", "verified")  # From the least to the most certain.
SHIFTS_SHOWN = 10
# A ring can be absent on one side of a trunk only. Paths that end nearer to each other than this can both
# miss it. The archive does not record how far such places extend, so the limit is a judgment.
SAME_PLACE_MM = 20.0


@dataclass(frozen=True, slots=True)
class Member:
    """One series and its part in the common series.

    ``role`` is "reference" for the longest series, which gives the ring count.
    Another series has the status of its comparison: "agree", "unclear",
    "differ" or "unmatched". A series that was not compared is "off" (the user
    left it out), "gap" (a gap on the same path separates it from the
    reference), "short" (too few rings) or "flat" (its widths do not vary).
    """

    series: Series
    role: str
    offset: int | None = None  # Its last ring minus the last ring of the reference.
    positions: np.ndarray | None = None  # Place of each ring in the common series, from 0.

    @property
    def used(self) -> bool:
        return self.positions is not None


@dataclass(frozen=True, slots=True)
class Combination:
    """The average of all paths that match, on the ring count of the longest one."""

    members: tuple[Member, ...]
    widths: np.ndarray
    ring_count: str
    older_rings: int  # Rings before ring 1 of the reference.
    newer_rings: int  # Rings after its last ring.
    comparisons: tuple[RadiusComparison, ...]
    ends_apart_mm: float  # Largest distance between the ends of the paths that show the last ring.
    same_place: bool  # Only for this reason, the paths do not confirm the ring count.

    @property
    def used(self) -> list[Member]:
        return [member for member in self.members if member.used]

    @property
    def at_the_last_ring(self) -> list[Member]:
        return _latest(self.members)

    @property
    def reference(self) -> Member:
        return next(member for member in self.members if member.role == "reference")

    @property
    def problem(self) -> str:
        """Why this series cannot be dated: "short", "flat", or an empty text."""
        return _problem(self.reference.series.widths_mm.tobytes())

    def place(self, first: int, last: int) -> dict[str, Any]:
        """Rings of the common series as they are numbered on one path.

        This is the path that shows most of them. The reference wins a tie.
        """
        best, rings = self.reference, np.empty(0, dtype=int)
        for member in sorted(self.used, key=lambda member: member.role != "reference"):
            inside = np.flatnonzero((member.positions >= first - 1) & (member.positions <= last - 1))
            if len(inside) > len(rings):
                best, rings = member, inside
        return {"series": best.series.key, "from_ring": int(rings[0]) + 1, "to_ring": int(rings[-1]) + 1}

    def words(self, first: int, last: int | None = None) -> str:
        """The name of one ring, or of all rings from the first to the last."""
        place = self.place(first, last or first)
        rings = (
            f"Ring {place['from_ring']}"
            if last is None
            else f"Rings {place['from_ring']} to {place['to_ring']}"
        )
        if len(self.used) == 1:
            return rings
        return f"{rings} of path {next(m.series.name for m in self.used if m.series.key == place['series'])}"


def combine(session: Mapping[str, Any], without: Collection[str] = ()) -> Combination | None:
    """Match the paths of a sample. ``without`` holds the keys of series to leave out.

    None means that there are no measured rings.
    """
    series = sample_series(session)
    wanted = [item for item in series if item.key not in without]
    if not wanted:
        return None
    problems = {item.key: _problem(item.widths_mm.tobytes()) for item in wanted}
    usable = [item for item in wanted if not problems[item.key]]
    # The engine takes the same series as its reference.
    longest = min(usable or wanted, key=lambda item: (-len(item.rings), item.name))
    # The two sides of a gap share no rings, so they cannot be compared.
    compared = [longest, *(item for item in usable if item.path_id != longest.path_id)]
    found = _combine(tuple((path_title(item), item.widths_mm.tobytes()) for item in compared))
    results = {item.second: item for item in found.comparisons}

    members = []
    for item in series:
        if item is longest:
            members.append(Member(item, "reference", 0, np.arange(len(item.rings)) + found.older_rings))
        elif result := results.get(path_title(item)):
            places = None if result.positions is None else result.positions + found.older_rings
            members.append(Member(item, result.status, result.offset, places))
        else:
            members.append(Member(item, "off" if item.key in without else problems[item.key] or "gap"))
    paths = {path["id"]: path for path in session["paths"]}
    ends = [
        point_on_path(paths[member.series.path_id]["points"], member.series.rings[-1].outer_px)
        for member in _latest(members)
    ]
    apart = max((math.dist(*pair) for pair in combinations(ends, 2)), default=0.0) * mm_per_px(session)
    checked = all(is_reviewed(paths[member.series.path_id]) for member in members if member.used)
    ring_count = found.ring_count if checked else "automatic"
    same_place = ring_count == "verified" and apart < SAME_PLACE_MM
    return Combination(
        members=tuple(members),
        widths=found.widths,
        ring_count="reviewed" if same_place else ring_count,
        older_rings=found.older_rings,
        newer_rings=found.newer_rings,
        comparisons=tuple(found.comparisons),
        ends_apart_mm=apart,
        same_place=same_place,
    )


def _latest(members: Iterable[Member]) -> list[Member]:
    """The members that show the last ring of all."""
    used = [member for member in members if member.used]
    last = max(member.offset for member in used)
    return [member for member in used if member.offset == last]


def measured_rings(widths: np.ndarray) -> int:
    """Rings with a width. The engine does not count absent rings and rings in a gap."""
    return int(np.count_nonzero(np.nan_to_num(widths) > 0))


def path_title(series: Series) -> str:
    """The name of a series in the sentences of the engine."""
    return f"Path {series.name}"


def shift_table(first: Series, second: Series, middle: int) -> list[dict[str, Any]]:
    """Agreement of two series for each shift near ``middle``, for the chart.

    A shift of 2 means that ``second`` ends two rings later than ``first``.
    """
    a, b = (_signal(item.widths_mm.tobytes()) for item in (first, second))
    rows = []
    for shift in range(middle - SHIFTS_SHOWN, middle + SHIFTS_SHOWN + 1):
        # Position 0 is the last ring of the first series.
        low, high = max(1 - len(a), shift + 1 - len(b)), min(0, shift)
        if high < low:
            continue
        x = a[low + len(a) - 1 : high + len(a)]
        y = b[low + len(b) - 1 - shift : high + len(b) - shift]
        both = np.isfinite(x) & np.isfinite(y)
        overlap = int(both.sum())
        if overlap < MIN_RINGS or not x[both].std() or not y[both].std():
            continue
        r = float(np.corrcoef(x[both], y[both])[0, 1])
        t = r * math.sqrt((overlap - 2) / max(1.0 - r * r, 1e-9))
        rows.append({"offset": shift, "correlation": round(r, 3), "t": round(t, 1), "overlap": overlap})
    return rows


# Each save describes the sample again. Paths that did not change keep their answers.


@lru_cache(maxsize=512)
def _combine(radii: tuple[tuple[str, bytes], ...]) -> CombinedRadii:
    return combine_radii({name: np.frombuffer(data) for name, data in radii})


@lru_cache(maxsize=512)
def _signal(data: bytes) -> np.ndarray:
    return standardize_widths(np.frombuffer(data))


@lru_cache(maxsize=512)
def _problem(data: bytes) -> str:
    """Why the engine cannot use a series, or an empty text."""
    if measured_rings(np.frombuffer(data)) < MIN_RINGS:
        return "short"
    try:
        _signal(data)
    except ValueError:
        return "flat"
    return ""
