"""Ring series of a sample: what is dated, exported and compared."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from statistics import median
from typing import Any

import numpy as np

from ..imaging.session import MM_PER_INCH, Ring, path_length_px, ring_widths, rings_along_path


@dataclass(frozen=True, slots=True)
class Series:
    """One unbroken run of rings on one path, oldest ring first.

    A gap with an unknown number of rings splits a path into parts, because the
    years on its two sides no longer join.
    """

    path_id: str
    path_name: str
    part: int  # 1 is the part nearest to the pith.
    parts: int
    rings: tuple[Ring, ...]
    unfinished_ring: Ring | None  # The last ring when it was still growing. It is never dated.
    absent_outside: int  # Absent rings after the last one with wood. Nothing is left of them to date.
    rings_outside: int  # Rings in the parts nearer to the bark.

    @property
    def key(self) -> str:
        return self.path_id if self.parts == 1 else f"{self.path_id}-{self.part}"

    @property
    def name(self) -> str:
        return self.path_name if self.parts == 1 else f"{self.path_name}, part {self.part} of {self.parts}"

    @property
    def is_outermost(self) -> bool:
        return self.part == self.parts

    @property
    def widths_mm(self) -> np.ndarray:
        return ring_widths(self.rings)

    @property
    def digest(self) -> str:
        """Changes when a width, a gap or an absent ring changes."""
        return hashlib.sha256(np.round(self.widths_mm, 5).tobytes()).hexdigest()[:16]


def mm_per_px(session: Mapping[str, Any]) -> float | None:
    dpi = session["scale"]["dpi"]
    return MM_PER_INCH / dpi if dpi else None


def is_reviewed(path: Mapping[str, Any]) -> bool:
    """Whether a person checked every ring of the path, and then the last ones one by one.

    A wrong count near the bark moves the year of the last ring, and the
    comparison with the references cannot show it.
    """
    return path["reviewed"] and path["last_rings_checked"]


def path_series(session: Mapping[str, Any], path: Mapping[str, Any]) -> list[Series]:
    """Series of one path, innermost first. Without a scale there are no widths."""
    scale = mm_per_px(session)
    if scale is None:
        return []
    parts = rings_along_path(path, scale)
    if not parts:
        return []
    absent, unfinished = path["boundaries"][-1]["absent"], None
    if path["edge"]["last_ring_complete"] == "no":
        *outer, unfinished = parts[-1]
        parts[-1] = outer
    # The engine starts and ends a series with a ring that has wood, so the years must count from there.
    while parts[-1] and parts[-1][-1].kind == "absent":
        parts[-1].pop()
        absent += 1
    counts = [len(part) for part in parts]
    counts[-1] += absent + (unfinished is not None)
    return [
        Series(
            path_id=path["id"],
            path_name=path["name"],
            part=index + 1,
            parts=len(parts),
            rings=tuple(part),
            unfinished_ring=unfinished if index == len(parts) - 1 else None,
            absent_outside=absent if index == len(parts) - 1 else 0,
            rings_outside=sum(counts[index + 1 :]),
        )
        for index, part in enumerate(parts)
        if part
    ]


def sample_series(session: Mapping[str, Any]) -> list[Series]:
    return [series for path in session["paths"] for series in path_series(session, path)]


def unmeasured_outside(path: Mapping[str, Any]) -> int | None:
    """Rings outside the last measured one, or None when nobody knows their number.

    The user counts them for the outer edge, or a gap holds them. The same rings can be in both numbers.
    """
    counted = path["edge"]["unmeasured_outer_rings"]
    marks = [mark["position_px"] for mark in path["boundaries"][-2:]]
    outer = [gap for gap in path["gaps"] if marks and gap["end_px"] > marks[0]]
    if counted is None or any(gap["rings"] is None for gap in outer):
        return None
    # With a mark on its other side, a gap with a known number is part of the series.
    beyond = [gap["rings"] for gap in outer if gap["end_px"] > marks[-1]]
    return max(counted, 1 + sum(rings - 1 for rings in beyond)) if beyond else counted


def unmarked_wood_px(path: Mapping[str, Any]) -> float | None:
    """Length of the path outside the last mark, when it can be one more ring.

    The program finds the edge between two rings. The outer edge of the last
    ring lies under the bark, so this ring is easy to forget, and the date is
    then one year too early. The program cannot tell wood from bark there. A
    mark in the bark makes the date one year too late.
    """
    marks = [mark["position_px"] for mark in path["boundaries"][-11:]]
    if len(marks) < 2 or path["edge"]["outer_edge"] not in ("bark", "waney"):
        return None
    if unmeasured_outside(path) != 0:
        return None
    rest = path_length_px(path["points"]) - marks[-1]
    return rest if rest > max(3.0, 0.3 * median(outer - inner for inner, outer in pairwise(marks))) else None


def sapwood_rings(path: Mapping[str, Any], series: Series) -> int | None:
    """Rings outside the marked sapwood boundary, or None when it is not marked."""
    start = path["sapwood_px"]
    if start is None or not series.is_outermost:
        return None
    rings = [*series.rings, *([series.unfinished_ring] if series.unfinished_ring else [])]
    count = sum(1 for ring in rings if ring.outer_px > start + 0.5)
    return count + series.absent_outside if count else 0


def count_kinds(series: Series) -> dict[str, int]:
    kinds = [ring.kind for ring in series.rings]
    return {kind: kinds.count(kind) for kind in ("measured", "missing", "absent")}


def mean_width(series: Series) -> float | None:
    widths = series.widths_mm
    return float(np.nanmean(widths)) if np.isfinite(widths).any() else None


def json_widths(series: Series) -> list[float | None]:
    return [None if math.isnan(width) else round(float(width), 4) for width in series.widths_mm]
