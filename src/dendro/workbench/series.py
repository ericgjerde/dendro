"""Ring series of a sample: what is dated, exported and compared."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..imaging.session import MM_PER_INCH, Ring, ring_widths, rings_along_path
from .compare import compare_series

RING_COUNTS = ("verified", "reviewed", "automatic")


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


def path_series(session: Mapping[str, Any], path: Mapping[str, Any]) -> list[Series]:
    """Series of one path, innermost first. Without a scale there are no widths."""
    scale = mm_per_px(session)
    if scale is None:
        return []
    parts = rings_along_path(path, scale)
    unfinished = None
    if parts and path["edge"]["last_ring_complete"] == "no":
        *outer, unfinished = parts[-1]
        parts[-1] = outer
    return [
        Series(
            path_id=path["id"],
            path_name=path["name"],
            part=index + 1,
            parts=len(parts),
            rings=tuple(part),
            unfinished_ring=unfinished if index == len(parts) - 1 else None,
            rings_outside=sum(len(other) for other in parts[index + 1 :]),
        )
        for index, part in enumerate(parts)
        if part
    ]


def sample_series(session: Mapping[str, Any]) -> list[Series]:
    return [series for path in session["paths"] for series in path_series(session, path)]


def find_series(session: Mapping[str, Any], key: str) -> Series | None:
    return next((series for series in sample_series(session) if series.key == key), None)


def compare_paths(session: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Compare the outermost rings of every two paths."""
    outer = [series for series in sample_series(session) if series.is_outermost]
    results = []
    for index, first in enumerate(outer):
        for second in outer[index + 1 :]:
            result = compare_series(first.widths_mm, second.widths_mm, first.path_name, second.path_name)
            results.append({"a": first.path_id, "b": second.path_id, **result})
    return results


def ring_count_status(
    session: Mapping[str, Any], path_id: str, comparisons: Sequence[Mapping[str, Any]] | None = None
) -> str:
    """How well the number of rings on a path is known.

    ``automatic``: nobody looked at every ring. ``reviewed``: a person did.
    ``verified``: another reviewed path of the sample gives the same count.
    """
    reviewed = {path["id"] for path in session["paths"] if path["reviewed"]}
    if path_id not in reviewed:
        return "automatic"
    if comparisons is None:
        comparisons = compare_paths(session) if len(reviewed) > 1 else []
    for item in comparisons:
        if item["agrees"] and path_id in (item["a"], item["b"]) and {item["a"], item["b"]} <= reviewed:
            return "verified"
    return "reviewed"


def sapwood_rings(path: Mapping[str, Any], series: Series) -> int | None:
    """Rings outside the marked sapwood boundary, or None when it is not marked."""
    start = path["sapwood_px"]
    if start is None or not series.is_outermost:
        return None
    rings = [*series.rings, *([series.unfinished_ring] if series.unfinished_ring else [])]
    return sum(1 for ring in rings if ring.outer_px > start + 0.5)


def count_kinds(series: Series) -> dict[str, int]:
    kinds = [ring.kind for ring in series.rings]
    return {kind: kinds.count(kind) for kind in ("measured", "missing", "absent")}


def mean_width(series: Series) -> float | None:
    widths = series.widths_mm
    return float(np.nanmean(widths)) if np.isfinite(widths).any() else None


def json_widths(series: Series) -> list[float | None]:
    return [None if math.isnan(width) else round(float(width), 4) for width in series.widths_mm]
