"""Compare several radii of one timber and combine them.

A ring can be too narrow to see on one radius, and a crack or a false ring can
add one. Two radii that agree rule most of these errors out. In the reference
archive 1.7 % of such pairs with 100 rings still lack a ring, because it is
absent on both cores. So agreement makes the count reliable, not certain.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .alignment import log_evidence, logsumexp, trace_alignment
from .series import standardize_widths

# Radii of one tree correlate at 0.37 to 0.82 (5 to 95 %, 4,809 archive pairs).
RESPONSE = np.array([0.40, 0.55, 0.65, 0.75, 0.84])
WEIGHT = np.array([0.15, 0.25, 0.30, 0.20, 0.10])
ERRORS = ((0.65, 0.0, 0.0), (0.35, 0.006, 0.006))
PRIOR_NO_OVERLAP = 0.1
MIN_OVERLAP = 20
RELIABLE_OVERLAP = 30
AGREEMENT = 0.90
DIFFERENCE = 0.50


@dataclass(frozen=True, slots=True)
class CountDifference:
    """A zone where one radius has one ring more than the other. Ring 1 is the oldest."""

    longer: str
    shorter: str
    longer_rings: tuple[int, int]
    shorter_rings: tuple[int, int]
    probability: float


@dataclass(slots=True)
class RadiusComparison:
    first: str
    second: str
    status: str  # "agree", "unclear", "differ" or "unmatched"
    match_probability: float  # that the radii match within two rings of ``offset``
    agreement: float  # probability that the counts agree over the shared rings
    offset: int | None  # last ring of ``second`` minus last ring of ``first``
    overlap: int
    correlation: float | None
    t: float | None
    differences: list[CountDifference] = field(default_factory=list)
    positions: np.ndarray | None = None  # ring of ``first`` (from 0) that matches each ring of ``second``


@dataclass(slots=True)
class CombinedRadii:
    """One series for the timber, on the ring count of its longest radius."""

    widths: np.ndarray
    ring_count: str
    reference: str
    comparisons: list[RadiusComparison]
    older_rings: int = 0  # rings before the first ring of the reference radius
    newer_rings: int = 0  # rings after its last ring


def compare_radii(
    first: np.ndarray, second: np.ndarray, names: tuple[str, str] = ("A", "B")
) -> RadiusComparison:
    """Match two radii of one timber and find where their ring counts differ."""
    a, b = standardize_widths(first), standardize_widths(second)
    pad = len(b)
    mean = np.concatenate([np.zeros(pad), np.nan_to_num(a), np.zeros(pad)])
    explained = np.concatenate([np.zeros(pad), np.isfinite(a).astype(float), np.zeros(pad)])
    ring = np.arange(len(mean)) - pad
    overlap = np.minimum(ring, len(a) - 1) - np.maximum(ring - len(b) + 1, 0) + 1
    allowed = overlap >= min(MIN_OVERLAP, len(a), len(b))
    detail = log_evidence(b, mean[None], explained[None], [rates[1:] for rates in ERRORS], response=RESPONSE)[
        :, 0
    ]
    detail = detail + np.log(WEIGHT)[None, :, None] - np.log(allowed.sum()) + np.log1p(-PRIOR_NO_OVERLAP)
    detail = np.where(allowed, detail, -np.inf)
    detail += np.log([rates[0] for rates in ERRORS])[:, None, None]
    total = np.logaddexp(float(logsumexp(detail)), np.log(PRIOR_NO_OVERLAP))
    at_ring = logsumexp(detail.reshape(-1, detail.shape[-1]), axis=0)
    last = int(at_ring.argmax())
    placed = float(np.exp(at_ring[max(0, last - 2) : last + 3] - total).sum())
    if placed < 0.95:
        return RadiusComparison(*names, "unmatched", placed, 0.0, None, 0, None, None)

    # Paths without any error also occur in the second class, at a known rate.
    weight, missed, extra = ERRORS[1]
    clean = 1 + weight / ERRORS[0][0] * (1 - missed - extra) ** (len(b) - 1)
    agreement = min(1.0, float(np.exp(logsumexp(detail[0, :, last]) - total)) * clean)
    kind = 0 if agreement >= 0.5 else 1
    response = float(RESPONSE[int(detail[kind, :, last].argmax())])
    trace = trace_alignment(b, mean, explained, last, response=response, missed=missed, extra=extra)
    path = trace.years if kind else np.arange(last - len(b) + 1, last + 1)
    matched = path - pad
    inside = (matched >= 0) & (matched < len(a)) & np.isfinite(b)
    inside[inside] &= np.isfinite(a[matched[inside]])
    _, unique = np.unique(matched[inside], return_index=True)
    x, y = a[matched[inside]][unique], b[inside][unique]
    count = len(x)
    r = (
        float(np.clip(np.corrcoef(x, y)[0, 1], -0.9999, 0.9999))
        if count > 2 and x.std() and y.std()
        else None
    )
    status = "differ" if agreement < DIFFERENCE else "unclear"
    if agreement >= AGREEMENT and count >= RELIABLE_OVERLAP:
        status = "agree"
    result = RadiusComparison(
        *names,
        status,
        min(placed, 1.0),
        agreement,
        last - pad - (len(a) - 1),
        count,
        r,
        None if r is None else float(r * np.sqrt((count - 2) / (1 - r * r))),
        positions=matched,
    )
    if agreement < AGREEMENT:
        result.differences = _differences(trace, matched, len(a), names)
    return result


def _differences(trace, matched, rings: int, names) -> list[CountDifference]:
    found = []
    for longer_is_first, chance in ((True, trace.missed), (False, trace.extra)):
        remaining = np.where((matched >= 0) & (matched < rings), chance, 0.0)
        for _ in range(6):
            centre = int(np.convolve(remaining, np.ones(11), mode="same").argmax())
            low, high = max(0, centre - 8), min(len(remaining), centre + 9)
            mass = float(remaining[low:high].sum())
            if mass < 0.3:
                break
            share = np.cumsum(remaining[low:high]) / mass
            start, stop = low + int(np.searchsorted(share, 0.05)), low + int(np.searchsorted(share, 0.95))
            on_second = (max(start, 1), min(stop, len(remaining) - 1) + 1)
            on_first = tuple(int(np.clip(matched[i - 1], 0, rings - 1)) + 1 for i in on_second)
            order = (
                (names[0], names[1], on_first, on_second)
                if longer_is_first
                else (names[1], names[0], on_second, on_first)
            )
            found.append(CountDifference(*order, min(mass, 1.0)))
            remaining[low:high] = 0.0
    return sorted(found, key=lambda item: item.longer_rings)


def combine_radii(radii: Mapping[str, np.ndarray], reference: str | None = None) -> CombinedRadii:
    """Average the radii of one timber on the count of ``reference``, or of the longest radius.

    The combined series carries less noise than one radius. Its ring count is
    ``"verified"`` only if every other radius agrees with the reference and two
    radii show the outermost ring. A ring near the bark that is missing on one
    radius makes that radius end earlier and leaves no other trace.
    """
    if not radii:
        raise ValueError("Give at least one radius.")
    reference, *others = sorted(radii, key=lambda name: (name != reference, -len(radii[name]), name))
    base = np.asarray(radii[reference], dtype=float)
    if not others:
        return CombinedRadii(base, "reviewed", reference, [])
    comparisons = [compare_radii(base, radii[name], (reference, name)) for name in others]
    usable = [item for item in comparisons if item.positions is not None]
    first = min([0, *(int(item.positions.min()) for item in usable)])
    last = max([len(base) - 1, *(int(item.positions.max()) for item in usable)])
    logs = np.full((len(usable) + 1, last - first + 1), np.nan)
    absent = np.zeros(logs.shape, dtype=bool)
    _place(logs[0], absent[0], base, np.arange(len(base)) - first)
    for row, item in enumerate(usable, start=1):
        _place(logs[row], absent[row], np.asarray(radii[item.second], dtype=float), item.positions - first)
        shared = np.isfinite(logs[0]) & np.isfinite(logs[row])
        logs[row] += np.mean(logs[0][shared] - logs[row][shared])
    measured = np.isfinite(logs)
    counts = measured.sum(axis=0)
    widths = np.where(
        counts > 0, np.exp(np.where(measured, logs, 0.0).sum(axis=0) / np.maximum(counts, 1)), np.nan
    )
    widths[(counts == 0) & absent.any(axis=0)] = 0.0
    ends = [0, *(item.offset for item in usable)]
    agree = all(item.status == "agree" for item in comparisons) and ends.count(max(ends)) > 1
    ring_count = "verified" if agree else "reviewed"
    return CombinedRadii(widths, ring_count, reference, comparisons, -first, last - len(base) + 1)


def _place(row, absent, widths, positions) -> None:
    for position, width in zip(positions, widths, strict=True):
        if width > 0:
            row[position] = np.log(width)
        elif width == 0:
            absent[position] = True
