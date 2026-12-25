"""Compare two radii of one sample to find a missed or a false ring.

Both series are aligned at the outer end. Each width becomes the logarithm of
its share of the local five-ring mean (Baillie and Pilcher, 1973), so slow
growth trends do not count. The best alignment may shift by a ring where the
data ask for it. Such a shift is where one radius has a ring that the other
does not.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MIN_OVERLAP = 20
MAX_OFFSET = 10
# Odds against a missed or false ring at any one ring, as a log-likelihood cost.
SHIFT_COST = 6.0
# Correlation that two radii of one tree normally exceed.
EXPECTED_CORRELATION = 0.5
# Total evidence that two paths come from one tree. In the reference files, 95% of the pairs of
# cores from one tree pass this limit, and about 1% of the pairs from different sites do.
MIN_SCORE = 8.0
# Places whose score is within this distance of the best are all possible.
PLACE_MARGIN = 3.0


def ring_index(widths: np.ndarray) -> np.ndarray:
    """High-frequency index of a width series, scaled to mean 0 and deviation 1."""
    widths = np.asarray(widths, dtype=np.float64)
    padded = np.pad(widths, 2, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
    known = np.isfinite(windows)
    counts = known.sum(axis=1)
    means = np.where(known, windows, 0.0).sum(axis=1) / np.maximum(counts, 1)
    index = np.full(len(widths), np.nan)
    usable = np.isfinite(widths) & (counts >= 3) & (means > 0)
    # An absent ring has width 0. The floor keeps its logarithm finite.
    index[usable] = np.log(np.maximum(widths[usable] / means[usable], 0.05))
    deviation = np.nanstd(index) if usable.any() else 0.0
    return (index - np.nanmean(index)) / deviation if deviation > 0 else np.full(len(widths), np.nan)


def compare_series(a: np.ndarray, b: np.ndarray, name_a: str = "A", name_b: str = "B") -> dict[str, Any]:
    """Correlation, best offset and places where the ring counts disagree.

    An offset of 2 means that the outermost ring of ``a`` matches the third
    ring from the outside of ``b``. ``matches`` is true when the patterns show
    that both paths come from one tree. ``agrees`` also needs the same count.
    """
    # Outermost ring first, so that position 0 is the shared end.
    x, y = ring_index(a)[::-1], ring_index(b)[::-1]
    offsets = [_at_offset(x, y, offset) for offset in range(-MAX_OFFSET, MAX_OFFSET + 1)]
    offsets = [item for item in offsets if item["overlap"] >= MIN_OVERLAP]
    if not offsets:
        return {
            "offsets": [],
            "best_offset": None,
            "correlation": None,
            "t": None,
            "overlap": 0,
            "steps": [],
            "matches": False,
            "agrees": False,
            "text": f"Paths {name_a} and {name_b} share too few rings to compare. "
            f"Each needs at least {MIN_OVERLAP} measured rings.",
        }

    matched, score = _align(x, y)
    steps = _steps(x, y, matched, len(a), len(b))
    pairs = [(x[i], y[j]) for i, j in matched if np.isfinite(x[i]) and np.isfinite(y[j])]
    correlation, t = _correlation(np.array(pairs).reshape(-1, 2))
    best = matched[0][1] - matched[0][0] if matched else 0
    significant = bool(score >= MIN_SCORE)
    return {
        "offsets": offsets,
        "best_offset": best,
        "correlation": round(correlation, 3),
        "t": round(t, 1),
        "overlap": len(pairs),
        "steps": steps if significant else [],
        "matches": significant,
        "agrees": significant and not steps and best == 0,
        "text": _describe(name_a, name_b, best, steps, significant),
    }


def _at_offset(x: np.ndarray, y: np.ndarray, offset: int) -> dict[str, Any]:
    first, second = (x, y[offset:]) if offset >= 0 else (x[-offset:], y)
    length = min(len(first), len(second))
    pairs = np.column_stack([first[:length], second[:length]]) if length > 0 else np.empty((0, 2))
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    correlation, t = _correlation(pairs)
    return {"offset": offset, "correlation": round(correlation, 3), "t": round(t, 1), "overlap": len(pairs)}


def _correlation(pairs: np.ndarray) -> tuple[float, float]:
    if len(pairs) < 3 or np.any(np.std(pairs, axis=0) == 0):
        return 0.0, 0.0
    r = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
    return r, r * math.sqrt((len(pairs) - 2) / max(1.0 - r * r, 1e-9))


def _match_scores(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evidence that ring ``i`` of ``x`` and ring ``i + offset`` of ``y`` grew in the same year.

    Log-likelihood ratio of a correlated pair against two unrelated rings. A
    ring without data says nothing, so it scores 0.
    """
    rho = EXPECTED_CORRELATION
    scores = np.full((len(x), 2 * MAX_OFFSET + 1), -np.inf)
    for column, offset in enumerate(range(-MAX_OFFSET, MAX_OFFSET + 1)):
        i = np.arange(max(0, -offset), min(len(x), len(y) - offset))
        if not len(i):
            continue
        u, v = np.clip(x[i], -3, 3), np.clip(y[i + offset], -3, 3)
        value = -0.5 * math.log(1 - rho**2) - (rho**2 * (u * u + v * v) - 2 * rho * u * v) / (
            2 * (1 - rho**2)
        )
        scores[i, column] = np.nan_to_num(value)
    return scores


def _align(x: np.ndarray, y: np.ndarray) -> tuple[list[tuple[int, int]], float]:
    """Best matching of rings from the outside inward, and its total evidence.

    Each change of offset has a cost, so a step appears only where the rings ask for it.
    """
    scores = _match_scores(x, y)
    count, width = scores.shape
    changes = np.abs(np.arange(width)[:, None] - np.arange(width)[None, :]) * SHIFT_COST
    # Rings beyond the end of the other series cost nothing. They have no partner to disagree with.
    free = np.where(np.isfinite(scores), scores, 0.0)
    outside = ~np.isfinite(scores)
    total = free[0].copy()
    came_from = np.zeros((count, width), dtype=int)
    for i in range(1, count):
        options = total[:, None] - changes
        came_from[i] = np.argmax(options, axis=0)
        total = options[came_from[i], np.arange(width)] + free[i]
    # Of equally good offsets, take the one closest to "both end at the same ring".
    column = min(np.flatnonzero(total >= total.max() - 1e-9), key=lambda value: abs(value - MAX_OFFSET))
    columns = np.empty(count, dtype=int)
    for i in range(count - 1, -1, -1):
        columns[i] = column
        column = came_from[i, column]
    matched = [(i, i + int(columns[i]) - MAX_OFFSET) for i in range(count) if not outside[i, columns[i]]]
    return matched, float(total.max())


def _steps(
    x: np.ndarray, y: np.ndarray, matched: list[tuple[int, int]], rings_a: int, rings_b: int
) -> list[dict[str, Any]]:
    """Where the offset changes, with the range of rings that could hold the cause."""
    scores = _match_scores(x, y)
    offsets = [j - i for i, j in matched]
    changes = [k for k in range(1, len(matched)) if offsets[k] != offsets[k - 1]]
    steps = []
    for index, k in enumerate(changes):
        outer, inner = offsets[k - 1], offsets[k]
        start = changes[index - 1] if index else 0
        stop = changes[index + 1] if index + 1 < len(changes) else len(matched)
        rows = [i for i, _ in matched[start:stop]]
        # Score every place between the neighboring changes, not only the best one.
        gain = np.nan_to_num(
            scores[rows, outer + MAX_OFFSET] - scores[rows, inner + MAX_OFFSET], neginf=-50.0, posinf=50.0
        )
        by_place = np.concatenate(([0.0], np.cumsum(gain)))
        possible = np.flatnonzero(by_place >= by_place.max() - PLACE_MARGIN)
        first, last = rows[max(possible[0] - 1, 0)], rows[min(possible[-1], len(rows) - 1)]
        steps.append(
            {
                "more_on": "b" if inner > outer else "a",
                "count": abs(inner - outer),
                # Ring numbers count from the pith, and the outermost ring has the highest number.
                "rings_a": [rings_a - last, rings_a - first],
                "rings_b": [
                    max(1, rings_b - (last + max(inner, outer))),
                    min(rings_b, rings_b - (first + min(inner, outer))),
                ],
            }
        )
    return steps


def _describe(name_a: str, name_b: str, best: int, steps: list[dict[str, Any]], significant: bool) -> str:
    if not significant:
        return (
            f"The ring patterns of paths {name_a} and {name_b} do not match well enough to compare the counts. "
            "Check that both paths run from the pith side to the bark side, and look for several missed rings."
        )
    parts = []
    for step in steps:
        more, fewer = (name_b, name_a) if step["more_on"] == "b" else (name_a, name_b)
        rings = step["rings_a"] if step["more_on"] == "b" else step["rings_b"]
        amount = "one ring" if step["count"] == 1 else f"{step['count']} rings"
        parts.append(
            f"Path {more} has {amount} more than path {fewer} near rings {rings[0]} to {rings[1]} of path {fewer}. "
            f"Look there for a ring that was missed on {fewer}, or for a false ring on {more}."
        )
    if best:
        longer, shorter = (name_b, name_a) if best > 0 else (name_a, name_b)
        amount = "one ring" if abs(best) == 1 else f"{abs(best)} rings"
        parts.insert(
            0,
            f"Path {longer} ends {amount} later than path {shorter}. This is correct when the outer wood of "
            f"path {shorter} is damaged. If both paths reach the same outer edge, {shorter} misses {amount} "
            "near the bark side.",
        )
    if not parts:
        return f"Paths {name_a} and {name_b} have the same number of rings over their shared length."
    return " ".join(parts)
