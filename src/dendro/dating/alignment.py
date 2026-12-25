"""Align a sample with a predicted signal and allow for counting errors.

A person or a detector can miss a ring or count one ring twice. Every ring
before that error then has the wrong year. The forward algorithm below sums over
all such alignments. It returns the evidence that the last measured ring formed
in each calendar year, relative to no match at all.

Rings go missing mostly in bad years, so the chance of a missing ring depends on
the predicted signal of its year. They also come in runs: in the reference
archive, 34 % of absent rings are followed by another one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# Trees differ in how closely they follow their site. These are the shares of a
# tree's signal (as a correlation) that the search averages over, with weights.
RESPONSE = np.array([0.30, 0.45, 0.60, 0.72, 0.84])
RESPONSE_WEIGHT = np.array([0.25, 0.25, 0.25, 0.15, 0.10])
# Chance that a ring reflects a local disturbance and carries no shared signal.
DISTURBED = 0.10
# The log of the absence rate falls by this much per unit of the site's signal
# (1.005 in 2.3 million archive rings).
ABSENCE_SLOPE = 1.0
# Chance that a gap holds one more missing ring, up to LONGEST_RUN in total.
RUN = 0.35
LONGEST_RUN = 8
# Missing rings that a traced alignment can hold in total, besides known gaps.
SLACK = 64

# How far to trust the ring count: (weight, gaps per ring, extra rings per ring).
# Two cores of one tree can lack the same ring. In the archive this happens in 1.0, 1.7 and
# 2.5 % of 60, 100 and 150 rings, although the cores agree. "verified" implies 1.1, 1.7 and 2.3 %.
# "automatic" follows the errors of the ring detector on 451 annotated images of 128 trees,
# with equal weight for conifers and hardwoods (docs/imaging-validation.md). It has no share
# without errors: a perfect match would then prove a count that nobody checked.
RING_COUNT: dict[str, tuple[tuple[float, float, float], ...]] = {
    "verified": ((0.95, 0.0, 0.0), (0.05, 0.004, 0.002)),
    "reviewed": ((0.70, 0.0, 0.0), (0.30, 0.006, 0.004)),
    "automatic": ((0.10, 0.01, 0.01), (0.40, 0.06, 0.04), (0.50, 0.22, 0.20)),
}

Gaps = Mapping[int, tuple[int, int]]


def logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    top = np.max(values, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        total = np.log(np.exp(values - top).sum(axis=axis, keepdims=True)) + top
    return total.item() if axis is None else np.squeeze(total, axis=axis)


def check_gaps(gaps: Gaps | None, rings: int) -> dict[int, tuple[int, int]]:
    """Validate zones with an unknown number of lost rings, keyed by the ring after the zone."""
    checked = {}
    for ring, (low, high) in (gaps or {}).items():
        if not 0 < ring < rings or not 0 <= low <= high <= 200:
            raise ValueError("A gap needs a position inside the series and a range of 0 to 200 lost rings.")
        checked[int(ring)] = (int(low), int(high))
    return checked


class _Emission:
    """Likelihood ratio of a ring under each target, response and year."""

    def __init__(self, mean: np.ndarray, explained: np.ndarray, response: np.ndarray):
        b = response[None, :, None]
        remaining = 1 - b * b * explained[:, None]
        expected = b * mean[:, None]
        # Single precision is ample for a ratio per ring and three times as fast.
        self.square = (0.5 - 0.5 / remaining).astype(np.float32)
        self.linear = (expected / remaining).astype(np.float32)
        self.constant = (-0.5 * np.log(remaining) - 0.5 * expected**2 / remaining).astype(np.float32)

    def __call__(self, value: float) -> np.ndarray | None:
        if not np.isfinite(value):
            return None
        exponent = (self.square * float(value) + self.linear) * float(value) + self.constant
        return np.exp(np.minimum(exponent, 50.0)) * (1 - DISTURBED) + DISTURBED


def absence(mean: np.ndarray, explained: np.ndarray) -> np.ndarray:
    """Rate of absent rings in each year relative to the average, given the references."""
    return np.exp(-ABSENCE_SLOPE * mean - 0.5 * ABSENCE_SLOPE**2 * explained)


def _shift(state: np.ndarray, outside, years: int) -> np.ndarray:
    """Move the state forward in time. ``outside`` is its value before the calendar."""
    if years == 0:
        return state
    moved = np.empty_like(state)
    moved[..., years:] = state[..., :-years]
    moved[..., :years] = outside
    return moved


def _advance(state, outside, ring, missed, absent, extra, gaps):
    """Sum over all steps from the previous ring to ``ring``.

    ``absent`` is the chance that the ring of a year is the first of a run of
    missing ones. Before the calendar this chance is ``missed``.
    """
    if gaps and ring in gaps:
        low, high = gaps[ring]
        return sum(_shift(state, outside, 1 + lost) for lost in range(low, high + 1)) / (high - low + 1)
    previous = _shift(state, outside, 1)
    if not (missed or extra):
        return previous
    moved = (1 - extra - absent) * previous + extra * state
    if missed:
        # Runs of 1 to 8 missing rings need three additions this way.
        total, edge, reach, weight = absent * previous, missed * outside, 1, RUN
        while reach < LONGEST_RUN:
            total = total + weight * _shift(total, edge, reach)
            edge = edge * (1 + weight)
            reach, weight = 2 * reach, weight * weight
        moved += (1 - RUN) / (1 - RUN**LONGEST_RUN) * _shift(total, edge, 1)
    return moved


def _steps(ring, missed, absent, extra, gaps):
    """The same steps one by one: years from the previous ring, and the chance per year of arrival.

    0 is a ring that was counted twice, 1 is normal, and more than 1 means that
    rings are missing in between.
    """
    if gaps and ring in gaps:
        low, high = gaps[ring]
        return [(1 + lost, np.full(len(absent), 1 / (high - low + 1))) for lost in range(low, high + 1)]
    options = [(1, 1 - extra - absent)]
    if extra:
        options.append((0, np.full(len(absent), extra)))
    if missed:
        runs = RUN ** np.arange(LONGEST_RUN)
        options += [
            (2 + index, share * _shift(absent, missed, 1 + index))
            for index, share in enumerate(runs / runs.sum())
        ]
    return options


@lru_cache(maxsize=32)
def years_left(rings: int, missed: float, extra: float, gaps: tuple = ()) -> np.ndarray:
    """Chance of each number of years from every ring of a series to its last one.

    The rows are the rings, the columns the years. ``gaps`` has the items of a gap table.
    """
    lost = dict(gaps)
    years = rings + SLACK + sum(high for _, high in lost.values())
    table, absent = np.zeros((rings, years)), np.full(years, missed)
    table[-1, 0] = 1.0
    for ring in range(rings - 1, 0, -1):
        table[ring - 1] = _advance(table[ring], 0.0, ring, missed, absent, extra, lost)
    return table


def log_evidence(
    signal: np.ndarray,
    mean: np.ndarray,
    explained: np.ndarray,
    errors: Sequence[tuple[float, float]] = ((0.0, 0.0),),
    *,
    gaps: Gaps | None = None,
    response: np.ndarray = RESPONSE,
) -> np.ndarray:
    """Log likelihood ratio for the last ring in each year.

    ``errors`` lists pairs of rates per ring: gaps with missing rings, and extra
    rings. The result has the axes error pair, target, response and year.
    """
    emission = _Emission(mean, explained, response)
    rate = absence(mean, explained)[:, None]
    absents = [np.minimum(missed * rate, 0.5).astype(np.float32) for missed, _ in errors]
    shape = (mean.shape[0], len(response), mean.shape[1])
    states = [np.ones(shape, dtype=np.float32) for _ in errors]
    outsides = [np.ones((*shape[:2], 1), dtype=np.float32) for _ in errors]
    scales = [np.zeros((*shape[:2], 1)) for _ in errors]
    for ring, value in enumerate(signal):
        ratio = emission(value)
        for index, (missed, extra) in enumerate(errors):
            state, outside = states[index], outsides[index]
            if ring:
                state = _advance(state, outside, ring, missed, absents[index], extra, gaps)
            if ratio is not None:
                state = state * ratio
            # A perfect match can run past the end of the calendar and leave nothing that counts.
            top = np.maximum(np.maximum(state.max(axis=-1, keepdims=True), outside), 1e-37)
            states[index], outsides[index] = state / top, outside / top
            scales[index] += np.log(top.astype(float))
    return np.stack(
        [np.log(np.maximum(state, 1e-37)) + scale for state, scale in zip(states, scales, strict=True)]
    )


@dataclass(frozen=True, slots=True)
class Trace:
    """The most likely alignment that ends at one chosen year."""

    years: np.ndarray  # calendar position of each ring
    missed: np.ndarray  # chance that rings were missed just before each ring
    lost: np.ndarray  # expected number of rings missed just before each ring
    extra: np.ndarray  # chance that each ring is a false one
    support: np.ndarray  # log likelihood ratio of each ring at its year


def _window(signal, mean, explained, response, missed, last, gaps):
    """Everything about the years that can lead to ``last``.

    Returns the likelihood ratio of every ring and year, the chance of an absent
    ring per year, and the calendar position of the first column. Years before
    the calendar have a ratio of 1.
    """
    slack = SLACK + sum(high for _, high in (gaps or {}).values())
    start = last - len(signal) + 1 - slack
    emission = _Emission(mean[None], explained[None], np.array([response]))
    ratios = np.ones((len(signal), len(signal) + slack))
    absent = np.full(ratios.shape[1], float(missed))
    inside, years = slice(max(-start, 0), None), slice(max(start, 0), last + 1)
    absent[inside] = np.minimum(missed * absence(mean, explained)[years], 0.5)
    for ring, value in enumerate(signal):
        ratio = emission(value)
        if ratio is not None:
            ratios[ring, inside] = ratio[0, 0, years]
    return ratios, absent, start


def trace_alignment(
    signal: np.ndarray,
    mean: np.ndarray,
    explained: np.ndarray,
    last: int,
    *,
    response: float,
    missed: float,
    extra: float,
    gaps: Gaps | None = None,
) -> Trace:
    """Find where counting errors are likely, given that the last ring is at ``last``."""
    ratios, absent, start = _window(signal, mean, explained, response, missed, last, gaps)
    rings, years = ratios.shape

    # Forward pass that keeps every step, then a backward pass from the end year.
    forward = np.empty((rings, years))
    before = np.empty(rings)
    state, outside = np.ones(years), 1.0
    for ring in range(rings):
        if ring:
            state = _advance(state, outside, ring, missed, absent, extra, gaps)
        state = state * ratios[ring]
        top = max(float(state.max()), outside)
        state, outside = state / top, outside / top
        forward[ring], before[ring] = state, outside
    chance_missed, lost, chance_extra = np.zeros(rings), np.zeros(rings), np.zeros(rings)
    backward = np.zeros(years)
    backward[-1] = 1.0
    for ring in range(rings - 1, 0, -1):
        arriving = ratios[ring] * backward
        backward = np.zeros(years)
        weights = {}
        for step, chance in _steps(ring, missed, absent, extra, gaps):
            moved = _shift(forward[ring - 1], before[ring - 1], step)
            weights[step] = float((chance * moved * arriving).sum())
            backward[: years - step] += chance[step:] * arriving[step:]
        total = sum(weights.values())
        if not (gaps and ring in gaps):
            chance_extra[ring] = weights.get(0, 0.0) / total
            chance_missed[ring] = sum(weight for step, weight in weights.items() if step > 1) / total
            lost[ring] = sum((step - 1) * weight for step, weight in weights.items() if step > 1) / total
        backward /= backward.max()
    path = _best_path(ratios, missed, absent, extra, gaps)
    support = np.log(ratios[np.arange(rings), path])
    return Trace(path + start, chance_missed, lost, chance_extra, support)


def best_path(
    signal: np.ndarray,
    mean: np.ndarray,
    explained: np.ndarray,
    last: int,
    *,
    response: float,
    missed: float,
    extra: float,
    gaps: Gaps | None = None,
) -> np.ndarray:
    """Calendar position of each ring when the last one is at ``last``. May be negative."""
    if not (missed or extra or gaps):
        return np.arange(last - len(signal) + 1, last + 1)
    ratios, absent, start = _window(signal, mean, explained, response, missed, last, gaps)
    return _best_path(ratios, missed, absent, extra, gaps) + start


def _best_path(ratios, missed, absent, extra, gaps):
    """Most likely alignment that ends in the last column (Viterbi algorithm)."""
    rings, years = ratios.shape
    logs = np.log(ratios)
    score = logs[0].copy()
    taken = np.zeros((rings, years), dtype=np.int16)
    for ring in range(1, rings):
        best = np.full(years, -np.inf)
        for step, chance in _steps(ring, missed, absent, extra, gaps):
            moved = np.full(years, -np.inf)
            moved[step:] = score[: years - step] + np.log(chance[step:])
            better = moved > best
            best[better] = moved[better]
            taken[ring, better] = step
        score = best + logs[ring]
    path = np.empty(rings, dtype=int)
    path[-1] = years - 1
    for ring in range(rings - 1, 0, -1):
        path[ring - 1] = path[ring] - taken[ring, path[ring]]
    return path
