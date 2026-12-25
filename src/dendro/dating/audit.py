"""Check that reference series carry the right calendar years.

Published files contain errors: whole sites shifted by a year, single cores
matched at the wrong place, the same trees filed twice. One wrong site can pull
a date with it. Every series is therefore compared with the rest of its own site
and with the network of other sites before it may enter a bank.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .alignment import log_evidence, logsumexp
from .bank import FIRST_YEAR, LAST_YEAR
from .model import NetworkModel
from .series import MIN_RINGS, standardize_widths

SEGMENT_YEARS = 70
MASTER_RESPONSE = np.array([0.50, 0.70, 0.85, 0.95])
CONFIDENT = 0.99
WEAK = 1.0

DatedSeries = Mapping[str, tuple[int, np.ndarray]]


@dataclass(frozen=True, slots=True)
class DateCheck:
    """Best calendar position of a dated series or master.

    ``shift`` is the number of years to add to the stated dates. ``evidence`` is
    the log likelihood ratio at the best position, ``stated`` at the given one.
    """

    name: str
    first_year: int
    last_year: int
    shift: int
    probability: float
    evidence: float
    stated: float

    @property
    def verdict(self) -> str:
        if self.shift == 0:
            return "confirmed" if self.probability >= CONFIDENT else "unconfirmed"
        return "misdated" if self.probability >= CONFIDENT else "unconfirmed"


def check_site(model: NetworkModel, species: str, latitude: float, longitude: float, series: DatedSeries):
    """Compare a site with the network, then every series with the rest of its site.

    Returns the check of the whole master, of its segments and of each series.
    Leave the site itself out of ``model``.
    """
    signals = {
        name: _on_calendar(first, widths) for name, (first, widths) in series.items() if _long_enough(widths)
    }
    signals = {name: row for name, row in signals.items() if np.isfinite(row).any()}
    if not signals:
        raise ValueError("The site has no series that is long enough to check.")
    prediction = model.predict([(species, latitude, longitude)])
    mean, explained = prediction.mean[0], prediction.explained[0]
    matrix = np.array(list(signals.values()))
    present = np.isfinite(matrix)
    values = np.where(present, matrix, 0.0)
    depth, total = present.sum(axis=0), values.sum(axis=0)
    needed = 2 if np.count_nonzero(depth >= 2) >= 40 else 1
    master = np.where(depth >= needed, total / np.maximum(depth, 1), np.nan)
    whole, *segments = _check_master(master, mean, explained)

    coherence = _coherence(total, values, depth)
    checks = []
    for index, name in enumerate(signals):
        others = depth - present[index]
        rest = np.where(others > 0, (total - values[index]) / np.maximum(others, 1), 0.0) / np.sqrt(coherence)
        # Combine the network with the other trees of the site, each by its precision.
        network, trees = 1 / (1 - explained), others * coherence / (1 - coherence)
        variance = 1 / (network + trees)
        expected = variance * (mean * network + rest * trees)
        checks.append(_check(name, matrix[index], expected, np.clip(1 - variance, 0.0, 0.98), response=None))
    return whole, segments, checks


def _long_enough(widths) -> bool:
    return np.count_nonzero(np.nan_to_num(np.asarray(widths, dtype=float)) > 0) >= MIN_RINGS


def _on_calendar(first: int, widths: np.ndarray) -> np.ndarray:
    row = np.full(LAST_YEAR - FIRST_YEAR + 1, np.nan)
    signal = standardize_widths(widths)
    start, stop = max(first, FIRST_YEAR), min(first + len(signal) - 1, LAST_YEAR)
    if stop >= start:
        row[start - FIRST_YEAR : stop - FIRST_YEAR + 1] = signal[start - first : stop - first + 1]
    return row


def _coherence(total, values, depth) -> float:
    shared = depth >= 2
    if np.count_nonzero(shared) < 30:
        return 0.3
    cross = (total**2 - (values**2).sum(axis=0))[shared].sum()
    return float(np.clip(cross / (depth * (depth - 1))[shared].sum(), 0.08, 0.8))


def _check_master(master, mean, explained) -> list[DateCheck]:
    years = np.flatnonzero(np.isfinite(master))
    start, length = int(years[0]), int(years[-1] - years[0] + 1)
    pieces = max(1, length // SEGMENT_YEARS)
    spans = [(start, start + length)]
    if pieces > 1:
        spans += [(start + i * length // pieces, start + (i + 1) * length // pieces) for i in range(pieces)]
    checks = []
    for low, high in spans:
        part = master[low:high]
        spread = np.nanstd(part) if np.isfinite(part).sum() >= 30 else 0.0
        if spread > 0:
            row = np.full(len(master), np.nan)
            row[low:high] = (part - np.nanmean(part)) / spread
            checks.append(_check("master", row, mean, explained, response=MASTER_RESPONSE))
    if not checks:
        raise ValueError("The site master is too short to check.")
    return checks


def _check(name, row, mean, explained, *, response) -> DateCheck:
    years = np.flatnonzero(np.isfinite(row))
    first, last = int(years[0]), int(years[-1])
    grid = {} if response is None else {"response": response}
    detail = log_evidence(row[first : last + 1], mean[None], explained[None], **grid)[0, 0]
    evidence = logsumexp(detail, axis=0) - np.log(len(detail))
    # A position needs at least 60 rings, or 60 % of the series, inside the calendar.
    evidence[: int(min(0.6 * (last - first + 1), 60))] = -np.inf
    best = int(evidence.argmax())
    probability = float(np.exp(evidence[best] - logsumexp(evidence)))
    return DateCheck(
        name,
        first + FIRST_YEAR,
        last + FIRST_YEAR,
        best - last,
        probability,
        float(evidence[best]),
        float(evidence[last]),
    )
