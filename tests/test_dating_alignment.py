"""The alignment algorithm against a full enumeration of every alignment."""

import itertools

import numpy as np
import pytest

from dendro.dating import alignment
from dendro.dating.alignment import (
    absence,
    best_path,
    check_gaps,
    log_evidence,
    trace_alignment,
    years_left,
)

RESPONSE = 0.72
MISSED, EXTRA = 0.06, 0.05


def step_chance(ring, step, previous, rate, gaps):
    """Chance that ``ring`` formed ``step`` years after a ring of year ``previous``."""
    if gaps and ring in gaps:
        low, high = gaps[ring]
        return 1 / (high - low + 1)
    if step == 0:
        return EXTRA
    absent = rate[previous + 1] if previous + 1 >= 0 else MISSED
    if step == 1:
        return 1 - EXTRA - absent
    runs = [alignment.RUN**count for count in range(alignment.LONGEST_RUN)]
    return absent * runs[step - 2] / sum(runs)


def enumerate_alignments(signal, mean, explained, last, gaps):
    """Evidence, error chances and the weight of every path from the definition of the model."""
    emission = alignment._Emission(mean[None], explained[None], np.array([RESPONSE]))
    ratios = [emission(value)[0, 0] if np.isfinite(value) else np.ones(len(mean)) for value in signal]
    rate = np.minimum(MISSED * absence(mean, explained), 0.5)
    rings = len(signal)
    total, missed, extra, lost = 0.0, np.zeros(rings), np.zeros(rings), np.zeros(rings)
    weights = {}
    choices = [
        range(1 + gaps[ring][0], 2 + gaps[ring][1])
        if gaps and ring in gaps
        else range(alignment.LONGEST_RUN + 2)
        for ring in range(1, rings)
    ]
    for moves in itertools.product(*choices):
        years = [last]
        for step in reversed(moves):
            years.append(years[-1] - step)
        years.reverse()
        weight = np.prod(
            [step_chance(ring, step, years[ring - 1], rate, gaps) for ring, step in enumerate(moves, 1)]
        )
        weight *= np.prod([ratios[ring][year] for ring, year in enumerate(years) if year >= 0])
        total += weight
        weights[tuple(years)] = weight
        for ring, step in enumerate(moves, start=1):
            if ring not in (gaps or {}):
                missed[ring] += weight * (step > 1)
                lost[ring] += weight * max(step - 1, 0)
                extra[ring] += weight * (step == 0)
    return np.log(total), missed / total, lost / total, extra / total, weights


@pytest.mark.parametrize("gaps", [None, {3: (1, 3)}])
@pytest.mark.parametrize("missing_value", [False, True])
def test_matches_full_enumeration(gaps, missing_value):
    rng = np.random.default_rng(4)
    mean, explained = 0.7 * rng.normal(size=16), np.full(16, 0.5)
    signal = rng.normal(size=5)
    if missing_value:
        signal[2] = np.nan
    evidence = log_evidence(
        signal, mean[None], explained[None], [(MISSED, EXTRA)], gaps=gaps, response=np.array([RESPONSE])
    )[0, 0, 0]
    for last in range(16):
        expected, missed, lost, extra, weights = enumerate_alignments(signal, mean, explained, last, gaps)
        assert evidence[last] == pytest.approx(expected, abs=1e-5)
        trace = trace_alignment(
            signal, mean, explained, last, response=RESPONSE, missed=MISSED, extra=EXTRA, gaps=gaps
        )
        np.testing.assert_allclose(trace.missed, missed, atol=1e-6)
        np.testing.assert_allclose(trace.lost, lost, atol=1e-6)
        np.testing.assert_allclose(trace.extra, extra, atol=1e-6)
        # Two paths can be equally likely around a ring without a value.
        assert weights[tuple(trace.years.tolist())] == pytest.approx(max(weights.values()), rel=1e-5)


@pytest.mark.parametrize("gaps", [(), ((2, (1, 3)),)])
def test_years_to_the_last_ring_match_full_enumeration(gaps):
    rings, lost = 5, dict(gaps)
    table = years_left(rings, MISSED, EXTRA, gaps)
    for first in range(rings):
        choices = [
            range(1 + lost[ring][0], 2 + lost[ring][1]) if ring in lost else range(alignment.LONGEST_RUN + 2)
            for ring in range(first + 1, rings)
        ]
        expected = np.zeros(table.shape[1])
        for moves in itertools.product(*choices):
            chances = [
                step_chance(ring, step, 0, [MISSED, MISSED], lost)
                for ring, step in enumerate(moves, first + 1)
            ]
            expected[sum(moves)] += np.prod(chances)
        np.testing.assert_allclose(table[first], expected, atol=1e-12)
        assert table[first].sum() == pytest.approx(1.0)


def test_a_blank_reference_gives_no_evidence():
    """All steps together have probability 1, so without references every ratio is 1."""
    for gaps in (None, {2: (0, 40)}):
        evidence = log_evidence(np.ones(30), np.zeros((1, 90)), np.zeros((1, 90)), [(0.02, 0.01)], gaps=gaps)
        np.testing.assert_allclose(evidence, 0.0, atol=1e-5)


def test_missing_rings_are_expected_in_bad_years():
    rate = absence(np.array([-2.0, 0.0, 2.0]), np.full(3, 0.8))
    assert rate[0] > 5 * rate[2]
    draws = np.sqrt(0.8) * np.random.default_rng(0).normal(size=200_000)
    assert absence(draws, np.full(len(draws), 0.8)).mean() == pytest.approx(1.0, abs=0.02)


def test_a_missing_ring_next_to_the_bark_is_not_ruled_out():
    """One ring after a very bad year cannot confirm the count."""
    truth, signal = _simulated(np.random.default_rng(12))
    truth[419] = -3.5
    damaged = np.delete(signal, -2)
    evidence = log_evidence(damaged, truth[None], np.full((1, 600), 0.98), [(0.006, 0.004)])[0, 0, 3]
    calm = truth.copy()
    calm[419] = 1.0
    other = log_evidence(damaged, calm[None], np.full((1, 600), 0.98), [(0.006, 0.004)])[0, 0, 3]
    assert evidence[420] - evidence[419] > other[420] - other[419] + 2


def test_without_errors_rings_are_consecutive():
    path = best_path(np.zeros(6), np.zeros(40), np.zeros(40), 3, response=0.6, missed=0.0, extra=0.0)
    assert list(path) == [-2, -1, 0, 1, 2, 3]


def test_long_series_stay_finite():
    rng = np.random.default_rng(0)
    evidence = log_evidence(
        rng.normal(size=900), rng.normal(size=(1, 726)), np.full((1, 726), 0.9), [(0.02, 0.02)]
    )
    assert np.isfinite(evidence).all()


def _simulated(rng, rings=140, years=600, last=420):
    """A site signal and a tree that follows it closely."""
    truth = rng.normal(size=years)
    signal = 0.8 * truth[last - rings + 1 : last + 1] + 0.6 * rng.normal(size=rings)
    return truth, signal


def test_finds_a_run_of_missing_rings():
    truth, signal = _simulated(np.random.default_rng(8))
    damaged = np.delete(signal, slice(90, 94))
    trace = trace_alignment(damaged, truth, np.ones(600) * 0.98, 420, response=0.8, missed=0.006, extra=0.004)
    zone = slice(84, 97)
    assert trace.missed[zone].sum() > 0.9
    assert trace.lost[zone].sum() == pytest.approx(4, abs=0.4)
    assert trace.years[0] == 420 - 140 + 1


def test_finds_a_ring_that_was_counted_twice():
    truth, signal = _simulated(np.random.default_rng(3))
    damaged = np.insert(signal, 60, signal[60])
    trace = trace_alignment(damaged, truth, np.ones(600) * 0.98, 420, response=0.8, missed=0.006, extra=0.004)
    assert trace.extra[54:68].sum() > 0.9
    assert trace.years[0] == 420 - 140 + 1


@pytest.mark.parametrize("gaps", [{0: (0, 3)}, {50: (0, 3)}, {5: (4, 2)}, {5: (-1, 2)}, {5: (0, 500)}])
def test_rejects_impossible_gaps(gaps):
    with pytest.raises(ValueError, match="gap"):
        check_gaps(gaps, 50)
