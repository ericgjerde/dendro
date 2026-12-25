"""From the probability of every sample to boundaries, confidence values and possible missed rings."""

from __future__ import annotations

import numpy as np
import pytest

from dendro.imaging import ring_detector as D


def _bump(count: int, places: dict[float, float], spread: float = 0.7) -> np.ndarray:
    """Probabilities that add up to the given value around each place."""
    out = np.full(count, 1e-5)
    x = np.arange(count)
    for place, total in places.items():
        shape = np.exp(-0.5 * ((x - place) / spread) ** 2)
        out += total * shape / shape.sum()
    return np.minimum(out, 0.999)[None]


def test_confidence_adds_up_the_evidence_around_a_peak():
    probability = _bump(200, {50: 0.9, 120: 0.6})
    picked = D._pick_boundaries(probability, 0.4, min_distance=4)
    assert picked.samples.tolist() == [50, 120]
    # 1 - (1 - p1)(1 - p2)... is a little less than the sum of the shares.
    assert picked.confidence[0] == pytest.approx(0.69, abs=0.02)
    assert probability[0, 50] < 0.6 < picked.confidence[0]


def test_evidence_counts_once():
    # Two neighbouring peaks: the higher one takes what lies within its reach.
    probability = _bump(100, {50: 0.9, 54: 0.8}, spread=0.8)
    samples, confidence = D._events(probability, np.full(100, 2))
    kept = {int(s): c for s, c in zip(samples, confidence, strict=True) if c > 0.05}
    assert set(kept) == {50, 54}
    total = 1.0 - np.prod(1.0 - probability)
    assert 1.0 - np.prod([1.0 - c for c in confidence]) <= total + 1e-9


def test_networks_that_disagree_by_a_sample_stay_as_sure_as_one_network():
    ahead, behind = _bump(200, {50: 0.9, 120: 0.6}, 0.2), _bump(200, {51: 0.9, 121: 0.6}, 0.2)
    alone = D._pick_boundaries(ahead, 0.4, 4)
    both = D._pick_boundaries(np.concatenate([ahead, behind]), 0.4, 4)
    assert both.confidence == pytest.approx(alone.confidence, abs=0.01)
    assert both.missed == pytest.approx(alone.missed, abs=0.01)
    # One network that sees nothing halves the confidence, and the rest is a possible missed ring.
    blind = np.full((1, 200), 1e-5)
    half = D._pick_boundaries(np.concatenate([ahead, blind]), 0.4, 4)
    assert half.samples.tolist() == [50]
    assert half.confidence[0] == pytest.approx(alone.confidence[0] / 2, abs=0.01)
    assert half.missed[1] == pytest.approx(alone.confidence[1] / 2, abs=0.01)


def test_threshold_follows_the_sensitivity():
    places = {40: 0.95, 80: 0.6, 120: 0.95, 160: 0.25, 200: 0.95}
    probability = _bump(240, places)
    strict = D._pick_boundaries(probability, 0.6, 4)
    normal = D._pick_boundaries(probability, 0.4, 4)
    loose = D._pick_boundaries(probability, 0.15, 4)
    assert [len(p.samples) for p in (strict, normal, loose)] == [3, 4, 5]
    assert set(strict.samples) < set(normal.samples) < set(loose.samples)


def test_rejected_evidence_is_reported_as_a_possible_missed_ring():
    probability = _bump(240, {40: 0.95, 80: 0.3, 120: 0.95, 200: 0.95})
    picked = D._pick_boundaries(probability, 0.5, 4)
    assert picked.samples.tolist() == [40, 120, 200]
    assert len(picked.missed) == 4
    assert picked.missed[1] == pytest.approx(0.27, abs=0.02)
    assert picked.expected_missed[1] == pytest.approx(0.3, abs=0.01)
    assert picked.missed[2] < 0.01
    # The evidence of the accepted boundaries themselves does not count as a missed ring.
    assert picked.missed[0] < 0.05 and picked.missed[3] < 0.05


def test_several_missed_rings_in_one_gap_are_counted():
    probability = _bump(400, {50: 0.95, 120: 0.45, 180: 0.4, 240: 0.45, 350: 0.95}, 0.2)
    picked = D._pick_boundaries(probability, 0.5, 4)
    assert picked.samples.tolist() == [50, 350]
    assert picked.missed[1] == pytest.approx(1 - 0.55 * 0.6 * 0.55, abs=0.01)
    assert picked.expected_missed[1] == pytest.approx(1.3, abs=0.01)


def test_minimum_distance_keeps_the_stronger_boundary():
    probability = _bump(120, {50: 0.7, 56: 0.95, 90: 0.95})
    assert D._pick_boundaries(probability, 0.4, 4).samples.tolist() == [50, 56, 90]
    assert D._pick_boundaries(probability, 0.4, 7).samples.tolist() == [56, 90]


def test_a_wide_gap_keeps_its_weak_candidate_as_a_possible_missed_ring():
    # Four of ten rings on the annotated pine discs are wider than the default maximum of 10 mm.
    # A rule that added a boundary to every wide gap made more errors than it repaired.
    probability = _bump(400, {50: 0.95, 100: 0.95, 200: 0.2, 300: 0.95, 350: 0.95})
    picked = D._pick_boundaries(probability, 0.5, 4)
    assert picked.samples.tolist() == [50, 100, 300, 350]
    assert picked.missed[2] == pytest.approx(0.18, abs=0.02)
    assert np.delete(picked.missed, 2).max() < 0.05


def test_wide_rings_tolerate_less_exact_places():
    wide = {k: 0.9 for k in range(100, 1000, 100)}
    probability = _bump(1000, wide, spread=2.5)
    picked = D._pick_boundaries(probability, 0.5, 4)
    assert picked.samples.tolist() == list(wide)
    assert picked.confidence.min() > 0.55


def test_positions_are_refined_between_samples():
    for place in (50.0, 50.3, 49.6):
        probability = _bump(100, {place: 0.9}, spread=1.0)
        samples = D._pick_boundaries(probability, 0.4, 4).samples
        assert D._refine(probability[0], samples)[0] == pytest.approx(place, abs=0.05)
    assert D._refine(np.zeros(5), np.array([], dtype=int)).shape == (0,)


def test_nothing_is_found_in_empty_evidence():
    picked = D._pick_boundaries(np.full((1, 300), 1e-6), 0.5, 4)
    assert not len(picked.samples) and picked.missed.shape == (1,) and picked.missed[0] < 0.001
