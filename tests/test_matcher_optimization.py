"""Correctness checks for deferred peak statistics and strict report JSON."""

import inspect
import json

import numpy as np
import pytest

from dendro.crossdating.correlator import (
    _compute_sliding_stats,
    _prepare_series_stats,
    calculate_gleichlauf,
    calculate_pvalue,
)
from dendro.crossdating.matcher import (
    CrossdateMatcher,
    DatingCandidate,
    DatingReport,
)


@pytest.mark.parametrize("with_gaps", [False, True])
def test_deferred_peak_statistics_equal_full_lag_statistics(with_gaps: bool):
    rng = np.random.default_rng(9012)
    sample = rng.normal(size=83)
    reference = rng.normal(size=231)
    if with_gaps:
        sample[[13, 46]] = np.nan
        reference[[75, 141, 188]] = np.nan

    full = _compute_sliding_stats(sample, reference, 1600, min_overlap=30, compute_glk=True, compute_p=True)
    deferred = _compute_sliding_stats(
        sample, reference, 1600, min_overlap=30, compute_glk=False, compute_p=False
    )

    positions, correlations, t_values, p_values, overlaps, glks = full
    d_positions, d_correlations, d_t_values, _, d_overlaps, _ = deferred
    np.testing.assert_array_equal(positions, d_positions)
    np.testing.assert_array_equal(overlaps, d_overlaps)
    np.testing.assert_allclose(correlations, d_correlations, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(t_values, d_t_values, atol=0.0, rtol=0.0)

    selected = np.argsort(np.nan_to_num(t_values, nan=-1.0, posinf=1e9))[-8:]
    for idx in selected:
        assert calculate_pvalue(float(t_values[idx]), int(overlaps[idx])) == pytest.approx(
            p_values[idx], rel=1e-12, abs=1e-300
        )
        start = int(positions[idx] - 1600)
        sample_start = max(0, -start)
        sample_end = min(len(sample), len(reference) - start)
        ref_start = max(0, start)
        ref_end = min(len(reference), start + len(sample))
        assert calculate_gleichlauf(
            sample[sample_start:sample_end], reference[ref_start:ref_end]
        ) == pytest.approx(glks[idx], abs=1e-12)


@pytest.mark.parametrize("with_gaps", [False, True])
def test_precomputed_series_moments_preserve_sliding_statistics(with_gaps: bool):
    rng = np.random.default_rng(311)
    sample = rng.normal(size=83)
    reference = rng.normal(size=231)
    if with_gaps:
        sample[19] = np.nan
        reference[115] = np.nan

    direct = _compute_sliding_stats(sample, reference, 1600, min_overlap=30)
    cached = _compute_sliding_stats(
        sample,
        reference,
        1600,
        min_overlap=30,
        sample_stats=_prepare_series_stats(sample),
        reference_stats=_prepare_series_stats(reference),
    )
    for expected, actual in zip(direct, cached):
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def _candidate(*, t_value: float = float("inf")) -> DatingCandidate:
    return DatingCandidate(
        reference_id="REF1",
        reference_name="Reference one",
        reference_species="TSCA",
        reference_state="NH",
        reference_file_type="rwl",
        reference_material_group="hemlock",
        proposed_start_year=1700,
        proposed_end_year=1749,
        correlation=1.0,
        t_value=t_value,
        p_value=0.0,
        overlap=50,
        gleichlauf=100.0,
    )


def test_report_encodes_non_finite_statistics_as_null_for_strict_json():
    report = DatingReport(
        sample_name="perfect",
        sample_length=50,
        bark_edge=False,
        requested_orientation="oldest_to_newest",
        chosen_orientation="oldest_to_newest",
        analysis_orientation="oldest_to_newest",
        status="ranked",
        policy_version="test",
        candidates=[_candidate()],
        diagnostics={
            "top_t_value": float("inf"),
            "nested": (np.float64(float("nan")), np.int64(3)),
        },
    )

    payload = report.to_dict()
    json.dumps(payload, allow_nan=False)
    assert payload["best_candidate"]["t_value"] is None
    assert payload["diagnostics"]["top_t_value"] is None
    assert payload["diagnostics"]["nested"] == [None, 3]


def test_failed_recommendation_checks_are_machine_readable():
    matcher = CrossdateMatcher()
    failures = matcher._recommendation_failures(_candidate(t_value=4.0), recommendation_blocked=True)

    assert failures == [
        "sparse_reference_coverage",
        "composite_score_below_threshold",
        "t_value_below_threshold",
        "segment_consistency_below_threshold",
        "year_consensus_support_below_threshold",
        "score_gap_below_threshold",
    ]


def test_bark_edge_defaults_are_conservative():
    assert inspect.signature(CrossdateMatcher.date_sample).parameters["has_bark_edge"].default is False
    from dendro.crossdating.matcher import date_measurements

    assert inspect.signature(date_measurements).parameters["has_bark_edge"].default is False


def test_search_plan_uses_date_sample_era_and_normalized_filters():
    class EmptyIndex:
        def search(self, **kwargs):
            self.calls = getattr(self, "calls", []) + [kwargs]
            return []

    index = EmptyIndex()
    plan = CrossdateMatcher(index=index).search_plan(
        sample_length=50,
        species_filter=["tsca"],
        state_filter=["nh"],
        era_start=1700,
        era_end=1850,
        min_overlap=30,
    )
    assert plan.reference_count == 0
    assert index.calls[0] == {
        "species": ["TSCA"],
        "states": ["NH"],
        "min_year": 1650,
        "max_year": 1850,
        "min_overlap": 30,
    }


@pytest.mark.parametrize("length", [1, 2, 3, 30, 101, 246, 991])
def test_fast_median_matches_numpy_on_finite_work_vectors(length):
    from dendro.crossdating.matcher import _finite_median_inplace

    values = np.random.default_rng(length).normal(size=length)
    assert _finite_median_inplace(values.copy()) == np.median(values)
    ties = np.round(values)
    assert _finite_median_inplace(ties.copy()) == np.median(ties)


@pytest.mark.parametrize("with_gaps", [False, True])
def test_finalist_batches_match_individual_segment_scores(with_gaps):
    from dendro.crossdating.correlator import segment_correlation

    rng = np.random.default_rng(421)
    sample = rng.normal(size=411)
    if with_gaps:
        sample[::11] = np.nan
    alignments = []
    expected = []
    for length in (15, 20, 35, 47, 79, 80, 99, 100, 101, 239, 412):
        for offset in (-40, 0, 10):
            master = rng.normal(size=length)
            if with_gaps:
                master[::8] = np.nan
            alignments.append((master, offset))
            first = max(0, -offset)
            overlap = min(len(sample) - first, length - max(offset, 0))
            scores = segment_correlation(
                sample[first:],
                master[max(offset, 0) :],
                segment_length=min(50, max(20, overlap // 2)),
                lag=max(10, min(25, overlap // 4)),
            )
            expected.append([(start + first, r, t) for start, r, t in scores])
    alignments.extend([(np.ones(130), 1), (np.full(101, np.nan), -2)])
    expected.extend([[], []])
    assert CrossdateMatcher._candidate_segments(sample, alignments) == expected


def test_correlation_benchmark_checks_every_available_lag():
    from scripts.benchmark_speed import FIXTURES, measure_correlation

    result = measure_correlation(FIXTURES.parents[1] / "data" / "reference", repeats=1)
    assert {site: r["checked_lags"] for site, r in result["correlations"].items()} == {
        "CT002": 356,
        "NH001": 764,
    }


def test_long_overlap_preserves_segment_order_across_batches():
    from dendro.crossdating.correlator import segment_correlation

    rng = np.random.default_rng(15)
    sample = rng.normal(size=52_000)
    reference = rng.normal(size=len(sample))
    [segments] = CrossdateMatcher._candidate_segments(sample, [(reference, 0)])
    assert segments == segment_correlation(sample, reference)
