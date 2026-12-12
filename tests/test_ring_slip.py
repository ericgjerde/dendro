"""Tests for the experimental review-only ring-slip diagnostic."""

import json

import numpy as np
import pytest

from dendro.crossdating.slip import review_ring_slip


def _sample_with_slip(offset: int, *, seed: int = 23) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    master = rng.uniform(0.2, 2.0, size=300)
    split = 83
    sample = np.concatenate((master[:split], master[split + offset : 180 + offset]))
    return sample, master, split


@pytest.mark.parametrize(
    ("offset", "direction"),
    [(-1, "sample_suffix_earlier_by_one_year"), (1, "sample_suffix_later_by_one_year")],
)
def test_finds_a_clear_single_year_slip_with_direction_and_boundary(offset, direction):
    sample, master, split = _sample_with_slip(offset)

    result = review_ring_slip(
        sample,
        master,
        sample_start_year=1700,
        master_start_year=1700,
        min_pairs=30,
    )

    assert result["status"] == "candidate_for_review"
    assert result["applied_correction"] is False
    assert result["candidate"]["sample_suffix_year_offset"] == offset
    assert result["candidate"]["candidate_direction"] == direction
    assert result["candidate"]["split_sample_index"] == split
    assert result["candidate"]["boundary_between_sample_indices"] == [split - 1, split]
    assert result["candidate"]["boundary_nominal_years"] == [1700 + split - 1, 1700 + split]
    assert (
        result["candidate"]["suffix_pair_count_no_shift"] == result["candidate"]["suffix_pair_count_shifted"]
    )
    assert result["candidate"]["piecewise_correlation_gain"] > 0.2
    json.dumps(result)


def test_uses_finite_mask_for_conditioned_series_including_negative_values():
    sample, master, split = _sample_with_slip(1)
    sample = sample - 1.0
    master = master - 1.0
    sample[10] = np.nan
    master[100] = np.nan

    result = review_ring_slip(
        sample,
        master,
        sample_start_year=1700,
        master_start_year=1700,
        min_pairs=30,
        conditioned=True,
    )

    assert result["conditioned"] is True
    assert result["status"] == "candidate_for_review"
    assert result["candidate"]["split_sample_index"] == split
    assert result["candidate"]["candidate_direction"] == "sample_suffix_later_by_one_year"


def test_unshifted_unrelated_samples_do_not_produce_a_review_candidate():
    rng = np.random.default_rng(51)
    master = rng.uniform(0.1, 3.0, size=260)
    sample = np.random.default_rng(52).uniform(0.1, 3.0, size=160)

    result = review_ring_slip(
        sample,
        master,
        sample_start_year=1800,
        master_start_year=1800,
        min_pairs=25,
    )

    assert result["status"] in {"no_clear_slip_candidate", "ambiguous"}
    assert result["candidate"] is None
    assert result["applied_correction"] is False


def test_constant_series_is_reported_as_uninformative():
    result = review_ring_slip(
        np.ones(100),
        np.ones(120),
        sample_start_year=1800,
        master_start_year=1790,
        min_pairs=20,
    )

    assert result["status"] == "uninformative"
    assert result["candidate"] is None


def test_short_samples_and_insufficient_common_pairs_are_guarded():
    short = review_ring_slip(
        np.arange(1, 35, dtype=float),
        np.arange(1, 40, dtype=float),
        sample_start_year=1900,
        master_start_year=1900,
        min_pairs=20,
    )
    assert short["status"] == "insufficient_data"

    sample, master, _ = _sample_with_slip(1)
    sample[:] = np.nan
    sparse = review_ring_slip(
        sample,
        master,
        sample_start_year=1700,
        master_start_year=1700,
        min_pairs=20,
    )
    assert sparse["status"] == "insufficient_data"


def test_uses_common_nominal_and_shifted_pairs_and_reports_counts():
    sample, master, split = _sample_with_slip(1)
    # The shifted alignment at the last sample position is outside the master.
    # That position must be omitted from both suffix correlations.
    master = master[:180]

    result = review_ring_slip(
        sample,
        master,
        sample_start_year=1700,
        master_start_year=1700,
        min_pairs=30,
    )

    assert result["status"] == "candidate_for_review"
    assert result["candidate"]["split_sample_index"] == split
    assert (
        result["candidate"]["suffix_pair_count_no_shift"] == result["candidate"]["suffix_pair_count_shifted"]
    )
    assert result["candidate"]["suffix_pair_count_shifted"] == len(sample) - split - 1


def test_rejects_non_1d_series_and_invalid_min_pairs():
    with pytest.raises(ValueError, match="one-dimensional"):
        review_ring_slip(np.ones((10, 2)), np.ones(30), sample_start_year=1, master_start_year=1)
    with pytest.raises(ValueError, match="at least 3"):
        review_ring_slip(np.ones(30), np.ones(30), sample_start_year=1, master_start_year=1, min_pairs=2)
